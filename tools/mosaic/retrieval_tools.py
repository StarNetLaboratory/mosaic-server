"""Unified CPU retrieval tools. Reference locations are operator-controlled only."""

import json
import os
import re
from pathlib import Path

from .artifacts import output_directory
from .runtime import configuration, selected_model
from .requests import DEFAULT_MODEL
from .settings import Settings


def _sha(path):
    import hashlib

    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def _registry():
    value = os.environ.get("MOSAIC_RETRIEVAL_REGISTRY")
    if not value:
        return {}
    path = Path(value).resolve()
    data = json.loads(path.read_text())
    entries = data.get("indices")
    if not isinstance(entries, dict):
        raise ValueError("MOSAIC_RETRIEVAL_REGISTRY must contain an indices object; see docs/RETRIEVAL.md")
    result = {}
    for key, spec in entries.items():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", key):
            raise ValueError("Index IDs must be simple identifiers")
        root = (path.parent / Path(spec["path"])).resolve()
        if _sha(root / "index.json") != spec["manifest_sha256"]:
            raise ValueError("Operator index manifest digest mismatch: " + key)
        metadata = json.loads((root / "index.json").read_text())
        if metadata.get("format") != "mosaic-retrieval-v1":
            raise ValueError("Build a public-format index with build_reference_index")
        result[key] = {**spec, "path": str(root), "metadata": metadata}
    return result


def _available():
    entries = _registry()
    if not entries:
        raise ValueError(
            "No reference index configured. Extract embeddings, build a compatible local index with "
            "build_reference_index, then set MOSAIC_RETRIEVAL_REGISTRY; see docs/RETRIEVAL.md. "
            "Reconstruction and embedding extraction work without an index."
        )
    return entries


def list_mosaic_retrieval_indices() -> dict:
    """Discover locally configured indices; an empty catalog needs no model or inference dependencies."""
    entries = _registry()
    return {
        "status": "ready" if entries else "no_indices_configured",
        "indices": [
            {
                "index_id": key,
                "count": spec["metadata"]["count"],
                "conditioning": spec["metadata"]["conditioning"],
                "pooling": spec["metadata"]["pooling"],
            }
            for key, spec in entries.items()
        ],
        "message": "Reference catalogs are user-provided; no reference database is bundled. "
        "See docs/RETRIEVAL.md to build and register a compatible local index.",
    }


def describe_mosaic_retrieval_index(index_id: str) -> dict:
    """Verify a registered index and inspect its conditioning, model, runtime, units and integrity."""
    entries = _available()
    if index_id not in entries:
        raise ValueError("Unknown registered index ID")
    from mosaic_inference.retrieval import load_reference_index

    spec = entries[index_id]
    index = load_reference_index(spec["path"])
    return {
        "index_id": index_id,
        "metadata": index["metadata"],
        "manifest_sha256": spec["manifest_sha256"],
        "allow_cross_runtime": spec.get("allow_cross_runtime", False),
    }


def _save(kind, arrays, metadata):
    import numpy as np

    settings = Settings.environment()
    with output_directory(settings, kind) as directory:
        np.savez_compressed(directory / "arrays.npz", **arrays)
        (directory / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        hashes = {p.name: _sha(p) for p in directory.iterdir() if p.is_file()}
        (directory / "SHA256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    return {"artifact_id": directory.name, "artifact_path": str(directory), "files": hashes, "metadata": metadata}


def compute_mosaic_embeddings(objects: list[dict], pooling: str = "auto") -> dict:
    """Extract FP32 768D embeddings with the resident reconstruction model; no index is required.

    auto selects global_mean for the returned embeddings array. Both established
    pools are retained in the artifact; retrieval uses the registered index pool.
    Inputs require native units. See the mosaic-galaxy-retrieval scientific skill.
    """
    if not isinstance(objects, list) or not 1 <= len(objects) <= 16:
        raise ValueError("Supply 1..16 native-unit objects")
    if pooling not in ["auto", "global_mean", "native_unified"]:
        raise ValueError("Choose auto, global_mean or native_unified")
    from mosaic_inference.retrieval import embed_galaxies

    settings, registry = configuration()
    if len(json.dumps(objects, allow_nan=False).encode()) > settings.max_request_bytes:
        raise ValueError("Embedding request exceeds configured byte limit; use fewer objects")
    with selected_model(settings, registry, DEFAULT_MODEL) as (model, lifecycle):
        result = embed_galaxies(model, objects, batch_size=2)
    chosen = "global_mean" if pooling == "auto" else pooling
    arrays = dict(result.pop("embeddings"))
    arrays["embeddings"] = arrays[chosen]
    result.update(
        kind="mosaic-embeddings-v1",
        pooling=chosen,
        available_pooling=["global_mean", "native_unified"],
        shared_reconstruction_model=True,
        public_model_lifecycle=lifecycle,
    )
    return _save("embeddings", arrays, result)


compute_mosaic_embeddings.weight = "heavy"


def _embedded(token):
    if not re.fullmatch(r"embeddings-[a-f0-9]{32}", token):
        raise ValueError("Use an embedding_artifact_id returned by this server, not a path")
    root = Settings.environment().output_root
    directory = root / token
    if directory.is_symlink() or directory.resolve().parent != root.resolve():
        raise ValueError("Embedding artifact escapes configured output root")
    hashes = json.loads((directory / "SHA256.json").read_text())
    if set(hashes) != {"arrays.npz", "metadata.json"}:
        raise ValueError("Incomplete embedding artifact integrity record")
    for name, digest in hashes.items():
        if (directory / name).is_symlink() or _sha(directory / name) != digest:
            raise ValueError("Embedding artifact integrity failure")
    import numpy as np

    meta = json.loads((directory / "metadata.json").read_text())
    if meta.get("kind") != "mosaic-embeddings-v1":
        raise ValueError("Not a public embedding artifact")
    with np.load(directory / "arrays.npz", allow_pickle=False) as z:
        meta["embeddings"] = {pool: z[pool] for pool in ["global_mean", "native_unified"]}
    return meta


def search_mosaic_similar_galaxies(
    index_id: str | None = None,
    objects: list[dict] | None = None,
    observed: dict | None = None,
    query_id: str = "query",
    k: int = 20,
    embedding_artifact_id: str | None = None,
    property_fields: list[str] | None = None,
) -> dict:
    """Exact Top-K cosine retrieval from operator-registered, conditioning-compatible local references.

    Cosines are not probabilities; reference properties and neighbor dispersion
    are not calibrated predictions or uncertainty. Known object IDs exclude self.
    """
    entries = _available()  # Explain missing configuration before any neural work.
    if type(k) is not int or not 1 <= k <= 100:
        raise ValueError("k must be an integer in 1..100")
    if embedding_artifact_id is not None:
        if objects is not None or observed is not None:
            raise ValueError("Supply an artifact ID or observations, not both")
        embedded = _embedded(embedding_artifact_id)
    else:
        if objects is not None and observed is not None:
            raise ValueError("Supply objects or observed, not both")
        objects = objects if objects is not None else [{"object_id": query_id, "observed": observed}]
        embedded = _embedded(compute_mosaic_embeddings(objects)["artifact_id"])
    if index_id is not None and index_id not in entries:
        raise ValueError("Unknown registered index ID")
    from mosaic_inference.retrieval import load_reference_index, search_reference_index

    matches = []
    output = {}
    properties = {}
    contract = None
    for i, signature in enumerate(embedded["conditioning"]):
        candidates = [index_id] if index_id else list(entries)
        candidates = [key for key in candidates if entries[key]["metadata"]["conditioning"] == signature]
        if len(candidates) != 1:
            raise ValueError(
                "Select exactly one conditioning-compatible registered index; specify index_id for ambiguity"
            )
        key = candidates[0]
        spec = entries[key]
        one = {
            **embedded,
            "object_ids": [embedded["object_ids"][i]],
            "conditioning": [signature],
            "embeddings": {p: v[i : i + 1] for p, v in embedded["embeddings"].items()},
        }
        result = search_reference_index(
            load_reference_index(spec["path"]),
            one,
            k=k,
            property_fields=property_fields,
            allow_cross_runtime=spec.get("allow_cross_runtime", False),
        )
        returned = result.pop("properties")
        if contract is not None and contract != result["property_contract"]:
            raise ValueError("Mixed indices require identical requested property contracts")
        contract = result["property_contract"]
        result["index_id"] = key
        matches.append(result)
        for field, arrays in returned.items():
            for kind, values in arrays.items():
                name = ("reference__" if kind == "values" else "reference_valid__") + field
                properties.setdefault(name, []).append(values[0])
    import numpy as np

    output.update(
        neighbor_ids=np.asarray([r["galaxy_ids"][0] for r in matches]),
        similarities=np.asarray([r["similarities"][0] for r in matches], np.float32),
    )
    output.update({name: np.stack(values) for name, values in properties.items()})
    # Do not inline full reference identities or vectors in the response.
    metadata = {
        "queries": [{k: v for k, v in r.items() if k not in ["galaxy_ids", "index_provenance"]} for r in matches],
        "top_k": k,
        "query_count": len(matches),
        "property_contract": contract,
        "embedding_provenance": embedded["provenance"],
        "warnings": list(dict.fromkeys(w for r in matches for w in r["warnings"])),
    }
    return _save("neighbors", output, metadata)


search_mosaic_similar_galaxies.weight = "heavy"
