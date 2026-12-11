"""Portable local retrieval. No catalogs, precomputed vectors or model weights bundled."""

import inspect
import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .embedding import FrozenEncoder
from .provenance import sha256
from .retrieval_warnings import WARNINGS
from .runtime import inference_runtime
from .schema import validate_records
from .similarity import build_retrieval_index, load_retrieval_index, search_similar_galaxies

POOLS = ("global_mean", "native_unified")
BINDINGS = (
    "model_id",
    "weight_sha256",
    "normalization_sha256",
    "encoder_sha256",
    "pooling_sha256",
    "architecture_sha256",
    "schema_sha256",
    "transform_sha256",
    "grids_sha256",
    "preprocessing_sha256",
)


def conditioning_signatures(bundle, objects):
    signatures = []
    names = [f["name"] for f in bundle.schema["fields"]]
    for obj in objects:
        absent = next((n for n in names if n not in obj["observed"]), None)
        if absent:
            _, rows, _ = validate_records(bundle, [obj], [absent])
            row = rows[0]
        else:
            row = {}
            for name, value in obj["observed"].items():
                target = next(n for n in names if n != name)
                _, rows, _ = validate_records(
                    bundle, [{"object_id": obj["object_id"], "observed": {name: value}}], [target]
                )
                row.update(rows[0])
        signatures.append(
            {
                name: sorted(int(i) for i, v in zip(item[0], item[2], strict=True) if v)
                for name, item in sorted(row.items())
            }
        )
    return signatures


def embed_galaxies(model, objects, *, batch_size=2):
    """Extract two established 768D pools from the supplied resident MosaicModel.

    Returns raw FP32 embeddings, exact effective conditioning signatures, and
    checkpoint/transform/runtime provenance. No reference index is needed.
    """
    import torch

    if any(p.dtype != torch.float32 or p.device.type != "cpu" for p in model.model.parameters()):
        raise ValueError("Public embedding extraction requires frozen FP32 CPU model parameters")
    bundle = model.bundle
    signatures = conditioning_signatures(bundle, objects)
    with inference_runtime(model.runtime_mode, model.model) as effective:
        encoder = FrozenEncoder(model)
        result = encoder.embed_batch(objects, batch_size=batch_size)
    provenance = {
        "model_id": bundle.manifest["model_id"],
        "weight_sha256": bundle.manifest["assets"]["model.safetensors"],
        "normalization_sha256": bundle.manifest["assets"]["normalization.json"],
        "encoder_sha256": sha256(inspect.getsourcefile(type(model.model))),
        "pooling_sha256": sha256(Path(__file__).with_name("embedding.py")),
        "architecture_sha256": bundle.manifest["assets"]["architecture.json"],
        "schema_sha256": bundle.manifest["assets"]["modality_schema.json"],
        "transform_sha256": bundle.manifest["assets"]["transform_policy.json"],
        "grids_sha256": bundle.manifest["assets"]["grids.npz"],
        "preprocessing_sha256": {
            n: sha256(Path(__file__).with_name(n))
            for n in ["preprocessing.py", "transforms.py", "batching.py"]
        },
        "runtime": {
            "torch": effective["torch_version"],
            "device": "cpu",
            "fp32": True,
            "tf32": False,
            "mode": effective["mode"],
            "attention_policy": effective["attention_policy"],
            "threads": effective["intra_op_threads"],
            "matmul_precision": effective["matmul_precision"],
        },
        "effective_runtime": effective,
        "warnings": WARNINGS,
    }
    arrays = {pool: result["embeddings"][pool] for pool in POOLS}
    for array in arrays.values():
        if (
            array.shape != (len(objects), 768)
            or array.dtype != np.float32
            or not np.isfinite(array).all()
        ):
            raise ValueError("Expected finite FP32 768-dimensional embeddings")
    return {
        "object_ids": result["object_ids"],
        "embeddings": arrays,
        "conditioning": signatures,
        "provenance": provenance,
        "request_sha256": result["request_sha256"],
        "effective_token_masks": result["effective_token_masks"],
    }


def build_reference_index(
    directory, embedded, *, pooling="global_mean", properties=None, property_contract=None
):
    """Build a local index from user-owned embedding results and optional properties.

    Properties are {name: {values: numeric ndarray, valid: boolean ndarray}}.
    Contracts must declare a unit and definition for every associated property.
    All records must have the same effective observed-modality/bin configuration.
    """
    dest = Path(directory).absolute()
    if dest.exists():
        raise ValueError("Index output must not exist; existing indices are never overwritten")
    if pooling not in POOLS:
        raise ValueError(f"Choose pooling from {POOLS}")
    signatures = embedded["conditioning"]
    if not signatures or any(s != signatures[0] for s in signatures):
        raise ValueError(
            "Reference records require one identical conditioning configuration per index"
        )
    vectors = np.asarray(embedded["embeddings"][pooling])
    if vectors.dtype != np.float32 or vectors.shape != (len(signatures), 768):
        raise ValueError("Require FP32 (N,768) reference vectors")
    ids = embedded["object_ids"]
    if any(not isinstance(i, str) or not i for i in ids):
        raise ValueError("Reference galaxy IDs must be nonempty strings")
    provenance = embedded["provenance"]
    for key in BINDINGS:
        if key not in provenance:
            raise ValueError("Missing embedding provenance: " + key)
    properties = properties or {}
    contract = property_contract or {}
    if set(contract) != set(properties):
        raise ValueError("Provide a unit and definition contract for every property")
    payload = {}
    for name, prop in properties.items():
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", name):
            raise ValueError("Property names must be simple identifiers")
        values = np.asarray(prop["values"])
        valid = np.asarray(prop["valid"])
        if values.dtype.kind not in "fiu" or values.ndim < 1 or len(values) != len(ids):
            raise ValueError("Properties require numeric arrays aligned with reference IDs")
        if (
            valid.dtype != bool
            or valid.shape != values.shape
            or not np.isfinite(values[valid]).all()
        ):
            raise ValueError(
                "Property validity masks must match values; valid values must be finite"
            )
        if not contract[name].get("unit") or not contract[name].get("definition"):
            raise ValueError("Explicit property units and definitions are required")
        payload["reference__" + name] = values
        payload["reference_valid__" + name] = valid
    dest.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".mosaic-index-", dir=dest.parent))
    try:
        metadata = {k: provenance[k] for k in BINDINGS}
        metadata.update(
            format="mosaic-retrieval-v1",
            conditioning=signatures[0],
            pooling=pooling,
            split="user-provided",
            subset="user-provided reference catalog",
            runtime=provenance["runtime"],
            embedding_provenance=provenance,
            property_contract=contract,
        )
        build_retrieval_index(staging, vectors, ids, metadata)
        metadata = json.loads((staging / "index.json").read_text())
        if payload:
            np.savez_compressed(staging / "properties.npz", **payload)
            metadata["property_asset"] = {
                "file": "properties.npz",
                "sha256": sha256(staging / "properties.npz"),
            }
        (staging / "index.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        load_reference_index(staging)
        staging.rename(dest)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return {
        "path": str(dest),
        "manifest_sha256": sha256(dest / "index.json"),
        "count": len(ids),
        "pooling": pooling,
    }


def load_reference_index(directory):
    index = load_retrieval_index(directory)
    meta = index["metadata"]
    if meta.get("format") != "mosaic-retrieval-v1" or meta["dimension"] != 768:
        raise ValueError(
            "Require a public mosaic-retrieval-v1 768D index; build one with build_reference_index"
        )
    for key in BINDINGS:
        if key not in meta:
            raise ValueError("Missing index model/transform provenance: " + key)
    index["properties"] = {}
    if "property_asset" in meta:
        asset = meta["property_asset"]
        if (
            asset["file"] != "properties.npz"
            or sha256(Path(directory) / asset["file"]) != asset["sha256"]
        ):
            raise ValueError("Reference property integrity failure")
        with np.load(Path(directory) / asset["file"], allow_pickle=False) as z:
            for name in meta["property_contract"]:
                values = z["reference__" + name]
                valid = z["reference_valid__" + name]
                if (
                    len(values) != meta["count"]
                    or values.dtype.kind not in "fiu"
                    or valid.shape != values.shape
                    or valid.dtype != bool
                ):
                    raise ValueError("Invalid property payload shape/type")
                if not np.isfinite(values[valid]).all():
                    raise ValueError("Nonfinite property marked valid")
                index["properties"][name] = {"values": values, "valid": valid}
    return index


def search_reference_index(
    index, embedded, *, k=20, property_fields=None, allow_cross_runtime=False
):
    """Original exact FP32 cosine, strict model/mask compatibility, self exclusion."""
    meta = index["metadata"]
    actual = embedded["provenance"]
    for key in BINDINGS:
        if actual.get(key) != meta[key]:
            raise ValueError("Incompatible query/reference provenance: " + key)
    if any(s != meta["conditioning"] for s in embedded["conditioning"]):
        raise ValueError("Incompatible conditioning; use matching observed modalities and bins")
    fields = property_fields or []
    if (
        not isinstance(fields, list)
        or len(set(fields)) != len(fields)
        or any(f not in index["properties"] for f in fields)
    ):
        raise ValueError("Choose property_fields from the operator index property contract")
    provenance = {key: actual[key] for key in ["weight_sha256", "normalization_sha256"]}
    provenance.update(
        conditioning=meta["conditioning"], pooling=meta["pooling"], runtime=actual["runtime"]
    )
    result = search_similar_galaxies(
        index,
        embedded["embeddings"][meta["pooling"]],
        provenance,
        k=k,
        query_ids=embedded["object_ids"],
        allow_cross_runtime=allow_cross_runtime,
    )
    rows = np.asarray(result["reference_rows"])
    # row_mapping for public indices is the identity mapping created by the builder.
    result["properties"] = {
        f: {kind: value[rows] for kind, value in index["properties"][f].items()} for f in fields
    }
    result["property_contract"] = {f: meta["property_contract"][f] for f in fields}
    if result["cross_runtime"]:
        result["warnings"].append("CROSS_RUNTIME_EMBEDDING_COMPARISONS_NOT_EXACTLY_GUARANTEED")
    return result
