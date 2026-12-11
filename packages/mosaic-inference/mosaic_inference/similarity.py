"""Exact chunked cosine index. Private local artifacts; no executable serialization."""

import json
from pathlib import Path

import numpy as np

from .provenance import sha256
from .retrieval_warnings import WARNINGS


def unit(x):
    x = np.asarray(x, dtype=np.float32)
    if (
        x.ndim != 2
        or len(x) == 0
        or not np.isfinite(x).all()
        or np.any(np.linalg.norm(x, axis=1) <= 0)
    ):
        raise ValueError("Finite nonzero 2D embeddings required")
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def build_retrieval_index(
    directory,
    embeddings,
    galaxy_ids,
    metadata,
    row_mapping=None,
    related_ids=None,
    dataset_row_mapping=None,
):
    path = Path(directory)
    if path.exists() and any(path.iterdir()):
        raise ValueError("Refuse to overwrite existing index")
    required = {
        "conditioning",
        "pooling",
        "weight_sha256",
        "normalization_sha256",
        "split",
        "subset",
        "runtime",
    }
    if not required <= metadata.keys():
        raise ValueError("Incomplete index provenance")
    e = unit(embeddings)
    ids = np.asarray(galaxy_ids, dtype=str)
    if len(ids) != len(e) or len(set(ids)) != len(ids) or any(not i for i in ids):
        raise ValueError("Unique stable IDs required")
    rows = np.arange(len(ids)) if row_mapping is None else np.asarray(row_mapping)
    if rows.shape != (len(ids),) or len(set(rows.tolist())) != len(rows):
        raise ValueError("Invalid row mapping")
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "embeddings.npy", e, allow_pickle=False)
    dataset_rows = rows if dataset_row_mapping is None else np.asarray(dataset_row_mapping)
    if dataset_rows.shape != rows.shape or len(set(dataset_rows.tolist())) != len(dataset_rows):
        raise ValueError("Invalid original dataset row mapping")
    np.savez(
        path / "identities.npz",
        ids=ids,
        rows=rows,
        dataset_rows=dataset_rows,
        related=np.asarray(related_ids if related_ids is not None else ids, dtype=str),
    )
    m = {
        **metadata,
        "dimension": e.shape[1],
        "dtype": "float32",
        "count": len(e),
        "warnings": WARNINGS,
        "assets": {n: sha256(path / n) for n in ["embeddings.npy", "identities.npz"]},
    }
    (path / "index.json").write_text(json.dumps(m, indent=2, allow_nan=False))
    return load_retrieval_index(path)


def load_retrieval_index(directory):
    path = Path(directory)
    m = json.loads((path / "index.json").read_text())
    if (
        set(m.get("assets", {})) != {"embeddings.npy", "identities.npz"}
        or m.get("dtype") != "float32"
    ):
        raise ValueError("Incomplete index integrity metadata")
    for name, digest in m["assets"].items():
        if name not in {"embeddings.npy", "identities.npz"} or sha256(path / name) != digest:
            raise ValueError("Index integrity failure")
    e = np.load(path / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    with np.load(path / "identities.npz", allow_pickle=False) as f:
        ids = f["ids"]
        rows = f["rows"]
        related = f["related"]
        dataset_rows = f["dataset_rows"]
    if (
        e.shape != (m["count"], m["dimension"])
        or e.dtype != np.float32
        or len(ids) != len(e)
        or len(set(ids)) != len(ids)
        or rows.shape != (len(ids),)
        or related.shape != (len(ids),)
        or len(set(rows.tolist())) != len(rows)
        or not np.isfinite(e).all()
        or not np.allclose(np.linalg.norm(e, axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Invalid index payload")
    return {
        "embeddings": e,
        "ids": ids,
        "rows": rows,
        "dataset_rows": dataset_rows,
        "related": related,
        "metadata": m,
    }


def exact_topk(queries, references, k=20, exclude=None, chunk_size=4096):
    q = unit(queries)
    r = np.asarray(references, dtype=np.float32)
    if (
        r.ndim != 2
        or q.shape[1] != r.shape[1]
        or not np.isfinite(r).all()
        or not np.allclose(np.linalg.norm(r, axis=1), 1, atol=1e-5)
    ):
        raise ValueError("Reference must be unit-normalized and compatible")
    if type(k) is not int or not 1 <= k <= len(r) or chunk_size < 1:
        raise ValueError("Invalid k/chunk")
    scores = np.full((len(q), k), -np.inf, dtype=np.float32)
    indices = np.full((len(q), k), -1, dtype=np.int64)
    for start in range(0, len(r), chunk_size):
        s = q @ r[start : start + chunk_size].T
        if exclude is not None:
            s[np.asarray(exclude[:, start : start + len(s.T)], bool)] = -np.inf
        ii = np.broadcast_to(np.arange(start, start + s.shape[1]), s.shape)
        ss = np.concatenate([scores, s], axis=1)
        jj = np.concatenate([indices, ii], axis=1)
        # Stable tie-breaking by reference row across chunks.
        order = np.lexsort((jj, -ss), axis=1)[:, :k]
        scores = np.take_along_axis(ss, order, 1)
        indices = np.take_along_axis(jj, order, 1)
    if not np.isfinite(scores).all():
        raise ValueError("Insufficient eligible neighbors")
    return scores, indices


def search_similar_galaxies(
    index,
    query,
    query_provenance,
    k=20,
    query_ids=None,
    exclude_self=True,
    related_query_ids=None,
    allow_cross_condition=False,
    allow_cross_runtime=False,
):
    m = index["metadata"]
    for key in ["weight_sha256", "normalization_sha256", "pooling"]:
        if query_provenance.get(key) != m[key]:
            raise ValueError("Incompatible " + key)
    if query_provenance.get("runtime") != m["runtime"] and not allow_cross_runtime:
        raise ValueError("Incompatible runtime")
    if query_provenance.get("conditioning") != m["conditioning"] and not allow_cross_condition:
        raise ValueError("Cross-condition research search must be explicit")
    if not 1 <= k <= 100:
        raise ValueError("k must be 1..100")
    n = len(query)
    exclude = np.zeros((n, len(index["ids"])), bool)
    if exclude_self and query_ids is not None:
        exclude |= np.asarray(query_ids)[:, None] == index["ids"][None, :]
    if related_query_ids is not None:
        exclude |= np.asarray(related_query_ids)[:, None] == index["related"][None, :]
    scores, ix = exact_topk(query, index["embeddings"], k, exclude)
    return {
        "query_ids": query_ids,
        "galaxy_ids": index["ids"][ix].tolist(),
        "reference_rows": index["rows"][ix].tolist(),
        "dataset_rows": index["dataset_rows"][ix].tolist(),
        "similarities": scores.tolist(),
        "ranks": list(range(1, k + 1)),
        "conditioning": query_provenance["conditioning"],
        "index_conditioning": m["conditioning"],
        "pooling": m["pooling"],
        "index_provenance": m,
        "query_provenance": query_provenance,
        "cross_runtime": query_provenance.get("runtime") != m["runtime"],
        "warnings": WARNINGS
        + (["CROSS_MODAL_ALIGNMENT_NOT_ESTABLISHED"] if allow_cross_condition else []),
    }
