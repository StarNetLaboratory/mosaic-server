"""Independent synthetic vectors/IDs/annotations; no model or simulation catalog."""

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages/mosaic-inference"))
from mosaic_inference.retrieval import build_reference_index, load_reference_index, search_reference_index
from tools.mosaic.retrieval_tools import list_mosaic_retrieval_indices, search_mosaic_similar_galaxies


def fixture():
    vectors = np.zeros((4, 768), np.float32)
    vectors[0, 0] = 1
    vectors[1, :2] = [1, 1]
    vectors[2, 1] = 1
    vectors[3, 0] = -1
    p = {
        k: "independent-fixture"
        for k in [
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
        ]
    }
    p["runtime"] = {"device": "synthetic-test-no-inference", "fp32": True}
    return {
        "object_ids": ["fixture-a", "fixture-b", "fixture-c", "fixture-d"],
        "embeddings": {"global_mean": vectors, "native_unified": vectors.copy()},
        "conditioning": [{"LSST": [1, 2, 5]} for _ in range(4)],
        "provenance": p,
    }


def build(tmp_path):
    e = fixture()
    prop = np.arange(4, dtype=np.float32)[:, None]
    spec = build_reference_index(
        tmp_path / "index",
        e,
        properties={"toy": {"values": prop, "valid": np.ones_like(prop, bool)}},
        property_contract={"toy": {"unit": "arbitrary", "definition": "Independent synthetic annotation"}},
    )
    return e, spec, load_reference_index(spec["path"])


def test_exact_cosine_self_exclusion_and_properties(tmp_path):
    e, spec, index = build(tmp_path)
    one = {
        **e,
        "object_ids": ["fixture-a"],
        "conditioning": e["conditioning"][:1],
        "embeddings": {p: v[:1] for p, v in e["embeddings"].items()},
    }
    result = search_reference_index(index, one, k=3, property_fields=["toy"])
    assert result["galaxy_ids"] == [["fixture-b", "fixture-c", "fixture-d"]]
    np.testing.assert_allclose(result["similarities"][0], [1 / np.sqrt(2), 0, -1], atol=1e-7, rtol=1e-7)
    assert result["properties"]["toy"]["values"].tolist() == [[[1.0], [2.0], [3.0]]]
    assert spec["count"] == 4


def test_integrity_and_no_overwrite(tmp_path):
    e, spec, index = build(tmp_path)
    with pytest.raises(ValueError, match="must not exist"):
        build_reference_index(spec["path"], e)
    p = Path(spec["path"]) / "properties.npz"
    p.write_bytes(p.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="integrity"):
        load_reference_index(spec["path"])


def test_embedding_integrity(tmp_path):
    _, spec, _ = build(tmp_path)
    p = Path(spec["path"]) / "embeddings.npy"
    p.write_bytes(p.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="integrity"):
        load_reference_index(spec["path"])


def test_incompatible_mask_model_pool_and_runtime(tmp_path):
    e, _, index = build(tmp_path)
    for mutate, message in [
        (lambda x: x["conditioning"][0].update(LSST=[1, 2]), "conditioning"),
        (lambda x: x["provenance"].update(weight_sha256="other"), "provenance"),
        (lambda x: x["provenance"].update(runtime={"device": "other"}), "runtime"),
    ]:
        bad = copy.deepcopy(e)
        mutate(bad)
        with pytest.raises(ValueError, match=message):
            search_reference_index(index, bad, k=2)
    heterogeneous = copy.deepcopy(e)
    heterogeneous["conditioning"][1]["LSST"] = [1]
    with pytest.raises(ValueError, match="one identical"):
        build_reference_index(tmp_path / "bad", heterogeneous)


def test_empty_registry_does_not_require_model(monkeypatch):
    monkeypatch.delenv("MOSAIC_RETRIEVAL_REGISTRY", raising=False)
    assert list_mosaic_retrieval_indices()["indices"] == []
    with pytest.raises(ValueError, match="No reference index configured"):
        search_mosaic_similar_galaxies(observed={})
