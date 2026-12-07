"""Display-only private training provenance is not required for public discovery."""
import hashlib
import json

from tools.mosaic.registry import Registry


def test_public_manifest_without_training_policy(tmp_path):
    model_id = "skypatch100-v4-seed42-c2-50"
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    manifest = {"model_id": model_id, "bundle_version": "mosaic-bundle-v1", "assets": {}}
    path = bundle / "manifest.json"
    path.write_text(json.dumps(manifest))
    # Synthetic metadata fixture only; never passed to model loading.
    (bundle / "model.safetensors").write_bytes(b"synthetic fixture, not a checkpoint")
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"models": {model_id: {
        "bundle_path": "bundle", "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest()
    }}}))
    rows = Registry(registry).list()
    assert len(rows) == 1
    assert rows[0]["model_id"] == model_id
    assert rows[0]["local_available"] is True
    assert rows[0]["training_policy"] is None
    assert "research preview" in rows[0]["qualification"]
