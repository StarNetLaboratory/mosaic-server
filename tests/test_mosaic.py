import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
import weakref

import pytest
from pydantic import ValidationError

from tools.mosaic import science_tools as api
from tools.mosaic.artifacts import output_directory, read_request
from tools.mosaic.registry import Registry
from tools.mosaic.requests import DEFAULT_MODEL, InferenceRequest, ModelId
from tools.mosaic.settings import Settings
from typing import get_args


@pytest.fixture
def settings(tmp_path, monkeypatch):
    config = tmp_path / "models.json"
    models = {}
    for model_id in get_args(ModelId):
        root = tmp_path / model_id
        root.mkdir()
        fields = [
            dict(name="LSST", width=6, bands=["z", "g", "r", "y", "u", "i"], input_unit="mag_AB", definition="test"),
            dict(name="redshift", width=1, input_unit="dimensionless", definition="test"),
            dict(name="mah", width=101, input_unit="Msun/h", definition="test"),
        ]
        assets = {
            "architecture.json": {},
            "inference_config.json": {
                "model_id": model_id,
                "log_modalities": ["mah"],
                "history_transform_version": "history_log1p_firstvalid_v4",
                "sfh_scale": 0.001,
            },
            "modality_schema.json": {"fields": fields},
            "normalization.json": {"LSST": [0, 1], "redshift": [0, 1], "mah": [0, 1]},
            "transform_policy.json": {},
            "band_names.json": {},
        }
        for name, value in assets.items():
            (root / name).write_text(json.dumps(value))
        (root / "grids.npz").write_bytes(b"synthetic non-scientific fixture")
        manifest = {
            "bundle_version": "mosaic-bundle-v1",
            "model_id": model_id,
            "training_policy": {"observation_mask_prob": 0.5},
            "assets": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.iterdir()},
        }
        (root / "manifest.json").write_text(json.dumps(manifest))
        models[model_id] = {
            "bundle_path": model_id,
            "manifest_sha256": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(),
        }
    config.write_text(json.dumps({"models": models}))
    inputs = tmp_path / "input"
    inputs.mkdir()
    monkeypatch.setenv("MOSAIC_REGISTRY_PATH", str(config))
    monkeypatch.setenv("MCP_OUTPUT_ROOT", str(tmp_path / "output"))
    monkeypatch.setenv("MOSAIC_INPUT_ROOT", str(inputs))
    return Settings.environment()


def request(observed=None):
    return InferenceRequest.model_validate(
        {
            "objects": [
                {
                    "object_id": "synthetic",
                    "observed": observed
                    if observed is not None
                    else {"LSST": {"bands": ["g"], "values": [22.0], "unit": "mag_AB"}},
                }
            ],
            "targets": ["redshift"],
        }
    )


def test_trusted_registry(settings):
    registry = Registry(settings.registry)
    assert len(registry.list()) == 4
    assert all("bundle_path" not in x for x in registry.list())
    with pytest.raises(ValueError):
        registry.location("/tmp/evil")
    (registry.location(DEFAULT_MODEL) / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="digest"):
        registry.metadata(DEFAULT_MODEL)


def test_typed_validation():
    with pytest.raises(ValidationError):
        api.describe_mosaic_model(model_id="/tmp/model")
    with pytest.raises(ValidationError):
        request({"wrong": {"value": 1, "unit": "x"}})
    with pytest.raises(ValidationError):
        InferenceRequest.model_validate({"objects": [], "targets": ["redshift"], "bundle_path": "/tmp"})
    with pytest.raises(ValidationError):
        api.compute_mosaic_predictions(request=request(), batch_size=True)


def test_effective_conditioning_and_partial_bands(settings):
    pytest.importorskip("mosaic_inference")
    registry = Registry(settings.registry)
    for obs in [
        {},
        {"mah": {"values": [0.0] * 101, "unit": "Msun/h"}},
        {"mah": {"values": [1.0] * 101, "unit": "Msun/h", "valid": [False] * 101}},
    ]:
        with pytest.raises(ValueError, match="effective observations"):
            api.prepare_request(settings, registry, DEFAULT_MODEL, request(obs), None, 1)
    data, size = api.prepare_request(settings, registry, DEFAULT_MODEL, request(), None, 1)
    assert data["objects"][0]["observed"]["LSST"]["bands"] == ["g"] and size > 0
    bad = request({"LSST": {"bands": ["sdss_g"], "values": [22.0], "unit": "mag_AB"}})
    with pytest.raises(ValueError, match="Unknown band"):
        api.prepare_request(settings, registry, DEFAULT_MODEL, bad, None, 1)


def test_resource_bounds_before_load(settings, monkeypatch):
    pytest.importorskip("mosaic_inference")
    registry = Registry(settings.registry)
    from dataclasses import replace

    for config in [
        replace(settings, max_batch_size=1),
        replace(settings, max_request_bytes=4),
        replace(settings, max_output_bytes=16),
    ]:
        with pytest.raises(ValueError):
            api.prepare_request(config, registry, DEFAULT_MODEL, request(), None, 2)
    two = request().model_copy(deep=True)
    two.objects.append(two.objects[0].model_copy(update={"object_id": "second"}))
    with pytest.raises(ValueError, match="Object count"):
        api.prepare_request(replace(settings, max_objects=1), registry, DEFAULT_MODEL, two, None, 1)
    monkeypatch.setattr(api, "selected_model", lambda *_: pytest.fail("Must reject before model loading"))
    with pytest.raises(ValueError):
        api.compute_mosaic_predictions(request=request({}))
    with pytest.raises(ValueError):
        api.compute_mosaic_predictions(request=request(), output_dir="../escape")


def test_artifacts_and_input_confinement(settings, tmp_path):
    from dataclasses import replace

    for name in ["../escape", "/etc", "a/b", ".."]:
        with pytest.raises(ValueError):
            with output_directory(settings, name):
                pass
    with output_directory(settings, "run") as a:
        (a / "ok.txt").write_text("private")
    with output_directory(settings, "run") as b:
        (b / "ok.txt").write_text("other")
    assert a != b and (a / "ok.txt").read_text() == "private"
    assert a.stat().st_mode & 0o777 == 0o700
    assert (a / "ok.txt").stat().st_mode & 0o777 == 0o600
    with pytest.raises(ValueError, match="size limit"):
        with output_directory(replace(settings, max_output_bytes=2), "large") as c:
            (c / "bad.txt").write_text("large")
    assert not c.exists()
    (settings.input_root / "test.json").write_text('{"ok":true}')
    assert read_request(settings, "test.json") == {"ok": True}
    (settings.input_root / "linked.json").symlink_to(settings.input_root / "test.json")
    for name in ["../test.json", "/etc/passwd", "linked.json"]:
        with pytest.raises(ValueError):
            read_request(settings, name)
    with pytest.raises(ValueError):
        read_request(replace(settings, max_request_bytes=2), "test.json")


def test_model_reuse_eviction_and_thread_safety(settings, monkeypatch):
    pytest.importorskip("torch", reason="Resident-model lifecycle requires optional inference dependencies")
    pytest.importorskip("mosaic_inference")
    import mosaic_inference
    from tools.mosaic import runtime

    class Fake:
        pass

    calls = []
    references = []

    def load(path, device):
        obj = Fake()
        calls.append(str(path))
        references.append(weakref.ref(obj))
        return obj

    monkeypatch.setattr(mosaic_inference.MosaicModel, "from_bundle", load)
    monkeypatch.setattr(runtime, "_MODEL", None)
    monkeypatch.setattr(runtime, "_KEY", None)
    monkeypatch.setattr(runtime, "_LOADS", 0)
    registry = Registry(settings.registry)
    active = 0
    max_active = 0

    def run(_):
        nonlocal active, max_active
        with runtime.selected_model(settings, registry, DEFAULT_MODEL) as (_, state):
            active += 1
            max_active = max(max_active, active)
            time.sleep(0.01)
            active -= 1
            return state

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        states = list(pool.map(run, range(3)))
    assert len(calls) == 1 and max_active == 1 and sum(not s["cache_hit"] for s in states) == 1
    other = next(x for x in registry.entries if x != DEFAULT_MODEL)
    with runtime.selected_model(settings, registry, other):
        pass
    assert len(calls) == 2 and references[0]() is None


def test_metadata_without_backend(settings):
    env = {**os.environ, "MOSAIC_REGISTRY_PATH": str(settings.registry)}
    code = "from tools.mosaic import list_mosaic_models,describe_mosaic_model; import sys; assert len(list_mosaic_models().metadata['models'])==4; describe_mosaic_model(); assert 'torch' not in sys.modules; assert 'mosaic_inference' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, env=env, capture_output=True, text=True)


def test_public_subset_registry_preserves_internal_support(settings):
    """A public registry can expose one model without enabling unprovisioned IDs."""
    data = json.loads(settings.registry.read_text())
    internal = Registry(settings.registry)
    assert len(internal.list()) == 4
    data['models'] = {DEFAULT_MODEL: data['models'][DEFAULT_MODEL]}
    settings.registry.write_text(json.dumps(data))
    public = Registry(settings.registry)
    assert [item['model_id'] for item in public.list()] == [DEFAULT_MODEL]
    public.metadata(DEFAULT_MODEL)
    with pytest.raises(ValueError, match='Unknown approved'):
        public.location('skypatch100-v4-seed43-c2-50')
    for entries in [{}, {'unapproved': next(iter(data['models'].values()))}]:
        settings.registry.write_text(json.dumps({'models': entries}))
        with pytest.raises(ValueError, match='nonempty subset'):
            Registry(settings.registry)
