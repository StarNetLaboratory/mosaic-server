"""Trusted operator registry, digest-bound metadata; never imports Torch."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import get_args

from .requests import ModelId

LIMITATIONS = [
    "Simulation-trained research preview; quantitative observational inference is not validated.",
    "Synthetic-to-observational domain shift and population selection remain unresolved.",
    "DEEP2 native filters/calibration and meeting-figure version remain unresolved; no certified adapter.",
    "Native AB model filters only; no SDSS/CFHTLS substitution or AB/Vega conversion.",
    "Simulator-prior dependent, degenerate inference; arbitrary subset acceptance is not an accuracy guarantee.",
    "No posterior uncertainty; state codes are continuous regressions, not calibrated probabilities.",
    "simulator_native units remain unresolved; no unverified solar-mass or time conversion.",
    "Negative/nonfinite predictions and history forecasts are preserved and flagged, never repaired.",
    "Earlier CPU installations succeeded on NERSC and Phoenix; public MOSAIC software/weights use Apache-2.0.",
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Registry:
    def __init__(self, path):
        self.path = Path(path)
        self.entries = json.loads(self.path.read_text())["models"]
        if not self.entries or not set(self.entries) <= set(get_args(ModelId)):
            raise ValueError("Registry must contain a nonempty subset of approved model identifiers")

    def location(self, model_id):
        if model_id not in self.entries:
            raise ValueError("Unknown approved model identifier")
        return (self.path.parent / self.entries[model_id]["bundle_path"]).resolve()

    def manifest(self, model_id):
        path = self.location(model_id) / "manifest.json"
        if not path.is_file():
            raise ValueError("Approved model bundle is unavailable; ask the operator to configure it")
        if digest(path) != self.entries[model_id]["manifest_sha256"]:
            raise ValueError("Trusted registry manifest digest mismatch")
        result = json.loads(path.read_text())
        if result["model_id"] != model_id or result["bundle_version"] != "mosaic-bundle-v1":
            raise ValueError("Registry model identity mismatch")
        return result

    def metadata(self, model_id):
        manifest = self.manifest(model_id)
        root = self.location(model_id)
        result = {"manifest": manifest}
        for name in [
            "architecture.json",
            "inference_config.json",
            "modality_schema.json",
            "normalization.json",
            "transform_policy.json",
            "band_names.json",
            "grids.npz",
        ]:
            if digest(root / name) != manifest["assets"][name]:
                raise ValueError("Approved bundle metadata integrity mismatch")
            if name.endswith(".json"):
                result[name.removesuffix(".json")] = json.loads((root / name).read_text())
        if result["inference_config"]["model_id"] != model_id:
            raise ValueError("Approved inference configuration identity mismatch")
        return result

    def describe(self, model_id):
        data = self.metadata(model_id)
        return {
            "model_id": model_id,
            "architecture": data["architecture"],
            "schema": data["modality_schema"],
            "transform_policy": data["transform_policy"],
            "provenance": data["manifest"],
            "limitations": LIMITATIONS,
            "input_requirements": "Native units and exact named filters; complete histories/SED require bundle grid_id; at least one effective observation per object; observed/target overlap is rejected.",
            "targets": "Whole modalities or disjoint named bands/bin indices; full model sequence always runs.",
        }

    def validation_bundle(self, model_id):
        data = self.metadata(model_id)
        return SimpleNamespace(
            schema=data["modality_schema"], config=data["inference_config"], normalization=data["normalization"]
        )

    def list(self):
        result = []
        for model_id in self.entries:
            try:
                m = self.manifest(model_id)
                available = (self.location(model_id) / "model.safetensors").is_file()
                policy = m.get("training_policy")  # Optional, display-only provenance; public bundles may omit it.
            except (ValueError, OSError):
                available, policy = False, None
            result.append(
                {
                    "model_id": model_id,
                    "training_policy": policy,
                    "generation": "SkyPatch100 V4 ModernBERT",
                    "schema_version": "mosaic-native-v1",
                    "local_available": available,
                    "qualification": "Simulation-trained research preview; numerical qualification is not observational validation",
                }
            )
        return result
