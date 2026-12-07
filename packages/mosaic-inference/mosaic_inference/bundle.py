"""Explicit offline bundles; no training-tree discovery and no remote code."""

import copy
import json
from pathlib import Path

import numpy as np

from .exceptions import BundleError
from .provenance import array_hash, sha256
from .schema import SCALAR_ORDER, VECTOR_WIDTHS

REQUIRED = {
    "model.safetensors",
    "architecture.json",
    "inference_config.json",
    "modality_schema.json",
    "normalization.json",
    "band_names.json",
    "grids.npz",
    "transform_policy.json",
}


class ModelBundle:
    def __init__(self, path):
        self.path = Path(path).resolve()
        try:
            self.manifest = json.loads((self.path / "manifest.json").read_text())
            if self.manifest["bundle_version"] != "mosaic-bundle-v1":
                raise BundleError("Unsupported bundle version")
            assets = self.manifest["assets"]
            if not REQUIRED <= assets.keys():
                raise BundleError(f"Missing required assets: {REQUIRED - assets.keys()}")
            for name, expected in assets.items():
                if Path(name).name != name:
                    raise BundleError("Bundle asset names must be simple filenames")
                asset = self.path / name
                if not asset.is_file() or sha256(asset) != expected:
                    raise BundleError(f"Missing or SHA-256 mismatch: {name}")
            self.config = self.read_json("inference_config.json")
            self.schema = self.read_json("modality_schema.json")
            self.architecture = self.read_json("architecture.json")
            self.normalization = self.read_json("normalization.json")
            self.policy = self.read_json("transform_policy.json")
            with np.load(self.path / "grids.npz", allow_pickle=False) as data:
                self.grids = {key: data[key].copy() for key in data.files}
            self._validate()
        except BundleError:
            raise
        except (OSError, KeyError, ValueError, TypeError) as error:
            raise BundleError(f"Invalid bundle: {error}") from error

    def read_json(self, name):
        return json.loads((self.path / name).read_text())

    def _validate(self):
        c = self.config
        if (
            list(c["vector_shape"]) != list(VECTOR_WIDTHS)
            or tuple(c["scalar_shape"]) != SCALAR_ORDER
        ):
            raise BundleError("Unsupported frozen modality order")
        if any(c["vector_shape"][name] != [width] for name, width in VECTOR_WIDTHS.items()):
            raise BundleError("Unsupported frozen vector widths")
        order = [f["name"] for f in self.schema["fields"]]
        if order != list(c["vector_shape"]) + list(c["scalar_shape"]):
            raise BundleError("Schema order differs from model construction order")
        if len(order) != len(set(order)) or len(order) != 26:
            raise BundleError("Expected 26 unique modalities")
        if c["sed_patch_size"] != 100 or c["mask_token"] != 0:
            raise BundleError("Unsupported patch or mask contract")
        tokens = sum(
            (v[0] + 99) // 100 if k == "SED" else v[0] for k, v in c["vector_shape"].items()
        ) + len(c["scalar_shape"])
        if tokens != 712 or self.architecture["max_position_embeddings"] != tokens:
            raise BundleError("Full schema must produce 712 tokens")
        if c["history_transform_version"] != "history_log1p_firstvalid_v4":
            raise BundleError("Only the verified V4 transform is supported")
        if c["sfh_scale"] != 0.001:
            raise BundleError("Unsupported SFH scale")
        for field in self.schema["fields"]:
            name = field["name"]
            factors = np.asarray(self.normalization[name], dtype=np.float32)
            if factors.shape != (2,) or not np.isfinite(factors).all() or factors[1] <= 0:
                raise BundleError(f"Invalid normalization: {name}")
            if field.get("bands") and len(field["bands"]) != field["width"]:
                raise BundleError(f"Band width mismatch: {name}")
            if field["width"] != VECTOR_WIDTHS.get(name, 1):
                raise BundleError(f"Schema width mismatch: {name}")
            if field.get("grid"):
                grid = self.grids[field["grid"]]
                if grid.shape != (field["width"],) or not np.isfinite(grid).all():
                    raise BundleError(f"Invalid grid: {name}")
                if not np.all(np.diff(grid) > 0) or field["grid_id"] != array_hash(grid):
                    raise BundleError(f"Grid order or identity mismatch: {name}")
        if self.manifest["model_id"] != c["model_id"]:
            raise BundleError("Model identity mismatch")

    def describe(self):
        return copy.deepcopy(
            {
                "model_id": self.config["model_id"],
                "schema": self.schema,
                "manifest": self.manifest,
                "transform_policy": self.policy,
            }
        )


def list_local_models(directory):
    """Discover manifests without loading Torch or weight tensors."""
    result = []
    for path in sorted(Path(directory).glob("*/manifest.json")):
        item = json.loads(path.read_text())
        result.append(
            {
                "model_id": item["model_id"],
                "bundle_path": str(path.parent),
                "bundle_version": item["bundle_version"],
            }
        )
    return result
