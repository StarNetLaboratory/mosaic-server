import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bundle import ModelBundle
from .exceptions import BundleError, RequestError
from .preprocessing import physical_inverse
from .provenance import array_hash, json_hash, versions
from .runtime import configure_cpu_runtime, inference_runtime
from .schema import validate_records


@dataclass
class PredictionBatch:
    object_ids: list
    predictions: dict
    normalized: dict | None
    metadata: dict
    flags: dict
    provenance: dict

    def save(self, directory):
        """Write array artifacts with no pickle, plus small JSON metadata/provenance."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        arrays = {"object_ids": np.asarray(self.object_ids)}
        arrays.update({f"prediction__{k}": v for k, v in self.predictions.items()})
        arrays.update({f"normalized__{k}": v for k, v in (self.normalized or {}).items()})
        for name, flags in self.flags.items():
            arrays.update({f"flag__{name}__{key}": value for key, value in flags.items()})
        np.savez_compressed(directory / "predictions.npz", **arrays)
        (directory / "provenance.json").write_text(
            json.dumps(self.provenance, indent=2, allow_nan=False)
        )
        (directory / "metadata.json").write_text(
            json.dumps(self.metadata, indent=2, allow_nan=False)
        )
        return directory


class MosaicModel:
    @classmethod
    def from_bundle(cls, bundle_path, device="cpu"):
        runtime_mode = configure_cpu_runtime()
        import torch
        import transformers
        from safetensors.torch import load_file

        from .model import FoundationBert, FoundationBertConfig

        if device != "cpu":
            raise RequestError("Phase 1 qualifies float32 CPU inference only")
        if transformers.__version__ != "4.57.1":
            raise BundleError("Private ModernBERT APIs require transformers==4.57.1")
        start = time.perf_counter()
        bundle = ModelBundle(bundle_path)
        c = bundle.config
        model = FoundationBert(
            FoundationBertConfig(**c["model_config"]),
            vector_shape=c["vector_shape"],
            scalar_shape=c["scalar_shape"],
            mask_token=c["mask_token"],
            sed_patch_size=c["sed_patch_size"],
        )
        effective = model.config.to_dict()
        for key, value in bundle.architecture.items():
            if key in {"architectures", "dtype", "torch_dtype", "transformers_version"}:
                continue
            if effective.get(key) != value:
                raise BundleError(f"Effective architecture mismatch: {key}")
        state = load_file(str(bundle.path / "model.safetensors"), device="cpu")
        if any(v.dtype != torch.float32 or not torch.isfinite(v).all() for v in state.values()):
            raise BundleError("Weights must be finite float32 tensors")
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError as error:
            raise BundleError(f"Strict state-dictionary loading failed: {error}") from error
        instance = cls()
        instance.runtime_mode = runtime_mode
        instance.bundle = bundle
        instance.model = model.eval().requires_grad_(False)
        instance.load_seconds = time.perf_counter() - start
        return instance

    def describe(self):
        return self.bundle.describe()

    def predict(self, observed, targets, object_id="example", return_normalized=False):
        return self.predict_batch(
            [{"object_id": object_id, "observed": observed}],
            targets,
            return_normalized=return_normalized,
        )

    def predict_batch(self, objects, targets, batch_size=1, return_normalized=False):
        import torch

        from .batching import build_batch

        if type(batch_size) is not int or not 1 <= batch_size <= 16:
            raise RequestError("batch_size must be an integer in 1..16")
        ids, rows, selections = validate_records(self.bundle, objects, targets)
        # Preprocess every row before any model execution, including later chunks.
        feed = build_batch(self.bundle, rows)
        collected = {name: [] for name in selections}
        scalars = list(self.bundle.config["scalar_shape"])
        with inference_runtime(self.runtime_mode, self.model) as runtime, torch.inference_mode():
            for start in range(0, len(rows), batch_size):
                outputs = self.model({k: v[start : start + batch_size] for k, v in feed.items()})
                for name, indices in selections.items():
                    if name in scalars:
                        values = outputs["scalars_logits"][:, scalars.index(name), 0:1]
                    else:
                        values = outputs[f"{name}_logits"]
                        if values.ndim == 3:
                            values = values.squeeze(-1)
                    collected[name].append(values[:, indices].cpu().numpy().copy())
        normalized = {k: np.concatenate(v) for k, v in collected.items()}
        with np.errstate(over="ignore", invalid="ignore"):
            physical = {k: physical_inverse(self.bundle, k, v) for k, v in normalized.items()}
        metadata, flags = {}, {}
        fields = {f["name"]: f for f in self.bundle.schema["fields"]}
        warnings = [
            "SIMULATION_PRIOR",
            "UNCALIBRATED_UNCERTAINTY",
            "ARBITRARY_SUBSET_ACCURACY_UNQUALIFIED",
        ]
        for row in rows:
            for name, (_, values, _) in row.items():
                if name == "sfh" and np.any(values < 0):
                    warnings.append("NEGATIVE_OBSERVATION:sfh")
        for name, values in physical.items():
            field = fields[name]
            indices = selections[name]
            metadata[name] = {
                **field,
                "selected_indices": indices,
                "selected_bands": [field["bands"][i] for i in indices]
                if field.get("bands")
                else None,
                "scientific_validity": "unknown; finite flags are numerical checks, not physical validity",
            }
            if field.get("grid"):
                metadata[name]["selected_grid"] = self.bundle.grids[field["grid"]][indices].tolist()
                redshift_grid = "sfh_redshift" if name == "sfh" else "mah_redshift"
                if redshift_grid in self.bundle.grids and name != "SED":
                    future = []
                    for row in rows:
                        z = row.get("redshift")
                        future.append(
                            (self.bundle.grids[redshift_grid][indices] < z[1][0]).tolist()
                            if z
                            else None
                        )
                    metadata[name]["future_bin_if_known_redshift"] = future
            nonnegative = name in self.bundle.config["log_modalities"] or name == "redshift"
            flags[name] = {
                "finite": np.isfinite(values),
                "negative": values < 0 if nonnegative else np.zeros_like(values, dtype=bool),
            }
            if name in {"mah", "mah_host"}:
                # Diagnose in chronological grid order without reordering outputs.
                chronological = np.argsort(indices)
                flags[name]["nonmonotonic_selected_sequence"] = np.any(
                    np.diff(values[:, chronological], axis=1) < 0, axis=1
                )
            if name in {"central", "merged"}:
                flags[name]["outside_binary_interval"] = (values < 0) | (values > 1)
            if field["unit_status"] != "verified":
                warnings.append(f"UNRESOLVED_UNIT:{name}")
            if field["kind"] == "state":
                warnings.append(f"CONTINUOUS_REGRESSION:{name}")
            for key, value in flags[name].items():
                bad = ~value if key == "finite" else value
                if bad.any():
                    warnings.append(f"{key.upper()}:{name}")
        mask_hashes = {
            k: array_hash(v.numpy()) for k, v in feed.items() if not k.startswith("input_")
        }
        provenance = {
            "model_id": self.bundle.config["model_id"],
            "manifest": self.bundle.manifest,
            "versions": versions(),
            "precision": "float32",
            "runtime": runtime,
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
            "request_sha256": json_hash(objects),
            "target_selection": selections,
            "effective_mask_sha256": mask_hashes,
            "object_ids": ids,
            "warnings": warnings,
            "conditioning": [
                {
                    name: {
                        "indices": item[0],
                        "valid": feed["valid_" + (name if name not in scalars else "scalars")][
                            index, item[0] if name not in scalars else [scalars.index(name)]
                        ].tolist(),
                    }
                    for name, item in row.items()
                }
                for index, row in enumerate(rows)
            ],
        }
        return PredictionBatch(
            ids, physical, normalized if return_normalized else None, metadata, flags, provenance
        )
