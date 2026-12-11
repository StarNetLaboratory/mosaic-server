"""Frozen public-model encoder view; original pooling operations, no weight reload."""

import hashlib

import numpy as np

POOLS = (
    "native_unified",
    "global_mean",
    "valid_mean",
    "observed_mean",
    "modality_balanced_valid",
    "modality_balanced_observed",
)


def token_masks(feed, groups, patch_size=100):
    import torch

    valid = []
    observed = []
    boundaries = {}
    start = 0
    for name in groups:
        v = feed["valid_" + name].bool()
        o = v & ~feed["labels_" + name].bool()
        if name == "SED":
            pad = (-v.shape[1]) % patch_size
            v = (
                torch.nn.functional.pad(v, (0, pad), value=False)
                .reshape(len(v), -1, patch_size)
                .any(-1)
            )
            o = (
                torch.nn.functional.pad(o, (0, pad), value=False)
                .reshape(len(o), -1, patch_size)
                .any(-1)
            )
        boundaries[name] = (start, start + v.shape[1])
        start += v.shape[1]
        valid.append(v)
        observed.append(o)
    return torch.cat(valid, 1), torch.cat(observed, 1), boundaries


def pool_hidden(hidden, valid, observed, boundaries):
    import torch

    def masked(x, m):
        count = m.sum(1)
        return (x * m.unsqueeze(-1)).sum(1) / count.clamp_min(1).unsqueeze(-1), count > 0

    results = {}
    native = []
    grouped = {k: [] for k in ["valid", "observed"]}
    eligible = {k: [] for k in grouped}
    for name, (a, b) in boundaries.items():
        x = hidden[:, a:b]
        native.append(x.mean(1))
        # Modality-specific native and mask-aware representations, empty eligibility explicit.
        results["modality__" + name] = x.mean(1)
        for kind, mask in [("valid", valid[:, a:b]), ("observed", observed[:, a:b])]:
            value, ok = masked(x, mask)
            grouped[kind].append(value)
            eligible[kind].append(ok)
            results["modality_" + kind + "__" + name] = value
            results["eligible_" + kind + "__" + name] = ok
    results["native_unified"] = torch.stack(native, 0).mean(0)
    results["global_mean"] = hidden.mean(1)
    for kind, mask in [("valid", valid), ("observed", observed)]:
        value, ok = masked(hidden, mask)
        if not ok.all():
            raise ValueError("Cannot pool an empty " + kind + " token set")
        results[kind + "_mean"] = value
        x = torch.stack(grouped[kind], 1)
        m = torch.stack(eligible[kind], 1)
        results["modality_balanced_" + kind] = masked(x, m)[0]
    return results


class FrozenEncoder:
    def __init__(self, backend):
        import torch

        self.bundle = backend.bundle
        self.model = backend.model
        self.device = torch.device("cpu")
        self.provenance = {}

    def extract_feed(self, feed, hidden_states=False):
        import torch

        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("Frozen eval encoder required")
        f = {k: v.to(self.device) for k, v in feed.items()}
        with torch.inference_mode(), torch.autocast(device_type=self.device.type, enabled=False):
            h, mapping = self.model.encode_hidden_states(f)
            v, o, b = token_masks(f, self.model.modalscalars, self.model.sed_patch_size)
            result = pool_hidden(h, v, o, b)
            result = {
                k: v.cpu().numpy().astype(np.float32) if v.dtype != torch.bool else v.cpu().numpy()
                for k, v in result.items()
            }
            if hidden_states:
                result["hidden_states"] = h.cpu().numpy()
        result["boundaries"] = b
        return result

    def embed_batch(
        self, objects, batch_size=8, conditioning="user_defined", return_hidden_states=False
    ):
        from .batching import build_batch
        from .schema import validate_records

        # Schema forbids observed-target overlap. Choose one absent field solely for validation.
        if not isinstance(objects, list) or not 1 <= len(objects) <= 4096:
            raise ValueError("Require 1..4096 objects")
        if return_hidden_states and len(objects) > 16:
            raise ValueError("Hidden-state diagnostics limited to 16 objects")
        ids = []
        rows = []
        for obj in objects:
            if (
                not isinstance(obj, dict)
                or set(obj) - {"object_id", "observed"}
                or not isinstance(obj.get("object_id"), str)
                or not obj["object_id"]
                or not isinstance(obj.get("observed"), dict)
                or not obj["observed"]
            ):
                raise ValueError("Require ID and nonempty valid observations")
            absent = next(
                (
                    f["name"]
                    for f in self.bundle.schema["fields"]
                    if f["name"] not in obj.get("observed", {})
                ),
                None,
            )
            if absent is None:
                # Reuse full observation validation even when every modality is supplied.
                row = {}
                for name, obs in obj["observed"].items():
                    target = next(
                        f["name"] for f in self.bundle.schema["fields"] if f["name"] != name
                    )
                    _, checked, _ = validate_records(
                        self.bundle,
                        [{"object_id": obj["object_id"], "observed": {name: obs}}],
                        [target],
                    )
                    row[name] = checked[0][name]
            else:
                _, rr, _ = validate_records(self.bundle, [obj], [absent])
                row = rr[0]
            ids.append(obj["object_id"])
            rows.append(row)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate IDs")
        if type(batch_size) is not int or not 1 <= batch_size <= 128:
            raise ValueError("batch_size must be 1..128")
        full_feed = build_batch(self.bundle, rows)
        parts = {}
        effective_masks = []
        for start in range(0, len(rows), batch_size):
            batch_feed = {k: v[start : start + batch_size] for k, v in full_feed.items()}
            valid_mask, observed_mask, _ = token_masks(
                batch_feed, self.model.modalscalars, self.model.sed_patch_size
            )
            for v, o in zip(valid_mask.numpy(), observed_mask.numpy()):
                effective_masks.append(
                    {
                        "valid_tokens": int(v.sum()),
                        "observed_tokens": int(o.sum()),
                        "valid_sha256": hashlib.sha256(v.tobytes()).hexdigest(),
                        "observed_sha256": hashlib.sha256(o.tobytes()).hexdigest(),
                    }
                )
            out = self.extract_feed(batch_feed, hidden_states=return_hidden_states)
            for k, v in out.items():
                if k != "boundaries":
                    parts.setdefault(k, []).append(v)
        arrays = {k: np.concatenate(v) for k, v in parts.items()}
        for p in POOLS:
            x = arrays[p]
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            if not np.isfinite(x).all() or (norms <= 0).any():
                raise ValueError("Invalid embedding")
            arrays[p + "_l2"] = x / norms
        from .provenance import json_hash

        return {
            "object_ids": ids,
            "embeddings": arrays,
            "conditioning": conditioning,
            "request_sha256": json_hash(objects),
            "effective_token_masks": effective_masks,
            "observation_definitions": [
                {
                    name: {
                        "indices": item[0]
                        if len(item[0]) <= 128
                        else {"full_canonical_count": len(item[0])},
                        "supplied_valid_count": int(item[2].sum()),
                    }
                    for name, item in row.items()
                }
                for row in rows
            ],
            "provenance": self.provenance,
        }
