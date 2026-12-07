import numpy as np

from .exceptions import RequestError
from .transforms import inverse_transform_values, transform_values


def normalize(bundle, modality, values, *, strict=False):
    c = bundle.config
    values = transform_values(
        values,
        modality,
        take_log=modality in c["log_modalities"],
        log_epsilon=1e-30 if modality == "SED" else 1e-8,
        transform_version=c["history_transform_version"],
        sfh_scale=c["sfh_scale"],
    )
    mean, std = np.asarray(bundle.normalization[modality], dtype=np.float32)
    normalized = (values - mean) / std
    if strict and not np.isfinite(normalized).all():
        raise RequestError(f"{modality} overflows or is outside the preprocessing domain")
    # Matches ScalingMultiIODataset._transform, including its final cast.
    return np.nan_to_num(normalized, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def affine_inverse(bundle, modality, values):
    mean, std = np.asarray(bundle.normalization[modality], dtype=np.float32)
    return np.asarray(values, dtype=np.float32) * std + mean


def physical_inverse(bundle, modality, values):
    transformed = affine_inverse(bundle, modality, values)
    if modality in {"sfh", "mah", "mah_host"}:
        return inverse_transform_values(
            transformed,
            modality,
            transform_version=bundle.config["history_transform_version"],
            sfh_scale=bundle.config["sfh_scale"],
        )
    if modality in bundle.config["log_modalities"]:
        return np.power(np.float32(10), transformed) - (1e-30 if modality == "SED" else 1e-8)
    return transformed


def observed_normalize(bundle, name, values, valid):
    sentinel = {"mah": 0, "mah_host": -1}.get(name)
    if sentinel is not None and np.all(values == sentinel):
        return np.zeros_like(values), np.zeros_like(valid)
    if not valid.any():
        return np.zeros_like(values), valid
    if name == "sfh" and np.any(values <= -bundle.config["sfh_scale"]):
        raise RequestError("SFH values must exceed -0.001 for the V4 logarithm")
    if name in {"mah", "mah_host"} and np.any((values < 0) & (values != sentinel)):
        raise RequestError("Mass histories require nonnegative masses or their declared sentinel")
    if (
        name in bundle.config["log_modalities"]
        and name not in {"sfh", "mah", "mah_host"}
        and np.any(values < 0)
    ):
        raise RequestError(f"{name} requires nonnegative physical input values")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        result = normalize(bundle, name, values, strict=True)
    return result, valid
