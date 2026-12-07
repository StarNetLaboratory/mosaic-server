"""Copied from object_foundation/data/modality_transforms.py; MOSAIC contributors.
Internal development; redistribution authorization pending.
"""

import numpy as np

HISTORY_TRANSFORM_V2 = "history_validity_v2"
HISTORY_TRANSFORM_V3 = "history_log_plus2_v3"
HISTORY_TRANSFORM_V4 = "history_log1p_firstvalid_v4"
SFH_SCALE = 1.0e-3

_HISTORY_TRANSFORMS = {
    HISTORY_TRANSFORM_V2,
    HISTORY_TRANSFORM_V3,
    HISTORY_TRANSFORM_V4,
}

MAH_LEADING_SENTINEL = 0.0
MAH_HOST_LEADING_SENTINEL = -1.0
HISTORY_LEADING_SENTINELS = {
    "mah": MAH_LEADING_SENTINEL,
    "mah_host": MAH_HOST_LEADING_SENTINEL,
}


def fill_leading_sentinel_prefix(
    values: np.ndarray,
    sentinel: float,
    *,
    modality: str = "history",
    fill_remaining_sentinels: bool = False,
) -> np.ndarray:
    """Replace sentinel bins with a physical value from the same history.

    Stored SuperMock MAH bins increase in cosmic time, so index 0 is the
    earliest age.  The leading sentinel run is always replaced with the first
    non-sentinel value.  ``mah`` later zeros are physical and are left
    unchanged.  ``mah_host`` ``-1`` is never a physical mass, so remaining
    sentinel bins (trailing suffix or interior gaps) are filled from the
    nearest earlier valid value, falling back to the last valid value.
    An all-sentinel history has no physical fill value.
    """
    arr = np.array(values, dtype=np.float64, copy=True)
    leading = arr.ndim == 1
    if leading:
        arr = arr[None, :]
    if arr.ndim != 2:
        raise ValueError(f"{modality} histories must be 1D or 2D, got shape {arr.shape}")

    is_sentinel = arr == sentinel
    valid = ~is_sentinel
    if not np.all(valid.any(axis=1)):
        n_invalid = int((~valid.any(axis=1)).sum())
        raise ValueError(
            f"{modality} contains {n_invalid} all-sentinel "
            f"(sentinel={sentinel:g}) histor{'y' if n_invalid == 1 else 'ies'}; "
            "refusing to invent a fill value"
        )
    time_index = np.arange(arr.shape[1])
    first_valid = np.argmax(valid, axis=1)
    fill_values = np.take_along_axis(arr, first_valid[:, None], axis=1)
    prefix = time_index[None, :] < first_valid[:, None]
    arr = np.where(prefix, fill_values, arr)
    if fill_remaining_sentinels:
        remaining = arr == sentinel
        if np.any(remaining):
            valid_idx = np.where(~remaining, time_index[None, :], -1)
            ffill_idx = np.maximum.accumulate(valid_idx, axis=1)
            rev_idx = np.where(~remaining[:, ::-1], time_index[::-1][None, :], -1)
            bfill_idx = np.maximum.accumulate(rev_idx, axis=1)[:, ::-1]
            source_idx = np.where(ffill_idx >= 0, ffill_idx, bfill_idx)
            filled = np.take_along_axis(arr, source_idx, axis=1)
            arr = np.where(remaining, filled, arr)
    return arr[0] if leading else arr


def _transform_sfh(values: np.ndarray, *, sfh_scale: float) -> np.ndarray:
    """Apply ln(1 + SFR / S0) directly to the supplied physical rates."""
    if sfh_scale <= 0:
        raise ValueError("sfh_scale must be positive")
    return np.log1p(values / sfh_scale)


def transform_values(
    values: np.ndarray,
    modality: str,
    *,
    take_log: bool,
    log_epsilon: float,
    transform_version: str | None = None,
    sfh_scale: float = SFH_SCALE,
) -> np.ndarray:
    """Return the transformed values for one modality.

    Every element of the SuperMock arrays is a physical measurement, so the
    transforms are applied to complete arrays and no element is withheld.
    ``history_log_plus2_v3`` maps MAH and host MAH through ``log10(2 + x)``,
    which keeps the ``0`` and ``-1`` unresolved states on the same continuous
    axis as resolved masses.  ``history_log1p_firstvalid_v4`` first copies the
    leading sentinel prefix from the first valid bin, then applies ``log1p``.
    V4 SFH uses ``ln(1 + SFR / S0)`` directly, with ``S0 = 1e-3 Msun/yr``.
    Pre-V4 versions keep their original numerical output so their checkpoints
    and normalization files stay reproducible.
    """
    values = np.asarray(values)
    if transform_version in _HISTORY_TRANSFORMS and modality == "sfh":
        if transform_version != HISTORY_TRANSFORM_V4:
            # Preserve the historical V2/V3 behavior for existing checkpoints.
            values = np.clip(values, 0.0, None)
        return _transform_sfh(values, sfh_scale=sfh_scale)

    if transform_version == HISTORY_TRANSFORM_V2 and modality in {"mah", "mah_host"}:
        # V2 logged only strictly positive masses and emitted zero elsewhere.
        positive = np.isfinite(values) & (values > 0)
        return np.where(positive, np.log10(np.where(positive, values, 1.0)), 0.0)

    if transform_version == HISTORY_TRANSFORM_V3 and modality in {"mah", "mah_host"}:
        return np.log10(np.asarray(values, dtype=np.float64) + 2.0)

    if transform_version == HISTORY_TRANSFORM_V4 and modality in HISTORY_LEADING_SENTINELS:
        filled = fill_leading_sentinel_prefix(
            values,
            HISTORY_LEADING_SENTINELS[modality],
            modality=modality,
            fill_remaining_sentinels=modality == "mah_host",
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.log1p(filled)

    transformed = np.asarray(values, dtype=np.float32).copy()
    if take_log:
        transformed = np.log10(np.clip(transformed, 0, None) + log_epsilon)
    return transformed


def legacy_normalization_mask(
    values: np.ndarray,
    modality: str,
    *,
    take_log: bool,
    log_epsilon: float,
    transform_version: str | None = None,
    sfh_scale: float = SFH_SCALE,
) -> np.ndarray | None:
    """Return the pre-V3 statistics mask, or ``None`` when every value counts.

    ``history_log_plus2_v3`` and ``history_log1p_firstvalid_v4`` treat every
    transformed bin as a physical measurement.  Older versions excluded
    sentinel and non-finite elements; that exclusion is reproduced here so the
    checked-in legacy normalization files remain byte-comparable.
    """
    if transform_version in {HISTORY_TRANSFORM_V3, HISTORY_TRANSFORM_V4}:
        return None
    values = np.asarray(values)
    if transform_version == HISTORY_TRANSFORM_V2 and modality == "sfh":
        return np.isfinite(values) & (values >= 0)
    if transform_version == HISTORY_TRANSFORM_V2 and modality in {"mah", "mah_host"}:
        return np.isfinite(values) & (values > 0)
    transformed = transform_values(
        values,
        modality,
        take_log=take_log,
        log_epsilon=log_epsilon,
        transform_version=transform_version,
        sfh_scale=sfh_scale,
    )
    return np.isfinite(values) & np.isfinite(transformed)


def inverse_transform_values(
    values: np.ndarray,
    modality: str,
    *,
    transform_version: str | None = None,
    sfh_scale: float = SFH_SCALE,
) -> np.ndarray:
    """Invert only the versioned history transforms; leave legacy values as-is."""
    values = np.asarray(values)
    if transform_version in _HISTORY_TRANSFORMS and modality == "sfh":
        sfr = sfh_scale * np.expm1(values)
        if transform_version == HISTORY_TRANSFORM_V4:
            return sfr
        return np.clip(sfr, 0.0, None)
    if transform_version == HISTORY_TRANSFORM_V2 and modality in {"mah", "mah_host"}:
        return np.power(10.0, values)
    if transform_version == HISTORY_TRANSFORM_V3 and modality in {"mah", "mah_host"}:
        return np.power(10.0, values) - 2.0
    if transform_version == HISTORY_TRANSFORM_V4 and modality in HISTORY_LEADING_SENTINELS:
        return np.expm1(values)
    return values
