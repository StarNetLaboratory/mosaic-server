"""Strict named observations and target selections on frozen native grids."""

import numpy as np

from .exceptions import RequestError

VECTOR_WIDTHS = dict(
    zip(
        (
            "sfh",
            "mah",
            "mah_host",
            "core_state_history",
            "2MASS",
            "COSMOS",
            "F784",
            "LEGACYSURVEY",
            "LSST",
            "SPHEREx",
            "WISE",
            "M_ABS_SDSS",
            "M_ABS_WISE",
            "SED",
        ),
        (117, 101, 101, 101, 3, 31, 2, 8, 6, 102, 7, 5, 4, 11149),
        strict=True,
    )
)
SCALAR_ORDER = (
    "redshift",
    "peak_mass",
    "stellar_mass",
    "stellar_mass_zobs",
    "central",
    "merged",
    "core_state",
    "t25_a1",
    "t50_a1",
    "time_infall",
    "L_BOL_LSUN",
    "L_8_33UM_LSUN",
)


def select(field, spec):
    width = field["width"]
    if "bands" in spec and "bin_indices" in spec:
        raise RequestError("bands and bin_indices are mutually exclusive")
    if "bands" in spec:
        names = spec["bands"]
        if not isinstance(names, (list, tuple)) or not field.get("bands"):
            raise RequestError(f"Named bands unavailable for {field['name']}")
        if any(not isinstance(n, str) or n not in field["bands"] for n in names):
            raise RequestError(f"Unknown band for {field['name']}; use {field['bands']}")
        indices = [field["bands"].index(n) for n in names]
    elif "bin_indices" in spec:
        indices = spec["bin_indices"]
        if not isinstance(indices, (list, tuple)) or any(type(i) is not int for i in indices):
            raise RequestError("bin_indices must be integers")
    else:
        indices = list(range(width))
    if (
        not indices
        or len(indices) != len(set(indices))
        or any(i < 0 or i >= width for i in indices)
    ):
        raise RequestError("Empty, duplicate, or out-of-range selector")
    return indices


def validate_records(bundle, records, targets):
    fields = {f["name"]: f for f in bundle.schema["fields"]}
    if not isinstance(records, (list, tuple)) or not 1 <= len(records) <= 4096:
        raise RequestError("objects must contain 1..4096 records")
    if not isinstance(targets, (list, tuple)) or not targets:
        raise RequestError("targets must be nonempty")
    selections = {}
    for target in targets:
        spec = {"modality": target} if isinstance(target, str) else target
        if not isinstance(spec, dict) or set(spec) - {"modality", "bands", "bin_indices"}:
            raise RequestError("Unknown target keys")
        name = spec.get("modality")
        if not isinstance(name, str) or name not in fields or name in selections:
            raise RequestError(f"Unknown or duplicate target: {name}")
        selections[name] = select(fields[name], spec)
    cleaned, ids = [], []
    for row in records:
        if not isinstance(row, dict) or set(row) - {"object_id", "observed"}:
            raise RequestError("Record keys must be object_id and observed")
        object_id = row.get("object_id")
        if not isinstance(object_id, str) or not object_id or object_id in ids:
            raise RequestError("object_id must be a unique nonempty string")
        ids.append(object_id)
        observed = row.get("observed", {})
        if not isinstance(observed, dict):
            raise RequestError("observed must be a mapping")
        item = {}
        for name, obs in observed.items():
            if name not in fields or not isinstance(obs, dict):
                raise RequestError(f"Unknown modality or invalid observation: {name}")
            if set(obs) - {"value", "values", "unit", "bands", "bin_indices", "grid_id", "valid"}:
                raise RequestError(f"Unknown observation keys: {name}")
            field = fields[name]
            if obs.get("unit") != field["input_unit"]:
                raise RequestError(
                    f"{name} requires unit={field['input_unit']!r}; {field['definition']}"
                )
            indices = select(field, obs)
            if not field.get("bands") and indices != list(range(field["width"])):
                raise RequestError(
                    "Non-photometric observations must use the complete canonical grid order"
                )
            if field.get("grid") and obs.get("grid_id") != field["grid_id"]:
                raise RequestError(f"{name} requires the bundle grid_id={field['grid_id']}")
            if not field.get("grid") and "grid_id" in obs:
                raise RequestError(f"{name} does not accept grid_id")
            if (
                name in {"sfh", "mah", "mah_host", "core_state_history", "SED"}
                and len(indices) != field["width"]
            ):
                raise RequestError("Phase 1 accepts complete histories/SED grids only")
            if set(indices) != set(range(field["width"])) and not field.get("bands"):
                raise RequestError(
                    "Partial observations require verified named photometric channels"
                )
            if name in selections and set(indices) & set(selections[name]):
                raise RequestError(f"Observed/target overlap: {name}")
            if ("values" in obs) == ("value" in obs):
                raise RequestError("Provide exactly one of value or values")
            if "value" in obs and field["width"] != 1:
                raise RequestError("value is reserved for scalar observations")
            try:
                values = np.asarray(obs.get("values", [obs.get("value")]), dtype=np.float32)
            except (ValueError, TypeError) as error:
                raise RequestError(f"Invalid numeric values: {name}") from error
            if values.shape != (len(indices),) or not np.isfinite(values).all():
                raise RequestError(f"{name}: expected {len(indices)} finite values")
            if "valid" in obs and name not in {"mah", "mah_host"}:
                raise RequestError(
                    "Explicit physical validity is supported only for observed MAH histories"
                )
            valid = np.asarray(obs.get("valid", [True] * len(indices)))
            if (
                valid.dtype != bool
                or valid.shape != values.shape
                or (valid.any() and not valid.all())
            ):
                raise RequestError(
                    "History validity must be a full boolean array, all true or all false"
                )
            item[name] = (indices, values, valid)
        cleaned.append(item)
    return ids, cleaned, selections
