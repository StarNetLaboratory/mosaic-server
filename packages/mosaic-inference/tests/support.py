"""Synthetic contract fixtures; no catalog or checkpoint required."""

import json
import tempfile
from pathlib import Path

import numpy as np

from mosaic_inference.bundle import ModelBundle
from mosaic_inference.provenance import array_hash, sha256

VECTORS = dict(
    zip(
        [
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
        ],
        [117, 101, 101, 101, 3, 31, 2, 8, 6, 102, 7, 5, 4, 11149],
    )
)
SCALARS = [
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
]


def fixture():
    temp = tempfile.TemporaryDirectory()
    path = Path(temp.name)
    grid = np.arange(117, dtype=np.float32)
    bands = {
        "LSST": ["z", "g", "r", "y", "u", "i"],
        "WISE": ["W1", "W2", "z_DEcam", "y_DEcam", "r_DEcam", "g_DEcam", "i_DEcam"],
        "2MASS": ["Ks", "J", "H"],
    }
    fields = []
    for name in list(VECTORS) + SCALARS:
        unit = (
            "mag_AB"
            if name in bands
            else "Msun/yr"
            if name == "sfh"
            else "Msun/h"
            if name in {"mah", "mah_host"}
            else "dimensionless"
        )
        fields.append(
            dict(
                name=name,
                width=VECTORS.get(name, 1),
                bands=bands.get(name),
                input_unit=unit,
                output_unit=unit,
                definition="Synthetic fixture",
                unit_status="verified",
                kind="continuous",
                grid="sfh_age_gyr" if name == "sfh" else None,
                grid_id=array_hash(grid) if name == "sfh" else None,
            )
        )
    config = dict(
        model_id="test",
        vector_shape={k: [v] for k, v in VECTORS.items()},
        scalar_shape={k: [] for k in SCALARS},
        sed_patch_size=100,
        mask_token=0,
        history_transform_version="history_log1p_firstvalid_v4",
        sfh_scale=0.001,
        log_modalities=[
            "sfh",
            "mah",
            "mah_host",
            "stellar_mass",
            "peak_mass",
            "stellar_mass_zobs",
            "SED",
            "L_BOL_LSUN",
            "L_8_33UM_LSUN",
        ],
    )
    for name, value in {
        "inference_config.json": config,
        "architecture.json": dict(max_position_embeddings=712),
        "modality_schema.json": dict(fields=fields),
        "normalization.json": {k: [0.3, 1.7] for k in list(VECTORS) + SCALARS},
        "band_names.json": bands,
        "transform_policy.json": {},
    }.items():
        (path / name).write_text(json.dumps(value))
    np.savez(path / "grids.npz", sfh_age_gyr=grid)
    (path / "model.safetensors").write_bytes(b"synthetic non-model asset")
    (path / "manifest.json").write_text(
        json.dumps(
            dict(
                bundle_version="mosaic-bundle-v1",
                model_id="test",
                assets={p.name: sha256(p) for p in path.iterdir()},
            )
        )
    )
    return temp, ModelBundle(path)
