"""Five illustrative native scientific inputs; no catalog data or accuracy claim."""

import argparse
import numpy as np
from mosaic_inference import MosaicModel

p = argparse.ArgumentParser()
p.add_argument("bundle")
p.add_argument("output")
p.add_argument(
    "--case", choices=["photoz", "completion", "reconstruction", "forward", "heterogeneous"], default="reconstruction"
)
a = p.parse_args()
model = MosaicModel.from_bundle(a.bundle)
optical = {"LSST": {"bands": ["g", "r", "i"], "values": [22.1, 21.7, 21.5], "unit": "mag_AB"}}
if a.case == "heterogeneous":
    rows = [
        {"object_id": "toy-optical", "observed": optical},
        {
            "object_id": "toy-infrared",
            "observed": {"WISE": {"bands": ["W1", "W2"], "values": [19.0, 18.8], "unit": "mag_AB"}},
        },
    ]
    result = model.predict_batch(rows, ["redshift", "sfh", "SED"], batch_size=1)
elif a.case == "forward":
    f = next(f for f in model.bundle.schema["fields"] if f["name"] == "mah")
    obs = {
        "mah": {"values": np.geomspace(1e8, 1e12, 101).tolist(), "unit": "Msun/h", "grid_id": f["grid_id"]},
        "redshift": {"value": 0.3, "unit": "dimensionless"},
    }
    result = model.predict(obs, ["sfh", "SED", {"modality": "LSST", "bands": ["g", "r", "i"]}], object_id="toy-forward")
else:
    targets = {
        "photoz": ["redshift"],
        "completion": [{"modality": "LSST", "bands": ["u", "z", "y"]}],
        "reconstruction": ["redshift", "sfh", "SED"],
    }[a.case]
    result = model.predict(optical, targets, object_id="toy-" + a.case)
result.save(a.output)
print(result.provenance["warnings"])
