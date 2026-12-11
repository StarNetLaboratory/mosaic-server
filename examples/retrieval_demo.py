"""Build an independently constructed toy index; annotations are not physical truth.

Run with the public installed packages, supplying an approved pinned model bundle.
No simulation catalog, private index, or precomputed embedding is used.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from mosaic_inference import MosaicModel
from mosaic_inference.retrieval import build_reference_index, embed_galaxies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--registry", required=True)
    args = parser.parse_args()
    objects = [
        {
            "object_id": "synthetic-" + str(i),
            "observed": {"LSST": {"bands": ["g", "r", "i"], "values": values, "unit": "mag_AB"}},
        }
        for i, values in enumerate([[22.1, 21.7, 21.5], [23.0, 22.8, 22.6], [20.5, 19.8, 19.3], [24.0, 23.9, 23.8]])
    ]
    model = MosaicModel.from_bundle(args.bundle)
    embedded = embed_galaxies(model, objects, batch_size=2)
    # Explicitly artificial labels demonstrate property alignment, not accuracy.
    redshift = np.array([[0.1], [0.3], [0.6], [1.0]], dtype=np.float32)
    spec = build_reference_index(
        args.index,
        embedded,
        properties={"redshift": {"values": redshift, "valid": np.ones_like(redshift, dtype=bool)}},
        property_contract={
            "redshift": {
                "unit": "dimensionless",
                "definition": "Arbitrary synthetic fixture label, not measured or model-predicted truth",
            }
        },
    )
    registry = Path(args.registry).absolute()
    if registry.exists():
        raise ValueError("Refusing to overwrite an existing operator registry")
    registry.parent.mkdir(parents=True, exist_ok=True)
    registry.write_text(
        json.dumps(
            {
                "indices": {
                    "synthetic-gri": {
                        "path": spec["path"],
                        "manifest_sha256": spec["manifest_sha256"],
                        "allow_cross_runtime": False,
                    }
                }
            },
            indent=2,
        )
        + "\n"
    )
    print(
        "Created synthetic-gri with four independently constructed objects. Use k<=3 when excluding a fixture self ID."
    )


if __name__ == "__main__":
    main()
