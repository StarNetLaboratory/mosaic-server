import unittest

import numpy as np
from support import fixture

from mosaic_inference.batching import build_batch
from mosaic_inference.schema import validate_records


class BatchTests(unittest.TestCase):
    def test_missing_queries_partial_bands_and_scalars(self):
        temp, b = fixture()
        with temp:
            objects = [
                dict(
                    object_id="one",
                    observed={"LSST": dict(bands=["g"], values=[22.0], unit="mag_AB")},
                ),
                dict(
                    object_id="two",
                    observed={
                        "redshift": dict(value=0.3, unit="dimensionless"),
                        "mah_host": dict(values=[-1.0] * 101, unit="Msun/h"),
                    },
                ),
            ]
            ids, rows, _ = validate_records(b, objects, ["SED"])
            feed = build_batch(b, rows)
            self.assertEqual(ids, ["one", "two"])
            self.assertFalse(feed["labels_LSST"][0, 1])
            self.assertTrue(feed["labels_LSST"][0, 0])
            self.assertTrue(feed["labels_mah"].all())
            self.assertTrue(feed["valid_mah"].all())
            self.assertFalse(feed["valid_mah_host"][1].any())
            self.assertFalse(feed["labels_scalars"][1, 0])
            self.assertTrue(feed["valid_SED"].all())
            self.assertEqual(feed["input_SED"].shape, (2, 11149))
            np.testing.assert_array_equal(feed["input_LSST"][1].numpy(), 0)
