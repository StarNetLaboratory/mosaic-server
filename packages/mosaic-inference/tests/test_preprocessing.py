import unittest

import numpy as np
from support import fixture

from mosaic_inference.preprocessing import normalize
from mosaic_inference.transforms import transform_values


class PreprocessingTests(unittest.TestCase):
    def test_operation_order_all_modalities(self):
        temp, b = fixture()
        with temp:
            for f in b.schema["fields"]:
                name = f["name"]
                values = np.linspace(0, 10, 19, dtype=np.float32)
                original = transform_values(
                    values,
                    name,
                    take_log=name in b.config["log_modalities"],
                    log_epsilon=1e-30 if name == "SED" else 1e-8,
                    transform_version=b.config["history_transform_version"],
                    sfh_scale=0.001,
                )
                mean, std = np.asarray(b.normalization[name], dtype=np.float32)
                expected = np.nan_to_num(
                    (original - mean) / std, nan=0.0, posinf=0.0, neginf=0.0
                ).astype(np.float32)
                np.testing.assert_array_equal(normalize(b, name, values), expected)
