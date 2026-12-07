import unittest

import numpy as np
from support import fixture

from mosaic_inference import RequestError
from mosaic_inference.preprocessing import normalize, observed_normalize, physical_inverse
from mosaic_inference.transforms import fill_leading_sentinel_prefix, transform_values


class TransformTests(unittest.TestCase):
    def test_extreme_visible_transform_is_rejected(self):
        temp, b = fixture()
        with temp, self.assertRaises(RequestError):
            observed_normalize(
                b, "sfh", np.full(117, 1e38, dtype=np.float32), np.ones(117, dtype=bool)
            )

    def test_all_fields_round_trip(self):
        temp, b = fixture()
        with temp:
            for f in b.schema["fields"]:
                name = f["name"]
                x = np.array([0.1, 1.0, 10.0], dtype=np.float32)
                y = normalize(b, name, x)
                np.testing.assert_allclose(physical_inverse(b, name, y), x, rtol=3e-5, atol=3e-6)
                self.assertEqual(y.dtype, np.float32)

    def test_sentinels_and_zero_sfh(self):
        temp, b = fixture()
        with temp:
            x = np.array([0, 0, 10, 0, 20], dtype=np.float32)
            y = physical_inverse(b, "mah", normalize(b, "mah", x))
            np.testing.assert_allclose(y, [10, 10, 10, 0, 20], atol=1e-5)
            np.testing.assert_array_equal(
                fill_leading_sentinel_prefix(
                    [-1, -1, 10, -1, 20, -1], -1, fill_remaining_sentinels=True
                ),
                [10, 10, 10, 10, 20, 20],
            )
            for name, sentinel in [("mah", 0), ("mah_host", -1)]:
                y, valid = observed_normalize(
                    b, name, np.full(101, sentinel, dtype=np.float32), np.ones(101, dtype=bool)
                )
                self.assertFalse(valid.any())
                self.assertFalse(y.any())
            x = physical_inverse(b, "sfh", normalize(b, "sfh", np.zeros(117, dtype=np.float32)))
            np.testing.assert_allclose(x, 0, atol=1e-10)

    def test_epsilon_and_no_inverse_clipping(self):
        temp, b = fixture()
        with temp:
            for name, epsilon in [("SED", 1e-30), ("stellar_mass", 1e-8)]:
                result = transform_values(
                    np.array([0], dtype=np.float32), name, take_log=True, log_epsilon=epsilon
                )
                np.testing.assert_allclose(result, np.log10(np.float32(epsilon)))
            value = physical_inverse(b, "sfh", np.array([-1], dtype=np.float32))
            self.assertLess(value[0], 0)
