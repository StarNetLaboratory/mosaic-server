import unittest

from support import fixture

from mosaic_inference import RequestError
from mosaic_inference.schema import validate_records


class SchemaTests(unittest.TestCase):
    def setUp(self):
        self.temp, self.b = fixture()
        self.addCleanup(self.temp.cleanup)

    def validate(self, obs, targets=("redshift",)):
        return validate_records(self.b, [dict(object_id="toy", observed=obs)], targets)

    def test_named_partial_and_target(self):
        ids, rows, targets = self.validate(
            {"LSST": dict(bands=["g", "i"], values=[22.0, 21.0], unit="mag_AB")},
            [dict(modality="LSST", bands=["y"])],
        )
        self.assertEqual(ids, ["toy"])
        self.assertEqual(rows[0]["LSST"][0], [1, 5])
        self.assertEqual(targets["LSST"], [3])

    def test_rejections(self):
        bad = [
            {"unknown": {}},
            {"LSST": dict(bands=["g", "g"], values=[1, 2], unit="mag_AB")},
            {"LSST": dict(bands=["g"], values=[float("nan")], unit="mag_AB")},
            {"LSST": dict(bands=["g"], values=[1], unit="Vega")},
            {"redshift": dict(values=[[0.3]], unit="dimensionless")},
            {"LSST": dict(bands=["g"], bin_indices=[1], values=[1], unit="mag_AB")},
            {"sfh": dict(values=[1] * 117, unit="Msun/yr")},
            {"LSST": dict(bands=["sdss_g"], values=[1], unit="mag_AB")},
            {"LSST": dict(bands=["g"], values=[1], unit="mag_AB", valid=[False])},
        ]
        for obs in bad:
            with self.subTest(obs=obs), self.assertRaises(RequestError):
                self.validate(obs)
        with self.assertRaisesRegex(RequestError, "overlap"):
            self.validate({"redshift": dict(value=0.3, unit="dimensionless")})
        with self.assertRaises(RequestError):
            validate_records(self.b, [dict(object_id="x"), dict(object_id="x")], ["SED"])
        for targets in [[], ["redshift", "redshift"], [dict(modality="SED", bin_indices=[-1])]]:
            with self.assertRaises(RequestError):
                self.validate({}, targets)
