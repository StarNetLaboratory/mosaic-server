import json
import unittest

from support import fixture

from mosaic_inference import BundleError, ModelBundle, list_local_models


class BundleTests(unittest.TestCase):
    def test_identity_and_hash_failure(self):
        temp, b = fixture()
        with temp:
            self.assertEqual(b.config["model_id"], "test")
            (b.path / "normalization.json").write_text("{}")
            with self.assertRaisesRegex(BundleError, "SHA-256"):
                ModelBundle(b.path)

    def test_missing_and_order(self):
        temp, b = fixture()
        with temp:
            manifest = b.manifest
            del manifest["assets"]["normalization.json"]
            (b.path / "manifest.json").write_text(json.dumps(manifest))
            with self.assertRaisesRegex(BundleError, "Missing required"):
                ModelBundle(b.path)
        temp, b = fixture()
        with temp:
            b.schema["fields"].reverse()
            with self.assertRaisesRegex(BundleError, "order"):
                b._validate()

    def test_discovery(self):
        temp, b = fixture()
        with temp:
            self.assertTrue(any(r["model_id"] == "test" for r in list_local_models(b.path.parent)))
