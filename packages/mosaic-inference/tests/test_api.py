import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from support import fixture

from mosaic_inference import MosaicModel, RequestError, configure_cpu_runtime


class RecordingBackend:
    def __init__(self):
        self.calls = 0
        self.training = False
        self.config = SimpleNamespace(_attn_implementation="sdpa")

    def parameters(self):
        return iter([torch.zeros(1, dtype=torch.float32)])

    def __call__(self, feed):
        self.calls += 1
        return {
            key.removeprefix("input_") + "_logits": value.unsqueeze(-1)
            if key != "input_SED"
            else value
            for key, value in feed.items()
            if key.startswith("input_")
        }


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.temp, bundle = fixture()
        self.addCleanup(self.temp.cleanup)
        self.model = MosaicModel()
        self.model.bundle = bundle
        self.model.runtime_mode = configure_cpu_runtime()
        self.model.model = RecordingBackend()

    def test_validation_precedes_execution(self):
        records = [
            {"object_id": "a", "observed": {}},
            {
                "object_id": "b",
                "observed": {
                    "sfh": {
                        "values": [-2.0] * 117,
                        "unit": "Msun/yr",
                        "grid_id": self.model.bundle.schema["fields"][0]["grid_id"],
                    }
                },
            },
        ]
        with self.assertRaises(RequestError):
            self.model.predict_batch(records, ["redshift"], batch_size=1)
        self.assertEqual(self.model.model.calls, 0)

    def test_arrays_identifiers_and_serialization(self):
        next(f for f in self.model.bundle.schema["fields"] if f["name"] == "stellar_mass")[
            "unit_status"
        ] = "unresolved"
        observed = {
            "LSST": {"bands": ["g"], "values": np.array([22.0], dtype=np.float32), "unit": "mag_AB"}
        }
        result = self.model.predict(
            observed, ["redshift", "stellar_mass"], object_id="synthetic-1", return_normalized=True
        )
        self.assertEqual(result.object_ids, ["synthetic-1"])
        self.assertEqual(result.predictions["redshift"].shape, (1, 1))
        self.assertIn("UNRESOLVED_UNIT:stellar_mass", result.provenance["warnings"])
        with tempfile.TemporaryDirectory() as directory:
            result.save(directory)
            with np.load(Path(directory) / "predictions.npz", allow_pickle=False) as data:
                self.assertEqual(data["object_ids"].tolist(), ["synthetic-1"])
                np.testing.assert_array_equal(
                    data["normalized__redshift"], result.normalized["redshift"]
                )
                self.assertEqual(data["flag__redshift__finite"].dtype, bool)
        self.assertFalse(torch.distributed.is_initialized())


class HistoryOrderingTests(unittest.TestCase):
    setUp = ApiTests.setUp

    def test_history_diagnostic_uses_chronology_preserving_request_order(self):
        class HistoryBackend(RecordingBackend):
            def __call__(self, feed):
                result = super().__call__(feed)
                history = torch.arange(101, dtype=torch.float32).reshape(1, 101, 1) / 100
                result["mah_logits"] = history.expand(feed["input_mah"].shape[0], -1, -1)
                return result

        self.model.model = HistoryBackend()
        observed = {"LSST": {"bands": ["g"], "values": [22.0], "unit": "mag_AB"}}
        requested = self.model.predict(observed, [{"modality": "mah", "bin_indices": [100, 0, 50]}])
        sorted_result = self.model.predict(
            observed, [{"modality": "mah", "bin_indices": [0, 50, 100]}]
        )
        self.assertFalse(requested.flags["mah"]["nonmonotonic_selected_sequence"].any())
        self.assertEqual(requested.metadata["mah"]["selected_indices"], [100, 0, 50])
        np.testing.assert_array_equal(
            requested.predictions["mah"][:, [1, 2, 0]], sorted_result.predictions["mah"]
        )
