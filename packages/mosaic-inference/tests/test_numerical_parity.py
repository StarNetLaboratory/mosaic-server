"""Small model invariance tests. Tests use synthetic fixtures; no private research checkout is required."""

import unittest

import torch

from mosaic_inference.model import FoundationBert, FoundationBertConfig


class ModelTests(unittest.TestCase):
    def test_hidden_invalid_padding_and_strict_state(self):
        torch.set_num_threads(2)
        torch.manual_seed(0)
        c = FoundationBertConfig(
            vocab_size=32,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
            pad_token_id=0,
            classifier_dropout=0.0,
            max_position_embeddings=32,
            contrastive_temperature=0.1,
            loss_weights={},
        )
        m = FoundationBert(
            c,
            vector_shape={"mah": [3], "SED": [7]},
            scalar_shape={"redshift": []},
            mask_token=0,
            sed_patch_size=4,
        ).eval()
        feed = {}
        for name, width in [("mah", 3), ("SED", 7), ("scalars", 1)]:
            feed["input_" + name] = torch.randn(2, width)
            feed["labels_" + name] = torch.ones(2, width, dtype=torch.bool)
            feed["valid_" + name] = torch.ones(2, width, dtype=torch.bool)
        feed["labels_mah"][:, 0] = False
        feed["valid_mah"][:, 0] = False
        with torch.inference_mode():
            out = m(feed, return_input_label_mapping=True)
            changed = {k: (v + 1e9 if k.startswith("input_") else v) for k, v in feed.items()}
            other = m(changed)
        for key in other:
            torch.testing.assert_close(other[key], out[key], rtol=0, atol=0)
        mapping = out["input_label_mapping"]
        self.assertEqual(int(mapping["SED"]["sed_padding"].sum()), 2)
        self.assertEqual(out["SED_logits"].shape, (2, 7))
        state = m.state_dict()
        state.pop(next(iter(state)))
        with self.assertRaises(RuntimeError):
            m.load_state_dict(state, strict=True)
