from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from hcu_sglang.multimodal_gen import minimax_h3


class TestMiniMaxH3Rope(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(
            arch=SimpleNamespace(checkpoint_uses_diffusers_layout=True, rope_inv_freq_len=4),
            preprocess_loaded_state_dict=lambda weights: ((k.removeprefix("dit."), v) for k, v in weights),
        )

    def install(self, hcu=True, quant=None):
        with patch.object(minimax_h3, "is_hcu", return_value=hcu):
            minimax_h3.after_dit_init(None, self.model, None, {"rope_theta": 16.0}, quant)
        return self.model.preprocess_loaded_state_dict

    def test_missing(self):
        load = self.install()
        with torch.device("meta"):
            entries = list(load(iter([("dit.x", 1)])))
        self.assertEqual(entries[0], ("x", 1))
        self.assertEqual(entries[1][0], "rope.inv_freq")
        torch.testing.assert_close(entries[1][1], torch.tensor([1., .5, .25, .125]), rtol=0, atol=0)

    def test_existing_after_mapping(self):
        original = torch.randn(4)
        entries = list(self.install()(iter([("dit.x", 1), ("dit.rope.inv_freq", original)])))
        self.assertEqual(len(entries), 2)
        self.assertIs(entries[-1][1], original)

    def test_bypass(self):
        original = self.model.preprocess_loaded_state_dict
        self.assertIs(self.install(hcu=False), original)
        self.assertIs(self.install(quant=object()), original)
        self.model.arch.checkpoint_uses_diffusers_layout = False
        self.assertIs(self.install(), original)
