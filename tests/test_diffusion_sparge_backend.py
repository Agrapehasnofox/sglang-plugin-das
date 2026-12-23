# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.multimodal_gen import attention
from hcu_sglang.multimodal_gen.sparge_config import parse_sparge_config


class SpargeSelectionTest(unittest.TestCase):
    def test_explicit_hcu_only(self):
        for selector in (
            attention.around_cuda_backend_selection,
            attention.around_rocm_backend_selection,
        ):
            for hcu, name in ((False, "SPARGE_ATTN"), (True, "SPARGE_ATTN"), (True, "SOL_ATTN")):
                args = (object(), SimpleNamespace(name=name), 128, torch.bfloat16)
                original = Mock(return_value="original")
                with patch.object(attention, "is_hcu", return_value=hcu), patch.object(
                    attention, "_hcu_sparge_backend", return_value="sparge"
                ) as load:
                    result = selector(original, *args)
                    if hcu and name == "SPARGE_ATTN":
                        self.assertEqual(result, "sparge")
                        original.assert_not_called()
                    else:
                        self.assertEqual(result, "original")
                        original.assert_called_once_with(*args)
                        load.assert_not_called()


class SpargeConfigTest(unittest.TestCase):
    def parse(self, config):
        return parse_sparge_config(config, head_size=128, causal=False, scale=0.125)

    def test_defaults(self):
        options = self.parse({})
        self.assertEqual(options["topk"], 0.5)
        self.assertIsNone(options["cdfthreshd"])
        self.assertEqual(options["precision"], "int8")
        self.assertEqual(options["scale"], 0.125)
        self.assertFalse(options["is_causal"])
        self.assertTrue(options["smooth_k"])
        self.assertFalse(options["return_sparsity"])

    def test_cdf_excludes_default_topk(self):
        config = {"cdfthreshd": [0.6, 0.9], "attention_sink": True}
        options = self.parse({"sparge_attn": config, "other_backend": True})
        self.assertEqual(options["cdfthreshd"], (0.6, 0.9))
        self.assertIsNone(options["topk"])
        self.assertTrue(options["attention_sink"])
        self.assertNotIn("topk", config)
        self.assertIsNone(self.parse({"topk": None, "cdfthreshd": 1})["topk"])

    def test_invalid(self):
        for config in (
            {"topk": 0.5, "cdfthreshd": 0.9}, {"topk": None},
            {"topk": [0.5, 1.1]}, {"topk": True}, {"cdfthreshd": 0},
            {"pvthreshd": []}, {"simthreshd1": float("nan")},
            {"scale": -1}, {"return_sparsity": "false"}, {"smooth_k": 0},
            {"precision": "int3"}, {"tensor_layout": "HND"},
            {"output_dtype": "fp32"}, {"top_k": 0.5}, {"sparge_attn": 1},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                self.parse(config)
