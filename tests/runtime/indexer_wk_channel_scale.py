# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The fused indexer parameter takes a row-scaled fp8 wk, the layout of the GLM-5.x Channel-FP8 checkpoints."""

import unittest

import torch

from hcu_sglang.compat.aiter import bootstrap_aiter_compat

bootstrap_aiter_compat()
from hcu_sglang.models.deepseek.deepseek_common.methods import weight_loader as W
from sglang.srt.layers.quantization.fp8_utils import block_quant_dequant


class FusedIndexerWkTests(unittest.TestCase):
    PREFIX = "model.layers.3.self_attn.indexer."
    FUSED = PREFIX + "wk_weights_proj.weight"
    WK_ROWS, PROJ_ROWS, WIDTH = 256, 64, 256

    def load(self, stream, fused):
        """Feed one indexer's tensors in the order the checkpoint streams them; return the fused parameter."""
        params = {self.FUSED: fused}
        pending = {}
        for part, tensor in stream:
            self.assertTrue(
                W.load_fused_indexer_wk(self.PREFIX + part, tensor, params, pending, None)
            )
        self.assertEqual(pending, {})
        return fused

    @staticmethod
    def fp8_weight():
        # whole numbers up to 7 are exact in e4m3, so the dequantized values are exact in bf16
        return (
            (torch.arange(256 * 256, dtype=torch.float32) % 8)
            .reshape(256, 256)
            .to(torch.float8_e4m3fn)
        )

    def test_row_scaled_fp8_wk_is_dequantized_into_the_fused_parameter(self):
        weight = self.fp8_weight()
        scale = (torch.arange(1, 257, dtype=torch.float32) / 8).reshape(256, 1)
        expected = (weight.to(torch.float32) * scale).to(torch.bfloat16)
        tensors = {"wk.weight": weight, "wk.weight_scale": scale}
        for order in (("wk.weight", "wk.weight_scale"), ("wk.weight_scale", "wk.weight")):
            with self.subTest(order=order):
                fused = torch.zeros(self.WK_ROWS + self.PROJ_ROWS, self.WIDTH, dtype=torch.bfloat16)
                self.load([(part, tensors[part]) for part in order], fused)
                torch.testing.assert_close(fused[: self.WK_ROWS], expected, rtol=0, atol=0)
                self.assertEqual(fused[self.WK_ROWS :].count_nonzero().item(), 0)

    def test_block_scaled_fp8_wk_keeps_the_upstream_dequantization(self):
        weight = self.fp8_weight()
        scale = torch.tensor([[0.5, 1.5], [2.0, 3.0]])
        fused = torch.zeros(self.WK_ROWS + self.PROJ_ROWS, self.WIDTH, dtype=torch.bfloat16)
        self.load([("wk.weight", weight), ("wk.weight_scale", scale)], fused)
        expected = block_quant_dequant(weight, scale, [128, 128], torch.bfloat16)
        torch.testing.assert_close(fused[: self.WK_ROWS], expected, rtol=0, atol=0)

    def test_bf16_wk_and_weights_proj_fill_their_own_rows(self):
        generator = torch.manual_seed(0)
        wk = torch.randn(self.WK_ROWS, self.WIDTH, generator=generator).to(torch.bfloat16)
        proj = torch.randn(self.PROJ_ROWS, self.WIDTH, generator=generator).to(torch.bfloat16)
        fused = torch.zeros(self.WK_ROWS + self.PROJ_ROWS, self.WIDTH, dtype=torch.bfloat16)
        self.load([("weights_proj.weight", proj), ("wk.weight", wk)], fused)
        torch.testing.assert_close(fused[: self.WK_ROWS], wk, rtol=0, atol=0)
        torch.testing.assert_close(fused[self.WK_ROWS :], proj, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
