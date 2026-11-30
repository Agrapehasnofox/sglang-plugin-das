from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hcu_sglang.compat.aiter import bootstrap_aiter_compat

bootstrap_aiter_compat()

from hcu_sglang.environ import register_envs

register_envs()

from hcu_sglang.layers.moe import deepep_int8 as M
from hcu_sglang.layers.quantization import hcu_deepgemm_w8a8_utils as W
from sglang.srt.layers.moe.utils import DeepEPMode


@unittest.skipUnless(torch.cuda.is_available(), "requires a GPU")
class DeepEPInt8PublicGpuTests(unittest.TestCase):
    def setUp(self):
        if W.get_hcu_gfx_arch() != "gfx936":
            self.skipTest("requires gfx936")
        torch.manual_seed(20261128)
        self.experts, self.capacity, self.hidden, self.intermediate = 4, 32, 256, 128

    def make_layer(self, mode):
        layer = torch.nn.Module()
        w13 = torch.randint(-4, 5, (self.experts, 2 * self.intermediate, self.hidden), device="cuda", dtype=torch.int8)
        w2 = torch.randint(-4, 5, (self.experts, self.hidden, self.intermediate), device="cuda", dtype=torch.int8)
        layer.register_parameter("w13_weight", torch.nn.Parameter(w13.clone(), requires_grad=False))
        layer.register_parameter("w2_weight", torch.nn.Parameter(w2.clone(), requires_grad=False))
        layer.register_buffer("w13_weight_scale", torch.full((self.experts, 2 * self.intermediate, 1), 0.125, device="cuda"))
        layer.register_buffer("w2_weight_scale", torch.full((self.experts, self.hidden, 1), 0.125, device="cuda"))
        layer.quant_method = object()
        layer.moe_runner_config = SimpleNamespace(activation="silu", swiglu_limit=None)
        layer.deepep_mode = mode
        with patch.dict(os.environ, {"SGLANG_USE_DEEPGEMM_MOE": "1", "SGLANG_INT8_DEEPGEMM_ASM": "0"}):
            M.configure_layer(layer, M.W8A8Int8Config())
            with patch("sglang.srt.layers.moe.utils.get_deepep_mode", return_value=mode):
                W.prepare_w8a8_int8_deepgemm_weights(layer)
        self.assertTrue(layer.use_int8_w8a8_deepgemm)
        self.assertTrue(layer.use_pair32_w8a8_int8_deepgemm)
        self.assertFalse(hasattr(layer, "w13_weight"))
        packed_name = "w13_weight_deepgemm" if mode.enable_normal() else "w13_weight_deepgemm_masked"
        self.assertNotIn(packed_name, layer.state_dict())
        first_pointer = getattr(layer, packed_name).data_ptr()
        if mode.enable_normal() and mode.enable_low_latency():
            self.assertEqual(layer.w13_weight_deepgemm.data_ptr(), layer.w13_weight_deepgemm_masked.data_ptr())
            self.assertEqual(layer.w2_weight_deepgemm.data_ptr(), layer.w2_weight_deepgemm_masked.data_ptr())
        W.prepare_w8a8_int8_deepgemm_weights(layer)
        self.assertEqual(first_pointer, getattr(layer, packed_name).data_ptr())
        return layer, w13, w2

    def masked_reference(self, layer, a, a_scale, w13, w2, counts):
        gateup = (torch.bmm(a.float(), w13.float().transpose(1, 2)) * a_scale * layer.w13_weight_scale.transpose(1, 2)).bfloat16()
        q, scale = M.fuse_silu_mul_quant_ep_wrapper(gateup, counts)
        return (torch.bmm(q.float(), w2.float().transpose(1, 2)) * scale * layer.w2_weight_scale.transpose(1, 2)).bfloat16()

    def compare_valid(self, actual, expected, counts):
        for expert, count in enumerate(counts):
            if count:
                torch.testing.assert_close(actual[expert, :count], expected[expert, :count], rtol=0.02, atol=0.03125)

    def test_auto_and_low_latency_real_masked_moe(self):
        for mode in (DeepEPMode.AUTO, DeepEPMode.LOW_LATENCY):
            with self.subTest(mode=mode):
                layer, w13, w2 = self.make_layer(mode)
                a = torch.randint(-4, 5, (self.experts, self.capacity, self.hidden), device="cuda", dtype=torch.int8)
                scale = torch.full((self.experts, self.capacity, 1), 0.125, device="cuda")
                valid = [32, 17, 0, 8]
                counts = torch.tensor(valid, device="cuda", dtype=torch.int32)
                actual = M.forward_groupgemm_w8a8_int8_masked(layer, (a, scale, None, None, counts, self.capacity))
                expected = self.masked_reference(layer, a, scale, w13, w2, counts)
                torch.cuda.synchronize()
                self.compare_valid(actual, expected, valid)

    def test_auto_and_normal_real_contiguous_moe(self):
        for mode in (DeepEPMode.AUTO, DeepEPMode.NORMAL):
            with self.subTest(mode=mode):
                layer, w13, w2 = self.make_layer(mode)
                rows = 256
                a = torch.randint(-4, 5, (self.experts * rows, self.hidden), device="cuda", dtype=torch.int8)
                scale = torch.full((self.experts * rows, 1), 0.125, device="cuda")
                ids = torch.arange(self.experts, device="cuda", dtype=torch.int64).repeat_interleave(rows).view(-1, 1)
                weights = torch.ones((self.experts * rows, 1), device="cuda")
                counts = [rows] * self.experts
                with patch.object(M, "get_offloader", return_value=SimpleNamespace(forbid_copy_engine_usage=False)):
                    actual = M.forward_groupgemm_w8a8_int8_contiguous(layer, (a, scale, ids, weights, counts))
                gateup = torch.cat([(a[i * rows:(i + 1) * rows].float() @ w13[i].float().T) * scale[i * rows:(i + 1) * rows] * layer.w13_weight_scale[i].T for i in range(self.experts)]).bfloat16()
                q, q_scale = M.fuse_silu_mul_quant(gateup)
                expected = torch.cat([(q[i * rows:(i + 1) * rows].float() @ w2[i].float().T) * q_scale[i * rows:(i + 1) * rows] * layer.w2_weight_scale[i].T for i in range(self.experts)]).bfloat16()
                torch.cuda.synchronize()
                torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.03125)

    def test_masked_graph_replay_reads_updated_inputs_and_counts(self):
        layer, w13, w2 = self.make_layer(DeepEPMode.AUTO)
        a = torch.randint(-4, 5, (self.experts, self.capacity, self.hidden), device="cuda", dtype=torch.int8)
        scale = torch.full((self.experts, self.capacity, 1), 0.125, device="cuda")
        counts = torch.tensor([32, 17, 0, 8], device="cuda", dtype=torch.int32)
        dispatch = (a, scale, None, None, counts, self.capacity)
        for _ in range(3):
            M.forward_groupgemm_w8a8_int8_masked(layer, dispatch)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = M.forward_groupgemm_w8a8_int8_masked(layer, dispatch)
        for factor, valid in ((0.5, [1, 0, 16, 32]), (1.5, [17, 32, 2, 0])):
            a.copy_(torch.randint_like(a, -4, 5))
            scale.fill_(0.125 * factor)
            counts.copy_(torch.tensor(valid, device="cuda", dtype=torch.int32))
            graph.replay()
            torch.cuda.synchronize()
            expected = self.masked_reference(layer, a, scale, w13, w2, counts)
            self.compare_valid(actual, expected, valid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
