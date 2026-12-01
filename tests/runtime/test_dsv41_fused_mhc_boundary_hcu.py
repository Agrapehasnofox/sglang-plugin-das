from types import SimpleNamespace
import unittest

import torch

from hcu_sglang.environ import register_envs

register_envs()
from hcu_sglang.kernels.mhc import rmsnorm_per_token_fp8_with_sinkhorn
from hcu_sglang.models.deepseek.current_v4.execution import hip as hcu_hip


class TestDsv41FusedMhcBoundaryHcu(unittest.TestCase):
    def test_fused_boundary_allowed_excludes_prefill_and_tail(self):
        class Mode:
            def __init__(self, d=False, v=False):
                self._d = d
                self._v = v

            def is_decode_or_idle(self):
                return self._d

            def is_target_verify(self):
                return self._v

        self.assertFalse(hcu_hip.fused_boundary_allowed(SimpleNamespace(forward_mode=Mode()), None))
        self.assertTrue(hcu_hip.fused_boundary_allowed(SimpleNamespace(forward_mode=Mode(d=True)), None))
        self.assertTrue(hcu_hip.fused_boundary_allowed(SimpleNamespace(forward_mode=Mode(v=True)), None))
        self.assertFalse(hcu_hip.fused_boundary_allowed(SimpleNamespace(forward_mode=Mode(d=True)), object()))

    def test_rmsnorm_per_token_fp8_with_sinkhorn_matches_unfused(self):
        if not torch.cuda.is_available():
            self.skipTest("requires HCU/CUDA device")
        from sglang.kernels.ops.layernorm.mhc_boundary_hip import (
            hc_boundary_fused_deferred,
            rmsnorm_with_sinkhorn,
        )
        from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(7)
        M, K, HC = 16, 5120, 4
        residual = torch.randn((M, HC, K), device=device, generator=gen, dtype=torch.bfloat16)
        hc_fn = torch.randn((2 * HC + HC * HC, HC * K), device=device, generator=gen, dtype=torch.float32) * 0.02
        hc_scale = torch.ones(3, device=device, dtype=torch.float32)
        hc_base = torch.zeros(2 * HC + HC * HC, device=device, dtype=torch.float32)
        w = torch.randn(K, device=device, generator=gen, dtype=torch.bfloat16)
        pre_prev = torch.randn((M, HC), device=device, generator=gen, dtype=torch.float32)

        _, y_ref, coef_ref = hc_boundary_fused_deferred(
            None, residual.clone(), None, None, pre_prev, hc_fn, hc_scale, hc_base, HC, 20, 1e-6, 1e-6
        )
        _, norm_ref = rmsnorm_with_sinkhorn(y_ref, w, 1e-6, coef_ref, fake_quant=False)
        q_ref, s_ref = sglang_per_token_quant_fp8(norm_ref)

        _, y_got, coef_got = hc_boundary_fused_deferred(
            None, residual.clone(), None, None, pre_prev, hc_fn, hc_scale, hc_base, HC, 20, 1e-6, 1e-6
        )
        (q_got, s_got, dtype_got), norm_got = rmsnorm_per_token_fp8_with_sinkhorn(y_got, w, 1e-6, coef_got)

        self.assertEqual(dtype_got, torch.bfloat16)
        self.assertTrue(torch.equal(norm_got, norm_ref))
        torch.testing.assert_close(s_got, s_ref, rtol=1e-5, atol=1e-7)
        torch.testing.assert_close(q_got.float() * s_got, q_ref.float() * s_ref, rtol=0.125, atol=0.5)
