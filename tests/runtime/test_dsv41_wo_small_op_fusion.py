from types import SimpleNamespace
import unittest

import torch

from hcu_sglang.layers.quantization import channelwise_fp8


class TestDsv41WoSmallOpFusion(unittest.TestCase):
    def test_rope_grouped_and_quantize_output_parity(self):
        if not torch.cuda.is_available():
            self.skipTest("requires HCU/CUDA device")
        if not channelwise_fp8.transform_quant_available():
            self.skipTest("requires LightOp transform_quant_available")
        from sglang.kernels.ops.attention.deepseek_v4_rope import apply_rotary_emb_triton

        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(11)
        tokens, groups, d_in, rank, rope_dim = 16, 4, 256, 128, 64
        x = torch.randn((tokens, groups, d_in), device=device, generator=gen, dtype=torch.bfloat16)
        freqs = torch.randn((1024, rope_dim // 2, 2), device=device, dtype=torch.float32)
        freqs_c = torch.view_as_complex(freqs)
        pos = torch.arange(tokens, device=device, dtype=torch.int64)
        layer = SimpleNamespace(
            weight=torch.randn((groups * rank, d_in), device=device, dtype=torch.float32).to(torch.float8_e4m3fn),
            weight_scale_inv=torch.ones((groups * rank, 1), device=device, dtype=torch.float32) * 0.01,
        )

        x_ref = x.clone()
        apply_rotary_emb_triton(x_ref[..., -rope_dim:], freqs_c, positions=pos, inverse=True)
        out_ref = channelwise_fp8.grouped(x_ref, layer, groups, rank)

        q_in = channelwise_fp8.rope_grouped_input(x, freqs_c, pos, groups, rope_dim)
        self.assertIsNotNone(q_in)
        q_out, s_out, dtype_out = channelwise_fp8.grouped(
            x, layer, groups, rank, quantized=q_in, quantize_output=True
        )
        self.assertEqual(dtype_out, torch.bfloat16)
        self.assertEqual(q_out.shape, (tokens, groups * rank))
        self.assertEqual(s_out.shape, (tokens, 1))
        dequant = q_out.float() * s_out
        ref_flat = out_ref.reshape(tokens, groups * rank).float()
        rel = (dequant - ref_flat).abs().max() / ref_flat.abs().max().clamp(min=1e-5)
        self.assertLess(rel.item(), 0.15)
