from __future__ import annotations

import os
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.layers.attention import flashattention_interface as F
from hcu_sglang.mem_cache import hcu_mha_pool as P


class FlashAttentionInterfaceTests(unittest.TestCase):
    def test_two_tile_pa_left_pads_each_sequence_without_changing_kv(self):
        for hcu_layout in (False, True):
            for length in (7, 9, 11):
                q = torch.arange(2 * length, dtype=torch.bfloat16)[:, None, None].expand(-1, 20, 128)
                kv = torch.empty(3, 64, 4, 128, dtype=q.dtype)
                lens = torch.tensor([length, 64 + length], dtype=torch.int32)
                table = torch.tensor([[0, 0], [1, 2]], dtype=torch.int32)
                cu = torch.tensor([0, length, 2 * length], dtype=torch.int32)
                out = torch.empty_like(q)
                with (
                    self.subTest(hcu_layout=hcu_layout, length=length),
                    patch.object(F, "_layout_enabled", return_value=hcu_layout),
                    patch("flash_attn.flash_attn_varlen_func", side_effect=lambda **kw: kw["q"] + 1) as wheel,
                ):
                    actual = F.flash_attn_with_kvcache(
                        q, kv, kv, cache_seqlens=lens, page_table=table,
                        cu_seqlens_q=cu, max_seqlen_q=length, causal=True, out=out,
                    )
                    call = wheel.call_args.kwargs
                    self.assertEqual(call["max_seqlen_q"], length + 1)
                    self.assertEqual(call["cu_seqlens_q"].tolist(), [0, length + 1, 2 * (length + 1)])
                    self.assertEqual(cu.tolist(), [0, length, 2 * length])
                    self.assertIs(call["seqused_k"], lens)
                    self.assertIs(call["block_table"], table)
                    self.assertEqual(call["k"].data_ptr(), kv.data_ptr())
                    self.assertEqual(call["layout"], "bhsd" if hcu_layout else "bshd")
                    self.assertIs(actual, out)
                    torch.testing.assert_close(actual, q + 1)

    def test_two_tile_pa_preserves_other_shapes(self):
        kv = torch.empty(2, 64, 4, 128, dtype=torch.bfloat16)
        for length, heads, total in ((1, 20, 2), (5, 20, 10), (8, 20, 16), (13, 20, 26),
                                     (7, 24, 14), (9, 20, 16), (17, 20, 34)):
            q = torch.empty(total, heads, 128, dtype=kv.dtype)
            self.assertFalse(F._needs_even_pa_rows(q, kv, kv, 64, 4, 2, length))

    def test_fa3_dispatch_replaces_only_v3_for_both_layouts(self):
        from types import SimpleNamespace
        from hcu_sglang.layers.attention import flashattention_backend as backend

        for hcu_layout in (False, True):
            fa4 = (object(), object())
            instance = SimpleNamespace(_fa_kernels={3: (None, None), 4: fa4})
            with (
                self.subTest(hcu_layout=hcu_layout),
                patch.object(backend, "is_hcu", return_value=True),
                patch.object(P, "_layout_enabled", return_value=hcu_layout),
                patch("hcu_sglang.utils.detection.get_gcn_arch", return_value="gfx936"),
            ):
                backend.around_init(lambda obj: None, instance)
                self.assertEqual(
                    instance._fa_kernels[3],
                    (F.flash_attn_varlen_func, F.flash_attn_with_kvcache),
                )
                self.assertIs(instance._fa_kernels[4], fa4)

    def test_fa3_fp8_kv_restores_half_activation_but_not_lse(self):
        from types import SimpleNamespace
        from hcu_sglang.layers.attention import flashattention_backend as backend

        instance = SimpleNamespace(fa_impl_ver=3, kv_cache_dtype=torch.float8_e4m3fn)
        q = torch.ones(2, 16, dtype=torch.float16)
        bf16 = q.bfloat16()
        lse = torch.randn(2, dtype=torch.float32)
        with patch.object(backend, "is_hcu", return_value=True):
            for hook in (backend.around_forward_extend, backend.around_forward_decode):
                with self.subTest(hook=hook.__name__):
                    result = hook(Mock(return_value=bf16), instance, q)
                    torch.testing.assert_close(result, q)
                    result, stats = hook(Mock(return_value=(bf16, lse)), instance, q=q)
                    torch.testing.assert_close(result, q)
                    self.assertIs(stats, lse)
                    self.assertIs(hook(Mock(return_value=bf16), instance, bf16), bf16)
                    self.assertIs(hook(Mock(return_value=q), instance, q), q)

    def test_layout_default_and_explicit_override_select_matching_pool(self):
        for value, expected in ((None, False), ("0", False), ("false", False), ("1", True), ("true", True)):
            with (
                self.subTest(value=value),
                patch.dict(os.environ),
                patch.object(P, "is_hcu", return_value=True),
            ):
                os.environ.pop("SGLANG_KV_LAYOUT_HCU_FA", None)
                if value is not None:
                    os.environ["SGLANG_KV_LAYOUT_HCU_FA"] = value
                self.assertEqual(F._layout_enabled(), expected)
                self.assertEqual(P._layout_enabled(), expected)
                original_pool = object()
                original = Mock()
                P.around_build_with_mha_pool(
                    original, object(), mha_pool_class=original_pool
                )
                self.assertIs(
                    original.call_args.kwargs["mha_pool_class"],
                    P.HCUMHATokenToKVPool if expected else original_pool,
                )

    def test_flattened_prefill_uses_varlen_before_fixed_length_reshape(self):
        for batch_size, token_count in ((1, 1083), (4, 1138), (8, 1200)):
            with self.subTest(batch_size=batch_size, token_count=token_count):
                q = torch.empty(token_count, 12, 256)
                lengths = [1083] + [token_count - 1083] * (batch_size - 1)
                for index in range(1, batch_size):
                    lengths[index] = 1
                lengths[-1] = token_count - sum(lengths[:-1])
                cu_seqlens_q = torch.tensor(
                    [0] + list(torch.cumsum(torch.tensor(lengths), dim=0)),
                    dtype=torch.int32,
                )
                k_cache = torch.empty(2, 64, 12, 256)
                v_cache = torch.empty(2, 64, 12, 256)
                page_table = torch.zeros(batch_size, 2, dtype=torch.int32)
                result = object()
                with (
                    patch.object(F, "_layout_enabled", return_value=True),
                    patch(
                        "flash_attn.flash_attn_varlen_func",
                        return_value=result,
                    ) as varlen,
                    patch("flash_attn.vllm_flash_attn_with_kvcache") as fixed,
                    patch("flash_attn.flash_attn_with_kvcache") as fallback,
                ):
                    actual = F.flash_attn_with_kvcache(
                        q=q,
                        k_cache=k_cache,
                        v_cache=v_cache,
                        page_table=page_table,
                        cu_seqlens_q=cu_seqlens_q,
                        cache_seqlens=torch.tensor(lengths, dtype=torch.int32),
                        max_seqlen_q=1083,
                    )
                self.assertIs(actual, result)
                self.assertIs(varlen.call_args.kwargs["q"], q)
                fixed.assert_not_called()
                fallback.assert_not_called()

    def test_flattened_prefill_uses_varlen_with_official_layout(self):
        q = torch.empty(1138, 12, 256)
        cu_seqlens_q = torch.tensor([0, 1083, 1138], dtype=torch.int32)
        k_cache = torch.empty(2, 64, 12, 256)
        v_cache = torch.empty(2, 64, 12, 256)
        page_table = torch.zeros(2, 2, dtype=torch.int32)
        result = object()
        with (
            patch.object(F, "_layout_enabled", return_value=False),
            patch(
                "flash_attn.flash_attn_varlen_func",
                return_value=result,
            ) as varlen,
            patch("flash_attn.vllm_flash_attn_with_kvcache") as fixed,
        ):
            actual = F.flash_attn_with_kvcache(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=page_table,
                cu_seqlens_q=cu_seqlens_q,
                cache_seqlens=torch.tensor([1083, 55], dtype=torch.int32),
                max_seqlen_q=1083,
            )
        self.assertIs(actual, result)
        self.assertIs(varlen.call_args.kwargs["q"], q)
        self.assertEqual(varlen.call_args.kwargs["max_seqlen_k"], 2 * 64)
        # The official pool is [NP, PS, H, D]: the varlen entry must
        # be told bshd, not the HCU-only bhsd page layout.
        self.assertEqual(varlen.call_args.kwargs["layout"], "bshd")
        fixed.assert_not_called()

    def test_flattened_prefill_declares_bhsd_with_hcu_layout(self):
        q = torch.empty(1138, 12, 256)
        cu_seqlens_q = torch.tensor([0, 1083, 1138], dtype=torch.int32)
        k_cache = torch.empty(2, 12, 64, 256)
        v_cache = torch.empty(2, 12, 64, 256)
        page_table = torch.zeros(2, 2, dtype=torch.int32)
        result = object()
        with (
            patch.object(F, "_layout_enabled", return_value=True),
            patch(
                "flash_attn.flash_attn_varlen_func",
                return_value=result,
            ) as varlen,
            patch("flash_attn.vllm_flash_attn_with_kvcache") as fixed,
        ):
            actual = F.flash_attn_with_kvcache(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                page_table=page_table,
                cu_seqlens_q=cu_seqlens_q,
                cache_seqlens=torch.tensor([1083, 55], dtype=torch.int32),
                max_seqlen_q=1083,
            )
        self.assertIs(actual, result)
        # [NP, H, PS, D] pages carry bhsd; page_size is axis 2 here.
        self.assertEqual(varlen.call_args.kwargs["layout"], "bhsd")
        fixed.assert_not_called()

    def test_decode_retains_single_token_reshape(self):
        q = torch.empty(4, 12, 256)
        result = object()
        with (
            patch.object(F, "_layout_enabled", return_value=True),
            patch(
                "flash_attn.vllm_flash_attn_with_kvcache", return_value=result
            ) as fixed,
        ):
            actual = F.flash_attn_with_kvcache(
                q=q,
                k_cache=torch.empty(2, 64, 12, 256),
                v_cache=torch.empty(2, 64, 12, 256),
                page_table=torch.zeros(4, 2, dtype=torch.int32),
                cache_seqlens=torch.ones(4, dtype=torch.int32),
                max_seqlen_q=1,
            )
        self.assertIs(actual, result)
        self.assertEqual(fixed.call_args.kwargs["q"].shape, (4, 1, 12, 256))


if __name__ == "__main__":
    unittest.main()
