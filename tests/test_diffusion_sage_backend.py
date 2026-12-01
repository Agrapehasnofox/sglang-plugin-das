# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""GPU-free tests of the HCU SageAttention backend selection for diffusion models.

On HCU the diffusion backend selectors may pick SAGE_ATTN. ``_hcu_sage_backend``
then probes the optional ``sageattention`` wheel, replaces the upstream
SageAttention packed var-len forward with ``_sage_forward_varlen`` and names the
backend the selector should load instead; when the wheel is unusable the
selectors fall back to the platform default. The wheel, the upstream sglang
modules and ``is_hcu`` are replaced by stubs, so the dispatch and the arguments
handed to the kernel are what is under test. Nothing here needs a device; the
numerical behaviour of the kernel is outside these tests.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.multimodal_gen import attention

BACKENDS = "sglang.multimodal_gen.runtime.layers.attention.backends"
SAGE_ATTN = f"{BACKENDS}.sage_attn"
SAGE_BACKEND = f"{SAGE_ATTN}.SageAttentionBackend"
FLASH_BACKEND = "hcu_sglang.multimodal_gen.flash_attn_2.HcuFlashAttention2Backend"
UNAVAILABLE = "HCU SageAttention is unavailable, using the default backend."
SELECTORS = (attention.around_cuda_backend_selection, attention.around_rocm_backend_selection)
ROCM = attention.around_rocm_backend_selection


def _module(name, **attributes):
    module = ModuleType(name)
    module.__dict__.update(attributes)
    return module


@contextlib.contextmanager
def environment(*, wheel="complete", used=None, hcu=True, result="tensor"):
    """Stub is_hcu, the sageattention wheel and the upstream sglang modules.

    ``wheel`` is "complete", "no-varlen" (no packed var-len entry point) or
    "missing"; ``used`` is what the upstream trailing-padding helper answers and
    ``result`` makes the stub kernel answer a bare tensor or a (tensor, lse) tuple.
    """
    kernel_calls, padding_calls = [], []

    def sageattn_varlen(query, key, value, cu_q, cu_k, max_q, max_k, **kwargs):
        kernel_calls.append(SimpleNamespace(
            query=query, key=key, value=value, cu=cu_q, max_q=max_q, max_k=max_k, **kwargs))
        output = torch.ones_like(query)
        return (output, "lse") if result == "tuple" else output

    wheels = {
        "complete": _module("sageattention", sageattn=lambda *a, **k: None,
                            sageattn_varlen=sageattn_varlen),
        "no-varlen": _module("sageattention", sageattn=lambda *a, **k: None),
        "missing": None,
    }

    def trailing_padding_used_len(**kwargs):
        padding_calls.append(kwargs)
        return used

    modules = {
        SAGE_ATTN: _module(SAGE_ATTN, SageAttentionImpl=type(
            "SageAttentionImpl", (), {"forward_varlen": "upstream"})),
        f"{BACKENDS}.attention_backend": _module(
            f"{BACKENDS}.attention_backend", trailing_padding_used_len=trailing_padding_used_len),
    }
    modules[BACKENDS] = _module(BACKENDS, sage_attn=modules[SAGE_ATTN],
                                attention_backend=modules[f"{BACKENDS}.attention_backend"])
    for name in ("sglang", "sglang.multimodal_gen", "sglang.multimodal_gen.runtime",
                 "sglang.multimodal_gen.runtime.layers", "sglang.multimodal_gen.runtime.layers.attention"):
        if name not in sys.modules:  # the real packages stay when sglang is installed
            modules[name] = _module(name)
    modules["sageattention"] = wheels[wheel]
    attention._hcu_sage_backend.cache_clear()
    try:
        with patch.dict(sys.modules, modules), \
                patch.object(attention, "is_hcu", return_value=hcu):
            yield SimpleNamespace(kernel=kernel_calls, padding=padding_calls)
    finally:
        attention._hcu_sage_backend.cache_clear()


class SageBackendProbeTests(unittest.TestCase):
    def test_wheel_with_both_entry_points_enables_the_shared_backend(self):
        with environment():
            self.assertEqual(attention._hcu_sage_backend(), SAGE_BACKEND)
            impl = sys.modules[SAGE_ATTN].SageAttentionImpl
            self.assertIs(impl.forward_varlen, attention._sage_forward_varlen)

    def test_missing_or_incomplete_wheel_disables_the_backend_with_a_warning(self):
        for wheel in ("missing", "no-varlen"):
            with self.subTest(wheel=wheel), environment(wheel=wheel), \
                    self.assertLogs("hcu_sglang.multimodal_gen.attention", level="WARNING") as logs:
                self.assertIsNone(attention._hcu_sage_backend())
                impl = sys.modules[SAGE_ATTN].SageAttentionImpl
            self.assertIn(UNAVAILABLE, logs.output[0])
            self.assertEqual(impl.forward_varlen, "upstream")

    def test_broken_wheel_import_is_not_mistaken_for_an_absent_wheel(self):
        broken = ModuleNotFoundError("No module named 'triton'", name="triton")
        with environment(), patch.object(importlib, "import_module", side_effect=broken):
            with self.assertRaises(ModuleNotFoundError):
                attention._hcu_sage_backend()

    def test_probe_runs_once_per_process(self):
        with environment(), \
                patch.object(importlib, "import_module", wraps=importlib.import_module) as probe:
            first = attention._hcu_sage_backend()
            second = attention._hcu_sage_backend()
        self.assertEqual(first, SAGE_BACKEND)
        self.assertIs(first, second)
        self.assertEqual(probe.call_count, 1)


class SageVarlenForwardTests(unittest.TestCase):
    def impl(self, *, padded=False):
        return SimpleNamespace(causal=True, softmax_scale=0.125, packed_trailing_padding=padded)

    def test_empty_batch_returns_without_calling_the_kernel(self):
        with environment() as env:
            query = torch.empty(0, 2, 128)
            out = attention._sage_forward_varlen(
                self.impl(), query, query, query, cu_seqlens=torch.tensor([0]), max_seqlen=0)
        self.assertEqual(tuple(out.shape), (0, 2, 128))
        self.assertEqual(env.kernel, [])

    def test_sequences_reach_the_varlen_kernel_as_contiguous_tensors_with_int32_bounds(self):
        with environment() as env:
            query, key, value = (torch.randn(2, 160, 128).transpose(0, 1) for _ in range(3))
            self.assertFalse(query.is_contiguous())
            cu_seqlens = torch.tensor([0, 96, 160], dtype=torch.int64)
            out = attention._sage_forward_varlen(
                self.impl(), query, key, value, cu_seqlens=cu_seqlens, max_seqlen=96)
        call = env.kernel[0]
        for name, original in (("query", query), ("key", key), ("value", value)):
            argument = getattr(call, name)
            self.assertTrue(argument.is_contiguous())
            self.assertTrue(torch.equal(argument, original))
        self.assertEqual(call.cu.dtype, torch.int32)
        self.assertEqual(call.cu.tolist(), [0, 96, 160])
        self.assertEqual((call.max_q, call.max_k), (96, 96))
        self.assertIs(call.is_causal, True)
        self.assertEqual(call.sm_scale, 0.125)
        self.assertTrue(torch.equal(out, torch.ones(160, 2, 128)))
        self.assertEqual(env.padding, [])

    def test_empty_sequences_are_dropped_from_the_bounds(self):
        for host in (None, (0, 96, 96, 160)):
            with self.subTest(cu_seqlens_host=host), environment() as env:
                query, key, value = (torch.randn(160, 2, 128) for _ in range(3))
                attention._sage_forward_varlen(
                    self.impl(), query, key, value, cu_seqlens=torch.tensor([0, 96, 96, 160]),
                    max_seqlen=96, cu_seqlens_host=host)
            self.assertEqual(env.kernel[0].cu.dtype, torch.int32)
            self.assertEqual(env.kernel[0].cu.tolist(), [0, 96, 160])

    def test_packed_trailing_padding_runs_the_live_prefix_and_zeroes_the_tail(self):
        with environment(used=32) as env:
            query, key, value = (torch.randn(128, 2, 128) for _ in range(3))
            out = attention._sage_forward_varlen(
                self.impl(padded=True), query, key, value,
                cu_seqlens=torch.tensor([0, 32, 128], dtype=torch.int32), max_seqlen=32,
                cu_seqlens_host=(0, 32, 128))
        self.assertEqual(env.padding, [{"total_tokens": 128, "max_seqlen": 32, "bounds": (0, 32, 128)}])
        self.assertEqual(env.kernel[0].cu.tolist(), [0, 32, 128])
        # the longer of the live prefix and the padded tail sizes the kernel call
        self.assertEqual((env.kernel[0].max_q, env.kernel[0].max_k), (96, 96))
        self.assertTrue(torch.equal(out[:32], torch.ones(32, 2, 128)))
        self.assertTrue(torch.equal(out[32:], torch.zeros(96, 2, 128)))

    def test_padding_flag_without_padded_bounds_leaves_the_output_untouched(self):
        with environment(used=None) as env:
            query, key, value = (torch.randn(64, 2, 128) for _ in range(3))
            out = attention._sage_forward_varlen(
                self.impl(padded=True), query, key, value,
                cu_seqlens=torch.tensor([0, 64]), max_seqlen=64)
        self.assertEqual(env.padding, [{"total_tokens": 64, "max_seqlen": 64, "bounds": (0, 64)}])
        self.assertEqual(env.kernel[0].max_q, 64)
        self.assertTrue(torch.equal(out, torch.ones(64, 2, 128)))

    def test_tuple_kernel_results_are_unwrapped(self):
        with environment(result="tuple"):
            query, key, value = (torch.randn(8, 2, 128) for _ in range(3))
            out = attention._sage_forward_varlen(
                self.impl(), query, key, value, cu_seqlens=torch.tensor([0, 8]), max_seqlen=8)
        self.assertTrue(torch.equal(out, torch.ones(8, 2, 128)))


class SageBackendSelectionTests(unittest.TestCase):
    SAGE = SimpleNamespace(name="SAGE_ATTN")
    FA = SimpleNamespace(name="FA")

    def select(self, hook, backend, *, hcu=True, wheel="complete", flash=False, dtype=torch.bfloat16):
        cls = object()
        original = Mock(return_value="upstream.choice")
        with environment(wheel=wheel, hcu=hcu), \
                patch.object(importlib.util, "find_spec", return_value=object() if flash else None):
            result = hook(original, cls, backend, 128, dtype)
        return original, cls, result

    def test_hcu_sage_attn_selection_is_replaced_by_the_shared_backend(self):
        for hook in SELECTORS:
            with self.subTest(hook=hook.__name__):
                original, _, result = self.select(hook, self.SAGE)
                self.assertEqual(result, SAGE_BACKEND)
                original.assert_not_called()

    def test_cuda_selector_falls_back_to_the_platform_default_without_the_wheel(self):
        original, cls, result = self.select(
            attention.around_cuda_backend_selection, self.SAGE, wheel="missing")
        original.assert_called_once_with(cls, None, 128, torch.bfloat16)
        self.assertEqual(result, "upstream.choice")

    def test_rocm_selector_falls_back_to_flash_attention_when_the_wheel_is_missing(self):
        original, _, result = self.select(ROCM, self.SAGE, wheel="missing", flash=True)
        original.assert_not_called()
        self.assertEqual(result, FLASH_BACKEND)

    def test_rocm_fallback_keeps_the_float_dtype_gate_of_the_flash_backend(self):
        original, cls, result = self.select(ROCM, self.SAGE, wheel="missing", flash=True, dtype=torch.float32)
        original.assert_called_once_with(cls, None, 128, torch.float32)
        self.assertEqual(result, "upstream.choice")

    def test_other_platforms_and_other_backends_keep_the_upstream_choice(self):
        for hook in SELECTORS:
            for hcu, backend in ((False, self.SAGE), (True, self.FA)):
                with self.subTest(hook=hook.__name__, hcu=hcu, backend=backend.name):
                    original, cls, result = self.select(hook, backend, hcu=hcu, wheel="missing")
                    original.assert_called_once_with(cls, backend, 128, torch.bfloat16)
                    self.assertEqual(result, "upstream.choice")


if __name__ == "__main__":
    unittest.main()
