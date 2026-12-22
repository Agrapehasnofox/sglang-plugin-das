# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from importlib.util import find_spec
from inspect import signature
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

BACKEND = (
    Path(__file__).resolve().parents[2]
    / "hcu_sglang/layers/attention/current_dsa/dsa_topk_backend.py"
)
FAST_TOPK = "sglang.kernels.ops.attention.fast_topk"


class HiSparseTopKTests(unittest.TestCase):
    def setUp(self):
        self.score = torch.zeros((2, 4096), dtype=torch.float32)
        self.lengths = torch.tensor([2048, 3000], dtype=torch.int32)
        self.starts = torch.tensor([7, 13], dtype=torch.int32)
        self.native = Mock(return_value=False)
        self.hisparse = Mock(return_value=False)
        self.v2 = Mock()
        self.kernel = Mock()
        modules = {
            "sglang.srt.environ": NS(
                envs=NS(SGLANG_HCU_GLM53_FP8_DECODE_NATIVE_OPS=NS(get=self.native))
            ),
            "sglang.srt.runtime_context": NS(get_exec=Mock(), get_spec=Mock()),
            "sglang.srt.utils": NS(is_hip=lambda: True),
            "hcu_sglang.utils.detection": NS(is_hcu=lambda: True),
            "hcu_sglang.layers.attention.hisparse": NS(enabled=self.hisparse),
            "sgl_kernel": NS(fast_topk_v2=self.v2),
            "sglang.kernels.jit.utils": NS(
                cache_once=lambda fn: fn,
                is_arch_support_pdl=lambda: False,
                make_cpp_args=Mock(return_value=()),
                load_jit=Mock(return_value=NS(fast_topk=self.kernel)),
            ),
        }
        imports = patch.dict(sys.modules, modules)
        imports.start()
        self.addCleanup(imports.stop)
        package = Path(find_spec("sglang").origin).parent
        source = package / "kernels/ops/attention/fast_topk.py"
        official = run_path(str(source))["fast_topk"]
        self.signature = signature(official)
        self.jit = Mock(wraps=official)
        sys.modules[FAST_TOPK] = NS(fast_topk=self.jit)
        self.backend = run_path(str(BACKEND))["DSATopKBackend"].SGL_KERNEL

    def check_jit(self, starts):
        with patch.object(torch.Tensor, "is_cuda", True):
            result = self.backend.topk_func(
                self.score, self.lengths, 2048, row_starts=starts
            )
        self.v2.assert_not_called()
        self.jit.assert_called_once_with(
            self.score, self.lengths, 2048, row_starts=starts
        )
        args, kwargs = self.jit.call_args
        bound = self.signature.bind(*args, **kwargs)
        self.assertIsNone(self.signature.parameters["row_starts"].default)
        self.assertEqual(
            bound.arguments,
            {
                "score": self.score,
                "lengths": self.lengths,
                "topk": 2048,
                "row_starts": starts,
            },
        )
        # The upstream wrapper materializes a None row_starts default into
        # zeros before reaching the kernel (documented "defaults to zeros").
        self.kernel.assert_called_once()
        kernel_args = self.kernel.call_args.args
        self.assertIs(kernel_args[0], self.score)
        self.assertIs(kernel_args[2], result)
        self.assertIs(kernel_args[3], self.lengths)
        if starts is None:
            self.assertTrue(torch.equal(
                kernel_args[1],
                torch.zeros(self.score.size(0), dtype=torch.int32,
                            device=self.score.device),
            ))
        else:
            self.assertIs(kernel_args[1], starts)
        self.assertIs(result, self.kernel.call_args.args[2])
        self.assertEqual(result.shape, (2, 2048))
        self.assertEqual(result.dtype, torch.int32)

    def test_hisparse_default_starts(self):
        self.hisparse.return_value = True
        self.check_jit(None)

    def test_hisparse_with_starts(self):
        self.hisparse.return_value = True
        self.check_jit(self.starts)

    def test_native_without_hisparse(self):
        self.native.return_value = True
        self.check_jit(self.starts)

    def test_both_disabled_use_v2(self):
        with patch.object(torch.Tensor, "is_cuda", True):
            result = self.backend.topk_func(
                self.score, self.lengths, 2048, row_starts=self.starts
            )
        self.v2.assert_called_once_with(
            self.score, self.lengths, 2048, row_starts=self.starts
        )
        self.assertIs(result, self.v2.return_value)
        self.jit.assert_not_called()

    def test_hisparse_kvcacheio_overlays_use_kdl_gpu(self):
        overlay_dir = (
            Path(__file__).resolve().parents[2]
            / "hcu_sglang/jit_overlay/csrc/kvcacheio"
        )
        for name in ("hisparse.cuh", "hisparse_spec.cuh", "minimax_hisparse.cuh"):
            with self.subTest(name=name):
                text = (overlay_dir / name).read_text(encoding="utf-8")
                self.assertIn("set_options<kDLGPU>()", text)
                self.assertNotIn("kDLCUDA", text)


if __name__ == "__main__":
    unittest.main()
