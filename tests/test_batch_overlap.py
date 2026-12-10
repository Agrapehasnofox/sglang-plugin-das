# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hcu_sglang import batch_overlap


TARGET = "sglang.srt.batch_overlap.single_batch_overlap.compute_overlap_args"
HOST_CHECKER = "sglang.srt.layers.moe.token_dispatcher.base"


def is_cuda():
    return True


class BatchOverlapTests(unittest.TestCase):
    def test_register_hooks_keeps_moe_utils_intact_and_registers_once(self):
        registry = Mock()
        around = object()
        moe_utils = SimpleNamespace(is_cuda=Mock(return_value=True))
        modules = {
            "sglang.srt.plugins.hook_registry": SimpleNamespace(
                HookRegistry=registry, HookType=SimpleNamespace(AROUND=around)
            ),
            "sglang.srt.layers.moe": SimpleNamespace(utils=moe_utils),
        }
        with patch.dict(sys.modules, modules):
            batch_overlap.register_hooks()
        targets = [call.args[0] for call in registry.register.call_args_list]
        self.assertEqual(len(targets), len(set(targets)))
        self.assertIn(TARGET, targets)
        self.assertIn("sglang.srt.layers.moe.utils.initialize_moe_config", targets)
        self.assertTrue(moe_utils.is_cuda())

    def test_initialize_moe_config_scopes_is_cuda_override_to_hcu(self):
        def initialize_moe_config():
            if is_cuda():
                raise ValueError("SBO (single batch overlap) is not supported on SM90 GPUs")
            return "sbo-ok"

        for hcu, should_raise in ((True, False), (False, True)):
            with self.subTest(hcu=hcu):
                with patch.object(batch_overlap, "is_hcu", return_value=hcu):
                    if should_raise:
                        with self.assertRaisesRegex(ValueError, "SBO"):
                            batch_overlap.around_initialize_moe_config(initialize_moe_config)
                    else:
                        self.assertEqual(
                            batch_overlap.around_initialize_moe_config(initialize_moe_config),
                            "sbo-ok",
                        )

    def setUp(self):
        checker = SimpleNamespace(
            format_is_deepep_normal=lambda output: output.format == "deepep_normal"
        )
        host = patch.dict(
            sys.modules, {HOST_CHECKER: SimpleNamespace(DispatchOutputChecker=checker)}
        )
        host.start()
        self.addCleanup(host.stop)
        hcu = patch.object(batch_overlap, "is_hcu", return_value=True)
        hcu.start()
        self.addCleanup(hcu.stop)
        self.original = Mock()
        self.stream = object()

    def test_normal_2d_skips_host_overlap(self):
        for token_count in (0, 8):
            with self.subTest(token_count=token_count):
                output = SimpleNamespace(
                    format="deepep_normal", hidden_states=SimpleNamespace(
                        ndim=2, shape=(token_count, 64)
                    )
                )
                self.assertEqual(
                    batch_overlap.around_compute_overlap_args(
                        self.original, output, self.stream
                    ),
                    (None, None, {}),
                )
        self.original.assert_not_called()

    def test_invalid_normal_dimensions_raise(self):
        for ndim in (1, 3):
            with self.subTest(ndim=ndim):
                output = SimpleNamespace(
                    format="deepep_normal", hidden_states=SimpleNamespace(ndim=ndim)
                )
                with self.assertRaisesRegex(ValueError, "flat token activations"):
                    batch_overlap.around_compute_overlap_args(
                        self.original, output, self.stream
                    )
        self.original.assert_not_called()

    def test_other_formats_delegate_to_host(self):
        for dispatch_format in ("deepep_ll", "standard"):
            with self.subTest(dispatch_format=dispatch_format):
                self.original.reset_mock()
                output = SimpleNamespace(format=dispatch_format)
                self.assertIs(
                    batch_overlap.around_compute_overlap_args(
                        self.original, output, self.stream
                    ),
                    self.original.return_value,
                )
                self.original.assert_called_once_with(output, self.stream)

    def test_non_hcu_delegates_to_host(self):
        output = SimpleNamespace(format="deepep_normal", hidden_states=SimpleNamespace(ndim=3))
        with patch.object(batch_overlap, "is_hcu", return_value=False):
            self.assertIs(
                batch_overlap.around_compute_overlap_args(
                    self.original, output, self.stream
                ),
                self.original.return_value,
            )
        self.original.assert_called_once_with(output, self.stream)
