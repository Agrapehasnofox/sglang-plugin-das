# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""SGLang 1.0 removed PD multiplexing: ServerArgs has no ``enable_pdmux`` and the runner no longer copies it.
The GLM FP8 HiSparse MTP validation and the DSA DCP decode hook of this plugin read both; on a host without them
the reads must fall to "off" while the checks keep their verdicts on a host that still has them. No card, no
adapter and no SGLang needed: the imported SGLang modules are stubbed.
"""

from __future__ import annotations

import importlib
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

RESULT = object()


class DeepseekSparseAttnBackend:
    def __init__(self, dcp_enabled):
        self.dcp_enabled = dcp_enabled


class EagleDraftInput:
    pass


def sglang_modules(**entries):
    """Stub modules for the ``sglang.srt…`` names given as ``entries``, parents included."""
    modules = {"sglang": ModuleType("sglang"), "sglang.srt": ModuleType("sglang.srt")}
    for name, module in entries.items():
        parent = "sglang.srt"
        for part in name[len("sglang.srt"):].strip(".").split(".")[:-1]:
            parent = parent + "." + part
            modules.setdefault(parent, ModuleType(parent))
        modules[name] = module
    return modules


class GlmFp8HisparseMtpValidation(unittest.TestCase):
    def view(self, **overrides):
        # a launch the validation accepts, as SGLang 1.0 states it: no enable_pdmux
        names = dict(
            disaggregation_mode="null", page_size=64, speculative_algorithm="EAGLE",
            speculative_num_draft_tokens=4, enable_multi_layer_eagle=False, speculative_eagle_topk=1,
            speculative_adaptive=False, speculative_num_steps=3, pp_size=1, dcp_size=1,
            enable_two_batch_overlap=False,
        )
        return SimpleNamespace(**(names | overrides))

    def validate(self, view):
        hisparse = importlib.import_module("hcu_sglang.layers.attention.hisparse")
        base = ModuleType("sglang.srt.arg_groups.model_override_base")
        base.resolving_view = lambda server_args: server_args
        with patch.dict(sys.modules, sglang_modules(**{"sglang.srt.arg_groups.model_override_base": base})):
            with patch.object(hisparse, "enabled", return_value=True):
                return hisparse.around_validate_feature_combos(lambda server_args: RESULT, view)

    def test_the_validation_passes_on_a_host_without_pdmux(self):
        view = self.view()
        self.assertNotIn("enable_pdmux", vars(view))
        self.assertIs(self.validate(view), RESULT)

    def test_pdmux_of_an_older_host_is_still_refused(self):
        with self.assertRaisesRegex(ValueError, "one verify transaction"):
            self.validate(self.view(enable_pdmux=True))

    def test_overlap_is_still_refused(self):
        with self.assertRaisesRegex(ValueError, "one verify transaction"):
            self.validate(self.view(enable_two_batch_overlap=True))


class DsaDcpDecodeHook(unittest.TestCase):
    def modules(self, backend, *, forward_context=True, capture=False):
        forward = ModuleType("sglang.srt.model_executor.forward_context")
        forward.get_attn_backend = lambda: backend
        forward.has_forward_context = lambda: forward_context
        capture_mode = ModuleType("sglang.srt.model_executor.runner_utils.capture_mode")
        capture_mode.get_is_capture_mode = lambda: capture
        eagle = ModuleType("sglang.srt.speculative.eagle_info")
        eagle.EagleDraftInput = EagleDraftInput
        modules = sglang_modules(**{
            "sglang.srt.model_executor.forward_context": forward,
            "sglang.srt.model_executor.runner_utils.capture_mode": capture_mode,
            "sglang.srt.speculative.eagle_info": eagle,
        })
        # the real backend module pulls in the whole stack: the hook only needs the class it checks against
        backend_module = ModuleType("hcu_sglang.layers.attention.current_dsa.backend")
        backend_module.DeepseekSparseAttnBackend = DeepseekSparseAttnBackend
        modules["hcu_sglang.layers.attention.current_dsa.backend"] = backend_module
        return modules

    def test_the_active_backend_is_found_on_a_runner_without_pdmux(self):
        # SGLang 1.0 runner: no enable_pdmux attribute any more (0.5.22 copied it in its base runner)
        from hcu_sglang.layers.attention.current_dsa import dcp

        active = DeepseekSparseAttnBackend(dcp_enabled=True)
        with patch.dict(sys.modules, self.modules(active)):
            self.assertIs(dcp._active_dcp_backend(SimpleNamespace()), active)
            # an older host that still carries the switch: off keeps the backend active, on makes it inactive
            self.assertIs(dcp._active_dcp_backend(SimpleNamespace(enable_pdmux=False)), active)
            self.assertIsNone(dcp._active_dcp_backend(SimpleNamespace(enable_pdmux=True)))

    def test_no_context_or_capture_mode_leaves_the_backend_inactive(self):
        from hcu_sglang.layers.attention.current_dsa import dcp

        active = DeepseekSparseAttnBackend(dcp_enabled=True)
        with patch.dict(sys.modules, self.modules(active, forward_context=False)):
            self.assertIsNone(dcp._active_dcp_backend(SimpleNamespace()))
        with patch.dict(sys.modules, self.modules(active, capture=True)):
            self.assertIsNone(dcp._active_dcp_backend(SimpleNamespace()))

    def test_eager_decode_runs_to_its_end_on_a_runner_without_pdmux(self):
        # the hook wraps EagerRunner._execute_decode of every launch; with the metadata planned it asked for the
        # active DCP backend, which read the missing attribute
        from hcu_sglang.layers.attention.current_dsa import dcp

        active = DeepseekSparseAttnBackend(dcp_enabled=True)
        runner, batch = SimpleNamespace(), SimpleNamespace(
            forward_metadata_ready=True, spec_info=EagleDraftInput()
        )
        original = Mock(return_value="decoded")
        with patch.dict(sys.modules, self.modules(active)):
            self.assertEqual(dcp.around_eager_decode(original, runner, batch), "decoded")
        original.assert_called_once_with(runner, batch, None)
        self.assertTrue(batch.forward_metadata_replan_equivalent)

    def test_eager_decode_is_untouched_without_the_context(self):
        from hcu_sglang.layers.attention.current_dsa import dcp

        active = DeepseekSparseAttnBackend(dcp_enabled=True)
        batch = SimpleNamespace(forward_metadata_ready=True, spec_info=EagleDraftInput())
        original = Mock(return_value="decoded")
        with patch.dict(sys.modules, self.modules(active, forward_context=False)):
            self.assertEqual(dcp.around_eager_decode(original, SimpleNamespace(), batch), "decoded")
        self.assertFalse(getattr(batch, "forward_metadata_replan_equivalent", False))


if __name__ == "__main__":
    unittest.main()
