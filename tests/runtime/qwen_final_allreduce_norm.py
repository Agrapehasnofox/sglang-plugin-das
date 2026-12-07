import os
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import torch

from hcu_sglang.compat.aiter import bootstrap_aiter_compat
from hcu_sglang.environ import register_envs
from hcu_sglang.models.qwen import final_allreduce_norm as fusion

bootstrap_aiter_compat()
register_envs()

from sglang.srt.layers.layer_boundary.contracts import BatchVariant
from sglang.srt.layers.layer_boundary.layout import SumGroup
from sglang.srt.layers.layer_boundary.ops import keep_output
from sglang.srt.layers.layer_boundary.output import UnreducedOutput
from sglang.srt.layers.layer_boundary.residual import batch
from sglang.srt.layers.layer_boundary.residual.add_norm import PLAIN_ADD
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.plugins.hook_registry import HookRegistry


class QwenTerminalAllReduceNormTests(TestCase):
    def setUp(self):
        self.value = torch.empty((4, 5120), dtype=torch.bfloat16)
        self.residual = torch.empty_like(self.value)
        self.normalized = torch.empty_like(self.value)
        self.updated = torch.empty_like(self.value)
        self.group = Mock()
        self.comm = Mock()
        self.norm = SimpleNamespace(
            weight=torch.empty(5120, dtype=torch.bfloat16),
            variance_epsilon=1e-6,
            _hcu_tp2_terminal=(self.comm, self.group),
        )
        self.forward = SimpleNamespace(
            residual_stream=ResidualStream(self.residual), forward_mode=ForwardMode.TARGET_VERIFY
        )

    def test_unified_switch_blocks_an_explicit_aiter_selection(self):
        with (
            patch("hcu_sglang.utils.detection.is_hcu", return_value=True),
            patch.object(HookRegistry, "register") as register,
            patch.dict(os.environ, {
                "SGLANG_HCU_QWEN38_TP2_AR_NORM_BACKEND": "aiter",
                "SGLANG_HCU_QWEN38_TP2_GLUON_AR_RMS_QUANT": "0",
            }),
        ):
            fusion.register()
            register.assert_not_called()

    def test_terminal_exit_handoff_and_norm_consumption(self):
        producer = SimpleNamespace(
            plan=SimpleNamespace(
                terminal=True,
                fusions=SimpleNamespace(terminal_norm=self.norm),
                variant_for=lambda _: BatchVariant.ORDINARY,
            )
        )
        steps = SimpleNamespace(
            output=SimpleNamespace(
                group=SumGroup.TP, transform=None, always_partial=False, update=PLAIN_ADD
            ),
            output_move=keep_output,
            exit=SimpleNamespace(sum_in_reduce_scatter=False, sum_left_to_next_input=None),
            writes_at_handoff=False,
            returns_over_dp=False,
        )
        original_exit = Mock()
        decision = fusion.around_exit_decide(original_exit, producer, self.forward, steps)
        contribution, carried = decision.complete(self.value, self.residual)
        self.assertIs(carried, self.residual)
        self.assertIs(contribution.group, self.group)
        self.assertFalse(decision.defer_moe_finalize)
        original_exit.assert_not_called()
        output = self.forward.residual_stream.record(contribution, PLAIN_ADD)
        self.comm.try_forward.return_value = (self.normalized, self.updated)
        capture = Mock()
        result = fusion.around_final_norm(batch.final_norm, output, self.forward, self.norm, capture)
        self.assertIs(result, self.normalized)
        capture.assert_called_once_with(self.updated)
        self.comm.try_forward.assert_called_once_with(
            self.value, self.residual, self.norm.weight, 1e-6, quantize=False
        )
        self.group.all_reduce.assert_not_called()
        self.assertIsNone(self.forward.residual_stream)

    def test_terminal_kernel_rejection_completes_original_sum(self):
        output = self.forward.residual_stream.record(
            UnreducedOutput(self.value, group=self.group), PLAIN_ADD
        )
        norm = Mock(return_value=(self.normalized, self.updated))
        norm.weight = self.norm.weight
        norm.variance_epsilon = self.norm.variance_epsilon
        norm._hcu_tp2_terminal = self.norm._hcu_tp2_terminal
        self.group.all_reduce.return_value = self.value
        self.comm.try_forward.return_value = None
        result = fusion.around_final_norm(batch.final_norm, output, self.forward, norm)
        self.group.all_reduce.assert_called_once_with(self.value)
        norm.assert_called_once_with(self.value, self.residual)
        self.assertIs(result, self.normalized)
        self.assertIsNone(self.forward.residual_stream)

    def test_aiter_terminal_uses_raw_gemma_weight_and_falls_back(self):
        aiter = Mock(device=self.value.device)
        aiter.should_custom_ar_bytes.return_value = True
        aiter.fused_ar_rms.return_value = (self.normalized, self.updated)
        self.norm._hcu_tp2_terminal_aiter = aiter
        output = self.forward.residual_stream.record(
            UnreducedOutput(self.value, group=self.group), PLAIN_ADD
        )
        result = fusion.around_final_norm(batch.final_norm, output, self.forward, self.norm)
        self.assertIs(result, self.normalized)
        aiter.fused_ar_rms.assert_called_once_with(
            self.value,
            self.residual,
            w=self.norm.weight,
            eps=1e-6,
            registered=False,
            use_1stage=True,
            gemma_norm=True,
        )
        self.comm.try_forward.assert_not_called()
        aiter.fused_ar_rms.reset_mock()
        aiter.should_custom_ar_bytes.return_value = False
        self.assertIsNone(fusion._try_aiter_norm(aiter, self.value, self.residual, self.norm))
        aiter.fused_ar_rms.assert_not_called()


if __name__ == "__main__":
    main()
