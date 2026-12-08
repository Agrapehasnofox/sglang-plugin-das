import os
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import torch

from hcu_sglang.compat.aiter import bootstrap_aiter_compat
from hcu_sglang.environ import register_envs
from hcu_sglang.models.qwen import qwen4_ar_hc as fusion

bootstrap_aiter_compat()
register_envs()

from sglang.srt.layers.layer_boundary import layout
from sglang.srt.layers.layer_boundary.ops import keep_output
from sglang.srt.layers.layer_boundary.residual.gated import GatedResidualState
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.plugins.hook_registry import HookRegistry
from sglang.srt import runtime_context


class Layer:
    def __init__(self, session, norm):
        self._hcu_qwen4_ar_hc = session
        self._hc_norms = SimpleNamespace(next_norm=norm, output=None, ffn_input=None)
        weights = SimpleNamespace(weight=torch.empty((4, 8192), dtype=torch.bfloat16))
        self.attn_hyper_connection = SimpleNamespace(block_inject_weight=weights)
        self.mlp_hyper_connection = SimpleNamespace(block_inject_weight=weights, hc_norm=norm)

    def attn_combine(self, *args):
        raise AssertionError("attention combine was already performed")

    def ffn_combine(self, *args):
        raise AssertionError("FFN combine was already performed")

    def ffn_mix(self, raw):
        return raw[:, :2048], (raw, self._hc_norms.ffn_input, None)


class Qwen4ArHcTests(TestCase):
    def setUp(self):
        self.block = torch.empty((128, 2048), dtype=torch.bfloat16)
        self.residual = torch.zeros((128, 8192), dtype=torch.bfloat16)
        self.normed = torch.empty_like(self.residual)
        self.raw = torch.ones_like(self.residual)
        self.normalized = torch.full_like(self.residual, 2)
        self.norm = SimpleNamespace(group_size=2048)
        self.session = Mock()
        self.session.run.return_value = self.raw, self.normalized
        self.layer = Layer(self.session, self.norm)
        self.state = GatedResidualState(
            expand=None, attn_mix=None, ffn_mix=self.layer.ffn_mix,
            attn_combine=self.layer.attn_combine, ffn_combine=self.layer.ffn_combine,
            normed=self.normed,
        )
        self.ops = self.state.residual_ops()
        self.batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)

        tp = SimpleNamespace(ranks=[0, 1])
        parallel_patch = patch.object(runtime_context, "get_parallel", return_value=SimpleNamespace(tp_group=tp))
        layout_patch = patch.object(layout, "_sum_group", return_value=tp)
        capture_patch = patch.object(torch.cuda, "is_current_stream_capturing", return_value=True)
        self.graph_capture = capture_patch.start()
        parallel_patch.start()
        layout_patch.start()
        self.addCleanup(parallel_patch.stop)
        self.addCleanup(layout_patch.stop)
        self.addCleanup(capture_patch.stop)

    def test_exact_bf16_checkpoint_gate(self):
        text = SimpleNamespace(source_model_type="qwen4_moe", hidden_size=2048,
                               num_hidden_layers=40, hc_count=4, hc_lowrank=256, num_experts=256)
        config = SimpleNamespace(dtype=torch.bfloat16, quantization=None,
                                 hf_config=SimpleNamespace(get_text_config=lambda: text))
        self.assertTrue(fusion._is_target_config(config, torch.bfloat16))
        with patch.object(config, "quantization", "compressed-tensors"):
            self.assertFalse(fusion._is_target_config(config, torch.bfloat16))
        with patch.object(config, "dtype", torch.float16):
            self.assertFalse(fusion._is_target_config(config, torch.bfloat16))
        with patch.object(text, "source_model_type", "qwen4_exp"):
            self.assertFalse(fusion._is_target_config(config, torch.bfloat16))
        with patch.object(text, "num_hidden_layers", 1):
            self.assertFalse(fusion._is_target_config(config, torch.bfloat16))
        with patch.object(text, "compression_config", {"quant_method": "slimquant"}, create=True):
            self.assertFalse(fusion._is_target_config(config, torch.bfloat16))

    def test_default_and_opt_out_register_same_runtime_boundary(self):
        previous = os.environ.pop(fusion.ENV, None)
        if previous is not None:
            self.addCleanup(os.environ.__setitem__, fusion.ENV, previous)
        with patch.object(fusion, "is_hcu", return_value=True), patch.object(HookRegistry, "register") as register:
            fusion.register_hooks()
            self.assertEqual(register.call_count, 4)
            register.reset_mock()
            with patch.dict(os.environ, {fusion.ENV: "0"}):
                fusion.register_hooks()
                register.assert_not_called()

    def attn(self, original, **changes):
        kwargs = dict(gathers_residual=False, fusions=(), group=layout.SumGroup.ATTN_TP,
                      read=self.ops.ffn_readout, update=self.ops.attn_update)
        kwargs.update(changes)
        return fusion.around_reduce_update_read(
            original, self.block, self.residual, self.batch, None, **kwargs,
        )

    def test_attn_consumes_normalized_result_through_real_gated_read(self):
        original = Mock()
        output, raw = self.attn(original)
        self.assertIs(raw, self.raw)
        self.assertEqual(output.data_ptr(), raw.data_ptr())
        self.assertIs(self.state.normed, self.normalized)
        self.assertIs(self.layer._hc_norms.ffn_input, self.normalized)
        self.session.run.assert_called_once()
        original.assert_not_called()

    def test_prefill_and_scattered_rows_preserve_original_call(self):
        original = Mock()
        self.batch.forward_mode = ForwardMode.EXTEND
        self.assertIs(self.attn(original), original.return_value)
        self.session.run.assert_not_called()
        self.batch.forward_mode = ForwardMode.TARGET_VERIFY
        self.assertIs(self.attn(original, gathers_residual=True), original.return_value)
        self.assertTrue(original.call_args.kwargs["gathers_residual"])
        self.session.run.assert_not_called()

    def ffn(self, original, *, owes_sum=True):
        steps = SimpleNamespace(
            output=SimpleNamespace(update=self.ops.ffn_update, transform=None, group=layout.SumGroup.TP),
            returns_over_dp=False,
        )
        return fusion.around_complete_now(
            original, object(), self.block, self.residual, forward_batch=self.batch,
            dp_step=None, steps=steps, output_move=keep_output, owes_sum=owes_sum,
        )

    def test_ffn_preserves_raw_output_and_clears_coefficients(self):
        original = Mock()
        raw, residual = self.ffn(original)
        self.assertIs(raw, self.raw)
        self.assertIsNone(residual)
        self.assertIs(self.layer._hc_norms.output, self.normalized)
        self.assertIsNone(self.state.normed)
        self.session.run.assert_called_once()
        original.assert_not_called()

    def test_eager_warmup_preserves_both_original_boundaries(self):
        self.graph_capture.return_value = False
        original = Mock()
        self.assertIs(self.attn(original), original.return_value)
        self.assertIs(self.ffn(original), original.return_value)
        self.session.run.assert_not_called()

    def test_completed_collective_is_never_repeated(self):
        original = Mock()
        self.assertIs(self.ffn(original, owes_sum=False), original.return_value)
        self.session.run.assert_not_called()
        self.assertIs(self.state.normed, self.normed)

    def test_both_route_tables_cover_graph_rows(self):
        from hcu_sglang.kernels.communication.qwen4_hc.gfx936 import routes as gfx936
        from hcu_sglang.kernels.communication.qwen4_hc.gfx938 import routes as gfx938
        for routes in (gfx936, gfx938):
            self.assertEqual(len(routes.ROW_LABELS), 192)
            self.assertEqual(set(routes.ROW_LABELS), set(routes.CANDIDATES))
        self.assertEqual(gfx936.ROW_LABELS[127], "gate8")


if __name__ == "__main__":
    main()
