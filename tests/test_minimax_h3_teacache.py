# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.multimodal_gen import minimax_h3, minimax_h3_teacache as tea
from sglang.multimodal_gen.configs.sample.minimax_h3 import (
    FastH3SamplingParams,
    MiniMaxH3SamplingParams,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.constants import (
    MINIMAX_H3_SIGMAS_EXTRA_KEY,
)


class MiniMaxH3TeaCacheTests(unittest.TestCase):
    def make_state(self, threshold=0.1):
        params, coefficients = tea._resolve_params(
            {"teacache_thresh": threshold, "start_skipping": 1}
        )
        state = tea._RequestState(None, params, coefficients, 5, 0)
        state.set_target_rows(torch.tensor([3, 4]), torch.tensor([1]))
        return state

    def test_sparge_teacache_backend_gate(self):
        from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
        from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

        model = SimpleNamespace(
            final_layer=SimpleNamespace(),
            _resolved_attention_backend=AttentionBackendEnum.SPARGE_ATTN,
        )
        state = self.make_state()
        state.batch = SimpleNamespace()
        original = Mock(return_value=False)
        token = tea._REQUEST.set(state)
        self.addCleanup(tea._REQUEST.reset, token)
        with set_forward_context(2, None, forward_batch=state.batch):
            for world_size in (1, 8):
                self.assertTrue(tea.around_spectrum_requested(original, model, sp_ws=world_size))
                self.assertEqual(state.step, 2)
            model._resolved_attention_backend = SimpleNamespace(name="UNKNOWN")
            with self.assertRaisesRegex(ValueError, "UNKNOWN"):
                tea.around_spectrum_requested(original, model, sp_ws=1)
        original.assert_not_called()

    def test_snapshot_survives_inplace_block_and_excludes_reference_rows(self):
        state = self.make_state()
        hidden = torch.arange(10, dtype=torch.bfloat16).reshape(5, 2)
        before = hidden.clone()
        probe = torch.ones(3, 2)
        self.assertTrue(state.begin_step(hidden, probe))
        hidden.add_(4)
        state.record(hidden)
        self.assertIsNone(state.snapshot)

        state.step = 1
        current = before + 1
        expected = current.clone()
        expected[[1, 3, 4]] += 4
        self.assertFalse(state.begin_step(current, probe))
        torch.testing.assert_close(state.restore(current), expected)

    def test_audio_change_refreshes_cache(self):
        state = self.make_state()
        hidden = torch.zeros(5, 2)
        initial = torch.ones(3, 2)
        self.assertTrue(state.begin_step(hidden, initial))
        state.record(hidden)
        state.step = 1
        audio_changed = initial.clone()
        audio_changed[-1] *= 1.2
        self.assertTrue(state.begin_step(hidden, audio_changed))
        self.assertEqual(state.completed_steps, [0, 1])

    def test_forced_step_restarts_accumulator_and_final_step_computes(self):
        state = self.make_state()
        hidden = torch.zeros(5, 2)
        probe = torch.ones(3, 2)
        self.assertTrue(state.begin_step(hidden, probe))
        state.record(hidden)
        state.step = 1
        self.assertFalse(state.begin_step(hidden, probe * 1.05))
        self.assertGreater(state.accumulated_rel_l1_distance, 0.0)

        state.step = 2
        self.assertTrue(state.begin_step(hidden, probe * 1.05, force=True))
        self.assertEqual(state.accumulated_rel_l1_distance, 0.0)
        state.record(hidden)
        state.step = 4
        self.assertTrue(state.begin_step(hidden, probe * 1.05))

    def test_nonfinite_probe_forces_a_refresh(self):
        state = self.make_state()
        hidden = torch.zeros(5, 2)
        probe = torch.ones(3, 2)
        self.assertTrue(state.begin_step(hidden, probe))
        state.record(hidden)
        state.step = 1
        probe[0, 0] = float("nan")
        self.assertTrue(state.begin_step(hidden, probe))

    def test_sp_selects_global_probes_and_restores_only_local_targets(self):
        state = self.make_state()
        video = torch.arange(0, 128, 2)
        audio = torch.arange(80, 84)
        state.set_target_rows(video, audio, slice(32, 48))
        global_samples = video[torch.linspace(0, 63, 32, dtype=torch.long)]
        expected = global_samples[(global_samples >= 32) & (global_samples < 48)] - 32
        torch.testing.assert_close(state.probe_rows, expected)
        self.assertEqual(state.global_probe_counts, (32, 4))
        self.assertEqual(state.video_probe_count, expected.numel())

        hidden = torch.zeros(16, 2)
        self.assertTrue(state.begin_step(hidden, torch.ones(expected.numel(), 2)))
        state.record(hidden + 3)
        restored = hidden.clone()
        restored[::2] += 3
        torch.testing.assert_close(state.restore(hidden), restored)

    def test_sp_empty_shard_participates_in_global_audio_and_video_decision(self):
        state = self.make_state()
        state.sp_group = Mock()
        state.set_target_rows(torch.tensor([0, 1, 2, 3]), torch.tensor([4, 5]), slice(6, 8))
        hidden = torch.zeros(2, 2)
        probe = torch.empty(0, 2)
        self.assertTrue(state.begin_step(hidden, probe))
        state.record(hidden)
        torch.testing.assert_close(state.restore(hidden), hidden)

        state.step = 1
        state.sp_group.all_reduce.return_value = torch.tensor([0.4, 0.0, 8.0, 4.0])
        self.assertFalse(state.begin_step(hidden, probe))
        torch.testing.assert_close(
            state.sp_group.all_reduce.call_args.args[0], torch.zeros(4)
        )

        state.step = 2
        state.sp_group.all_reduce.return_value = torch.tensor([0.0, 0.24, 8.0, 4.0])
        self.assertTrue(state.begin_step(hidden, probe))
        self.assertEqual(state.skipped_steps, [1])

    def test_tp_uses_the_same_distance_when_local_probe_would_skip(self):
        state = self.make_state()
        state.tp_group = Mock()
        state.tp_group.broadcast.return_value = torch.tensor(0.2)
        hidden = torch.zeros(5, 2)
        probe = torch.ones(3, 2)
        self.assertTrue(state.begin_step(hidden, probe))
        state.record(hidden)

        state.step = 1
        self.assertTrue(state.begin_step(hidden, probe))
        torch.testing.assert_close(state.tp_group.broadcast.call_args.args[0], torch.tensor(0.0))

    def test_original_sampling_validation_and_opt_in(self):
        original_validate = MiniMaxH3SamplingParams._validate
        def validate(params):
            return tea.around_validate(original_validate, params)

        validation = patch.object(MiniMaxH3SamplingParams, "_validate", validate)
        validation.start()
        self.addCleanup(validation.stop)

        self.assertFalse(MiniMaxH3SamplingParams(prompt="cat").enable_teacache)
        params = MiniMaxH3SamplingParams(prompt="cat", enable_teacache=True)
        self.assertTrue(params.enable_teacache)
        self.assertIs(params.enable_cache_dit, False)
        with self.assertRaisesRegex(ValueError, "base MiniMax H3"):
            FastH3SamplingParams(prompt="cat", enable_teacache=True)
        for field in ("enable_spectrum", "enable_cache_dit"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "disabled"):
                MiniMaxH3SamplingParams(prompt="cat", enable_teacache=True, **{field: True})
        with self.assertRaisesRegex(ValueError, "flow_shift"):
            MiniMaxH3SamplingParams(prompt="cat", enable_teacache=True, flow_shift=-1)
        with self.assertRaisesRegex(ValueError, "threshold"):
            MiniMaxH3SamplingParams(
                prompt="cat", enable_teacache=True, teacache_params={"teacache_thresh": -1}
            )

    def test_video_api_forwards_additional_params_through_h3_contract(self):
        from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
            VideoGenerationsRequest,
        )
        from sglang.multimodal_gen.runtime.entrypoints.openai.utils import request_model_kwargs

        request = VideoGenerationsRequest(
            prompt="cat", enable_teacache=True, teacache_params={"teacache_thresh": 0.05}
        )
        fields = MiniMaxH3SamplingParams.video_request_extra_fields()
        patched_fields = minimax_h3.after_video_request_extra_fields(fields, MiniMaxH3SamplingParams)
        with patch.object(MiniMaxH3SamplingParams, "video_request_extra_fields", return_value=patched_fields):
            extra = request_model_kwargs(request, MiniMaxH3SamplingParams, "video")
        self.assertTrue(request.enable_teacache)
        self.assertEqual(extra["teacache_params"], {"teacache_thresh": 0.05})
        params, coefficients = tea._resolve_params(extra["teacache_params"])
        self.assertEqual(params.teacache_thresh, 0.05)
        self.assertEqual(params.get_skip_step_range(49), (5, 48))
        self.assertEqual(coefficients, [1.0, 0.0])

    def test_request_scope_clears_state_on_failure_and_next_request(self):
        server = SimpleNamespace(
            num_gpus=1,
            enable_breakable_cuda_graph=False,
            enable_torch_compile=False,
            dit_layerwise_offload=False,
            use_fsdp_inference=False,
            minimax_h3_adaln_online=False,
            minimax_h3_adaln_cache_path=None,
            attention_backend_config={"dense_steps": 1},
        )
        batch = SimpleNamespace(
            request_id="test",
            enable_teacache=True,
            teacache_params=None,
            extra={MINIMAX_H3_SIGMAS_EXTRA_KEY: {"video": [1.0, 0.5, 0]}},
        )
        with self.assertRaisesRegex(RuntimeError, "request failed"):
            with tea.request_scope(batch, server):
                failed_state = tea._REQUEST.get()
                failed_state.residual = torch.ones(1)
                raise RuntimeError("request failed")
        self.assertIsNone(tea._REQUEST.get())
        with tea.request_scope(batch, server):
            state = tea._REQUEST.get()
            self.assertIsNot(state, failed_state)
            self.assertIsNone(state.residual)
            self.assertEqual(state.params.teacache_thresh, 0.10)
            self.assertEqual(state.params.get_skip_step_range(49), (5, 48))
            self.assertEqual(state.coefficients, [1.0, 0.0])
        batch.teacache_params = {"teacache_thresh": 0}
        with tea.request_scope(batch, server):
            self.assertIsNone(tea._REQUEST.get())


    def test_layerwise_probe_waits_for_block_zero_before_reading_weights(self):
        server = SimpleNamespace(
            num_gpus=1,
            enable_breakable_cuda_graph=False,
            enable_torch_compile=False,
            dit_layerwise_offload=True,
            use_fsdp_inference=False,
            minimax_h3_adaln_online=False,
            minimax_h3_adaln_cache_path=None,
            attention_backend_config={},
        )
        batch = SimpleNamespace(
            request_id="layerwise",
            enable_teacache=True,
            teacache_params=None,
            extra={MINIMAX_H3_SIGMAS_EXTRA_KEY: {"video": [1.0, 0.5, 0]}},
        )
        event = object()
        manager = Mock(enabled=True, layers_attr_str="blocks", _prefetch_events={0: event})
        refiner = Mock(enabled=True, layers_attr_str="token_refiner.blocks")
        device_module = Mock()

        def read_adaln(_):
            manager.prefetch_layer.assert_called_once_with(0, non_blocking=False)
            device_module.current_stream.return_value.wait_event.assert_called_once_with(event)
            return torch.zeros(1, 2), torch.ones(1, 2)

        model = SimpleNamespace(
            layerwise_offload_managers=[refiner, manager],
            blocks=[SimpleNamespace(adaln_proj=read_adaln, norm1=None)],
            adaln_t_table=None,
            _resolved_attention_backend=SimpleNamespace(name="FA"),
        )
        original = Mock()
        with (
            tea.request_scope(batch, server),
            patch.object(torch, "get_device_module", return_value=device_module),
            patch(
                "sglang.multimodal_gen.runtime.models.dits.minimax_h3._modulate_rmsnorm_scale_shift",
                side_effect=lambda hidden, *args, **kwargs: hidden,
            ),
        ):
            state = tea._REQUEST.get()
            state.set_target_rows(torch.tensor([0]), torch.tensor([1]))
            state.combined_indices = torch.zeros(2, dtype=torch.long)
            state.embed = torch.ones(2, 2), torch.ones(1, 2)
            self.assertTrue(tea.around_begin_step(original, model))
            self.assertEqual(state.completed_steps, [0])
        refiner.prefetch_layer.assert_not_called()
        original.assert_not_called()

        server.num_gpus = 2
        with (
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state.get_sp_world_size",
                return_value=1,
            ),
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state.get_tp_world_size",
                return_value=1,
            ),
        ):
            with tea.request_scope(batch, server):
                state = tea._REQUEST.get()
                self.assertIsNotNone(state)
                self.assertIsNone(state.sp_group)
                self.assertIsNone(state.tp_group)
        server.dit_layerwise_offload = False
        server.is_dit_layerwise_offload_selected = True
        with (
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state.get_sp_world_size",
                return_value=1,
            ),
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state.get_tp_world_size",
                return_value=1,
            ),
        ):
            with tea.request_scope(batch, server):
                self.assertIsNotNone(tea._REQUEST.get())

    def test_distributed_layerwise_probe_prefetches_block_zero_on_each_rank(self):
        server = SimpleNamespace(
            num_gpus=4,
            enable_breakable_cuda_graph=False,
            enable_torch_compile=False,
            dit_layerwise_offload=True,
            is_dit_layerwise_offload_selected=True,
            use_fsdp_inference=False,
            minimax_h3_adaln_online=False,
            minimax_h3_adaln_cache_path=None,
            attention_backend_config={},
        )
        batch = SimpleNamespace(
            request_id="dist-layerwise",
            enable_teacache=True,
            teacache_params=None,
            extra={MINIMAX_H3_SIGMAS_EXTRA_KEY: {"video": [1.0, 0.5, 0]}},
        )
        sp_group = Mock()
        event = object()
        manager = Mock(enabled=True, layers_attr_str="blocks", _prefetch_events={0: event})
        device_module = Mock()
        model = SimpleNamespace(
            layerwise_offload_managers=[manager],
            blocks=[
                SimpleNamespace(
                    adaln_proj=lambda _: (torch.zeros(1, 2), torch.ones(1, 2)),
                    norm1=None,
                )
            ],
            adaln_t_table=None,
            _resolved_attention_backend=SimpleNamespace(name="FA"),
        )
        with (
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state.get_sp_world_size",
                return_value=4,
            ),
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state.get_sp_group",
                return_value=sp_group,
            ),
            patch(
                "sglang.multimodal_gen.runtime.distributed.parallel_state.get_tp_world_size",
                return_value=1,
            ),
            tea.request_scope(batch, server),
            patch.object(torch, "get_device_module", return_value=device_module),
            patch(
                "sglang.multimodal_gen.runtime.models.dits.minimax_h3._modulate_rmsnorm_scale_shift",
                side_effect=lambda hidden, *args, **kwargs: hidden,
            ),
        ):
            state = tea._REQUEST.get()
            self.assertIs(state.sp_group, sp_group)
            self.assertIsNone(state.tp_group)
            state.set_target_rows(
                torch.tensor([0, 1, 2, 3]), torch.tensor([4, 5]), slice(6, 8)
            )
            state.combined_indices = torch.zeros(0, dtype=torch.long)
            state.embed = torch.ones(0, 2), torch.ones(1, 2)
            self.assertTrue(tea.around_begin_step(Mock(), model))
            manager.prefetch_layer.assert_called_once_with(0, non_blocking=False)
            device_module.current_stream.return_value.wait_event.assert_called_once_with(event)
            self.assertEqual(state.completed_steps, [0])


if __name__ == "__main__":
    unittest.main()
