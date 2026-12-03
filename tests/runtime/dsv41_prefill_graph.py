# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.compat.aiter import bootstrap_aiter_compat
from hcu_sglang.environ import register_envs

bootstrap_aiter_compat()
register_envs()

from hcu_sglang.layers.moe import deepep_current as D
from hcu_sglang.layers.moe import dsv41_prefill_graph as G


class UnifiedPrefillGraphTests(unittest.TestCase):
    def test_installed_loader_reaches_registered_arena_reservation(self):
        from hcu_sglang.models.deepseek.deepseek_v4.hooks import causal_lm
        from sglang.srt.model_executor.model_runner_components.load_model_utils import (
            maybe_precompile_model_kernels_after_loading,
        )
        from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
        from sglang.srt.plugins.hook_registry import HookRegistry

        model = object.__new__(DeepseekV4ForCausalLM)
        events = []
        with (
            patch.object(causal_lm, "is_hcu", return_value=True),
            patch.object(causal_lm, "get_bool_env_var", return_value=True),
            patch.object(G, "reserve_for_model", side_effect=lambda value: events.append(("arena", id(value)))),
            patch.object(DeepseekV4ForCausalLM, "precompile_kernels_after_loading",
                         lambda value: events.append(("base", id(value)))),
        ):
            HookRegistry.reset()
            try:
                causal_lm.register_hooks()
                HookRegistry.apply_hooks()
                maybe_precompile_model_kernels_after_loading(model, "cpu")
            finally:
                HookRegistry.reset()
        self.assertEqual(events, [("base", id(model)), ("arena", id(model))])

    def test_model_layer_boundary_and_shape_fallback(self):
        inner = NS(_dsv41_prefill_graphs=True)
        module = NS(
            experts=NS(dispatcher=NS(_inners=[inner])),
            gate=NS(e_score_correction_bias_vl=None),
            is_hash=False,
        )
        cp = NS(ranks=list(range(8)))
        parallel = NS(attn_cp_size=8, moe_ep_size=8, tp_group=cp,
                      attn_cp_group=cp, moe_ep_group=cp)
        batch = NS(batch_size=1, extend_seq_lens_cpu=[32768],
                   forward_mode=NS(is_context_parallel_extend=lambda: True),
                   moe_num_token_non_padded=lambda: None)
        x = NS(is_cuda=True, dtype=torch.bfloat16, device=NS(index=0),
               is_contiguous=lambda: True)
        with ExitStack() as stack:
            stack.enter_context(patch.object(G, "get_parallel", return_value=parallel))
            stack.enter_context(patch.object(G, "get_exec", return_value=NS(moe=NS(enable_eplb=False))))
            recorder_type = type("Noop", (), {})
            stack.enter_context(patch.object(G, "_ExpertDistributionRecorderNoop", recorder_type))
            stack.enter_context(patch.object(G, "get_global_expert_distribution_recorder",
                                             return_value=recorder_type()))
            stack.enter_context(patch.object(G, "is_capturing", return_value=False))
            stack.enter_context(patch.object(torch.cuda, "is_current_stream_capturing", return_value=False))
            stack.enter_context(patch.dict(G._arenas, {0: NS()}))
            stack.enter_context(patch.object(G, "_normal_forward", return_value="normal"))
            stack.enter_context(patch.object(G, "_tail_forward", return_value="ll"))
            for layer in range(40):
                module.layer_id = layer
                x.shape = (4096 if layer < 21 else 16, 5120)
                self.assertEqual(G.maybe_forward(module, x, batch), "normal" if layer < 21 else "ll")
                x.shape = (17, 5120)
                self.assertIsNone(G.maybe_forward(module, x, batch))
            module.layer_id = 21
            x.shape = (16, 5120)
            batch.batch_size = 2
            self.assertIsNone(G.maybe_forward(module, x, batch))
            batch.batch_size = 1
            module._dsv41_graph_active = True
            self.assertIsNone(G.maybe_forward(module, x, NS()))
            module._dsv41_graph_active = False
            parallel.moe_ep_group = NS(ranks=list(range(1, 9)))
            self.assertIsNone(G.maybe_forward(module, x, batch))

    def test_tail_restores_dispatcher_on_failure(self):
        low = NS(num_max_dispatch_tokens_per_rank=32, _get_buffer=Mock())
        normal = object()
        dispatcher = object.__new__(D.DeepEPDispatcher)
        dispatcher._dsv41_prefill_graphs = True
        dispatcher._normal_dispatcher, dispatcher._low_latency_dispatcher = normal, low
        module = NS(experts=NS())
        self.assertIs(dispatcher._get_impl(), normal)
        with self.assertRaisesRegex(ValueError, "capture"):
            with G._tail_context(module, dispatcher):
                self.assertIs(dispatcher._get_impl(), low)
                self.assertEqual(low.num_max_dispatch_tokens_per_rank, 16)
                self.assertTrue(module.experts._dsv41_tail_graph)
                raise ValueError("capture")
        self.assertIs(dispatcher._get_impl(), normal)
        self.assertEqual(low.num_max_dispatch_tokens_per_rank, 32)
        self.assertFalse(module._dsv41_graph_active)
        self.assertFalse(module.experts._dsv41_tail_graph)
        low._get_buffer.assert_called_once()

    def test_constructor_scope_allocates_both_dispatchers(self):
        with (
            patch.object(D, "_is_hcu", True),
            patch.object(D, "should_use_aiter_runner", return_value=False),
            patch.object(D, "_DeepEPDispatcherImplNormal"),
            patch.object(D, "_DeepEPDispatcherImplLowLatency"),
        ):
            kwargs = dict(
                group=NS(), router_topk=6, num_experts=384,
                num_local_experts=48, hidden_size=5120, deepep_mode=D.DeepEPMode.NORMAL,
            )
            with D.dsv41_prefill_dispatchers():
                graph = D.DeepEPDispatcher(**kwargs)
                wrong_width = D.DeepEPDispatcher(**{**kwargs, "hidden_size": 2048})
            plain = D.DeepEPDispatcher(**kwargs)
        self.assertIs(graph.deepep_mode, D.DeepEPMode.AUTO)
        self.assertTrue(hasattr(graph, "_low_latency_dispatcher"))
        self.assertIs(wrong_width.deepep_mode, D.DeepEPMode.NORMAL)
        self.assertIs(plain.deepep_mode, D.DeepEPMode.NORMAL)
        self.assertFalse(hasattr(plain, "_low_latency_dispatcher"))

    def test_fixed_dispatch_rejects_host_counts(self):
        arena = object.__new__(G._NormalArena)
        arena.a, arena.oi, arena.scale, arena.mi = (object() for _ in range(4))
        buffer = Mock()
        buffer.get_dispatch_layout.return_value = (None, None, None, None, None)
        buffer.dispatch_scatter.return_value = (1, 2, 3, [], 4, 5)
        normal = NS(_get_buffer=lambda: buffer, async_finish=True)
        x = (torch.empty((4096, 5120), dtype=torch.int8, device="meta"),
             torch.empty((4096, 1), dtype=torch.float32, device="meta"))
        ids = torch.empty((4096, 6), dtype=torch.int64, device="meta")
        with patch.object(D.DeepEPConfig, "get_instance", return_value=NS(normal_dispatch_config=None)):
            self.assertEqual(arena.dispatch(normal, x, ids, None, None), (1, 2, 3, [], 5))
            self.assertEqual(normal.handle, 4)
            args = buffer.dispatch_scatter.call_args.kwargs
            self.assertEqual((args["expert_alignment"], args["num_worst_tokens"]), (64, 32768))
            buffer.dispatch_scatter.return_value = (1, 2, 3, [64], 4, 5)
            with self.assertRaisesRegex(RuntimeError, "host expert counts"):
                arena.dispatch(normal, x, ids, None, None)


@unittest.skipUnless(torch.cuda.is_available(), "requires a device for workspace views and stream events")
class PrefillWorkspaceTests(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda", 0)
        self.arena = NS(
            a=torch.empty((256, G.H), dtype=torch.int8, device=self.device),
            scale=torch.empty((256, 1), device=self.device),
            down=torch.empty((256, G.H), dtype=torch.bfloat16, device=self.device),
            active=False, stream=None, event=torch.cuda.Event(),
        )
        self.arena.gate = self.arena.down.view(-1)[:256 * 2 * G.I].view(256, 2 * G.I)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(G._arenas, {0: self.arena}, clear=True))
        stack.enter_context(patch.object(G, "is_capturing", return_value=False))

    def test_contiguous_core_uses_workspace_and_returns_private_result(self):
        from hcu_sglang.layers.moe import deepep_fp8, deepep_w4a8

        x = torch.ones((2, G.H), dtype=torch.int8, device=self.device)
        scales = torch.ones((2, 1), device=self.device)
        layer = NS(w13_weight=None, w13_weight_scale=torch.empty(1, 2 * G.I),
                   w2_weight=None, w2_weight_scale=torch.empty(1, G.H),
                   moe_runner_config=NS(swiglu_limit=None))
        dispatch = (x, scales, None, None, [256])

        def scatter(x, scale, ids, counts, grouped, grouped_scale, rows, **kwargs):
            self.assertEqual(grouped.data_ptr(), self.arena.a.data_ptr())
            self.assertEqual(grouped_scale.data_ptr(), self.arena.scale.data_ptr())
            grouped.fill_(1)
            grouped_scale.fill_(1)
            return None, None

        def gemm(inputs, weights, output, indices):
            self.assertEqual(output.data_ptr(), self.arena.down.data_ptr())
            output.fill_(2)

        def gather(down, ids, weights, indices, output):
            self.assertTrue(self.arena.active)
            output.copy_(down[:len(x)])

        with (
            patch.object(deepep_fp8, "get_offloader", return_value=NS(forbid_copy_engine_usage=True)),
            patch.object(deepep_fp8, "copy_list_to_gpu_no_ce"),
            patch.object(deepep_fp8, "_ep_scatter_with_optional_lightop", side_effect=scatter),
            patch.object(deepep_fp8, "_ep_gather_with_optional_lightop", side_effect=gather),
            patch("deepgemm.m_grouped_w4a8_gemm_nt_contiguous_hipc", side_effect=gemm),
            patch("lightop.activation.fuse_silu_mul_quant", return_value=(x, scales)),
        ):
            result = deepep_w4a8.run_contiguous_moe_core(layer, dispatch).hidden_states
        self.assertFalse(self.arena.active)
        self.arena.down.zero_()
        torch.testing.assert_close(result, torch.full_like(result, 2))

    def test_masked_core_keeps_combine_input_independent(self):
        from hcu_sglang.layers.moe import deepep_w4a8

        x = torch.ones((G.E, 2, G.H), dtype=torch.int8, device=self.device)
        scales = torch.ones((*x.shape[:-1], 1), device=self.device)
        layer = NS(w13_weight=None, w13_weight_scale=torch.empty((G.E, 2 * G.I, 1)),
                   w2_weight=None, w2_weight_scale=torch.empty((G.E, G.H, 1)),
                   moe_runner_config=NS(swiglu_limit=None))
        calls = []

        def gemm(inputs, weights, output, mask, expected):
            calls.append((output.data_ptr(), self.arena.active))
            output.fill_(len(calls))

        with (
            patch("deepgemm.m_grouped_w4a8_gemm_nt_masked_hipc", side_effect=gemm),
            patch("lightop.activation.fuse_silu_mul_quant_ep", return_value=(x, scales)),
        ):
            output = deepep_w4a8.run_masked_moe_core(layer, (x, scales, None, None, None, 2)).hidden_states
        self.assertEqual(calls, [(self.arena.down.data_ptr(), True), (output.data_ptr(), False)])
        self.assertNotEqual(output.data_ptr(), self.arena.down.data_ptr())
        self.arena.down.zero_()
        torch.testing.assert_close(output, torch.full_like(output, 2))

    def test_cp_view_orders_consumers_and_rejects_overlapping_leases(self):
        from sglang.srt import layers
        from sglang.srt.distributed.device_communicators import pynccl_allocator
        from sglang.srt.layers import dp_attention

        cp = NS(ranks=list(range(8)))
        parallel = NS(attn_cp_size=8, moe_ep_size=8, tp_group=cp,
                      attn_cp_group=cp, moe_ep_group=cp)
        x = torch.empty((8, 3 * G.H), dtype=torch.bfloat16, device=self.device)
        producer, consumer = (torch.cuda.Stream(device=self.device) for _ in range(2))
        with (
            patch.object(G, "get_parallel", return_value=parallel),
            patch.object(layers.moe, "is_tbo_enabled", return_value=False),
            patch.object(dp_attention, "is_allocation_symmetric", return_value=False),
            patch.object(pynccl_allocator, "is_symmetric_memory_enabled", return_value=False),
        ):
            with torch.cuda.stream(producer), G.reusable_cp_workspace(x, 8) as first:
                self.assertEqual(first.shape, (64, 3 * G.H))
                first.fill_(7)
                with G.reusable_cp_workspace(x, 8) as concurrent:
                    self.assertIsNone(concurrent)
            with torch.cuda.stream(consumer), G.reusable_cp_workspace(x, 8) as second:
                self.assertEqual(second.data_ptr(), first.data_ptr())
                observed = second.clone()
            consumer.synchronize()
            torch.testing.assert_close(observed, torch.full_like(observed, 7))
            with patch.object(G, "is_capturing", return_value=True), G.reusable_cp_workspace(x, 8) as capture:
                self.assertIsNone(capture)


if __name__ == "__main__":
    unittest.main()
