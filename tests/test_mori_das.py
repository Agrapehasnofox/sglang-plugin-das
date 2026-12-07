# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import unittest
from contextlib import ExitStack, contextmanager
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang.environ import register_envs
register_envs()  # topk_source reads envs.SGLANG_SIMULATED_EXPERT_BALANCE at import
from hcu_sglang.layers.moe import mori_das, topk_source
from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPLLCombineInput
from sglang.srt.layers.moe.utils import MoeA2ABackend


class FakeGroup:
    world_size = 16
    rank_in_group = 0


class FakeOp:
    def __init__(self):
        kernel = SimpleNamespace(name="InterNodeV1LLChunkedSync")
        self.config = SimpleNamespace(kernel_type=kernel)
        self.combine_buffer = torch.empty(2, 3, 4, dtype=torch.bfloat16)
        self.dispatch_calls = 0
        self.combine_calls = 0

    def dispatch_standard_moe(self, *, input, scales, weights, indices):
        self.dispatch_calls += 1
        packed = torch.ones(2, 3, 4, dtype=torch.int8)
        scale = torch.ones(2, 3, 1, dtype=torch.float32)
        counts = torch.tensor([2, 1], dtype=torch.int32)
        return (packed, scale), counts, None, None

    def combine_standard_moe(self, *, input, indices, weights):
        self.combine_calls += 1
        return torch.ones(indices.shape[0], 4, dtype=torch.bfloat16)

    def get_standard_moe_combine_input_buffer(self, *, dtype, hidden_dim):
        self.combine_buffer = self.combine_buffer.to(dtype)
        return self.combine_buffer


class MoriDasTest(unittest.TestCase):
    def setUp(self):
        self.previous = os.environ.get(mori_das._BACKEND_ENV)

    def tearDown(self):
        if self.previous is None:
            os.environ.pop(mori_das._BACKEND_ENV, None)
        else:
            os.environ[mori_das._BACKEND_ENV] = self.previous


    @contextmanager
    def _prefill_runtime(self, chunk=16384, cp=8, dp=1, strategy="interleave"):
        from sglang.srt.runtime_context import ParallelContext, RuntimeContext, use_context
        from sglang.srt.server_args import ServerArgs

        args = ServerArgs(
            model_path="unused-capacity-test", tp_size=8, attn_cp_size=cp,
            attn_dp_size=dp, enable_prefill_cp=cp > 1,
            cp_strategy=strategy if cp > 1 else None,
            chunked_prefill_size=chunk, max_prefill_tokens=32768,
        )
        context = RuntimeContext(parallel=ParallelContext())
        context.set_server_args(args)
        with use_context(context), patch.dict(os.environ):
            os.environ.pop("SGLANG_MORI_DAS_NUM_MAX_DISPATCH_TOKENS_PER_RANK", None)
            yield context

    @contextmanager
    def _high_throughput_handles(self):
        config = Mock()
        handles = []

        def make_op(cfg):
            op = Mock(
                return_local_routes=config.call_args.kwargs["return_local_routes"],
                intranode_early_counts=False,
            )
            handles.append(op)
            return op

        mori = SimpleNamespace(ops=SimpleNamespace(
            EpDispatchCombineConfig=config,
            EpDispatchCombineOp=make_op,
            EpDispatchCombineKernelType=SimpleNamespace(IntraNode="IntraNode"),
        ))
        with (
            patch.dict(sys.modules, {"mori": mori}),
            patch.dict(os.environ, {"MORI_EP_INTRANODE_EARLY_COUNTS": "0"}),
            patch.object(mori_das, "_OPS", {}),
            patch.object(mori_das, "_initialize_shmem", return_value="capacity_test"),
            patch.object(torch.distributed, "barrier"),
        ):
            yield config, handles

    def test_high_throughput_launch_mode_defaults_to_manual_and_respects_auto(self):
        key = "MORI_EP_LAUNCH_CONFIG_MODE"
        group = SimpleNamespace(world_size=8, rank_in_group=0)
        for cls in (mori_das.MoriDasHighThroughputDeepGemmDispatcher,
                    mori_das.MoriDasHighThroughputFuseMoEDispatcher):
            for mode in (None, "AUTO"):
                with self.subTest(backend=cls.gemm_backend, mode=mode):
                    with self._prefill_runtime(), self._high_throughput_handles():
                        if mode is None:
                            os.environ.pop(key, None)
                        else:
                            os.environ[key] = mode
                        cls(group, 2, 16, 2, 4, torch.bfloat16)
                        self.assertEqual(os.environ[key], mode or "MANUAL")

    def test_high_throughput_capacity_follows_prefill_budget(self):
        classes = (
            mori_das.MoriDasHighThroughputDeepGemmDispatcher,
            mori_das.MoriDasHighThroughputFuseMoEDispatcher,
        )
        for cls in classes:
            for chunk, expected in ((16384, 2048), (32768, 4096), (65536, 8192),
                                    (16385, 2056), (7, 8)):
                with self.subTest(backend=cls.gemm_backend, chunk=chunk):
                    with self._prefill_runtime(chunk), self._high_throughput_handles() as (config, _):
                        dispatcher = cls(SimpleNamespace(world_size=8, rank_in_group=0),
                                         2, 16, 2, 4, torch.bfloat16)
                        self.assertEqual(dispatcher.max_tokens, expected)
                        self.assertEqual(config.call_args.kwargs["max_num_inp_token_per_rank"], expected)

    def test_high_throughput_reads_resolved_dp_budget_and_rekeys_handles(self):
        from sglang.srt.runtime_context import get_schedule, get_server_args

        with self._prefill_runtime(32768, cp=1, dp=8) as context:
            context.override("capacity-test: DP-resolved budget", chunked_prefill_size=4096)
            self.assertEqual(get_server_args().chunked_prefill_size, 32768)
            self.assertEqual(get_schedule().chunked_prefill_size, 4096)
            with self._high_throughput_handles() as (config, handles):
                group = SimpleNamespace(world_size=8, rank_in_group=0)
                cls = mori_das.MoriDasHighThroughputDeepGemmDispatcher
                first = cls(group, 2, 16, 2, 4, torch.bfloat16)
                context.override("capacity-test: next deployment budget", chunked_prefill_size=8192)
                second = cls(group, 2, 16, 2, 4, torch.bfloat16)
                self.assertEqual((first.max_tokens, second.max_tokens), (4096, 8192))
                self.assertEqual(len(handles), 2)
                self.assertIsNot(first.mori_op, second.mori_op)

    def test_high_throughput_dispatch_accepts_4096_but_checks_allocated_capacity(self):
        with self._prefill_runtime(32768), self._high_throughput_handles() as (_, handles):
            dispatcher = mori_das.MoriDasHighThroughputDeepGemmDispatcher(
                SimpleNamespace(world_size=8, rank_in_group=0), 2, 16, 2, 4, torch.bfloat16,
            )
            op = handles[0]
            op.dispatch.return_value = (
                torch.empty(0, 4, dtype=torch.int8), torch.empty(0, 2),
                torch.empty(0, 1), torch.empty(0, 2, dtype=torch.int32),
                torch.tensor([0, 0, 0]),
            )
            op.combine.return_value = torch.ones(4096, 4, dtype=torch.bfloat16), None
            ids = torch.zeros(4096, 2, dtype=torch.int64)
            topk = SimpleNamespace(topk_ids=ids, topk_weights=torch.ones(4096, 2))
            output = dispatcher.dispatch(torch.ones(4096, 4, dtype=torch.bfloat16), topk)
            self.assertEqual(op.dispatch.call_args.args[0].shape[0], 4096)
            result = dispatcher.combine(mori_das.DeepEPNormalCombineInput(
                torch.empty(0, 4, dtype=torch.bfloat16), output.topk_ids, output.topk_weights,
            ))
            self.assertEqual(result.shape[0], 4096)
            with self.assertRaisesRegex(ValueError, "at most 4096"):
                dispatcher.dispatch(torch.ones(4097, 4, dtype=torch.bfloat16), topk)
            self.assertEqual(op.dispatch.call_count, 1)

    def test_high_throughput_capacity_override_and_unchunked_prefill(self):
        with self._prefill_runtime(32768), self._high_throughput_handles() as (config, _):
            with patch.dict(os.environ, {"SGLANG_MORI_DAS_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "3072"}):
                dispatcher = mori_das.MoriDasHighThroughputFuseMoEDispatcher(
                    SimpleNamespace(world_size=8, rank_in_group=0), 2, 16, 2, 4, torch.bfloat16,
                )
                self.assertEqual(dispatcher.max_tokens, 3072)
                self.assertEqual(config.call_args.kwargs["max_num_inp_token_per_rank"], 3072)
        with self._prefill_runtime(-1), self._high_throughput_handles():
            with patch("sglang.srt.runtime_context.process_model_config",
                       return_value=SimpleNamespace(context_len=65536)):
                dispatcher = mori_das.MoriDasHighThroughputDeepGemmDispatcher(
                    SimpleNamespace(world_size=8, rank_in_group=0), 2, 16, 2, 4, torch.bfloat16,
                )
                self.assertEqual(dispatcher.max_tokens, 8192)

    def test_intranode_normal_dispatch_and_unweighted_combine(self):
        group = SimpleNamespace(world_size=8, rank_in_group=3)
        op = Mock(return_local_routes=True)
        config = Mock()
        mori = SimpleNamespace(ops=SimpleNamespace(
            EpDispatchCombineConfig=config,
            EpDispatchCombineOp=Mock(return_value=op),
            EpDispatchCombineKernelType=SimpleNamespace(IntraNode="IntraNode"),
        ))
        x = torch.ones(3, 4, dtype=torch.int8)
        scale = torch.ones(3, 1)
        local_ids = torch.tensor([[0, -1], [1, -1], [0, -1]], dtype=torch.int32)
        route_weights = torch.ones(3, 2)
        op.dispatch.return_value = x, route_weights, scale, local_ids, torch.tensor([1, 257, 2])
        op.combine.return_value = torch.arange(8, dtype=torch.bfloat16).view(2, 4), None

        with (
            patch.dict(sys.modules, {"mori": mori}),
            patch.dict(os.environ, {"SGLANG_MORI_DAS_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "2048"}),
            patch.object(mori_das, "_OPS", {}),
            patch.object(mori_das, "_initialize_shmem", return_value="ep8_test"),
            patch.object(torch.distributed, "barrier"),
        ):
            dispatcher = mori_das.MoriDasHighThroughputDeepGemmDispatcher(
                group, 2, 16, 2, 4, torch.bfloat16,
            )
        self.assertEqual(config.call_args.kwargs["dispatch_quant_type"], "int8")
        self.assertTrue(config.call_args.kwargs["return_local_routes"])
        ids = torch.tensor([[6, 1]])
        topk = SimpleNamespace(topk_ids=ids, topk_weights=torch.ones(1, 2))
        hidden = torch.ones(1, 4, dtype=torch.bfloat16)
        valid = op.dispatch.return_value
        op.dispatch.side_effect = [(*valid[:-1], torch.tensor([2])), valid]
        with self.assertRaisesRegex(RuntimeError, "requires per-expert counts"):
            dispatcher.dispatch(hidden, topk)
        dispatched = dispatcher.dispatch(hidden, topk)
        self.assertEqual(dispatched.num_recv_tokens_per_expert, [256, 512])
        self.assertTrue(torch.equal(dispatched.hidden_states, x[:2]))
        self.assertEqual(dispatched.topk_ids.dtype, torch.int64)
        self.assertTrue(dispatched.topk_ids.is_contiguous())
        self.assertTrue(torch.equal(dispatched.topk_ids, local_ids[:2]))
        source_ids = op.dispatch.call_args.args[3]
        self.assertEqual(source_ids.dtype, torch.int32)
        self.assertTrue(torch.equal(source_ids, ids))
        self.assertEqual(op.dispatch.call_args.kwargs, {"block_num": 288, "warp_per_block": 14})

        partial = torch.ones(2, 4, dtype=torch.bfloat16)
        output = dispatcher.combine(mori_das.DeepEPNormalCombineInput(
            partial, dispatched.topk_ids, dispatched.topk_weights,
        ))
        args = op.combine.call_args.args
        self.assertIs(args[0], partial)
        self.assertIsNone(args[1])
        self.assertIs(args[2], source_ids)
        self.assertTrue(torch.equal(output, op.combine.return_value[0][:1]))

    def test_auto_uses_official_batch_mode_and_retains_dispatcher_until_combine(self):
        from sglang.srt.layers.moe.utils import DeepEPMode

        for ep_size, extend in ((8, True), (8, False), (16, False), (32, False)):
            with self.subTest(ep_size=ep_size, extend=extend):
                selected = Mock()
                dispatcher = mori_das.MoriDasAutoDispatcher(
                    DeepEPMode.AUTO, selected if extend else None,
                    None if extend else selected, ep_size=ep_size,
                )
                with patch(
                    "sglang.srt.layers.dp_attention.get_is_extend_in_batch", return_value=extend
                ) as is_extend:
                    self.assertIs(dispatcher.dispatch(None, None), selected.dispatch.return_value)
                    is_extend.return_value = not extend
                    self.assertIs(dispatcher.combine(None), selected.combine.return_value)
                    is_extend.assert_called_once_with()
                selected.dispatch.assert_called_once_with(None, None)
                selected.combine.assert_called_once_with(None)

    def test_fusemoe_dispatch_preserves_global_routes_and_combines_once(self):
        group = SimpleNamespace(world_size=8, rank_in_group=3)
        op = Mock(return_local_routes=False, intranode_early_counts=False)
        config = Mock()
        mori = SimpleNamespace(ops=SimpleNamespace(
            EpDispatchCombineConfig=config,
            EpDispatchCombineOp=Mock(return_value=op),
            EpDispatchCombineKernelType=SimpleNamespace(IntraNode="IntraNode"),
        ))
        ids = torch.tensor([[6, 1], [7, -1], [12, 6]], dtype=torch.int32)
        x = torch.ones(3, 4, dtype=torch.int8)
        scales, weights = torch.ones(3, 1), torch.rand(3, 2)
        op.dispatch.return_value = x, weights, scales, ids, torch.tensor([3])
        op.combine.return_value = torch.ones(1, 4, dtype=torch.bfloat16), None
        with (
            patch.dict(sys.modules, {"mori": mori}),
            patch.dict(os.environ, {"MORI_GEMM_BACKEND": "fusemoe", "MORI_EP_INTRANODE_EARLY_COUNTS": "0",
                                    "SGLANG_MORI_DAS_NUM_MAX_DISPATCH_TOKENS_PER_RANK": "2048"}),
            patch.object(mori_das, "_OPS", {}),
            patch.object(mori_das, "_initialize_shmem", return_value="fusemoe_test"),
            patch.object(torch.distributed, "barrier"),
        ):
            dispatcher = mori_das.MoriDasHighThroughputFuseMoEDispatcher(group, 2, 16, 2, 4, torch.bfloat16)
            self.assertEqual(os.environ["MORI_GEMM_BACKEND"], "fusemoe")
        self.assertFalse(config.call_args.kwargs["return_local_routes"])
        topk = SimpleNamespace(topk_ids=ids[:1], topk_weights=weights[:1])
        output = dispatcher.dispatch(torch.ones(1, 4, dtype=torch.bfloat16), topk)
        self.assertIsInstance(output, mori_das.MoriFuseMoEDispatchOutput)
        self.assertTrue(torch.equal(output.topk_ids, ids))
        self.assertEqual(output.topk_ids.dtype, torch.int32)
        self.assertTrue(torch.equal(output.topk_weights, weights))
        with self.assertRaisesRegex(RuntimeError, "Combine before"):
            dispatcher.dispatch(torch.ones(1, 4, dtype=torch.bfloat16), topk)
        partial = torch.ones(3, 4, dtype=torch.bfloat16)
        with self.assertRaises(TypeError):
            dispatcher.combine(mori_das.DeepEPNormalCombineInput(partial, ids, weights))
        dispatcher.combine(mori_das.MoriFuseMoECombineInput(partial))
        self.assertIs(op.combine.call_args.args[0], partial)
        self.assertIsNone(op.combine.call_args.args[1])
        self.assertIsNone(dispatcher._source_ids)
        op.combine.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "Dispatch before"):
            dispatcher.combine(mori_das.MoriFuseMoECombineInput(partial))
        empty = SimpleNamespace(topk_ids=ids[:0], topk_weights=weights[:0])
        hidden = torch.empty(0, 4, dtype=torch.bfloat16)
        valid = op.dispatch.return_value
        op.dispatch.side_effect = [(*valid[:-1], torch.tensor([0, 0, 0])), valid]
        with self.assertRaisesRegex(RuntimeError, "requires global expert IDs"):
            dispatcher.dispatch(hidden, empty)
        self.assertEqual(dispatcher._num_tokens, 1)
        with self.assertRaisesRegex(RuntimeError, "Dispatch before"):
            dispatcher.combine(mori_das.MoriFuseMoECombineInput(partial))
        dispatcher.dispatch(hidden, empty)
        self.assertEqual(tuple(op.dispatch.call_args.args[0].shape), (1, 4))
        self.assertTrue((op.dispatch.call_args.args[3] == -1).all())
        self.assertEqual(dispatcher.combine(mori_das.MoriFuseMoECombineInput(partial)).shape[0], 0)


    @contextmanager
    def factory_case(self, mode, nnodes, ep_size, env=None, backend=MoeA2ABackend.CUSTOMIZED):
        from sglang.srt.layers.moe import get_deepep_mode

        flags = SimpleNamespace(moe=SimpleNamespace(deepep_mode=mode))
        config = SimpleNamespace(
            top_k=6, num_experts=256, num_local_experts=256 // ep_size,
            hidden_size=4096, params_dtype=torch.bfloat16,
        )
        parallel = SimpleNamespace(
            nnodes=nnodes, moe_ep_group=SimpleNamespace(world_size=ep_size, rank_in_group=0),
        )
        with ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, env or {}, clear=True))
            mori_das._enable()
            stack.enter_context(patch("sglang.srt.layers.moe.get_moe_a2a_backend", return_value=backend))
            stack.enter_context(patch("sglang.srt.layers.moe.utils.get_flags", return_value=flags))
            stack.enter_context(patch("sglang.srt.runtime_context.get_flags", return_value=flags))
            get_parallel = stack.enter_context(patch("sglang.srt.runtime_context.get_parallel", return_value=parallel))
            runner = stack.enter_context(patch("sglang.srt.layers.moe.utils.get_moe_runner_backend"))
            runner.return_value.is_deep_gemm.return_value = False
            runner.return_value.is_auto.return_value = True
            constructors = [
                stack.enter_context(patch.object(mori_das, name))
                for name in (
                    "MoriDasHighThroughputDeepGemmDispatcher",
                    "MoriDasHighThroughputFuseMoEDispatcher",
                    "MoriDasLowLatencyDispatcher",
                    "MoriDasAutoDispatcher",
                )
            ]
            observed_modes = []
            for constructor in constructors:
                result = constructor.return_value

                def construct(*args, _result=result, **kwargs):
                    observed_modes.append(get_deepep_mode())
                    return _result

                constructor.side_effect = construct
            yield SimpleNamespace(
                config=config, flags=flags, constructors=constructors,
                observed_modes=observed_modes, get_parallel=get_parallel,
                runner=runner, original=Mock(),
            )

    def test_factory_creates_only_the_explicit_selected_path(self):
        from sglang.srt.layers.moe.utils import DeepEPMode

        cases = (
            (DeepEPMode.NORMAL, 1, 8, {}, 0),
            (DeepEPMode.NORMAL, 1, 8, {"MORI_GEMM_BACKEND": "fusemoe"}, 1),
            (DeepEPMode.NORMAL, 1, 8, {"mori_gemm_backend": "fusemoe"}, 1),
            (DeepEPMode.LOW_LATENCY, 2, 8, {}, 2),
            (DeepEPMode.LOW_LATENCY, 2, 16, {}, 2),
            (DeepEPMode.LOW_LATENCY, 4, 32, {}, 2),
            (DeepEPMode.LOW_LATENCY, 2, 16, {"MORI_GEMM_BACKEND": "invalid"}, 2),
        )
        for mode, nnodes, ep_size, env, selected in cases:
            with self.subTest(mode=mode, nnodes=nnodes, env=env):
                with self.factory_case(mode, nnodes, ep_size, env) as case:
                    result = mori_das.around_create_dispatcher(case.original, case.config, None)
                    self.assertIs(result, case.constructors[selected].return_value)
                    self.assertIs(case.flags.moe.deepep_mode, mode)
                    self.assertEqual(case.observed_modes, [mode])
                    case.constructors[selected].assert_called_once()
                    for index, constructor in enumerate(case.constructors):
                        if index != selected:
                            constructor.assert_not_called()
                    if selected == 2:
                        self.assertEqual(
                            case.constructors[selected].call_args.kwargs["kernel_name"],
                            "InterNodeV1LLChunkedSync",
                        )
                    case.original.assert_not_called()

    def test_intranode_init_without_deepgemm_env_uses_selected_core(self):
        from hcu_sglang.layers.moe import deepep_fp8, deepep_int8, mori_fusemoe
        from hcu_sglang.layers.quantization.compressed_moe_marlin import (
            CompressedTensorsW8A8Int8MarlinMoEMethod,
        )
        from sglang.srt.layers.moe.utils import DeepEPMode

        class CompressedTensorsW8A8Int8MoE:
            pass

        def original(layer, quant_config=None):
            layer.deprecate_flag = upstream_flag
            layer.deepep_mode = DeepEPMode.NORMAL

        for fusemoe, upstream_flag in product((False, True), repeat=2):
            for auto in (False, True):
                with self.subTest(fusemoe=fusemoe, auto=auto, upstream_flag=upstream_flag):
                    cls = (
                        mori_das.MoriDasHighThroughputFuseMoEDispatcher
                        if fusemoe else mori_das.MoriDasHighThroughputDeepGemmDispatcher
                    )
                    normal = object.__new__(cls)
                    dispatcher = (
                        mori_das.MoriDasAutoDispatcher(DeepEPMode.AUTO, normal, None, ep_size=8)
                        if auto else normal
                    )
                    layer = SimpleNamespace(
                        dispatcher=dispatcher,
                        scheme=CompressedTensorsW8A8Int8MoE(),
                        quant_method=object.__new__(CompressedTensorsW8A8Int8MarlinMoEMethod),
                        _moridas_auto_weights_prepared=True,
                    )
                    output = (
                        mori_das.MoriFuseMoEDispatchOutput(None, None, None, None)
                        if fusemoe else mori_das.DeepEPNormalDispatchOutput(None, None, None, None, [])
                    )
                    with (
                        patch.dict(os.environ, {"SGLANG_USE_DEEPGEMM_MOE": "0"}),
                        patch.object(deepep_fp8, "_is_hcu", True),
                        patch.object(deepep_int8, "is_hcu_pair32_int8", return_value=True),
                        patch.object(deepep_int8, "run_moe_core") as deepgemm,
                        patch.object(mori_fusemoe, "run_moe_core") as aiter,
                    ):
                        deepep_fp8.around_ep_init(original, layer)
                        self.assertIs(layer.deprecate_flag, upstream_flag)
                        self.assertEqual(layer.use_int8_w8a8_deepgemm, not fusemoe)
                        self.assertIs(layer.deepep_mode, DeepEPMode.AUTO if auto else DeepEPMode.NORMAL)
                        selected = aiter if fusemoe else deepgemm
                        self.assertIs(deepep_fp8.around_run_moe_core(None, layer, output), selected.return_value)
                        selected.assert_called_once()
                        (deepgemm if fusemoe else aiter).assert_not_called()
                        layer.scheme = None
                        with self.assertRaisesRegex(ValueError, "W8A8 INT8 quantization scheme"):
                            deepep_fp8.around_ep_init(original, layer)


    def test_ep16_auto_low_latency_init_without_deepgemm_env(self):
        from hcu_sglang.layers.moe import deepep_fp8, deepep_int8
        from hcu_sglang.layers.quantization.compressed_moe_marlin import (
            CompressedTensorsW8A8Int8MarlinMoEMethod,
        )
        from sglang.srt.layers.moe.utils import DeepEPMode

        def original(layer, quant_config):
            layer.deprecate_flag = True

        low_latency = object.__new__(mori_das.MoriDasLowLatencyDispatcher)
        dispatcher = mori_das.MoriDasAutoDispatcher(DeepEPMode.AUTO, None, low_latency, ep_size=16)
        quant = object.__new__(deepep_int8.SlimQuantCompressedTensorsMarlinConfig)
        for value in (None, "0", "1"):
            with (
                self.subTest(env=value),
                patch.dict(os.environ),
                patch.object(deepep_fp8, "_is_hcu", True),
            ):
                if value is None:
                    os.environ.pop("SGLANG_USE_DEEPGEMM_MOE", None)
                else:
                    os.environ["SGLANG_USE_DEEPGEMM_MOE"] = value
                layer = SimpleNamespace(
                    dispatcher=dispatcher,
                    quant_method=object.__new__(CompressedTensorsW8A8Int8MarlinMoEMethod),
                )
                deepep_fp8.around_ep_init(original, layer, quant)
                self.assertTrue(layer.deprecate_flag)
                self.assertIs(layer.deepep_mode, DeepEPMode.AUTO)
                self.assertFalse(layer.use_int8_w8a8_deepgemm)
                with self.assertRaisesRegex(ValueError, "W8A8 INT8"):
                    deepep_fp8.around_ep_init(original, layer, None)

    def test_fixed_low_latency_flags_and_deepep_wire_config_are_independent(self):
        from hcu_sglang.layers.moe import deepep_fp8, deepep_int8
        from hcu_sglang.layers.quantization.compressed_moe_marlin import (
            CompressedTensorsW8A8Int8MarlinMoEMethod,
        )
        from sglang.srt.layers.moe.utils import DeepEPMode

        def original(layer, quant_config):
            layer.deprecate_flag = True
            if not isinstance(layer.dispatcher, mori_das.MoriDasLowLatencyDispatcher):
                layer.deepep_mode = DeepEPMode.LOW_LATENCY

        slimquant = object.__new__(deepep_int8.SlimQuantCompressedTensorsMarlinConfig)
        low_latency = object.__new__(mori_das.MoriDasLowLatencyDispatcher)
        for switch in ("0", "1"):
            for dispatcher, quant, enabled, wire in (
                (low_latency, slimquant, False, False),
                (Mock(), slimquant, switch == "1", switch == "1"),
            ):
                layer = SimpleNamespace(
                    dispatcher=dispatcher,
                    quant_method=object.__new__(CompressedTensorsW8A8Int8MarlinMoEMethod),
                )
                dispatcher.quant_config = {"retained_option": 7}
                with (
                    self.subTest(dispatcher=type(dispatcher).__name__, quant=type(quant).__name__, env=switch),
                    patch.dict(os.environ, {"SGLANG_USE_DEEPGEMM_MOE": switch}),
                    patch.object(deepep_fp8, "_is_hcu", True),
                    patch("hcu_sglang.utils.detection.is_hcu", return_value=True),
                    patch.object(deepep_int8, "is_hcu_pair32_int8", return_value=False),
                    patch.object(dispatcher, "set_quant_config") as setter,
                ):
                    deepep_fp8.around_ep_init(original, layer, quant)
                    self.assertEqual(layer.use_int8_w8a8_deepgemm, enabled)
                    self.assertIs(layer.deepep_mode, DeepEPMode.LOW_LATENCY)
                    if wire:
                        setter.assert_called_once()
                        config = setter.call_args.args[0]
                        self.assertTrue(config["hcu_w8a8_int8_dispatch"])
                        self.assertEqual(config["retained_option"], 7)
                    else:
                        setter.assert_not_called()

    def test_low_latency_rejects_unsupported_quantization(self):
        from hcu_sglang.layers.moe import deepep_int8
        from hcu_sglang.layers.quantization.compressed_moe_marlin import (
            CompressedTensorsW8A8Int8MarlinMoEMethod,
        )
        from sglang.srt.layers.moe.utils import DeepEPMode

        slimquant = object.__new__(deepep_int8.SlimQuantCompressedTensorsMarlinConfig)
        int8_method = object.__new__(CompressedTensorsW8A8Int8MarlinMoEMethod)
        generic = object.__new__(deepep_int8.W8A8Int8Config)
        fixed = object.__new__(mori_das.MoriDasLowLatencyDispatcher)
        auto = mori_das.MoriDasAutoDispatcher(DeepEPMode.AUTO, None, fixed, ep_size=16)
        for dispatcher in (fixed, auto):
            for quant, method in ((None, None), (generic, int8_method), (slimquant, object())):
                layer = SimpleNamespace(dispatcher=dispatcher, quant_method=method)
                with (
                    self.subTest(dispatcher=type(dispatcher).__name__, config=type(quant).__name__,
                                 method=type(method).__name__),
                    patch.object(deepep_int8, "configure_layer") as configure,
                    self.assertRaisesRegex(ValueError, "only SlimQuant Marlin W8A8 INT8"),
                ):
                    mori_das.configure_ep_layer(layer, quant)
                configure.assert_not_called()

    def test_core_routes_fixed_and_auto_by_dispatch_output(self):
        from hcu_sglang.layers.moe import deepep_fp8, deepep_int8, mori_fusemoe
        from sglang.srt.layers.moe.utils import DeepEPMode

        cases = (
            (mori_das.MoriDasHighThroughputDeepGemmDispatcher,
             mori_das.DeepEPNormalDispatchOutput(None, None, None, None, []), 0),
            (mori_das.MoriDasHighThroughputFuseMoEDispatcher,
             mori_das.MoriFuseMoEDispatchOutput(None, None, None, None), 1),
            (mori_das.MoriDasLowLatencyDispatcher,
             mori_das.DeepEPLLDispatchOutput(None, None, None, None, None, 0), 2),
        )
        for cls, output, selected in cases:
            for auto in (False, True):
                with self.subTest(dispatcher=cls.__name__, auto=auto):
                    child = object.__new__(cls)
                    dispatcher = (
                        mori_das.MoriDasAutoDispatcher(
                            DeepEPMode.AUTO,
                            None if selected == 2 else child,
                            child if selected == 2 else None,
                            ep_size=16 if selected == 2 else 8,
                        ) if auto else child
                    )
                    layer = SimpleNamespace(
                        dispatcher=dispatcher, _moridas_auto_weights_prepared=True,
                        use_int8_w8a8_deepgemm=True,
                    )
                    original = Mock()
                    with (
                        patch.object(deepep_int8, "run_moe_core") as deepgemm,
                        patch.object(mori_fusemoe, "run_moe_core") as aiter,
                        patch.object(mori_das, "run_moe_core") as low_latency,
                    ):
                        cores = (deepgemm, aiter, low_latency)
                        result = deepep_fp8.around_run_moe_core(original, layer, output)
                        self.assertIs(result, cores[selected].return_value)
                        call_kwargs = {"contiguous_shuffle_unique": 0} if auto and selected == 0 else {}
                        cores[selected].assert_called_once_with(layer, output, **call_kwargs)
                        for index, core in enumerate(cores):
                            if index != selected:
                                core.assert_not_called()
                        original.assert_not_called()

    def test_core_auto_preserves_weight_guard_and_layout_policy(self):
        from hcu_sglang.layers.moe import deepep_fp8, deepep_int8
        from sglang.srt.layers.moe.utils import DeepEPMode

        normal = object.__new__(mori_das.MoriDasHighThroughputDeepGemmDispatcher)
        low_latency = object.__new__(mori_das.MoriDasLowLatencyDispatcher)
        dispatcher = mori_das.MoriDasAutoDispatcher(
            DeepEPMode.AUTO, normal, low_latency, ep_size=16
        )
        layer = SimpleNamespace(dispatcher=dispatcher)
        normal_output = mori_das.DeepEPNormalDispatchOutput(None, None, None, None, [])
        ll_output = mori_das.DeepEPLLDispatchOutput(None, None, None, None, None, 0)
        with (
            patch.object(deepep_int8, "run_moe_core") as core,
            patch.object(mori_das, "run_moe_core") as ll_core,
        ):
            for output in (normal_output, ll_output):
                with self.subTest(output=type(output).__name__):
                    with self.assertRaisesRegex(ValueError, "SlimQuant Marlin"):
                        deepep_fp8.around_run_moe_core(Mock(), layer, output)
            core.assert_not_called()
            ll_core.assert_not_called()
            layer._moridas_auto_weights_prepared = True
            for policy in (0, 1):
                with self.subTest(policy=policy):
                    with patch.object(deepep_fp8, "_get_deepgemm_shuffle_unique", return_value=(policy, "test")):
                        deepep_fp8.around_run_moe_core(Mock(), layer, normal_output)
                    core.assert_called_with(layer, normal_output, contiguous_shuffle_unique=policy)


    def test_core_keeps_deepep_and_original_fallback(self):
        from hcu_sglang.layers.moe import deepep_fp8, deepep_int8
        layer = SimpleNamespace(dispatcher=SimpleNamespace(), use_int8_w8a8_deepgemm=True)
        outputs = (
            mori_das.DeepEPNormalDispatchOutput(None, None, None, None, []),
            mori_das.DeepEPLLDispatchOutput(None, None, None, None, None, 0),
        )
        original = Mock()
        with (
            patch.object(deepep_fp8, "_is_hcu", True),
            patch.object(deepep_int8, "run_moe_core") as core,
            patch.object(mori_das, "run_moe_core") as ll_core,
            patch.object(deepep_fp8, "_use_hcu_legacy_channel_fp8_deepep", return_value=False),
        ):
            for output in outputs:
                self.assertIs(
                    deepep_fp8.around_run_moe_core(original, layer, output),
                    core.return_value,
                )
                core.assert_called_with(layer, output)
            ll_core.assert_not_called()
            original.assert_not_called()
            layer.use_int8_w8a8_deepgemm = False
            output = object()
            self.assertIs(
                deepep_fp8.around_run_moe_core(original, layer, output),
                original.return_value,
            )
            original.assert_called_once_with(layer, output)

    def test_factory_auto_prepares_only_the_supported_path(self):
        from sglang.srt.layers.moe.utils import DeepEPMode

        for mode in (DeepEPMode.AUTO, None):
            for nnodes, ep_size, env, selected in (
                (1, 8, {}, 0),
                (1, 8, {"MORI_GEMM_BACKEND": "fusemoe"}, 1),
                (2, 8, {}, 2),
                (2, 16, {}, 2),
                (4, 32, {}, 2),
            ):
                with self.subTest(mode=mode, ep_size=ep_size, env=env):
                    with self.factory_case(mode, nnodes, ep_size, env) as case:
                        result = mori_das.around_create_dispatcher(case.original, case.config, None)
                        self.assertIs(result, case.constructors[3].return_value)
                        self.assertIs(case.flags.moe.deepep_mode, DeepEPMode.AUTO)
                        self.assertEqual(case.observed_modes, [DeepEPMode.AUTO] * 2)
                        case.constructors[selected].assert_called_once()
                        for index in range(3):
                            if index != selected:
                                case.constructors[index].assert_not_called()
                        child = case.constructors[selected].return_value
                        case.constructors[3].assert_called_once_with(
                            DeepEPMode.AUTO, child if selected != 2 else None,
                            child if selected == 2 else None, ep_size=ep_size,
                        )
                        self.assertNotIn("MORI_EP_INTRANODE_EARLY_COUNTS", os.environ)
                        if selected == 2:
                            self.assertEqual(case.constructors[2].call_args.kwargs["kernel_name"],
                                             "InterNodeV1LLChunkedSync")
                            self.assertEqual(case.constructors[2].call_args.kwargs["max_tokens"], 128)
                        case.original.assert_not_called()
            with self.factory_case(mode, 1, 4) as case:
                with self.assertRaisesRegex(ValueError, "single-node EP8"):
                    mori_das.around_create_dispatcher(case.original, case.config, None)
                for constructor in case.constructors:
                    constructor.assert_not_called()

    def test_auto_rejects_incompatible_batch_before_communication(self):
        from sglang.srt.layers.moe.utils import DeepEPMode

        with self.assertRaisesRegex(ValueError, "at least one"):
            mori_das.MoriDasAutoDispatcher(DeepEPMode.AUTO, None, None, ep_size=8)
        for ep_size, valid_extend, error in (
            (8, True, "unavailable"),
            (8, False, "unavailable"),
            (16, False, "EP > 8"),
            (32, False, "EP > 8"),
        ):
            selected = Mock()
            dispatcher = mori_das.MoriDasAutoDispatcher(
                DeepEPMode.AUTO, selected if valid_extend else None,
                None if valid_extend else selected, ep_size=ep_size,
            )
            with self.assertRaisesRegex(RuntimeError, "Dispatch before"):
                dispatcher.combine(None)
            with patch(
                "sglang.srt.layers.dp_attention.get_is_extend_in_batch", return_value=not valid_extend
            ) as is_extend:
                with self.assertRaisesRegex(ValueError, error):
                    dispatcher.dispatch(None, None)
                selected.dispatch.assert_not_called()
                self.assertIsNone(dispatcher._active)
                is_extend.return_value = valid_extend
                dispatcher.dispatch(None, None)
                with self.assertRaisesRegex(RuntimeError, "Combine before"):
                    dispatcher.dispatch(None, None)
                is_extend.return_value = not valid_extend
                dispatcher.combine(None)
                selected.combine.assert_called_once_with(None)
                self.assertIsNone(dispatcher._active)

    def test_factory_rejects_unsupported_modes_before_constructing_handles(self):
        from sglang.srt.layers.moe.utils import DeepEPMode

        cases = (
            (DeepEPMode.LOW_LATENCY, 1, 8, {}, "single-node"),
            (DeepEPMode.LOW_LATENCY, 1, 8, {"SGLANG_MORI_DAS_KERNEL_TYPE": "InterNodeV1LLNative"}, "single-node"),
            (DeepEPMode.NORMAL, 2, 16, {}, "single-node EP8"),
            (DeepEPMode.NORMAL, 1, 4, {}, "single-node EP8"),
            (DeepEPMode.NORMAL, 1, 8, {"SGLANG_MORI_DAS_KERNEL_TYPE": "InterNodeV1LLChunkedSync"}, "IntraNode"),
            (DeepEPMode.LOW_LATENCY, 2, 16, {"SGLANG_MORI_DAS_KERNEL_TYPE": "IntraNode"}, "low_latency"),
            (DeepEPMode.LOW_LATENCY, 2, 16, {"SGLANG_MORI_DAS_KERNEL_TYPE": "invalid"}, "kernel"),
            (
                DeepEPMode.LOW_LATENCY, 2, 16,
                {"SGLANG_MORI_DAS_KERNEL_TYPE": "InterNodeV1LLChunked"},
                "got 'InterNodeV1LLChunked'",
            ),
            (
                DeepEPMode.AUTO, 2, 16,
                {"SGLANG_MORI_DAS_KERNEL_TYPE": "InterNodeV1LLChunked"},
                "got 'InterNodeV1LLChunked'",
            ),
            (DeepEPMode.NORMAL, 1, 8, {"MORI_GEMM_BACKEND": "invalid"}, "deepgemm or fusemoe"),
        )
        for mode, nnodes, ep_size, env, error in cases:
            with self.subTest(mode=mode, nnodes=nnodes, env=env):
                with self.factory_case(mode, nnodes, ep_size, env) as case:
                    with self.assertRaisesRegex(ValueError, error):
                        mori_das.around_create_dispatcher(case.original, case.config, None)
                    self.assertIs(case.flags.moe.deepep_mode, mode)
                    for constructor in case.constructors:
                        constructor.assert_not_called()
                    case.original.assert_not_called()

    def test_factory_preserves_explicit_compatible_kernels(self):
        from sglang.srt.layers.moe.utils import DeepEPMode

        for name in ("InterNodeV1LLNative", "InterNodeV1LLChunkedSync"):
            with self.subTest(kernel=name):
                with self.factory_case(
                    DeepEPMode.LOW_LATENCY, 2, 16, {"SGLANG_MORI_DAS_KERNEL_TYPE": name}
                ) as case:
                    mori_das.around_create_dispatcher(case.original, case.config, None)
                    self.assertEqual(case.constructors[2].call_args.kwargs["kernel_name"], name)
        with self.factory_case(
            DeepEPMode.NORMAL, 1, 8, {"SGLANG_MORI_DAS_KERNEL_TYPE": "IntraNode"}
        ) as case:
            mori_das.around_create_dispatcher(case.original, case.config, None)
            case.constructors[0].assert_called_once()

    def test_factory_delegates_deepep_and_disabled_plugin_without_mode_changes(self):
        from sglang.srt.layers.moe.utils import DeepEPMode

        for backend in (MoeA2ABackend.DEEPEP, MoeA2ABackend.CUSTOMIZED):
            for mode in (DeepEPMode.AUTO, DeepEPMode.NORMAL, DeepEPMode.LOW_LATENCY):
                with self.subTest(backend=backend, mode=mode):
                    with self.factory_case(mode, 1, 8, {
                        "MORI_GEMM_BACKEND": "invalid",
                        "SGLANG_MORI_DAS_KERNEL_TYPE": "invalid",
                    }, backend) as case:
                        if backend == MoeA2ABackend.CUSTOMIZED:
                            os.environ.pop(mori_das._BACKEND_ENV)
                        quant_method = object()
                        result = mori_das.around_create_dispatcher(
                            case.original, case.config, quant_method
                        )
                        self.assertIs(result, case.original.return_value)
                        case.original.assert_called_once_with(case.config, quant_method)
                        self.assertIs(case.flags.moe.deepep_mode, mode)
                        case.get_parallel.assert_not_called()
                        case.runner.assert_not_called()
                        for constructor in case.constructors:
                            constructor.assert_not_called()

    def test_fusemoe_core_hook_is_selected_before_deepgemm(self):
        from hcu_sglang.layers.moe import deepep_fp8, mori_fusemoe
        from sglang.srt.layers.moe.utils import DeepEPMode

        dispatcher = object.__new__(mori_das.MoriDasHighThroughputFuseMoEDispatcher)
        output = mori_das.MoriFuseMoEDispatchOutput(None, None, None, None)
        auto = mori_das.MoriDasAutoDispatcher(DeepEPMode.AUTO, dispatcher, None, ep_size=8)
        for selected in (dispatcher, auto):
            layer = SimpleNamespace(dispatcher=selected, use_int8_w8a8_deepgemm=True)
            with patch.object(mori_fusemoe, "run_moe_core") as run:
                self.assertIs(deepep_fp8.around_run_moe_core(None, layer, output), run.return_value)
                run.assert_called_once_with(layer, output)


    def test_fusemoe_rejects_expert_remapping_before_weight_preparation(self):
        from hcu_sglang.layers.moe import mori_fusemoe
        from sglang.srt.layers.moe.utils import DeepEPMode

        normal = object.__new__(mori_das.MoriDasHighThroughputFuseMoEDispatcher)
        auto = mori_das.MoriDasAutoDispatcher(DeepEPMode.AUTO, normal, None, ep_size=8)
        for settings in (
            {"enable_eplb": True},
            {"init_expert_location": "placement.json"},
            {"ep_num_redundant_experts": 8},
        ):
            with self._prefill_runtime() as ctx:
                ctx.override("FuseMoE expert placement test", **settings)
                for dispatcher in (normal, auto):
                    with self.subTest(settings=settings, dispatcher=type(dispatcher).__name__):
                        layer = torch.nn.Module()
                        layer.dispatcher = dispatcher
                        with self.assertRaisesRegex(ValueError, "requires contiguous expert placement"):
                            mori_fusemoe.prepare_weights(layer)
                        self.assertFalse(hasattr(layer, "_mori_fusemoe_expert_map"))

    def test_fusemoe_preserves_dispatch_rows_and_model_topk(self):
        from aiter.moe import AiterMoeConfig, MoeQuantType
        from hcu_sglang.layers.moe import mori_fusemoe

        dispatcher = object.__new__(mori_das.MoriDasHighThroughputFuseMoEDispatcher)
        dispatcher.rank, dispatcher.num_experts, dispatcher.num_local_experts, dispatcher.topk = 1, 4, 2, 2
        layer = torch.nn.Module()
        layer.dispatcher = dispatcher
        layer.moe_runner_config = SimpleNamespace(activation="silu", swiglu_limit=10.0)
        for name, shape, dtype in (
            ("w13_weight", (2, 16, 16), torch.int8), ("w2_weight", (2, 16, 8), torch.int8),
            ("w13_weight_scale", (2, 16, 1), torch.float32), ("w2_weight_scale", (2, 16, 1), torch.float32),
        ):
            layer.register_parameter(name, torch.nn.Parameter(torch.ones(shape, dtype=dtype), requires_grad=False))
        x = torch.zeros(3, 16, dtype=torch.int8)
        scale = torch.ones(3, 1)
        ids = torch.tensor([[2, 3], [0, 1], [3, -1]], dtype=torch.int32)
        weights = torch.rand(3, 2)
        down = torch.zeros(3, 16, dtype=torch.bfloat16)
        cfg = AiterMoeConfig(MoeQuantType.W8A8, "moe_c", {"MODE": 10204101}, True, dtype=torch.bfloat16)
        with (
            patch("aiter.moe.get_aiter_moe_config", return_value=(True, cfg)) as select,
            patch("aiter.moe.aiter_moe_shfl_weight", side_effect=lambda a, b, c: (a, b)),
            patch("aiter.moe.aiter_moe", return_value=down) as compute,
        ):
            mori_fusemoe.prepare_weights(layer)
            output = mori_fusemoe.run_moe_core(layer, mori_das.MoriFuseMoEDispatchOutput(x, scale, ids, weights))
        self.assertEqual(select.call_args.kwargs["M"], 3)
        self.assertEqual(select.call_args.kwargs["top_k"], 2)
        args = compute.call_args.kwargs
        self.assertIs(args["hidden_states"], x)
        self.assertIs(args["topk_ids"], ids)
        self.assertIs(args["topk_weights"], weights)
        self.assertIs(args["a1_scale"], scale)
        self.assertEqual(args["gemm1_limit"], 10.0)
        self.assertIs(output.hidden_states, down)

    def test_fusemoe_weight_preparation_for_supported_dispatchers(self):
        from aiter.moe import AiterMoeConfig, MoeQuantType
        from hcu_sglang.layers.quantization.compressed_moe_marlin import CompressedTensorsW8A8Int8MarlinMoEMethod
        from sglang.srt.layers.moe.utils import DeepEPMode

        for use_auto in (False, "high_only", "both"):
            normal = object.__new__(mori_das.MoriDasHighThroughputFuseMoEDispatcher)
            normal.rank, normal.num_experts, normal.num_local_experts, normal.topk = 3, 16, 2, 2
            layer = torch.nn.Module()
            layer.dispatcher = mori_das.MoriDasAutoDispatcher(DeepEPMode.AUTO, normal, Mock() if use_auto == "both" else None, ep_size=8) if use_auto else normal
            layer.moe_runner_config = SimpleNamespace(activation="silu", swiglu_limit=10.0)
            layer.w13_weight = torch.nn.Parameter(torch.zeros(2, 16, 16, dtype=torch.int8), requires_grad=False)
            layer.w2_weight = torch.nn.Parameter(torch.zeros(2, 16, 8, dtype=torch.int8), requires_grad=False)
            layer.w13_weight_scale = torch.nn.Parameter(torch.ones(2, 16, 1), requires_grad=False)
            layer.w2_weight_scale = torch.nn.Parameter(torch.ones(2, 16, 1), requires_grad=False)
            config = AiterMoeConfig(MoeQuantType.W8A8, "moe_c", {"MODE": 10204101}, True, dtype=torch.bfloat16)
            import weakref
            initial = weakref.ref(layer.w13_weight)
            with (
                patch("aiter.moe.get_aiter_moe_config", return_value=(True, config)) as select,
                patch("aiter.moe.aiter_moe_shfl_weight", side_effect=lambda a, b, c: (
                    None if a is None else a.clone(), None if b is None else b.clone(),
                )) as shuffle,
                patch("hcu_sglang.layers.quantization.compressed_moe_marlin.get_deepgemm_marlin_weight_pack_fn",
                      return_value=lambda weight: weight - 1) as pack,
            ):
                if use_auto == "both":
                    with self.assertRaisesRegex(ValueError, "distinct weight layouts"):
                        CompressedTensorsW8A8Int8MarlinMoEMethod.process_weights_after_loading(None, layer)
                    continue
                CompressedTensorsW8A8Int8MarlinMoEMethod.process_weights_after_loading(None, layer)
                CompressedTensorsW8A8Int8MarlinMoEMethod.process_weights_after_loading(None, layer)
                pack.assert_not_called()
                select.assert_called_once()
                self.assertIsNone(initial())
                self.assertEqual(shuffle.call_count, 2)
                self.assertEqual(set(dict(layer.named_buffers())), {"_mori_fusemoe_expert_map"})
                self.assertEqual(layer._mori_fusemoe_expert_map.tolist(), [-1] * 6 + [0, 1] + [-1] * 8)


    def test_auto_deepgemm_prepares_only_required_weight_layouts(self):
        from hcu_sglang.layers.quantization import compressed_moe_marlin as module
        from sglang.srt.layers.moe.utils import DeepEPMode

        for has_normal, has_ll in ((True, False), (False, True), (True, True)):
            for shuffle in (0, 1):
                with self.subTest(normal=has_normal, low_latency=has_ll, shuffle=shuffle):
                    layer = torch.nn.Module()
                    layer.dispatcher = mori_das.MoriDasAutoDispatcher(
                        DeepEPMode.AUTO, Mock() if has_normal else None,
                        Mock() if has_ll else None, ep_size=8 if has_normal else 16,
                    )
                    for name in ("w13_weight", "w2_weight"):
                        layer.register_parameter(name, torch.nn.Parameter(
                            torch.zeros(2, 8, 8, dtype=torch.int8), requires_grad=False))
                    def contiguous(weight, *, shuffle_unique):
                        return weight.add_(2)
                    def masked(weight, *, shuffle_unique):
                        return weight.add_(1)
                    with (
                        patch.object(module, "_get_deepgemm_shuffle_unique", return_value=(shuffle, 0)),
                        patch("deepgemm.marlin_i8_contiguous_weight", side_effect=contiguous) as normal_pack,
                        patch("deepgemm.marlin_i8_masked_weight", side_effect=masked) as ll_pack,
                    ):
                        module.CompressedTensorsW8A8Int8MarlinMoEMethod.process_weights_after_loading(None, layer)
                        module.CompressedTensorsW8A8Int8MarlinMoEMethod.process_weights_after_loading(None, layer)
                    use_shared = has_ll and shuffle == 1
                    self.assertEqual(normal_pack.call_count, 2 if has_normal or use_shared else 0)
                    self.assertEqual(ll_pack.call_count, 2 if has_ll and not use_shared else 0)
                    for name in ("w13_weight", "w2_weight"):
                        value = getattr(layer, name)
                        self.assertTrue((value == (1 if has_ll and not use_shared else 2)).all())
                        self.assertEqual(hasattr(layer, name + "_deepgemm"), has_normal)
                        if has_normal:
                            normal_value = getattr(layer, name + "_deepgemm")
                            self.assertTrue((normal_value == 2).all())
                            self.assertEqual(value.data_ptr() == normal_value.data_ptr(), not has_ll or use_shared)
                    self.assertTrue(layer._moridas_auto_weights_prepared)

    def test_auto_high_throughput_core_matches_contiguous_weight_layout(self):
        from hcu_sglang.layers.moe import deepep_fp8, deepep_int8
        from sglang.srt.layers.moe.utils import DeepEPMode

        dispatcher = mori_das.MoriDasAutoDispatcher(DeepEPMode.AUTO, Mock(), None, ep_size=8)
        layer = SimpleNamespace(dispatcher=dispatcher, _moridas_auto_weights_prepared=True)
        output = mori_das.DeepEPNormalDispatchOutput(None, None, None, None, [])
        with (
            patch.object(deepep_fp8, "_get_deepgemm_shuffle_unique", return_value=(1, 0)) as shuffle,
            patch.object(deepep_int8, "run_moe_core") as run,
        ):
            self.assertIs(deepep_fp8.around_run_moe_core(None, layer, output), run.return_value)
            run.assert_called_once_with(layer, output, contiguous_shuffle_unique=0)
            shuffle.assert_not_called()

    def test_masked_gemm_declares_output_buffer_write(self):
        schema = torch.ops.sglang.mori_grouped_i8_gemm_nt_masked.default._schema
        written_args = [
            arg.name
            for arg in schema.arguments
            if arg.alias_info is not None and arg.alias_info.is_write
        ]
        self.assertEqual(written_args, ["output"])
        self.assertEqual(len(schema.returns), 0)

    def test_moe_core_routes_by_dispatcher_with_both_backends_present(self):
        from hcu_sglang.layers.moe import ct_w4a8, deepep_fp8

        mori_das._enable()
        dispatcher = mori_das.MoriDasLowLatencyDispatcher(
            group=FakeGroup(),
            router_topk=2,
            num_experts=32,
            num_local_experts=2,
            hidden_size=4,
            mori_op=FakeOp(),
        )
        quant_method = SimpleNamespace(hcu_w4a8_hipc=True, hcu_ct_w4a8_hipc=True)
        mori_layer = SimpleNamespace(dispatcher=dispatcher, quant_method=quant_method)
        deepep_layer = SimpleNamespace(dispatcher=object(), quant_method=quant_method)
        output = object()
        original = Mock()
        with (
            patch.object(deepep_fp8, "_is_hcu", True),
            patch.object(mori_das, "run_moe_core") as mori_run,
            patch.object(ct_w4a8, "run_moe_core") as deepep_run,
        ):
            self.assertIs(
                deepep_fp8.around_run_moe_core(original, mori_layer, output),
                mori_run.return_value,
            )
            self.assertIs(
                deepep_fp8.around_run_moe_core(original, deepep_layer, output),
                deepep_run.return_value,
            )
        mori_run.assert_called_once_with(mori_layer, output)
        deepep_run.assert_called_once_with(deepep_layer, output)
        original.assert_not_called()

    def test_dispatch_uses_native_deepep_ll_protocol(self):
        dispatcher = mori_das.MoriDasLowLatencyDispatcher(
            group=FakeGroup(),
            router_topk=2,
            num_experts=32,
            num_local_experts=2,
            hidden_size=4,
            mori_op=FakeOp(),
        )
        topk = SimpleNamespace(
            topk_ids=torch.tensor([[0, 1], [2, -1]], dtype=torch.int64),
            topk_weights=torch.ones(2, 2),
        )
        output = dispatcher.dispatch(torch.ones(2, 4, dtype=torch.bfloat16), topk)
        self.assertEqual(output.topk_ids.dtype, torch.int32)
        self.assertEqual(output.hidden_states.dtype, torch.int8)
        self.assertEqual(output.expected_m, 3)
        combined = dispatcher.combine(
            DeepEPLLCombineInput(
                hidden_states=torch.ones(2, 3, 4, dtype=torch.bfloat16),
                topk_ids=output.topk_ids,
                topk_weights=output.topk_weights,
            )
        )
        self.assertEqual(tuple(combined.shape), (2, 4))

    def test_split_phase_keeps_mori_ops_in_b_phases(self):
        op = FakeOp()
        dispatcher = mori_das.MoriDasLowLatencyDispatcher(
            group=FakeGroup(),
            router_topk=2,
            num_experts=32,
            num_local_experts=2,
            hidden_size=4,
            mori_op=op,
        )
        topk = SimpleNamespace(
            topk_ids=torch.tensor([[0, 1], [2, -1]], dtype=torch.int64),
            topk_weights=torch.ones(2, 2),
        )

        dispatcher.dispatch_a(torch.ones(2, 4, dtype=torch.bfloat16), topk)
        self.assertEqual(dispatcher._stage, mori_das._Stage.AFTER_DISPATCH_A)
        self.assertEqual(op.dispatch_calls, 0)

        output = dispatcher.dispatch_b()
        self.assertEqual(dispatcher._stage, mori_das._Stage.AFTER_DISPATCH_B)
        self.assertEqual(op.dispatch_calls, 1)

        dispatcher.combine_a(
            DeepEPLLCombineInput(
                hidden_states=torch.ones(2, 3, 4, dtype=torch.bfloat16),
                topk_ids=output.topk_ids,
                topk_weights=output.topk_weights,
            )
        )
        self.assertEqual(dispatcher._stage, mori_das._Stage.AFTER_COMBINE_A)
        self.assertEqual(op.combine_calls, 0)

        combined = dispatcher.combine_b()
        self.assertEqual(dispatcher._stage, mori_das._Stage.INITIAL)
        self.assertEqual(op.combine_calls, 1)
        self.assertEqual(tuple(combined.shape), (2, 4))

    def test_torch_compile_keeps_communication_eager(self):
        class CompileProbeOp(FakeOp):
            def dispatch_standard_moe(self, **kwargs):
                self.dispatch_compiling = torch.compiler.is_compiling()
                return super().dispatch_standard_moe(**kwargs)

            def combine_standard_moe(self, *, input, indices, weights):
                self.combine_compiling = torch.compiler.is_compiling()
                self.combine_input = input
                return super().combine_standard_moe(
                    input=input, indices=indices, weights=weights
                )

        op = CompileProbeOp()
        dispatcher = mori_das.MoriDasLowLatencyDispatcher(
            group=FakeGroup(),
            router_topk=2,
            num_experts=32,
            num_local_experts=2,
            hidden_size=4,
            mori_op=op,
        )
        topk = SimpleNamespace(
            topk_ids=torch.tensor([[0, 1], [2, -1]], dtype=torch.int64),
            topk_weights=torch.ones(2, 2),
        )

        @torch.compile(backend="eager")
        def forward(hidden_states):
            dispatched = dispatcher.dispatch(hidden_states, topk)
            op.combine_buffer.copy_(dispatched.hidden_states)
            return dispatcher.combine(
                DeepEPLLCombineInput(
                    hidden_states=op.combine_buffer,
                    topk_ids=dispatched.topk_ids,
                    topk_weights=dispatched.topk_weights,
                )
            )

        combined = forward(torch.ones(2, 4, dtype=torch.bfloat16))
        self.assertFalse(op.dispatch_compiling)
        self.assertFalse(op.combine_compiling)
        self.assertIs(op.combine_input, op.combine_buffer)
        torch.testing.assert_close(op.combine_buffer, torch.ones_like(op.combine_buffer))
        torch.testing.assert_close(combined, torch.ones_like(combined))
        self.assertEqual(dispatcher._stage, mori_das._Stage.INITIAL)

    def test_split_phase_rejects_invalid_order(self):
        dispatcher = mori_das.MoriDasLowLatencyDispatcher(
            group=FakeGroup(),
            router_topk=2,
            num_experts=32,
            num_local_experts=2,
            hidden_size=4,
            mori_op=FakeOp(),
        )
        with self.assertRaisesRegex(RuntimeError, "expected after_dispatch_a"):
            dispatcher.dispatch_b()

    def test_empty_input_uses_one_negative_sentinel(self):
        dispatcher = mori_das.MoriDasLowLatencyDispatcher(
            group=FakeGroup(),
            router_topk=2,
            num_experts=32,
            num_local_experts=2,
            hidden_size=4,
            mori_op=FakeOp(),
        )
        topk = SimpleNamespace(
            topk_ids=torch.empty(0, 2, dtype=torch.int64),
            topk_weights=torch.empty(0, 2),
        )
        output = dispatcher.dispatch(torch.empty(0, 4, dtype=torch.bfloat16), topk)
        self.assertEqual(output.topk_ids.tolist(), [[-1, -1]])
        combined = dispatcher.combine(
            DeepEPLLCombineInput(
                hidden_states=torch.ones(2, 3, 4, dtype=torch.bfloat16),
                topk_ids=output.topk_ids,
                topk_weights=output.topk_weights,
            )
        )
        self.assertEqual(tuple(combined.shape), (0, 4))

    def test_registered_combine_buffer_is_exposed(self):
        dispatcher = mori_das.MoriDasLowLatencyDispatcher(
            group=FakeGroup(),
            router_topk=2,
            num_experts=32,
            num_local_experts=2,
            hidden_size=4,
            mori_op=FakeOp(),
        )
        self.assertTrue(dispatcher.requires_registered_combine_input_buffer())
        self.assertEqual(
            tuple(
                dispatcher.get_standard_moe_combine_input_buffer(
                    torch.bfloat16, 4
                ).shape
            ),
            (2, 3, 4),
        )

    def test_default_chunked_sync_matches_explicit_selection(self):
        kernels = SimpleNamespace(
            InterNodeV1LLChunkedSync=object(),
            InterNodeV1LLNative=object(),
        )
        mori = SimpleNamespace(
            ops=SimpleNamespace(
                EpDispatchCombineKernelType=kernels,
                EpDispatchCombineConfig=SimpleNamespace,
                EpDispatchCombineOp=lambda config: SimpleNamespace(config=config),
            )
        )
        env = {"SGLANG_MORI_DAS_CHUNKED_SYNC_IMPL": "0"}
        with (
            patch.dict(os.environ, env, clear=True),
            patch.dict(sys.modules, {"mori": mori}),
            patch.dict(mori_das._OPS, clear=True),
            patch.object(mori_das, "_initialize_shmem", return_value="test"),
        ):
            default_op = mori_das._build_op(FakeGroup(), 2, 2, 4, torch.bfloat16)
            self.assertIs(default_op.config.kernel_type, kernels.InterNodeV1LLChunkedSync)
            self.assertEqual(default_op.config.chunk_size, 32)
            self.assertEqual(default_op.config.warp_num_per_block, 8)
            self.assertFalse(default_op.config.combine_zero_copy)
            self.assertEqual(os.environ["MORI_CHUNKED_SYNC_IMPL"], "0")

            os.environ["SGLANG_MORI_DAS_KERNEL_TYPE"] = "InterNodeV1LLChunkedSync"
            explicit_op = mori_das._build_op(FakeGroup(), 2, 2, 4, torch.bfloat16)
            self.assertIs(default_op, explicit_op)

            os.environ["SGLANG_MORI_DAS_KERNEL_TYPE"] = "InterNodeV1LLNative"
            native_op = mori_das._build_op(FakeGroup(), 2, 2, 4, torch.bfloat16)
            self.assertIs(native_op.config.kernel_type, kernels.InterNodeV1LLNative)

    def test_build_op_rejects_retired_chunked_before_shmem_init(self):
        with patch.object(mori_das, "_initialize_shmem") as init_shmem:
            with self.assertRaisesRegex(ValueError, "got 'InterNodeV1LLChunked'"):
                mori_das._build_op(
                    FakeGroup(), 2, 2, 4, torch.bfloat16, kernel_name="InterNodeV1LLChunked"
                )
            init_shmem.assert_not_called()

    def test_gemm2_output_is_passed_directly_to_combine(self):
        layer = SimpleNamespace(
            w13_weight=torch.empty(0),
            w13_weight_scale=torch.ones(2, 8),
            w2_weight=torch.empty(0),
            w2_weight_scale=torch.ones(2, 4),
            moe_runner_config=SimpleNamespace(swiglu_limit=None),
        )
        topk = SimpleNamespace(
            topk_ids=torch.tensor([[0, 1], [2, -1]], dtype=torch.int64),
            topk_weights=torch.ones(2, 2),
        )
        for name, registered in (
            ("InterNodeV1LLChunkedSync", True),
            ("InterNodeV1LLNative", False),
        ):
            with self.subTest(kernel=name):
                op = FakeOp()
                op.config.kernel_type.name = name
                layer.dispatcher = mori_das.MoriDasLowLatencyDispatcher(
                    group=FakeGroup(),
                    router_topk=2,
                    num_experts=32,
                    num_local_experts=2,
                    hidden_size=4,
                    mori_op=op,
                )
                dispatch = layer.dispatcher.dispatch(
                    torch.ones(2, 4, dtype=torch.bfloat16), topk
                )
                with (
                    patch.object(
                        op,
                        "get_standard_moe_combine_input_buffer",
                        wraps=op.get_standard_moe_combine_input_buffer,
                    ) as get_buffer,
                    patch.object(
                        op, "combine_standard_moe", wraps=op.combine_standard_moe
                    ) as combine,
                    patch.object(
                        torch.ops.sglang,
                        "mori_grouped_i8_gemm_nt_masked",
                        side_effect=lambda *args: args[4].fill_(1),
                    ) as gemm,
                    patch.object(
                        torch.ops.sglang,
                        "fuse_silu_mul_quant_ep",
                        return_value=(dispatch.hidden_states, dispatch.hidden_states_scale),
                        create=True,
                    ),
                ):
                    result = mori_das.run_moe_core(layer, dispatch)
                    layer.dispatcher.combine(result)
                gemm2_output = gemm.call_args.args[4]
                self.assertEqual(gemm.call_count, 2)
                self.assertIs(result.hidden_states, gemm2_output)
                self.assertIs(combine.call_args.kwargs["input"], gemm2_output)
                self.assertEqual(gemm2_output.dtype, torch.bfloat16)
                if registered:
                    get_buffer.assert_called_once_with(dtype=torch.bfloat16, hidden_dim=4)
                    self.assertIs(gemm2_output, op.combine_buffer)
                else:
                    get_buffer.assert_not_called()
                    self.assertNotEqual(gemm2_output.data_ptr(), op.combine_buffer.data_ptr())

    def test_moe_core_selects_swiglu_quantization(self):
        unclamped = torch.tensor([[[-16.0, 18.0, -14.0, 16.0]]], dtype=torch.bfloat16)
        clamped = torch.tensor([[[-16.0, 10.0, -10.0, 10.0]]], dtype=torch.bfloat16)
        masked_m = torch.tensor([1], dtype=torch.int32)
        dispatch_output = mori_das.DeepEPLLDispatchOutput(
            hidden_states=torch.zeros(1, 1, 2, dtype=torch.int8),
            hidden_states_scale=torch.ones(1, 1, 1),
            topk_ids=torch.zeros(1, 1, dtype=torch.int32),
            topk_weights=torch.ones(1, 1),
            masked_m=masked_m,
            expected_m=1,
        )
        layer = SimpleNamespace(
            w13_weight=torch.empty(0),
            w13_weight_scale=torch.ones(1, 4),
            w2_weight=torch.empty(0),
            w2_weight_scale=torch.ones(1, 2),
            dispatcher=SimpleNamespace(
                requires_registered_combine_input_buffer=lambda: False
            ),
        )

        def gemm(hidden, _scale, _weight, _weight_scale, output, _mask, _expected):
            if output.size(-1) == 4:
                output.copy_(unclamped)
            else:
                output.copy_(hidden)

        register_envs()
        for limit, flag in ((10.0, "0"), (10.0, "1"), (None, "0"), (None, "1")):
            with self.subTest(limit=limit, fused=flag):
                layer.moe_runner_config = SimpleNamespace(swiglu_limit=limit)
                expected = clamped if limit is not None else unclamped

                def quant(gateup, mask):
                    torch.testing.assert_close(gateup, expected)
                    self.assertIs(mask, masked_m)
                    return gateup[..., :2].to(torch.int8), torch.ones(1, 1, 1)

                def fused_quant(*, input, limit, mask_m, expect_m):
                    torch.testing.assert_close(input, unclamped)
                    self.assertEqual(limit, 10.0)
                    self.assertIs(mask_m, masked_m)
                    self.assertEqual(expect_m, 1)
                    return clamped[..., :2].to(torch.int8), torch.ones(1, 1, 1)

                quant_op = Mock(side_effect=quant)
                fused_op = Mock(side_effect=fused_quant)
                with (
                    patch.dict(
                        os.environ, {"SGLANG_USE_FUSED_SILU_MUL_CLAMP_QUANT": flag}
                    ),
                    patch.dict(
                        sys.modules,
                        {
                            "lightop.activation": SimpleNamespace(
                                fuse_silu_mul_clamp_quant=fused_op
                            )
                        },
                    ),
                    patch.object(
                        torch.ops.sglang, "mori_grouped_i8_gemm_nt_masked", gemm
                    ),
                    patch.object(
                        torch.ops.sglang, "fuse_silu_mul_quant_ep", quant_op, create=True
                    ),
                ):
                    result = mori_das.run_moe_core(layer, dispatch_output)
                if limit is not None and flag == "1":
                    fused_op.assert_called_once()
                    quant_op.assert_not_called()
                else:
                    fused_op.assert_not_called()
                    quant_op.assert_called_once()
                torch.testing.assert_close(result.hidden_states, expected[..., :2])

    def test_backend_marker_is_isolated_to_mori_das(self):
        os.environ.pop(mori_das._BACKEND_ENV, None)
        self.assertFalse(
            mori_das.around_is_deepep(lambda _: False, MoeA2ABackend.CUSTOMIZED)
        )
        backend = mori_das.around_missing_backend(
            lambda cls, value: cls.NONE, MoeA2ABackend, "mori-das"
        )
        self.assertEqual(backend, MoeA2ABackend.CUSTOMIZED)
        self.assertTrue(mori_das.around_is_deepep(lambda _: False, backend))

    def test_topk_padding_uses_int32_negative_ids(self):
        class DeepGemmRunner:
            @staticmethod
            def is_deep_gemm():
                return True

        mori_das._enable()
        ids = torch.tensor([[1, 2], [0, 0]], dtype=torch.int32)
        weights = torch.ones(2, 2)
        config = SimpleNamespace(
            num_fused_shared_experts=0,
            fused_shared_experts_scaling_factor=None,
            top_k=2,
            allow_routed_experts_capture=False,
        )

        def postprocess(tensor, remap_info, count, output_int64=False):
            self.assertIsNone(remap_info)
            self.assertFalse(output_int64)
            result = tensor.clone()
            result[int(count.item()) :] = -1
            return result

        with (
            patch.object(topk_source, "_is_hcu", True),
            patch.object(topk_source, "_is_hip", True),
            patch.object(topk_source, "_is_cuda", False),
            patch.object(topk_source, "_use_aiter", False),
            patch.object(topk_source, "_use_deepgemm_moe", False),
            patch.object(
                topk_source,
                "get_moe_a2a_backend",
                return_value=MoeA2ABackend.CUSTOMIZED,
            ),
            patch.object(
                topk_source,
                "get_moe_runner_backend",
                return_value=DeepGemmRunner(),
            ),
            patch.object(
                topk_source, "has_per_rank_fused_shared_slots", return_value=False
            ),
            patch.object(
                topk_source, "is_expert_remapping_enabled", return_value=False
            ),
            patch.object(
                topk_source,
                "_biased_grouped_topk_postprocess",
                side_effect=postprocess,
            ),
            patch.object(topk_source, "_mask_topk_ids_padded_region") as mask_ids,
            patch.object(
                topk_source, "_zero_topk_weights_padded_region"
            ) as zero_weights,
        ):
            result = topk_source._post_process_topk_ids(
                topk_ids=ids,
                topk_weights=weights,
                topk_config=config,
                router_logits=torch.empty(2, 8),
                layer_id=0,
                num_token_non_padded=torch.tensor(1),
            )
        self.assertEqual(result[0].dtype, torch.int32)
        self.assertEqual(result[0].tolist(), [[1, 2], [-1, -1]])
        self.assertTrue(torch.equal(result[1], weights))
        mask_ids.assert_not_called()
        zero_weights.assert_not_called()

    def test_deepep_padding_keeps_int64_and_skips_weight_zero(self):
        class DeepGemmRunner:
            @staticmethod
            def is_deep_gemm():
                return True

        os.environ.pop(mori_das._BACKEND_ENV, None)
        ids = torch.tensor([[1, 2], [0, 0]], dtype=torch.int32)
        weights = torch.ones(2, 2)
        config = SimpleNamespace(
            num_fused_shared_experts=0,
            fused_shared_experts_scaling_factor=None,
            top_k=2,
            allow_routed_experts_capture=False,
        )

        def postprocess(tensor, remap_info, count, output_int64=False):
            self.assertTrue(output_int64)
            result = tensor.to(torch.int64)
            result[int(count.item()) :] = -1
            return result

        with (
            patch.object(topk_source, "_is_hcu", True),
            patch.object(topk_source, "_is_hip", True),
            patch.object(topk_source, "_is_cuda", False),
            patch.object(topk_source, "_use_aiter", False),
            patch.object(topk_source, "_use_deepgemm_moe", False),
            patch.object(
                topk_source,
                "get_moe_a2a_backend",
                return_value=MoeA2ABackend.DEEPEP,
            ),
            patch.object(
                topk_source,
                "get_moe_runner_backend",
                return_value=DeepGemmRunner(),
            ),
            patch.object(
                topk_source, "has_per_rank_fused_shared_slots", return_value=False
            ),
            patch.object(
                topk_source, "is_expert_remapping_enabled", return_value=False
            ),
            patch.object(
                topk_source,
                "_biased_grouped_topk_postprocess",
                side_effect=postprocess,
            ),
            patch.object(topk_source, "_mask_topk_ids_padded_region") as mask_ids,
            patch.object(
                topk_source, "_zero_topk_weights_padded_region"
            ) as zero_weights,
        ):
            result = topk_source._post_process_topk_ids(
                topk_ids=ids,
                topk_weights=weights,
                topk_config=config,
                router_logits=torch.empty(2, 8),
                layer_id=0,
                num_token_non_padded=torch.tensor(1),
            )
        self.assertEqual(result[0].dtype, torch.int64)
        self.assertEqual(result[0].tolist(), [[1, 2], [-1, -1]])
        mask_ids.assert_not_called()
        zero_weights.assert_not_called()

    def test_generic_hip_padding_still_zeros_weights(self):
        class DeepGemmRunner:
            @staticmethod
            def is_deep_gemm():
                return True

        os.environ.pop(mori_das._BACKEND_ENV, None)
        ids = torch.tensor([[1, 2], [7, 6]], dtype=torch.int32)
        weights = torch.ones(2, 2)
        config = SimpleNamespace(
            num_fused_shared_experts=0,
            fused_shared_experts_scaling_factor=None,
            top_k=2,
            allow_routed_experts_capture=False,
        )

        def mask_ids(tensor, count, fill_value=-1):
            tensor[int(count.item()) :] = fill_value

        def zero_weights(tensor, count):
            tensor[int(count.item()) :] = 0

        with (
            patch.object(topk_source, "_is_hcu", True),
            patch.object(topk_source, "_is_hip", True),
            patch.object(topk_source, "_is_cuda", False),
            patch.object(topk_source, "_use_aiter", False),
            patch.object(topk_source, "_use_deepgemm_moe", False),
            patch.object(
                topk_source,
                "get_moe_a2a_backend",
                return_value=MoeA2ABackend.NONE,
            ),
            patch.object(
                topk_source,
                "get_moe_runner_backend",
                return_value=DeepGemmRunner(),
            ),
            patch.object(
                topk_source, "has_per_rank_fused_shared_slots", return_value=False
            ),
            patch.object(
                topk_source, "is_expert_remapping_enabled", return_value=False
            ),
            patch.object(
                topk_source,
                "_mask_topk_ids_padded_region",
                side_effect=mask_ids,
            ) as mask_mock,
            patch.object(
                topk_source,
                "_zero_topk_weights_padded_region",
                side_effect=zero_weights,
            ) as zero_mock,
        ):
            result = topk_source._post_process_topk_ids(
                topk_ids=ids,
                topk_weights=weights,
                topk_config=config,
                router_logits=torch.empty(2, 8),
                layer_id=0,
                num_token_non_padded=torch.tensor(1),
            )
        self.assertEqual(result[0].tolist(), [[1, 2], [0, 0]])
        self.assertEqual(result[1].tolist(), [[1.0, 1.0], [0.0, 0.0]])
        mask_mock.assert_called_once()
        zero_mock.assert_called_once()

if __name__ == "__main__":
    unittest.main()
