from __future__ import annotations

import importlib.util
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch


@unittest.skipUnless(os.environ.get("HCU_PLUGIN_RUN_LAYER_FIX_TESTS") == "1", "requires pinned container runtime")
class LayerMoeFixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch, M, Q, C
        import torch
        from hcu_sglang.compat.aiter import bootstrap_aiter_compat
        bootstrap_aiter_compat()
        from hcu_sglang.environ import register_envs
        register_envs()
        from hcu_sglang.layers.moe import mega_moe as M
        from hcu_sglang.layers.quantization import slimquant_w4a8 as Q
        from hcu_sglang.layers.quantization import compressed_w8a8_int8_moe as C

    def test_deepgemm_prepared_weights_keep_graph_dispatch_and_capacity_rejection(self):
        experts = SimpleNamespace(_mega_moe_weights_built=True, _mega_moe_hcu_runtime="deep_gemm")
        moe = SimpleNamespace(experts=experts)
        with patch.object(M, "get_moe_a2a_backend", return_value=SimpleNamespace(is_megamoe=lambda: True)), patch.object(M, "get_hcu_mega_moe_runtime", return_value="deep_gemm"), patch.object(M, "_get_is_capture_mode" if hasattr(M, "_get_is_capture_mode") else "get_is_capture_mode", return_value=True):
            self.assertTrue(M.should_use_mega_moe(moe, torch.empty(1, 8)))
        with patch.object(M, "get_moe_a2a_backend", return_value=SimpleNamespace(is_megamoe=lambda: True)), patch.object(M, "get_hcu_mega_moe_runtime", return_value="deep_gemm"), patch.object(M, "_get_is_capture_mode" if hasattr(M, "_get_is_capture_mode") else "get_is_capture_mode", return_value=False), patch.object(M, "get_dp_global_num_tokens", return_value=[10**8]), patch.object(M, "is_dsa_enable_prefill_cp", return_value=False):
            with self.assertRaisesRegex(ValueError, "exceeds cap"):
                M.should_use_mega_moe(moe, torch.empty(1, 8))

    def test_standalone_quantizer_receives_view_of_flat_symmetric_scale_storage(self):
        x = torch.ones(3, 8)
        buf = SimpleNamespace(x=torch.empty(3, 8, dtype=torch.float8_e4m3fn), x_sf=torch.zeros(3), topk_idx=torch.empty(3, 1, dtype=torch.int64), topk_weights=torch.empty(3, 1))
        def quant(value, *, dtype, out_q, out_scale):
            self.assertEqual(out_scale.shape, (3, 1))
            self.assertEqual(out_scale.data_ptr(), buf.x_sf.data_ptr())
            out_scale.fill_(2)
        with patch.object(M, "_get_hcu_w8a8_pre_dispatch_quant", return_value=quant):
            M._prepare_standalone_megamoe_inputs(x, torch.zeros(3, 1, dtype=torch.int64), torch.ones(3, 1), buf, 3)
        torch.testing.assert_close(buf.x_sf, torch.full((3,), 2.))

    def test_ll_capability_gate_preserves_explicit_failure_and_auto_normal(self):
        provider = types.ModuleType("megamoe.dcu_megamoe_opt.v3_config")
        provider.staged_v3_capability_supported = Mock(return_value=False)
        buf = SimpleNamespace(group=SimpleNamespace(size=lambda: 8), num_experts=384, num_topk=6, hidden=4096, intermediate_hidden=2304)
        with patch.dict(sys.modules, {provider.__name__: provider}), patch.object(M, "is_dsa_enable_prefill_cp", return_value=False), patch.object(M, "_is_pd_prefill_instance", return_value=False):
            with patch.dict(os.environ, {"MEGAMOE_HCU_BACKEND": "auto"}):
                self.assertEqual(M._select_hcu_megamoe_backend(1, buf), "normal")
            with patch.dict(os.environ, {"MEGAMOE_HCU_BACKEND": "ll"}):
                with self.assertRaisesRegex(ValueError, "does not support"):
                    M._select_hcu_megamoe_backend(1, buf)
        self.assertEqual(provider.staged_v3_capability_supported.call_count, 2)

    def test_slimquant_expert_only_config_retains_bf16_dense_method(self):
        from sglang.srt.layers import linear as L
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        with patch.object(L, "get_parallel", return_value=SimpleNamespace(tp_group=None, tp_size=1, tp_rank=0)):
            layer = L.ReplicatedLinear(8, 4, bias=False, params_dtype=torch.float32)
        config = Q.SlimQuantW4A8Int8Config()
        self.assertIsInstance(config.get_quant_method(layer, "mlp"), UnquantizedLinearMethod)

    def test_compressed_int8_constructor_rejects_shuffled_aiter_without_matching_table(self):
        from compressed_tensors.quantization import QuantizationStrategy as S
        config = SimpleNamespace(strategy=S.CHANNEL)
        input_config = SimpleNamespace(strategy=S.TOKEN, dynamic=True)
        scheme = C.CompressedTensorsW8A8Int8MoE(config, input_config)
        layer = torch.nn.Module()
        scheme.create_weights(layer, 2, 64, 128, torch.bfloat16)
        layer.top_k = 2
        with patch.object(scheme, "_probe_hcu_aiter_int8_noshuffle", return_value=False), patch.object(C, "MoeRunner", side_effect=lambda backend, cfg: SimpleNamespace(runner_backend=backend)), patch.object(C, "get_moe_runner_backend", return_value=C.MoeRunnerBackend.AITER):
            scheme.create_moe_runner(layer, SimpleNamespace())
        self.assertTrue(scheme.runner.runner_backend.is_triton())
        original = layer.w13_weight
        scheme.process_weights_after_loading(layer)
        self.assertIs(layer.w13_weight, original)

    def _qwen4_int8_layer(self, backend, *, asm=False, eligible=True):
        from compressed_tensors.quantization import QuantizationStrategy as S
        scheme = C.CompressedTensorsW8A8Int8MoE(
            SimpleNamespace(strategy=S.CHANNEL), SimpleNamespace(strategy=S.TOKEN, dynamic=True)
        )
        self.assertFalse(scheme._qwen4_moe_c)
        layer = torch.nn.Module()
        layer.top_k = layer.num_experts = 2
        layer.moe_runner_config = SimpleNamespace(
            top_k=2, apply_router_weight_on_input=False, activation="silu", is_gated=True
        )
        scheme.create_weights(layer, 2, 2048, 256, torch.bfloat16, weight_loader=Mock())
        scheme._probe_hcu_aiter_int8_noshuffle = Mock(return_value=asm)
        with (
            patch.object(scheme, "_can_use_qwen4_moe_c", return_value=eligible),
            patch.object(C, "get_moe_runner_backend", return_value=backend),
            patch.object(C, "MoeRunner", side_effect=lambda kind, cfg: SimpleNamespace(runner_backend=kind, run=Mock())),
        ):
            scheme.create_moe_runner(layer, layer.moe_runner_config)
        return scheme, layer

    def test_qwen4_int8_moe_c_requires_explicit_aiter_without_asm(self):
        B = C.MoeRunnerBackend
        for backend, asm, eligible, chosen, packed in (
            (B.AITER, False, True, B.AITER, True),
            (B.AITER, True, True, B.AITER, False),
            (B.AITER, False, False, B.TRITON, False),
            (B.AUTO, False, True, B.TRITON, False),
            (B.TRITON, False, True, B.TRITON, False),
        ):
            with self.subTest(backend=backend, asm=asm, eligible=eligible):
                scheme, _ = self._qwen4_int8_layer(backend, asm=asm, eligible=eligible)
                self.assertEqual(scheme.runner.runner_backend, chosen)
                self.assertIs(scheme._qwen4_moe_c, packed)

    def test_qwen4_int8_moe_c_in_place_postload_restore_and_reload(self):
        scheme, layer = self._qwen4_int8_layer(C.MoeRunnerBackend.AITER)
        names = ("w13_weight", "w2_weight")
        params = [getattr(layer, name) for name in names]
        pointers = [w.data_ptr() for w in params]
        loaders = [w.weight_loader for w in params]

        def check_storage(packed):
            self.assertIs(layer._aiter_w8a8_int8_moe_c_weight_layout, packed)
            for name, param, pointer, loader in zip(names, params, pointers, loaders):
                self.assertIs(getattr(layer, name), param)
                self.assertEqual(param.data_ptr(), pointer)
                self.assertIs(param.weight_loader, loader)
                self.assertFalse(hasattr(param, "_hcu_aiter_moe_c_shuffled"))

        generator = torch.Generator().manual_seed(142)
        for _ in range(2):
            originals = [torch.randint(-128, 128, w.shape, dtype=torch.int8, generator=generator) for w in params]
            for w, original in zip(params, originals):
                w.copy_(original)
            scheme.process_weights_after_loading(layer)
            check_storage(True)
            packed = [w.clone() for w in params]
            scheme.process_weights_after_loading(layer)
            check_storage(True)
            for w, expected, original in zip(params, packed, originals):
                self.assertFalse(torch.equal(w, original))
                torch.testing.assert_close(w, expected)
            for _ in range(2):
                scheme.restore_weights_before_loading(layer)
                check_storage(False)
                for w, original in zip(params, originals):
                    torch.testing.assert_close(w, original)

    def test_qwen4_int8_moe_c_dispatch_uses_loaded_weights(self):
        scheme, layer = self._qwen4_int8_layer(C.MoeRunnerBackend.AITER)
        dispatch = SimpleNamespace(
            hidden_states=torch.ones(1, 2048, dtype=torch.bfloat16),
            topk_output=(torch.tensor([[0.75, 0.25]]), torch.tensor([[0, 1]], dtype=torch.int32), None),
        )
        with self.assertRaisesRegex(RuntimeError, "weights are not ready"):
            scheme.apply_weights(layer, dispatch)
        scheme.runner.run.assert_not_called()
        scheme.process_weights_after_loading(layer)
        output = scheme.apply_weights(layer, dispatch)
        self.assertIs(output, scheme.runner.run.return_value)
        scheme.runner.run.assert_called_once()
        request, info = scheme.runner.run.call_args.args
        self.assertIs(request, dispatch)
        self.assertIs(info.layer, layer)
        self.assertTrue(info.moe_c_weight_layout)
        self.assertTrue(info.require_moe_c)
        self.assertIs(info.w13_weight, layer.w13_weight)
        self.assertIs(info.w2_weight, layer.w2_weight)
        self.assertIs(info.w13_scale, layer.w13_weight_scale)
        self.assertIs(info.w2_scale, layer.w2_weight_scale)
        self.assertIsNone(info.a13_scale)
        self.assertIsNone(info.a2_scale)
        scheme.restore_weights_before_loading(layer)
        with self.assertRaisesRegex(RuntimeError, "weights are not ready"):
            scheme.apply_weights(layer, dispatch)
        scheme.runner.run.assert_called_once()

    def test_qwen4_int8_moe_c_does_not_consume_an_unshuffled_config(self):
        from aiter import moe
        from hcu_sglang.layers.moe import aiter_w4a8 as runner

        scheme, layer = self._qwen4_int8_layer(C.MoeRunnerBackend.AITER)
        scheme.process_weights_after_loading(layer)
        info = runner.get_aiter_w8a8_int8_quant_info(layer)
        inp = SimpleNamespace(
            hidden_states=torch.ones(4, 2048, dtype=torch.bfloat16),
            topk_ids=torch.zeros(4, 2, dtype=torch.int32),
        )
        asm = SimpleNamespace(
            solution_type=moe.MoeSolutionType.ASM,
            quant_type=moe.MoeQuantType.W8A8,
            need_shuffle=False,
        )
        with patch.object(moe, "get_aiter_moe_config", return_value=(True, asm)) as select:
            self.assertIs(runner._get_w8a8_moe_config(inp, info, layer.moe_runner_config), asm)
            info.require_moe_c = True
            with self.assertRaisesRegex(RuntimeError, "shuffled AITER moe_c"):
                runner._get_w8a8_moe_config(inp, info, layer.moe_runner_config)
            self.assertEqual(select.call_args.kwargs["spec_sol_type"], moe.MoeSolutionType.MOE_C)

    def test_qwen4_int8_moe_c_matches_aiter_layout(self):
        try:
            from aiter.ops.shuffle import moe_layout_shuffle_gemm2
        except ModuleNotFoundError as exc:
            if exc.name not in {"aiter", "aiter.ops", "aiter.ops.shuffle"}:
                raise
            self.skipTest("requires the AITER reference shuffle")
        scheme, layer = self._qwen4_int8_layer(C.MoeRunnerBackend.AITER)
        generator = torch.Generator().manual_seed(143)
        params = (layer.w13_weight, layer.w2_weight)
        for w in params:
            w.random_(-128, 128, generator=generator)
        expected = [moe_layout_shuffle_gemm2(w.clone()).view_as(w) for w in params]
        scheme.process_weights_after_loading(layer)
        for w, reference in zip(params, expected):
            torch.testing.assert_close(w, reference)

    def test_int8_deepgemm_postload_produces_both_layouts_for_real_dispatch_consumer(self):
        from hcu_sglang.layers.moe import deepep_int8 as I, deepep_fp8 as F, deepep_current as D
        from hcu_sglang.layers.quantization import hcu_deepgemm_w8a8_utils as W
        from compressed_tensors.quantization import QuantizationStrategy as S
        scheme = C.CompressedTensorsW8A8Int8MoE(SimpleNamespace(strategy=S.CHANNEL), SimpleNamespace(strategy=S.TOKEN, dynamic=True))
        layer = torch.nn.Module()
        scheme.create_weights(layer, 2, 256, 128, torch.bfloat16)
        layer.w13_weight.data.fill_(1)
        layer.w2_weight.data.fill_(2)
        layer.scheme = scheme
        layer.quant_method = scheme
        layer.moe_runner_config = SimpleNamespace(activation="silu", swiglu_limit=None)
        layer.deepep_mode = SimpleNamespace(is_normal=lambda: False)
        layer.dispatcher = SimpleNamespace(quant_config={}, set_quant_config=Mock())
        with patch("sglang.srt.layers.moe.get_moe_runner_backend", return_value=SimpleNamespace(is_deep_gemm=lambda: True)), patch("sglang.srt.layers.moe.get_moe_a2a_backend", return_value=SimpleNamespace(is_deepep=lambda: True)), patch.object(I, "use_int8_deepgemm_asm", return_value=True), patch.object(I, "is_hcu_pair32_int8", return_value=False):
            I.configure_layer(layer, None)
        self.assertTrue(layer.use_int8_w8a8_deepgemm)
        mode = SimpleNamespace(is_normal=lambda: False, enable_normal=lambda: True, enable_low_latency=lambda: True)
        with patch.object(W, "get_hcu_gfx_arch", return_value="gfx936"), patch.object(W, "use_int8_deepgemm_asm", return_value=True), patch("sglang.srt.layers.moe.utils.get_deepep_mode", return_value=mode), patch("deepgemm.group_gemm_weight_pack._get_current_gfx_arch", return_value="gfx936"):
            scheme.process_weights_after_loading(layer)
        self.assertFalse(hasattr(layer, "w13_weight"))
        self.assertEqual(layer._w8a8_int8_w13_weight_shape, (2, 256, 256))
        self.assertTrue(layer._w8a8_int8_deepgemm_has_contiguous)
        self.assertTrue(layer._w8a8_int8_deepgemm_has_masked)
        seen = []
        def gemm(a, weights, output, counts, expected, **kwargs):
            self.assertEqual(kwargs, {})
            self.assertEqual(weights[0].ndim, 3)
            self.assertEqual(expected, 3)
            self.assertEqual(counts.tolist(), [0, 3])
            seen.append(weights[0])
            output.fill_(len(seen))
        x = torch.ones(2, 3, 256, dtype=torch.int8)
        ids = torch.tensor([[0], [1]], dtype=torch.int64)
        output = D.DeepEPLLDispatchOutput(x, torch.ones(2, 3, 1), ids, torch.ones(2, 1), torch.tensor([0, 3], dtype=torch.int32), 99)
        with patch("deepgemm.m_grouped_w8a8_gemm_nt_masked", side_effect=gemm), patch("torch.ops.sglang.fuse_silu_mul_quant_ep", side_effect=I.fuse_silu_mul_quant_ep_wrapper), patch.object(I, "fuse_silu_mul_quant_ep", side_effect=lambda x, *args, **kw: (x[..., ::2].to(torch.int8), torch.ones(2, 3, 1))):
            combined = F.around_run_moe_core(Mock(side_effect=AssertionError("generic runner")), layer, output)
        self.assertIs(seen[0], layer.w13_weight_deepgemm_masked)
        self.assertIs(seen[1], layer.w2_weight_deepgemm_masked)
        torch.testing.assert_close(combined.hidden_states, torch.full((2, 3, 256), 2., dtype=torch.bfloat16))
        self.assertIs(combined.topk_ids, ids)
        from torch._subclasses.fake_tensor import FakeTensorMode
        with FakeTensorMode():
            fake_input = torch.empty(2, 3, 256)
            fake_q, fake_scale = torch.ops.sglang.fuse_silu_mul_quant_ep(fake_input)
            self.assertEqual(fake_q.shape, (2, 3, 128))
            self.assertEqual(fake_q.dtype, torch.int8)
            self.assertEqual(fake_scale.shape, (2, 3, 1))

    def test_int8_deepgemm_layouts_follow_dispatch_mode(self):
        from hcu_sglang.layers.quantization import hcu_deepgemm_w8a8_utils as W
        import deepgemm

        from deepgemm import group_gemm_weight_pack as packing
        for asm in (False, True):
            for normal, low_latency in [(True, False), (False, True), (True, True)]:
                with self.subTest(asm=asm, normal=normal, low_latency=low_latency):
                    originals = [torch.randint(-128, 128, (2, 256, k), dtype=torch.int8) for k in (256, 128)]
                    layer = torch.nn.Module()
                    layer.w13_weight = torch.nn.Parameter(originals[0].clone(), requires_grad=False)
                    layer.w2_weight = torch.nn.Parameter(originals[1].clone(), requires_grad=False)
                    mode = SimpleNamespace(is_normal=lambda: normal and not low_latency, enable_normal=lambda: normal, enable_low_latency=lambda: low_latency)
                    with patch.object(W, "get_hcu_gfx_arch", return_value="gfx936"), patch.object(W, "use_int8_deepgemm_asm", return_value=asm), patch("sglang.srt.layers.moe.utils.get_deepep_mode", return_value=mode), patch.object(packing, "_get_current_gfx_arch", return_value="gfx936"):
                        expected_normal = [deepgemm.marlin_i8_contiguous_weight(w.clone(), shuffle_unique=0, low_memory=True) for w in originals]
                        expected_masked = [(packing.pack_i8_weight_gfx936_asm(w.clone()) if asm else packing.pack_i8_weight_pair32(w)) for w in originals]
                        W.prepare_w8a8_int8_deepgemm_weights(layer)
                        saved = list(layer.buffers())
                        W.prepare_w8a8_int8_deepgemm_weights(layer)
                    self.assertEqual(hasattr(layer, "w13_weight_deepgemm"), normal)
                    self.assertEqual(hasattr(layer, "w13_weight_deepgemm_masked"), low_latency)
                    self.assertFalse(hasattr(layer, "w13_weight"))
                    for actual, previous in zip(layer.buffers(), saved):
                        self.assertIs(actual, previous)
                    for name, reference in zip(("w13", "w2"), expected_normal):
                        if normal:
                            torch.testing.assert_close(getattr(layer, name + "_weight_deepgemm"), reference, rtol=0, atol=0)
                    for name, reference in zip(("w13", "w2"), expected_masked):
                        if low_latency:
                            torch.testing.assert_close(getattr(layer, name + "_weight_deepgemm_masked"), reference, rtol=0, atol=0)

    def test_registered_int8_normal_dispatch_preserves_count_transfer(self):
        from hcu_sglang.layers.moe import deepep_int8 as I, deepep_fp8 as F, deepep_current as D

        for forbid_copy_engine in (False, True):
            with self.subTest(forbid_copy_engine=forbid_copy_engine):
                counts = [256, 0]
                gpu_counts = torch.tensor(counts, dtype=torch.int32)
                cpu_counts = SimpleNamespace(to=Mock(return_value=gpu_counts))
                layer = SimpleNamespace(quant_method=object(), use_int8_w8a8_deepgemm=True, use_int8_w8a8_deepgemm_asm=True, moe_runner_config=SimpleNamespace(activation="silu", swiglu_limit=None), deepep_mode=SimpleNamespace(is_normal=lambda: True), w13_weight_scale=torch.ones(2, 256, 1), w2_weight_scale=torch.ones(2, 256, 1), w13_weight_deepgemm=object(), w2_weight_deepgemm=object())
                x = torch.ones(3, 256, dtype=torch.int8)
                ids = torch.tensor([[0], [0], [0]], dtype=torch.int64)
                weights = torch.ones(3, 1)
                dispatch = D.DeepEPNormalDispatchOutput(x, torch.ones(3, 1), ids, weights, counts)
                def gemm(a, b, output, indices, *, shuffle_unique):
                    self.assertEqual(shuffle_unique, 0)
                    output.fill_(1)
                def gather(down, topk_ids, topk_weights, indices, output):
                    output.fill_(2)
                with patch.object(I, "get_offloader", return_value=SimpleNamespace(forbid_copy_engine_usage=forbid_copy_engine)), patch.object(I, "copy_list_to_gpu_no_ce", return_value=gpu_counts) as no_ce, patch.object(I, "_w8a8_int8_ep_workspace_tokens", 0), patch.object(I, "_ep_scatter_with_optional_lightop", return_value=(object(), object())) as scatter, patch("deepgemm.m_grouped_i8_gemm_nt_contiguous", side_effect=gemm) as provider, patch.object(I, "fuse_silu_mul_quant", side_effect=lambda v: (v[..., ::2].to(torch.int8), torch.ones(v.shape[0], 1))), patch.object(I, "_ep_gather_with_optional_lightop", side_effect=gather), patch("torch.tensor", return_value=cpu_counts) as tensor:
                    result = F.around_run_moe_core(Mock(side_effect=AssertionError("obsolete runner")), layer, dispatch)
                self.assertIs(scatter.call_args.args[3], gpu_counts)
                self.assertEqual(provider.call_count, 2)
                self.assertIs(result.topk_ids, ids)
                self.assertIs(result.topk_weights, weights)
                torch.testing.assert_close(result.hidden_states, torch.full((3, 256), 2., dtype=torch.bfloat16))
                if forbid_copy_engine:
                    no_ce.assert_called_once_with(counts)
                    tensor.assert_not_called()
                else:
                    no_ce.assert_not_called()
                    tensor.assert_called_once_with(counts, dtype=torch.int32, pin_memory=True, device="cpu")
                    cpu_counts.to.assert_called_once_with(device=x.device, non_blocking=True)

    def test_int8_asm_packing_rejects_invalid_shape_and_dtype(self):
        from hcu_sglang.layers.quantization import hcu_deepgemm_w8a8_utils as W
        with self.assertRaisesRegex(ValueError, "N%16"):
            W._pack_w8a8_int8_asm_masked_weight(torch.zeros(2, 17, 128, dtype=torch.int8))
        with self.assertRaisesRegex(ValueError, "must be 8-bit"):
            W._pack_w8a8_int8_asm_masked_weight(torch.zeros(2, 256, 128))

    def test_lightop_runner_preserves_explicit_zero_route_scale(self):
        from hcu_sglang.layers.moe import lightop_runner as L
        L.register_lightop_backend()
        config = SimpleNamespace(routed_scaling_factor=0., inplace=False, activation="silu", apply_router_weight_on_input=False, num_experts=1)
        runner = L.LightOpRunnerCore(config)
        value = torch.ones(2, 4)
        inputs = L.LightOpRunnerInput(value, torch.ones(2, 1), torch.zeros(2, 1, dtype=torch.int64))
        quant = L.LightOpMoeQuantInfo(torch.ones(1, 8, 4), torch.ones(1, 4, 4), torch.ones(1, 8, 1), torch.ones(1, 4, 1))
        def gemm(x, *args, **kwargs):
            self.assertEqual(kwargs["routed_scaling_factor"], 0.)
            return x * kwargs["routed_scaling_factor"]
        with patch("torch.ops.sglang.fused_experts_impl_int8_marlin", side_effect=gemm):
            output = runner.run(inputs, quant, {})
        torch.testing.assert_close(output.hidden_states, torch.zeros_like(value))

    def test_compressed_marlin_registry_constructs_source_config_lazily(self):
        from hcu_sglang.layers.quantization import registry as R
        from hcu_sglang.layers.quantization.compressed_marlin import SlimQuantCompressedTensorsMarlinConfig
        from sglang.srt.layers.quantization import get_quantization_config
        R.install_quantization_method()
        config_type = get_quantization_config("slimquant_marlin")
        config = config_type(target_scheme_map={}, ignore=[], quant_format="int-quantized", sparsity_scheme_map={}, sparsity_ignore_list=[])
        self.assertIsInstance(config, SlimQuantCompressedTensorsMarlinConfig)
        self.assertEqual(config.get_name(), "slimquant_marlin")
        self.assertEqual(config_type.override_quantization_method({"quant_method": "compressed-tensors"}, "slimquant_marlin"), "slimquant_marlin")

    @unittest.skipUnless(os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1", "requires owned GPU lane")
    def test_int8_custom_op_matches_provider_and_replays_changed_input(self):
        from hcu_sglang.layers.moe import deepep_int8 as I
        x = torch.randn(2, 4, 256, device="cuda", dtype=torch.bfloat16)
        counts = torch.tensor([2, 3], device="cuda", dtype=torch.int32)
        def run():
            return torch.ops.sglang.fuse_silu_mul_quant_ep(x, counts)
        expected = I.fuse_silu_mul_quant_ep(x, counts)
        actual = run()
        def check(a, b):
            for expert, rows in enumerate([2, 3]):
                torch.testing.assert_close(a[0][expert, :rows], b[0][expert, :rows], rtol=0, atol=0)
                torch.testing.assert_close(a[1][expert, :rows], b[1][expert, :rows], rtol=0, atol=0)
        check(actual, expected)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = run()
        x.copy_(torch.randn_like(x))
        graph.replay()
        torch.cuda.synchronize()
        check(output, I.fuse_silu_mul_quant_ep(x, counts))

    def test_dp_public_padding_class_preserves_type_and_hcu_graph_gate(self):
        from hcu_sglang.layers import dp_attention as D
        from sglang.srt.plugins.hook_registry import HookRegistry
        HookRegistry.reset()
        D.register_hooks()
        HookRegistry.apply_hooks()
        self.assertIs(D.DpPaddingMode, D.N.DpPaddingMode)
        with patch.object(D, "_dp_use_max_len", return_value=False):
            self.assertIs(D.N.DpPaddingMode.get_default_mode_in_cuda_graph(), D.N.DpPaddingMode.SUM_LEN)
        with patch.object(D, "_dp_use_max_len", return_value=True):
            self.assertIs(D.N.DpPaddingMode.get_default_mode_in_cuda_graph(), D.N.DpPaddingMode.MAX_LEN)
        backend = SimpleNamespace(is_pplx=lambda: False, is_deepep_v2=lambda: False)
        with patch("sglang.srt.layers.moe.utils.get_moe_a2a_backend", return_value=backend), patch.object(D, "dp_gather_width", return_value=4), patch.object(D, "get_flags", return_value=SimpleNamespace(dp=SimpleNamespace(max_len_with_idle=True))):
            self.assertIs(D.N.DpPaddingMode.get_dp_padding_mode(False, [0, 0, 0, 3]), D.N.DpPaddingMode.MAX_LEN)

    def test_dp_local_index_and_cp_combine_use_source_ownership(self):
        from hcu_sglang.layers import dp_attention as D
        batch = SimpleNamespace(dp_local_start_pos=None, dp_local_num_tokens=None, dp_local_token_index=1, global_num_tokens_gpu=torch.tensor([2, 3, 1]))
        start, count = D.get_dp_local_info(batch)
        self.assertEqual(start.item(), 2)
        self.assertEqual(count.item(), 3)
        data = torch.arange(24).reshape(6, 4).float()
        out = torch.empty(2, 4)
        group = SimpleNamespace(attn_cp_size=2, attn_dp_rank=1)
        with patch.object(D, "get_parallel", return_value=group), patch.object(D, "_note_dp_gather_in_prefill_graph"), patch.object(D, "tensor_model_parallel_all_reduce", side_effect=lambda x: x * 2):
            D.dp_reduce_scatter_tensor(out, data)
        torch.testing.assert_close(out, data[2:4] * 2)

    def test_dp_aiter_equal_chunk_uses_unregistered_output(self):
        from hcu_sglang.layers import dp_attention as D
        x = torch.arange(16).reshape(4, 4).float()
        out = torch.empty(2, 4)
        ca = SimpleNamespace(disabled=False, should_custom_ar=lambda x: True, reduce_scatter=Mock(side_effect=lambda x, y, **kw: y.copy_(x[:2])))
        parallel = SimpleNamespace(tp_group=SimpleNamespace(ca_comm=ca), tp_size=2)
        with patch.object(D, "_dp_use_max_len", return_value=True), patch.object(D, "get_parallel", return_value=parallel):
            self.assertTrue(D._aiter_reduce_scatter_tensor(out, x))
            self.assertFalse(D._aiter_reduce_scatter_tensor(out[:1], x))
        self.assertEqual(ca.reduce_scatter.call_args.kwargs, {"registered": False})
        torch.testing.assert_close(out, x[:2])

    def test_non_hcu_megamoe_preserves_previous_wrappers(self):
        original = Mock(return_value=object())
        marker = object()
        with patch.object(M, "_IS_HCU", False):
            self.assertIs(M.around_forward_mega_moe(original, marker), original.return_value)
        original.assert_called_once_with(marker)


if __name__ == "__main__":
    unittest.main()
