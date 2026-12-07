import os
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock, patch

import torch

from hcu_sglang.compat.aiter import bootstrap_aiter_compat
from hcu_sglang.environ import register_envs

bootstrap_aiter_compat()
register_envs()

from sglang.srt.layers.layer_boundary import prepare
from sglang.srt.layers.layer_boundary.contracts import BatchVariant
from sglang.srt.layers.layer_boundary.layout import Layout, SumGroup, TokenAxis
from sglang.srt.layers.layer_boundary.output import UnreducedOutput
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.plugins.hook_registry import HookRegistry

from hcu_sglang.layers.quantization import compressed_fp8, compressed_int8
from hcu_sglang.models.qwen import ffn_allreduce_quant as fusion


ENV = "SGLANG_HCU_QWEN38_TP2_GLUON_AR_RMS_QUANT"


def model_config(fmt, *, is_draft=False):
    name = {
        "bf16": "Qwen3.8-27B",
        "fp8": "Qwen3.8-27B-Channel-FP8",
        "int8": "Qwen3.8-27B-Channel-INT8-w8a8",
    }[fmt]
    common = dict(num_bits=8, type="float" if fmt == "fp8" else "int", symmetric=True)
    quant = dict(
        quant_method="compressed-tensors",
        config_groups={
            "group_0": {
                "input_activations": dict(common, strategy="token", dynamic=True),
                "weights": dict(common, strategy="channel", dynamic=False),
            }
        },
    )
    text = SimpleNamespace(
        model_type="qwen3_5_text",
        hidden_size=5120,
        intermediate_size=17408,
        num_hidden_layers=64,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        full_attention_interval=4,
        num_nextn_predict_layers=1,
    )
    field = "quantization_config" if fmt == "fp8" else "compression_config"
    config = SimpleNamespace(
        architectures=[
            "Qwen3_5ForCausalLMMTP" if is_draft else "Qwen3_5ForConditionalGeneration"
        ],
        model_type="qwen3_5",
        text_config=text,
        num_nextn_predict_layers=1,
        **({field: quant} if fmt != "bf16" else {}),
    )
    return SimpleNamespace(
        model_path="/models/" + name,
        hf_config=config,
        dtype=torch.bfloat16,
        quantization=None if fmt == "bf16" else "compressed-tensors",
    )


class QwenFfnAllReduceQuantTests(TestCase):
    def test_default_and_opt_out(self):
        for value, enabled in ((None, True), ("1", True), ("0", False)):
            with (
                self.subTest(value=value),
                patch.dict(os.environ),
                patch.object(fusion, "is_hcu", return_value=True),
                patch.object(HookRegistry, "register") as register,
            ):
                if value is None:
                    os.environ.pop(ENV, None)
                else:
                    os.environ[ENV] = value
                fusion.register()
                self.assertEqual(
                    [call.args[1] for call in register.call_args_list],
                    [
                        fusion.around_layer_fusions,
                        fusion.around_gdn_input_proj,
                        fusion.around_load_model,
                        fusion.around_destroy,
                    ]
                    if enabled
                    else [],
                )

    def test_checkpoint_identity_and_scheme_must_agree(self):
        for fmt in ("int8", "fp8"):
            with self.subTest(fmt=fmt):
                cfg = model_config(fmt)
                self.assertEqual(fusion._checkpoint_format(cfg), fmt)
                for wrong in (
                    cfg.model_path.replace("3.8", "3.5"),
                    cfg.model_path + "-copy",
                    cfg.model_path.replace("27B", "35B"),
                    "/models/Qwen3.8-27B",
                ):
                    with patch.object(cfg, "model_path", wrong):
                        self.assertIsNone(fusion._checkpoint_format(cfg))
                with patch.object(
                    cfg.hf_config,
                    "architectures",
                    ["Qwen3_5MoeForConditionalGeneration"],
                ):
                    self.assertIsNone(fusion._checkpoint_format(cfg))
                with patch.object(
                    cfg.hf_config.text_config, "intermediate_size", 10240
                ):
                    self.assertIsNone(fusion._checkpoint_format(cfg))
                quant = (
                    getattr(cfg.hf_config, "compression_config", None)
                    or cfg.hf_config.quantization_config
                )
                spec = quant["config_groups"]["group_0"]["input_activations"]
                for changed in (
                    dict(num_bits=4),
                    dict(dynamic=False),
                    dict(strategy="tensor"),
                    dict(type="int" if fmt == "fp8" else "float"),
                    dict(symmetric=False),
                ):
                    with patch.dict(spec, changed):
                        self.assertIsNone(fusion._checkpoint_format(cfg))

    def test_bf16_checkpoint_declines_quantization_metadata(self):
        cfg = model_config("bf16")
        self.assertEqual(fusion._checkpoint_format(cfg), "bf16")
        for owner in (cfg.hf_config, cfg.hf_config.text_config):
            for field in ("quantization_config", "compression_config"):
                with (
                    self.subTest(owner=owner, field=field),
                    patch.object(owner, field, {}, create=True),
                ):
                    self.assertIsNone(fusion._checkpoint_format(cfg))

    def test_topology_draft_and_lora_use_original_loader(self):
        parallel = SimpleNamespace(
            tp_size=2,
            attn_tp_size=2,
            pp_size=1,
            attn_dp_size=1,
            attn_cp_size=1,
            moe_ep_size=1,
        )
        args = SimpleNamespace(
            nnodes=1,
            dp_size=1,
            pp_size=1,
            enable_lora=False,
            lora_paths=None,
            enable_two_batch_overlap=False,
            enable_single_batch_overlap=False,
            enable_pdmux=False,
            enable_quant_communications=False,
            enable_deterministic_inference=False,
            rl_on_policy_target=None,
        )
        runner = SimpleNamespace(
            is_draft_worker=False,
            device="cuda",
            model_config=model_config("int8"),
            server_args=args,
        )
        args.model_path = runner.model_config.model_path
        with patch("sglang.srt.runtime_context.get_parallel", return_value=parallel):
            self.assertEqual(fusion._runner_format(runner), "int8")
            for owner, name, value in (
                (runner, "is_draft_worker", True),
                (runner, "device", "cpu"),
                (parallel, "tp_size", 4),
                (parallel, "attn_tp_size", 1),
                (parallel, "pp_size", 2),
                (args, "enable_lora", True),
                (args, "enable_two_batch_overlap", True),
                (args, "enable_quant_communications", True),
                (args, "nnodes", 2),
                (args, "dp_size", 2),
            ):
                original = Mock()
                with (
                    self.subTest(name=name),
                    patch.object(owner, name, value),
                    patch.object(fusion, "_bind_model") as bind,
                ):
                    self.assertIs(
                        fusion.around_load_model(original, runner),
                        original.return_value,
                    )
                    original.assert_called_once_with(runner)
                    bind.assert_not_called()
            runner.is_draft_worker = True
            runner.model_config = model_config("int8", is_draft=True)
            self.assertEqual(fusion._runner_format(runner), "int8")
            with patch.object(args, "model_path", "/standalone/" + args.model_path.rsplit("/", 1)[1]):
                self.assertIsNone(fusion._runner_format(runner))
            with patch.object(runner.model_config.hf_config, "num_nextn_predict_layers", 2):
                self.assertIsNone(fusion._runner_format(runner))
            runner.is_draft_worker = False
            runner.model_config = model_config("bf16")
            self.assertEqual(fusion._runner_format(runner), "bf16")
            for attr, value in (
                ("dtype", torch.float16),
                ("quantization", "compressed-tensors"),
            ):
                with patch.object(runner.model_config, attr, value):
                    self.assertIsNone(fusion._runner_format(runner))

    def test_draft_extend_is_scoped_to_the_draft_provider(self):
        x = torch.ones(2, 16, dtype=torch.bfloat16)
        norm = SimpleNamespace(weight=x[0], variance_epsilon=1e-6)
        layout = Layout(frozenset())
        plan = SimpleNamespace(
            norm=norm,
            incoming_residual_rows=layout,
            variant_for=lambda _: BatchVariant.ORDINARY,
            path_for=lambda _: SimpleNamespace(entry=SimpleNamespace(input_rows=layout)),
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.DRAFT_EXTEND_V2)
        for is_draft in (False, True):
            backend = fusion.FfnAllReduceQuant("int8", is_draft=is_draft)
            codes = x.to(torch.int8)
            backend.comm = Mock()
            backend.comm.try_forward.return_value = (codes, torch.ones(2, 1), x)
            (candidate,) = backend.ffn_input_fusions(plan)
            result = candidate.run(x, x, batch)
            if is_draft:
                self.assertIs(result[0].activation, codes)
                backend.comm.try_forward.assert_called_once_with(x, x, norm.weight, 1e-6)
            else:
                self.assertIsNone(result)
                backend.comm.try_forward.assert_not_called()

    def test_group_destroys_target_and_draft_workspaces(self):
        target = Mock()
        draft = Mock()
        group = SimpleNamespace(_hcu_qwen38_tp2_comm=target, _hcu_qwen38_mtp_tp2_comm=draft)
        original = Mock()
        self.assertIs(fusion.around_destroy(original, group), original.return_value)
        target.close.assert_called_once_with()
        draft.close.assert_called_once_with()
        original.assert_called_once_with(group)
        self.assertEqual(vars(group), {})

    def test_resolved_norm_method(self):
        from sglang.srt.layers.layernorm import GemmaRMSNorm

        norm = GemmaRMSNorm(16)
        for name in ("forward_cuda", "forward_hip", "forward_native"):
            method = getattr(norm, name)
            with (
                self.subTest(method=name),
                patch.object(norm, "_forward_method", method),
            ):
                self.assertEqual(fusion._uses_cuda_norm(norm), name == "forward_cuda")
            with (
                patch.object(norm, "_forward_method", None),
                patch.object(norm, "dispatch_forward", return_value=method),
            ):
                self.assertEqual(fusion._uses_cuda_norm(norm), name == "forward_cuda")

    def test_only_matching_norm_backend_can_fuse(self):
        from sgl_kernel import layernorm as adapter
        from sglang.kernels import fused_op
        from sglang.srt.layers import layernorm
        from hcu_sglang.layers import qwen_rms_int8

        policy = SimpleNamespace(
            comm=SimpleNamespace(enable_aiter_allreduce_fusion=False)
        )
        with ExitStack() as stack:
            stack.enter_context(
                patch.dict(os.environ, {"HCU_FUSED_ADD_RMS_IMPL": "auto"})
            )
            stack.enter_context(
                patch("sglang.srt.runtime_context.get_exec", return_value=policy)
            )
            stack.enter_context(patch.object(qwen_rms_int8, "enabled", False))
            stack.enter_context(
                patch.object(fused_op, "get_fused_op_backend", return_value=None)
            )
            if not hasattr(layernorm, "gemma_fused_add_rmsnorm"):
                for fmt in ("int8", "fp8"):
                    self.assertIn(
                        "could not identify", fusion._norm_input_dtype(fmt)[1]
                    )
                return
            stack.enter_context(
                patch.object(
                    layernorm,
                    "gemma_fused_add_rmsnorm",
                    adapter.gemma_fused_add_rmsnorm,
                )
            )
            stack.enter_context(
                patch.object(adapter, "_resolve_fused_add_impl", return_value="triton")
            )
            stack.enter_context(patch.object(adapter, "HAS_TRITON", True))
            for fmt in ("fp8", "int8"):
                self.assertEqual(fusion._norm_input_dtype(fmt), (torch.bfloat16, None))
                with patch.object(adapter, "_resolve_fused_add_impl", return_value="lightop"):
                    self.assertEqual(fusion._norm_input_dtype(fmt), (torch.float32, None))
                    with patch.dict(os.environ, {"HCU_FUSED_ADD_RMS_IMPL": "lightop"}):
                        self.assertIsNone(fusion._norm_input_dtype(fmt)[0])
            for owner, name, other in (
                (adapter, "_resolve_fused_add_impl", lambda: "unknown"),
                (adapter, "HAS_TRITON", False),
                (layernorm, "gemma_fused_add_rmsnorm", Mock()),
                (fused_op, "get_fused_op_backend", lambda: "torch"),
                (policy.comm, "enable_aiter_allreduce_fusion", True),
            ):
                with self.subTest(name=name), patch.object(owner, name, other):
                    self.assertIsNotNone(fusion._norm_input_dtype("fp8")[1])
                    self.assertIsNotNone(fusion._norm_input_dtype("int8")[1])
            with patch.object(qwen_rms_int8, "enabled", True):
                self.assertIsNotNone(fusion._norm_input_dtype("int8")[1])
                self.assertEqual(fusion._norm_input_dtype("fp8"), (torch.bfloat16, None))

    def test_bind_agrees_with_peer_on_norm_precision(self):
        from hcu_sglang.kernels.communication import tp2_gemma_quant
        from sglang.srt.layers.layernorm import GemmaRMSNorm
        from sglang.srt.models.qwen2_moe import Qwen2MoeMLP

        group = SimpleNamespace(device=torch.device("cuda", 0), world_size=2, cpu_group=object())
        norm = GemmaRMSNorm(16)
        mlp = Qwen2MoeMLP.__new__(Qwen2MoeMLP)
        torch.nn.Module.__init__(mlp)
        mlp.gate_up_proj = torch.nn.Identity()
        first = fusion.FfnAllReduceQuant("int8")
        provider = fusion.FfnAllReduceQuant("int8")
        modules = []
        for index, backend in enumerate((first, provider)):
            attn = SimpleNamespace(
                plan=SimpleNamespace(fusions=backend, enters_stack=index == 0), norm=norm
            )
            module = SimpleNamespace(
                ffn_boundary=SimpleNamespace(plan=SimpleNamespace(fusions=backend), norm=norm),
                attn_boundary=attn,
                mlp=mlp,
                linear_attn=SimpleNamespace(in_proj_qkvz=Mock(), in_proj_ba=Mock()),
            )
            modules.append((f"layer.{index}", module))
        runner = SimpleNamespace(model=Mock(), is_draft_worker=False)
        runner.model.named_modules.return_value = modules
        with (
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(attn_tp_group=group, tp_group=group),
            ),
            patch.object(fusion, "get_gcn_arch", return_value="gfx936"),
            patch.object(fusion, "_norm_input_dtype", return_value=(torch.float32, None)),
            patch.object(fusion, "_accepts_projection", return_value=True),
            patch("hcu_sglang.models.qwen.final_allreduce_norm.terminal_binding", return_value=None),
            patch.object(norm, "_forward_method", norm.forward_cuda),
            patch.object(tp2_gemma_quant, "AllReduceGemmaRMSNormPerTokenQuant") as kernel,
        ):
            for peer_dtype in (torch.bfloat16, torch.float32):
                def gather(peers, local, group):
                    arch, fmt, weights, dtype, available, active, aiter = local
                    self.assertIs(dtype, torch.float32)
                    peers[:] = [local, (arch, fmt, weights, peer_dtype, available, active, aiter)]

                with patch.object(torch.distributed, "all_gather_object", side_effect=gather):
                    fusion._bind_model(runner, "int8")
                if peer_dtype is torch.bfloat16:
                    kernel.assert_not_called()
                    self.assertIsNone(provider.comm)
                else:
                    kernel.assert_called_once_with(
                        group.cpu_group, group.device, quant_dtype=torch.int8,
                        weight_dtype=norm.weight.dtype, norm_input_dtype=torch.float32,
                    )
                    self.assertIs(provider.comm, kernel.return_value)
                    self.assertIs(first.comm, provider.comm)
                    self.assertIsNone(first.attention_projection)
                    self.assertEqual(provider.attention_projection, "in_proj_qkvz")
                    self.assertIs(provider.tp_group, group)

    def test_gdn_projection_preserves_existing_specialized_paths(self):
        gdn = SimpleNamespace(
            in_proj_qkvz=Mock(), in_proj_ba=Mock(), alt_stream=None, _fused_in_proj_weight=None
        )
        module = SimpleNamespace(linear_attn=gdn)
        with patch.object(fusion, "_accepts_projection", return_value=True) as accepts:
            self.assertEqual(fusion._attention_projection(module, "fp8"), "in_proj_qkvz")
            accepts.assert_called_once_with(gdn.in_proj_qkvz, "fp8")
            for name, other in (
                ("alt_stream", object()),
                ("_fused_in_proj_weight", object()),
                ("in_proj_ba", None),
            ):
                with self.subTest(name=name), patch.object(gdn, name, other):
                    self.assertIsNone(fusion._attention_projection(module, "fp8"))

    def test_bf16_gdn_projection_keeps_packed_and_multistream_paths(self):
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        qkvz, ba = (
            SimpleNamespace(
                weight=torch.empty(1, dtype=torch.bfloat16), quant_method=UnquantizedLinearMethod()
            )
            for _ in range(2)
        )
        module = SimpleNamespace(
            linear_attn=SimpleNamespace(
                in_proj_qkvz=qkvz, in_proj_ba=ba, alt_stream=object(), _fused_in_proj_weight=object()
            )
        )
        self.assertEqual(fusion._attention_projection(module, "bf16"), "in_proj_qkvz")
        with patch.object(ba, "quant_method", object()):
            self.assertIsNone(fusion._attention_projection(module, "bf16"))

    def test_bf16_boundary_returns_plain_norm_output(self):
        x = torch.ones(2, 16, dtype=torch.bfloat16)
        residual = x * 2
        normalized, updated = x * 3, x * 4
        norm = SimpleNamespace(weight=x[0], variance_epsilon=1e-6)
        plan = SimpleNamespace(
            norm=norm,
            variant_for=lambda batch: BatchVariant.ORDINARY,
            path_for=lambda batch: SimpleNamespace(
                entry=SimpleNamespace(input_rows=Layout(frozenset()))
            ),
        )
        group = Mock()
        owed = UnreducedOutput(partial=x, group=group)
        for projection, mode, is_draft in (
            ("gate_up_proj", ForwardMode.TARGET_VERIFY, False),
            ("gate_up_proj", ForwardMode.DRAFT_EXTEND_V2, True),
            ("qkv_proj", ForwardMode.TARGET_VERIFY, False),
            ("in_proj_qkvz", ForwardMode.EXTEND, False),
        ):
            with self.subTest(projection=projection, mode=mode):
                backend = fusion.FfnAllReduceQuant("bf16", is_draft=is_draft)
                kernel = Mock(return_value=(normalized, updated))
                backend.comm = SimpleNamespace(try_forward=kernel)
                batch = SimpleNamespace(forward_mode=mode)
                if projection == "gate_up_proj":
                    activation, result = backend._run(plan, x, residual, batch)
                else:
                    backend.tp_group = group
                    backend.attention_projection = projection
                    (read,) = backend.attn_input_fusions(plan)
                    activation, result = read(owed, residual, batch, None)
                self.assertIs(activation, normalized)
                self.assertIs(result, updated)
                kernel.assert_called_once_with(x, residual, norm.weight, 1e-6, quantize=False)
                if projection == "in_proj_qkvz":
                    original, layer = Mock(), Mock()
                    self.assertIs(
                        fusion.around_gdn_input_proj(original, layer, activation), original.return_value
                    )
                    original.assert_called_once_with(layer, normalized)
        group.all_reduce.assert_not_called()

    def test_interlayer_quantized_input_reaches_its_projection(self):
        layout = Layout(frozenset())
        x = torch.ones(2, 16, dtype=torch.bfloat16)
        residual = x * 2
        norm = SimpleNamespace(weight=x[0], variance_epsilon=1e-6)
        plan = SimpleNamespace(
            norm=norm,
            variant_for=lambda batch: BatchVariant.ORDINARY,
            path_for=lambda batch: SimpleNamespace(entry=SimpleNamespace(input_rows=layout)),
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        group = Mock()
        owed = UnreducedOutput(partial=x, group=group)
        scale = torch.ones(2, 1)
        updated = x * 3
        normalized = x * 4
        for fmt, dtype, packet in (
            ("int8", torch.int8, compressed_int8.PrequantizedInt8Input),
            ("fp8", torch.float8_e4m3fn, fusion.PrequantizedFp8Input),
        ):
            for projection in ("qkv_proj", "in_proj_qkvz"):
                with self.subTest(fmt=fmt, projection=projection):
                    backend = fusion.FfnAllReduceQuant(fmt)
                    backend.tp_group = group
                    backend.attention_projection = projection
                    backend.comm = Mock()
                    codes = x.to(dtype)
                    kernel = backend.comm.try_forward
                    kernel.return_value = (codes, scale, updated)
                    kwargs = {}
                    if projection == "in_proj_qkvz":
                        kernel.return_value += (normalized,)
                        kwargs["emit_bf16"] = True
                    (read,) = backend.attn_input_fusions(plan)
                    activation, result = read(owed, residual, batch, None)
                    self.assertIs(result, updated)
                    kernel.assert_called_once_with(x, residual, norm.weight, 1e-6, **kwargs)
                    group.all_reduce.assert_not_called()
                    if projection == "in_proj_qkvz":
                        self.assertIsInstance(activation, fusion.GdnProjectionInput)
                        qkvz, ba = Mock(), Mock()
                        layer = SimpleNamespace(
                            in_proj_qkvz=Mock(return_value=(qkvz, None)),
                            in_proj_ba=Mock(return_value=(ba, None)),
                        )
                        original = Mock()
                        self.assertEqual(
                            fusion.around_gdn_input_proj(original, layer, activation), (qkvz, ba)
                        )
                        layer.in_proj_qkvz.assert_called_once_with(activation.quantized)
                        layer.in_proj_ba.assert_called_once_with(normalized)
                        original.assert_not_called()
                        activation = activation.quantized
                    self.assertIsInstance(activation, packet)
                    self.assertIs(activation.activation, codes)
                    self.assertIs(activation.scale, scale)
                    self.assertIs(activation.dtype, x.dtype)

    def test_interlayer_declines_incompatible_pending_work(self):
        x = torch.ones(2, 16, dtype=torch.bfloat16)
        norm = SimpleNamespace(weight=x[0], variance_epsilon=1e-6)
        layout = Layout(frozenset())
        plan = SimpleNamespace(
            norm=norm,
            variant_for=lambda batch: BatchVariant.ORDINARY,
            path_for=lambda batch: SimpleNamespace(entry=SimpleNamespace(input_rows=layout)),
        )
        group = Mock()
        owed = UnreducedOutput(partial=x, group=group)
        backend = fusion.FfnAllReduceQuant("fp8")
        backend.tp_group = group
        backend.attention_projection = "qkv_proj"
        backend.comm = Mock()
        (read,) = backend.attn_input_fusions(plan)
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        mover = Mock()
        for partial, residual, post in (
            (x, x, None),
            (owed, None, None),
            (owed, x, x),
            (UnreducedOutput(partial=x, group=Mock()), x, None),
            (UnreducedOutput(partial=x, group=group, reduce_to_dp_local=mover), x, None),
        ):
            self.assertIsNone(read(partial, residual, batch, post))
        for key, value in (("attention_projection", None), ("comm", None)):
            with patch.object(backend, key, value):
                self.assertIsNone(read(owed, x, batch, None))
        with patch.object(batch, "forward_mode", ForwardMode.IDLE):
            self.assertIsNone(read(owed, x, batch, None))
        backend.comm.try_forward.assert_not_called()
        group.all_reduce.assert_not_called()
        mover.assert_not_called()
        backend.comm.try_forward.return_value = None
        self.assertIsNone(read(owed, x, batch, None))
        backend.comm.try_forward.assert_called_once_with(x, x, norm.weight, 1e-6)
        group.all_reduce.assert_not_called()
        original = Mock()
        layer = Mock()
        for plain in (x, (x, x, x)):
            self.assertIs(fusion.around_gdn_input_proj(original, layer, plain), original.return_value)
            original.assert_called_with(layer, plain)
        layer.in_proj_qkvz.assert_not_called()
        layer.in_proj_ba.assert_not_called()

    def test_boundary_consumes_exactly_one_sum(self):
        x = torch.ones(2, 16, dtype=torch.bfloat16)
        residual = x * 3
        raw = x[0]
        norm = Mock(
            weight=raw, variance_epsilon=1e-6, side_effect=lambda h, r: (h + r, r)
        )
        layout = Layout(frozenset())
        plan = SimpleNamespace(
            norm=norm,
            incoming_residual_rows=layout,
            variant_for=lambda batch: BatchVariant.ORDINARY,
            path_for=lambda batch: SimpleNamespace(
                entry=SimpleNamespace(input_rows=layout)
            ),
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        projection = SimpleNamespace(weight=x, weight_scale=raw)
        for fmt in ("int8", "fp8"):
            with self.subTest(fmt=fmt):
                backend = fusion.FfnAllReduceQuant(fmt)
                backend.comm = Mock()
                codes = x.to(torch.int8 if fmt == "int8" else torch.float8_e4m3fn)
                scale = torch.ones(2, 1)
                updated = x * 5
                kernel = backend.comm.try_forward
                kernel.return_value = codes, scale, updated
                (candidate,) = backend.ffn_input_fusions(plan)
                self.assertIs(candidate.completes, SumGroup.ATTN_TP)
                with patch.object(
                    prepare, "attn_tp_all_reduce", side_effect=lambda h, *a, **k: h * 2
                ) as ar:

                    def prepare_input():
                        return prepare._reduce_update_read(
                            x,
                            residual,
                            batch,
                            norm,
                            gathers_residual=False,
                            fusions=(candidate.run,),
                        )

                    activation, result = prepare_input()
                    ar.assert_not_called()
                    kernel.assert_called_once_with(x, residual, raw, 1e-6)
                    self.assertIs(updated, result)
                    if fmt == "int8":
                        with (
                            patch.object(
                                compressed_int8, "per_token_quant_int8"
                            ) as requant,
                            patch.object(compressed_int8.ops, "triton_scaled_mm") as mm,
                        ):
                            compressed_int8.apply_weights(
                                SimpleNamespace(w8a8_strategy=1),
                                projection,
                                activation,
                                None,
                            )
                            requant.assert_not_called()
                            self.assertIs(mm.call_args.args[0], codes)
                            self.assertIs(mm.call_args.args[2], scale)
                    else:
                        with (
                            patch.object(compressed_fp8, "_is_hcu", True),
                            patch.object(
                                compressed_fp8, "_use_lightop_channel_fp8", False
                            ),
                            patch.object(compressed_fp8.Q, "apply_fp8_linear") as mm,
                        ):
                            compressed_fp8.apply_weights(
                                SimpleNamespace(), projection, activation
                            )
                            q, s = mm.call_args.kwargs["input"]
                            self.assertIs(q, codes)
                            self.assertIs(s, scale)
                            self.assertIs(
                                mm.call_args.kwargs["pre_quant_output_dtype"], x.dtype
                            )
                    kernel.return_value = None
                    baseline, _ = prepare_input()
                    ar.assert_called_once()
                    self.assertEqual(kernel.call_count, 2)
                    torch.testing.assert_close(baseline, updated)
                with patch.object(
                    plan,
                    "incoming_residual_rows",
                    Layout(frozenset({TokenAxis.ATTN_TP})),
                ):
                    self.assertFalse(backend.ffn_input_fusions(plan))


if __name__ == "__main__":
    main()
