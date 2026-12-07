# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging
import os
from contextvars import ContextVar
from functools import lru_cache, partial
from pathlib import Path
from typing import NamedTuple

import torch

from hcu_sglang.utils.detection import get_gcn_arch, is_hcu


logger = logging.getLogger(__name__)
_loading_format = ContextVar("qwen38_ffn_allreduce_quant_format", default=None)
_CHECKPOINTS = {
    "Qwen3.8-27B": "bf16",
    "Qwen3.8-27B-Channel-INT8-w8a8": "int8",
    "Qwen3.8-27B-Channel-FP8": "fp8",
}
_COMM_ATTRIBUTES = {"target": "_hcu_qwen38_tp2_comm", "MTP draft": "_hcu_qwen38_mtp_tp2_comm"}


class PrequantizedFp8Input(NamedTuple):
    activation: torch.Tensor
    scale: torch.Tensor
    dtype: torch.dtype

    @property
    def shape(self):
        return self.activation.shape


class GdnProjectionInput(NamedTuple):
    normalized: torch.Tensor
    quantized: tuple


def around_gdn_input_proj(original, layer, hidden_states):
    if not isinstance(hidden_states, GdnProjectionInput):
        return original(layer, hidden_states)
    qkvz, _ = layer.in_proj_qkvz(hidden_states.quantized)
    ba, _ = layer.in_proj_ba(hidden_states.normalized)
    return qkvz, ba


def _checkpoint_format(model_config, *, is_draft=False):
    model_path = Path(model_config.model_path)
    fmt = _CHECKPOINTS.get(model_path.name)
    if fmt is None or (
        not model_path.anchor
        and len(model_path.parts) > 1
        and not model_path.is_dir()
        and model_path.parent.as_posix() != "hygon"
    ):
        return None
    hf = model_config.hf_config
    text = getattr(hf, "text_config", None)
    architecture = "Qwen3_5ForCausalLMMTP" if is_draft else "Qwen3_5ForConditionalGeneration"
    if (
        getattr(hf, "model_type", None) != "qwen3_5"
        or getattr(hf, "architectures", None) != [architecture]
        or (is_draft and getattr(hf, "num_nextn_predict_layers", None) != 1)
        or getattr(text, "model_type", None) != "qwen3_5_text"
        or getattr(text, "hidden_size", None) != 5120
        or getattr(text, "intermediate_size", None) != 17408
        or getattr(text, "num_hidden_layers", None) != 64
        or getattr(text, "num_attention_heads", None) != 24
        or getattr(text, "num_key_value_heads", None) != 4
        or getattr(text, "head_dim", None) != 256
        or getattr(text, "full_attention_interval", None) != 4
    ):
        return None
    config = getattr(hf, "quantization_config", None)
    if config is None:
        config = getattr(hf, "compression_config", None)
    if fmt == "bf16":
        if any(
            getattr(text, name, None) is not None
            for name in ("quantization_config", "compression_config")
        ):
            return None
        return fmt if config is None else None
    if hasattr(config, "to_dict"):
        config = config.to_dict()
    if not isinstance(config, dict) or config.get("quant_method") != "compressed-tensors":
        return None
    groups = config.get("config_groups", {})
    if not isinstance(groups, dict) or len(groups) != 1:
        return None
    group = next(iter(groups.values()))
    if not isinstance(group, dict):
        return None
    kind = "float" if fmt == "fp8" else "int"
    for name, strategy, dynamic in (
        ("input_activations", "token", True),
        ("weights", "channel", False),
    ):
        spec = group.get(name)
        if not isinstance(spec, dict) or (
            spec.get("num_bits"),
            spec.get("type"),
            spec.get("strategy"),
            spec.get("dynamic"),
            spec.get("symmetric"),
        ) != (8, kind, strategy, dynamic, True):
            return None
    return fmt


def _runner_format(runner):
    if runner.device != "cuda":
        return None
    is_draft = runner.is_draft_worker
    fmt = _checkpoint_format(runner.model_config, is_draft=is_draft)
    if fmt is None:
        return None
    if fmt == "bf16" and (
        runner.model_config.dtype != torch.bfloat16
        or runner.model_config.quantization is not None
    ):
        return None
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    args = runner.server_args
    if is_draft and (
        args.pp_size != 1
        or Path(args.model_path).resolve() != Path(runner.model_config.model_path).resolve()
    ):
        return None
    if (
        parallel.tp_size != 2
        or parallel.attn_tp_size != 2
        or parallel.pp_size != 1
        or parallel.attn_dp_size != 1
        or parallel.attn_cp_size != 1
        or parallel.moe_ep_size != 1
        or args.nnodes != 1
        or args.dp_size != 1
        or args.enable_lora
        or args.lora_paths
        or args.enable_two_batch_overlap
        or args.enable_single_batch_overlap
        or args.enable_pdmux
        or args.enable_quant_communications
        or args.enable_deterministic_inference
        or args.rl_on_policy_target is not None
    ):
        return None
    return fmt


def _accepts_projection(projection, fmt):
    if projection is None:
        return False
    if fmt == "bf16":
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        return (
            type(getattr(projection, "quant_method", None)) is UnquantizedLinearMethod
            and getattr(getattr(projection, "weight", None), "dtype", None) == torch.bfloat16
        )
    if fmt == "fp8":
        from hcu_sglang.layers.qwen_rms_fp8 import _accepts_fusion

        return _accepts_fusion(projection)
    from hcu_sglang.layers.qwen_rms_int8 import _accepts_fusion

    return _accepts_fusion(projection) and projection.weight.dtype == torch.int8


def _norm_input_dtype(fmt):
    from sglang.srt.runtime_context import get_exec

    if get_exec().comm.enable_aiter_allreduce_fusion:
        return None, "AITER AllReduce + RMSNorm is enabled"
    if fmt == "int8":
        from hcu_sglang.layers import qwen_rms_int8

        if qwen_rms_int8.enabled:
            return None, "Qwen LightOp RMSNorm + INT8 is enabled"
    requested = os.getenv("HCU_FUSED_ADD_RMS_IMPL", "auto").strip().lower()
    if requested not in ("", "auto", "triton"):
        return None, f"HCU_FUSED_ADD_RMS_IMPL={requested}"
    try:
        from sgl_kernel import layernorm as adapter
        from sglang.kernels.fused_op import get_fused_op_backend
        from sglang.srt.layers import layernorm

        forced = get_fused_op_backend()
        if forced is not None:
            return None, f"SGLang fused-op backend={forced}"
        if layernorm.gemma_fused_add_rmsnorm is not adapter.gemma_fused_add_rmsnorm:
            return None, "Gemma fused-add target differs from sgl_kernel.layernorm"
        tier = adapter._resolve_fused_add_impl()
        if not adapter.HAS_TRITON or tier not in ("triton", "lightop"):
            return None, f"sgl_kernel Gemma fused-add tier={tier}, HAS_TRITON={adapter.HAS_TRITON}"
        if tier == "triton":
            return torch.bfloat16, None
        try:
            from hcu_adapter.infra import hcu_env
        except ModuleNotFoundError:
            from hcu_adapter import hcu_env
        setting, source = hcu_env.resolve("HCU_FUSED_ADD_RMS_IMPL")
        if source not in ("default", "auto", "explicit", "config"):
            return None, f"unknown HCU_FUSED_ADD_RMS_IMPL source={source}"
        if source in ("explicit", "config") and setting not in ("", "auto"):
            return None, f"HCU_FUSED_ADD_RMS_IMPL={setting} from {source}"
        return torch.float32, None
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError) as exc:
        return None, f"could not identify the Gemma fused-add backend ({exc})"


def _norm_method(norm):
    method = getattr(norm, "_forward_method", None)
    if method is None:
        dispatch = getattr(norm, "dispatch_forward", None)
        if callable(dispatch):
            try:
                method = dispatch()
            except (AttributeError, RuntimeError, TypeError):
                return None
    return method


def _uses_cuda_norm(norm):
    return _norm_method(norm) == norm.forward_cuda


class FfnAllReduceQuant:
    def __init__(self, fmt, *, is_draft=False):
        self.fmt = fmt
        self.is_draft = is_draft
        self.comm = None
        self.gate_up_enabled = True
        self.attention_projection = None
        self.tp_group = None

    def attn_input_fusions(self, plan):
        return (partial(self._run_attention, plan),)

    def can_defer_all_reduce(self, plan, forward_batch):
        return False

    def can_defer_finalize(self, plan, forward_batch):
        return False

    def ffn_input_fusions(self, plan):
        from sglang.srt.layers.layer_boundary.contracts import FfnInputFusion
        from sglang.srt.layers.layer_boundary.layout import SumGroup, TokenAxis

        if TokenAxis.ATTN_TP in plan.incoming_residual_rows.sharded:
            return ()
        return (
            FfnInputFusion(completes=SumGroup.ATTN_TP, run=partial(self._run, plan)),
        )

    def _run(self, plan, x, residual, forward_batch):
        if not self.gate_up_enabled:
            return None
        return self._project(plan, x, residual, forward_batch, "gate_up_proj")

    def _run_attention(self, plan, owed, residual, forward_batch, post_residual_addition):
        from sglang.srt.layers.layer_boundary.output import UnreducedOutput

        if (
            self.attention_projection is None
            or self.tp_group is None
            or post_residual_addition is not None
            or not isinstance(owed, UnreducedOutput)
            or owed.reduce_to_dp_local is not None
            or getattr(owed, "complete_sum", None) is not None
            or owed.group is not self.tp_group
        ):
            return None
        return self._project(plan, owed.partial, residual, forward_batch, self.attention_projection)

    def _project(self, plan, x, residual, forward_batch, projection):
        if self.comm is None or residual is None or torch.compiler.is_compiling():
            return None
        from sglang.srt.layers.layer_boundary.contracts import BatchVariant
        from sglang.srt.layers.layer_boundary.layout import TokenAxis

        if (
            not supports_forward_mode(forward_batch.forward_mode, self.is_draft)
            or plan.variant_for(forward_batch) not in (
                BatchVariant.ORDINARY, BatchVariant.UNPADDED
            )
            or TokenAxis.ATTN_TP in plan.path_for(forward_batch).entry.input_rows.sharded
        ):
            return None
        args = (x, residual, plan.norm.weight, plan.norm.variance_epsilon)
        draft_mode = forward_batch.forward_mode.name if self.is_draft else None
        if self.fmt == "bf16":
            result = self.comm.try_forward(*args, quantize=False)
            if result is not None:
                _log_dispatch(self.fmt, projection, draft_mode)
            return result
        if projection == "in_proj_qkvz":
            result = self.comm.try_forward(*args, emit_bf16=True)
        else:
            result = self.comm.try_forward(*args)
        if result is None:
            return None
        q, scale, updated = result[:3]
        if self.fmt == "fp8":
            activation = PrequantizedFp8Input(q, scale, x.dtype)
        else:
            from hcu_sglang.layers.quantization.compressed_int8 import PrequantizedInt8Input

            activation = PrequantizedInt8Input(q, scale, x.dtype)
        if projection == "in_proj_qkvz":
            activation = GdnProjectionInput(result[3], activation)
        _log_dispatch(self.fmt, projection, draft_mode)
        return activation, updated


@lru_cache(maxsize=None)
def _log_dispatch(fmt, projection, draft_mode):
    logger.info(
        "Qwen3.8-27B TP2 Gluon AllReduce + Gemma RMSNorm%s dispatched before %s (%s)",
        "" if fmt == "bf16" else f" + {fmt}",
        projection,
        f"MTP draft {draft_mode}" if draft_mode else "target",
    )


def supports_forward_mode(mode, is_draft):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    return mode in (
        ForwardMode.DECODE,
        ForwardMode.EXTEND,
        ForwardMode.DRAFT_EXTEND_V2 if is_draft else ForwardMode.TARGET_VERIFY,
    )


def around_layer_fusions(original, config, is_nextn):
    existing = original(config, is_nextn)
    loading = _loading_format.get()
    if existing is not None or loading is None:
        return existing
    fmt, is_draft = loading
    if is_nextn != is_draft:
        return None
    return FfnAllReduceQuant(fmt, is_draft=is_draft)


def _attention_projection(layer, fmt):
    gdn = getattr(layer, "linear_attn", None)
    if gdn is not None:
        qkvz = getattr(gdn, "in_proj_qkvz", None)
        ba = getattr(gdn, "in_proj_ba", None)
        if fmt == "bf16":
            if _accepts_projection(qkvz, fmt) and _accepts_projection(ba, fmt):
                return "in_proj_qkvz"
            return None
        if (
            getattr(gdn, "_fused_in_proj_weight", None) is None
            and getattr(gdn, "alt_stream", None) is None
            and callable(ba)
            and _accepts_projection(qkvz, fmt)
        ):
            return "in_proj_qkvz"
        return None
    if not _accepts_projection(getattr(layer, "qkv_proj", None), fmt):
        return None
    if fmt == "bf16":
        return "qkv_proj"
    from sglang.srt.models import qwen3_5

    if qwen3_5._use_aiter and not (qwen3_5._is_cuda and layer.attn_output_gate):
        return None
    return "qkv_proj"


def _bind_model(runner, fmt):
    from sglang.srt.layers.layernorm import GemmaRMSNorm
    from sglang.srt.models.qwen2_moe import Qwen2MoeMLP
    from sglang.srt.runtime_context import get_parallel

    from hcu_sglang.models.qwen.final_allreduce_norm import (
        bind_terminal,
        terminal_aiter_communicator,
        terminal_binding,
    )

    parallel = get_parallel()
    is_draft = getattr(runner, "is_draft_worker", False)
    role = "MTP draft" if is_draft else "target"
    group = parallel.attn_tp_group
    tp_group = parallel.tp_group
    same_tp_members = group is tp_group or tuple(group.ranks) == tuple(tp_group.ranks)
    device = group.device
    arch = get_gcn_arch(device.index).split(":", 1)[0]
    supported = arch == "gfx938" or (arch == "gfx936" and fmt in ("bf16", "int8"))
    norm_input_dtype, reason = (
        _norm_input_dtype(fmt) if supported else (None, f"unsupported {arch}/{fmt}")
    )
    if is_draft:
        from sglang.srt.models.qwen3_5 import Qwen3_5AttentionDecoderLayer, Qwen3_5ForCausalLM
        from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP

        model = runner.model
        if not (
            type(model) is Qwen3_5ForCausalLMMTP
            and type(model.model) is Qwen3_5ForCausalLM
            and len(model.model.layers) == 1
            and type(model.model.layers[0]) is Qwen3_5AttentionDecoderLayer
        ):
            reason = "draft is not the bundled single full-attention MTP decoder"
    providers = {}
    weight_dtypes = {}
    norm_methods = set()
    for name, module in runner.model.named_modules():
        boundary = getattr(module, "ffn_boundary", None)
        provider = getattr(getattr(boundary, "plan", None), "fusions", None)
        mlp = getattr(module, "mlp", None)
        if (
            not isinstance(provider, FfnAllReduceQuant)
            or provider.is_draft != is_draft
            or type(mlp) is not Qwen2MoeMLP
        ):
            continue
        attn = getattr(module, "attn_boundary", None)
        consumers = {}
        if _accepts_projection(mlp.gate_up_proj, fmt):
            consumers["gate_up_proj"] = boundary.norm
        if (
            same_tp_members
            and getattr(getattr(attn, "plan", None), "fusions", None) is provider
            and not attn.plan.enters_stack
        ):
            projection = _attention_projection(module, fmt)
            if projection is not None:
                consumers[projection] = attn.norm
        accepted = []
        for projection, norm in consumers.items():
            if type(norm) is not GemmaRMSNorm:
                continue
            method = _norm_method(norm)
            norm_methods.add(getattr(method, "__qualname__", "unknown"))
            if method == norm.forward_cuda:
                weight_dtypes[f"{name}.{projection}"] = norm.weight.dtype
                accepted.append(projection)
        if accepted:
            providers[provider] = accepted

    terminal = terminal_binding(runner.model, _uses_cuda_norm) if same_tp_members else None
    aiter_comm = None
    if terminal is not None and isinstance(terminal[0], FfnAllReduceQuant):
        weight_dtypes["terminal"] = terminal[1].weight.dtype
        aiter_comm = terminal_aiter_communicator(terminal[1], norm_input_dtype, tp_group)
    else:
        terminal = None
    if not weight_dtypes and reason is None:
        reason = "no eligible consumer with Gemma forward_cuda"
    kernel = None
    if reason is None:
        try:
            from hcu_sglang.kernels.communication.tp2_gemma_quant import (
                AllReduceGemmaRMSNormPerTokenQuant,
            )

            kernel = AllReduceGemmaRMSNormPerTokenQuant
        except (ImportError, OSError) as exc:
            logger.warning("Qwen TP2 Gluon kernel unavailable: %s", exc)
    comm_attr = _COMM_ATTRIBUTES[role]
    existing = getattr(group, comm_attr, None)
    local = (
        (arch, role), fmt, weight_dtypes, norm_input_dtype, kernel is not None,
        existing is not None, aiter_comm is not None,
    )
    states = [None] * group.world_size
    torch.distributed.all_gather_object(states, local, group=group.cpu_group)
    if kernel is None or existing is not None or any(state[:-1] != local[:-1] for state in states):
        logger.info(
            "Qwen3.8-27B TP2 Gluon %s kept the existing path for %s on %s because %s (Gemma forwards=%s)",
            fmt, role, arch, reason or "workspace unavailable or peer configuration mismatch",
            sorted(norm_methods),
        )
        return
    dtypes = set(weight_dtypes.values())
    try:
        comm = kernel(
            group.cpu_group,
            device,
            quant_dtype={"bf16": None, "fp8": torch.float8_e4m3fn, "int8": torch.int8}[fmt],
            weight_dtype=next(iter(dtypes)) if len(dtypes) == 1 else None,
            norm_input_dtype=norm_input_dtype,
        )
    except (ImportError, OSError, RuntimeError) as exc:
        logger.warning("Qwen TP2 Gluon workspace unavailable: %s", exc)
        return
    setattr(group, comm_attr, comm)
    for provider, projections in providers.items():
        provider.comm = comm
        provider.tp_group = tp_group
        provider.gate_up_enabled = "gate_up_proj" in projections
        provider.attention_projection = next((p for p in projections if p != "gate_up_proj"), None)
    if terminal is not None:
        if not all(state[-1] for state in states):
            aiter_comm = None
        bind_terminal(terminal, comm, aiter_comm)
    gate_up_count = sum("gate_up_proj" in p for p in providers.values())
    input_count = sum(len(p) for p in providers.values()) - gate_up_count
    logger.info(
        "Qwen3.8-27B TP2 Gluon %s initialized for %d GateUp, %d attention input and %d terminal "
        "boundaries on %s (norm input %s, %s)",
        fmt, gate_up_count, input_count, int(terminal is not None), arch, norm_input_dtype, role,
    )


def around_load_model(original, runner, *args, **kwargs):
    fmt = _runner_format(runner)
    if fmt is None:
        return original(runner, *args, **kwargs)
    token = _loading_format.set((fmt, runner.is_draft_worker))
    try:
        result = original(runner, *args, **kwargs)
    finally:
        _loading_format.reset(token)
    _bind_model(runner, fmt)
    return result


def around_destroy(original, group, *args, **kwargs):
    for attribute in _COMM_ATTRIBUTES.values():
        comm = getattr(group, attribute, None)
        if comm is not None:
            comm.close()
            delattr(group, attribute)
    return original(group, *args, **kwargs)


def register():
    from sglang.srt.environ import envs
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if not is_hcu() or not envs.SGLANG_HCU_QWEN38_TP2_GLUON_AR_RMS_QUANT.get():
        return
    HookRegistry.register(
        "sglang.srt.models.qwen3_5._layer_fusions",
        around_layer_fusions,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet._forward_input_proj",
        around_gdn_input_proj,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.load_model",
        around_load_model,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.distributed.parallel_state.GroupCoordinator.destroy",
        around_destroy,
        HookType.AROUND,
    )
