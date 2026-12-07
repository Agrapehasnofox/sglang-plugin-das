# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging
from functools import lru_cache, partial
from inspect import signature

import torch

from .ffn_allreduce_quant import supports_forward_mode


logger = logging.getLogger(__name__)


def terminal_binding(model, uses_cuda_norm):
    from sglang.srt.layers.layernorm import GemmaRMSNorm
    from sglang.srt.models.qwen3_5 import (
        Qwen3_5ForCausalLM,
        Qwen3_5ForConditionalGeneration,
    )
    from sglang.srt.models.qwen3_5_mtp import Qwen3_5ForCausalLMMTP

    if type(model) in (Qwen3_5ForConditionalGeneration, Qwen3_5ForCausalLMMTP):
        model = model.model
    if type(model) is not Qwen3_5ForCausalLM or model.start_layer >= model.end_layer:
        return None
    norm = model.norm
    plan = model.layers[model.end_layer - 1].ffn_boundary.plan
    if (
        not plan.terminal
        or type(norm) is not GemmaRMSNorm
        or not uses_cuda_norm(norm)
        or tuple(norm.weight.shape) != (5120,)
        or norm.weight.dtype not in (torch.bfloat16, torch.float32)
        or model.flashinfer_mnnvl_cutedsl_fusion is not None
    ):
        return None
    return plan.fusions, norm


def terminal_aiter_communicator(norm, norm_input_dtype, group):
    from sglang.srt.environ import envs

    if (
        envs.SGLANG_HCU_QWEN38_TP2_AR_NORM_BACKEND.get() != "aiter"
        or norm_input_dtype != torch.float32
        or norm.weight.dtype != torch.bfloat16
    ):
        return None
    try:
        from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce
    except (ImportError, OSError):
        return None

    comm = getattr(group, "ca_comm", None)
    operation = getattr(comm, "fused_ar_rms", None)
    if (
        isinstance(comm, CustomAllreduce)
        and not comm.disabled
        and getattr(comm, "transport", None) == "ipc"
        and callable(operation)
        and callable(getattr(comm, "should_custom_ar_bytes", None))
    ):
        try:
            if "gemma_norm" in signature(operation).parameters:
                return comm
        except (ValueError, TypeError):
            pass
    return None


def bind_terminal(binding, comm, aiter_comm):
    provider, norm = binding
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    provider.terminal_norm = norm
    norm._hcu_tp2_terminal = (comm, group)
    norm._hcu_tp2_terminal_is_draft = provider.is_draft
    norm._hcu_tp2_terminal_aiter = aiter_comm


def _carry_terminal(output, residual, *, group):
    from sglang.srt.layers.layer_boundary.output import UnreducedOutput

    return UnreducedOutput(output, group=group), residual


def around_exit_decide(original, self, forward_batch, steps, *args, **kwargs):
    plan = self.plan
    norm = getattr(plan.fusions, "terminal_norm", None) if plan.terminal else None
    if norm is None or torch.compiler.is_compiling():
        return original(self, forward_batch, steps, *args, **kwargs)

    from sglang.srt.layers.layer_boundary.contracts import BatchVariant
    from sglang.srt.layers.layer_boundary.exit import ExitDecision
    from sglang.srt.layers.layer_boundary.layout import SumGroup
    from sglang.srt.layers.layer_boundary.ops import keep_output

    is_draft = getattr(norm, "_hcu_tp2_terminal_is_draft", False)
    if (
        supports_forward_mode(forward_batch.forward_mode, is_draft)
        and plan.variant_for(forward_batch) in (BatchVariant.ORDINARY, BatchVariant.UNPADDED)
        and steps.output.group is SumGroup.TP
        and steps.output_move is keep_output
        and steps.output.transform is None
        and not steps.output.always_partial
        and not steps.exit.sum_in_reduce_scatter
        and steps.exit.sum_left_to_next_input is None
        and not steps.returns_over_dp
        and not steps.writes_at_handoff
        and steps.output.update.is_plain_add
        and not steps.output.update.applied_at_exit
        and getattr(steps.output, "sum_impl", None) is None
        and forward_batch.residual_stream.residual is not None
    ):
        _, group = norm._hcu_tp2_terminal
        return ExitDecision(False, False, partial(_carry_terminal, group=group))
    return original(self, forward_batch, steps, *args, **kwargs)


def _try_aiter_norm(comm, hidden, residual, norm):
    if (
        comm is None
        or residual is None
        or hidden.ndim != 2
        or hidden.shape[1] != 5120
        or hidden.dtype != torch.bfloat16
        or residual.shape != hidden.shape
        or residual.dtype != hidden.dtype
        or hidden.device != comm.device
        or residual.device != comm.device
    ):
        return None
    hidden = hidden.contiguous()
    if not comm.should_custom_ar_bytes(hidden):
        return None
    byte_count = hidden.numel() * hidden.element_size()
    return comm.fused_ar_rms(
        hidden,
        residual.contiguous(),
        w=norm.weight,
        eps=norm.variance_epsilon,
        registered=False,
        use_1stage=byte_count <= 128 * 1024,
        gemma_norm=True,
    )


@lru_cache(maxsize=None)
def _log_dispatch(backend, draft_mode):
    logger.info(
        "Qwen3.8-27B TP2 %s AllReduce + Gemma RMSNorm dispatched before lm_head (%s)",
        backend, f"MTP draft {draft_mode}" if draft_mode else "target",
    )


def around_final_norm(
    original,
    hidden_states,
    forward_batch,
    layernorm,
    capture=None,
    *,
    finalize_norm=None,
    skip_empty=False,
    **read_kwargs,
):
    binding = getattr(layernorm, "_hcu_tp2_terminal", None)
    is_draft = getattr(layernorm, "_hcu_tp2_terminal_is_draft", False) is True
    if (
        binding is not None
        and finalize_norm is None
        and not read_kwargs
        and supports_forward_mode(forward_batch.forward_mode, is_draft)
    ):
        from sglang.srt.layers.layer_boundary.output import UnreducedOutput
        from sglang.srt.layers.layer_boundary.residual import batch

        comm, group = binding
        stream = batch.stream_of(forward_batch)
        stream.check(hidden_states)
        pending = stream.pending
        owed = pending.owed if pending is not None else None
        if (
            isinstance(owed, UnreducedOutput)
            and owed.group is group
            and owed.reduce_to_dp_local is None
            and getattr(owed, "complete_sum", None) is None
            and pending.update.is_plain_add
        ):
            aiter_comm = getattr(layernorm, "_hcu_tp2_terminal_aiter", None)
            result = _try_aiter_norm(aiter_comm, owed.partial, stream.residual, layernorm)
            backend = "AITER"
            if result is None:
                backend = "Gluon"
                result = comm.try_forward(
                    owed.partial,
                    stream.residual,
                    layernorm.weight,
                    layernorm.variance_epsilon,
                    quantize=False,
                )
            if result is not None:
                normalized, updated = result
                batch.take_output(stream.write(updated), forward_batch)
                if capture is not None:
                    capture(updated)
                _log_dispatch(backend, forward_batch.forward_mode.name if is_draft else None)
                return normalized
    return original(
        hidden_states,
        forward_batch,
        layernorm,
        capture,
        finalize_norm=finalize_norm,
        skip_empty=skip_empty,
        **read_kwargs,
    )


def register():
    from sglang.srt.environ import envs
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu() or not envs.SGLANG_HCU_QWEN38_TP2_GLUON_AR_RMS_QUANT.get():
        return
    HookRegistry.register(
        "sglang.srt.layers.layer_boundary.exit.ExitPolicy._decide",
        around_exit_decide,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.layer_boundary.residual.batch.final_norm",
        around_final_norm,
        HookType.AROUND,
    )
