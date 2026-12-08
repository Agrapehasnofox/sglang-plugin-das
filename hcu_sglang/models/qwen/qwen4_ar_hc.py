from importlib import import_module
import logging
import math

from hcu_sglang.models.qwen.released_config import MODEL_TYPE
from hcu_sglang.utils.detection import is_hcu

logger = logging.getLogger(__name__)

PREFIX = "hcu_sglang.kernels.communication.qwen4_hc"
ENV = "SGLANG_HCU_QWEN4_BF16_TP2_AR_HC"
GROUP_SESSIONS = "_hcu_qwen4_ar_hc_sessions"
TARGET_SHAPE = (2048, 40, 4, 256, 256)


def _is_target_config(model_config, bf16):
    if model_config.dtype != bf16 or model_config.quantization is not None:
        return False
    config = model_config.hf_config
    text = config.get_text_config()
    if getattr(text, "source_model_type", None) != MODEL_TYPE:
        return False
    if any(getattr(c, key, None) for c in (config, text)
           for key in ("quantization_config", "compression_config")):
        return False
    return tuple(getattr(text, key, None) for key in (
        "hidden_size", "num_hidden_layers", "hc_count", "hc_lowrank", "num_experts",
    )) == TARGET_SHAPE


def _supported_parallel(parallel):
    return (
        parallel.tp_size == parallel.attn_tp_size == parallel.moe_tp_size == 2
        and parallel.pp_size == parallel.attn_dp_size == parallel.attn_cp_size
        == parallel.moe_ep_size == 1
    )


def _load_routes(arch):
    package = f"{PREFIX}.{arch}"
    routes = import_module(f"{package}.routes")
    constructors = {
        name: (import_module(f"{package}.{module}").Qwen4ArHc, cap)
        for name, (module, cap) in routes.CANDIDATES.items()
    }
    return routes.ROW_LABELS, constructors


class Qwen4ArHcSessions:
    def __init__(self, labels, constructors, cpu_group, device):
        self.labels = labels
        self.sessions = {}
        self.reported = set()
        try:
            for label, (factory, cap) in sorted(constructors.items()):
                options = {"max_ctas": cap} if cap is not None else {}
                self.sessions[label] = factory(cpu_group, device, len(labels), **options)
        except (OSError, RuntimeError, ValueError):
            self.close()
            raise

    def close(self):
        for session in reversed(tuple(self.sessions.values())):
            session.close()
        self.sessions.clear()

    def run(self, block, raw, normed, gate, norm, phase, site):
        import torch

        m = block.shape[0]
        if (
            not 1 <= m <= len(self.labels)
            or norm is None or normed is None
            or norm.group_size != 2048
            or not math.isfinite(norm.variance_epsilon)
            or norm.variance_epsilon <= 0
        ):
            return None
        tensors = (block, raw, normed, gate, norm.weight)
        shapes = ((m, 2048), (m, 8192), (m, 8192), (4, 8192), (8192,))
        if not block.is_cuda or any(
            x.shape != shape or x.dtype != torch.bfloat16 or x.device != block.device
            or not x.is_contiguous() or x.data_ptr() % 16
            for x, shape in zip(tensors, shapes)
        ):
            return None
        label = self.labels[m - 1]
        result = self.sessions[label].forward(*tensors, eps=norm.variance_epsilon)
        key = (phase, m, site)
        if key not in self.reported:
            self.reported.add(key)
            logger.info("Qwen4 BF16 TP2 AR+HC fusion phase=%s M=%s site=%s route=%s", *key, label)
        return result


def around_init_cuda_graphs(original, runner, *args, **kwargs):
    _bind(runner)
    return original(runner, *args, **kwargs)


def _bind(runner):
    import torch
    from sglang.srt.environ import envs

    if (
        not getattr(envs, ENV).get()
        or runner.is_draft_worker
        or not _is_target_config(runner.model_config, torch.bfloat16)
        or getattr(runner.server_args, "enable_lora", False)
        or getattr(runner.server_args, "lora_paths", None)
    ):
        return
    import torch.distributed as dist
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend
    from sglang.srt.models.qwen4_exp import (
        Qwen4ExpAttentionDecoderLayer,
        Qwen4ExpLinearDecoderLayer,
    )
    from sglang.srt.runtime_context import get_exec, get_parallel

    parallel = get_parallel()
    if (
        not _supported_parallel(parallel)
        or not get_moe_a2a_backend().is_none()
        or get_exec().comm.enable_quant_communications
    ):
        return
    layers = tuple(layer for layer in runner.model.modules()
                   if isinstance(layer, (Qwen4ExpAttentionDecoderLayer, Qwen4ExpLinearDecoderLayer)))
    group = parallel.tp_group
    device = torch.cuda.current_device()
    arch = getattr(torch.cuda.get_device_properties(device), "gcnArchName", "").split(":")[0]
    installed = getattr(runner, GROUP_SESSIONS, None) is not None
    choices = None
    if arch in ("gfx936", "gfx938") and len(layers) == TARGET_SHAPE[1] and not installed:
        try:
            choices = _load_routes(arch)
        except (ImportError, OSError) as exc:
            logger.warning("Qwen4 BF16 TP2 AR+HC kernel unavailable: %s", exc)
    local = (arch, len(layers), choices is not None, installed)
    peers = [None, None]
    dist.all_gather_object(peers, local, group=group.cpu_group)
    if choices is None or any(peer != local for peer in peers):
        return
    try:
        sessions = Qwen4ArHcSessions(*choices, group.cpu_group, device)
    except (OSError, RuntimeError, ValueError) as exc:
        logger.warning("Qwen4 BF16 TP2 AR+HC IPC setup failed; using existing route: %s", exc)
        return
    active = getattr(group, GROUP_SESSIONS, None)
    if active is None:
        active = []
        setattr(group, GROUP_SESSIONS, active)
    active.append(sessions)
    setattr(runner, GROUP_SESSIONS, sessions)
    for layer in layers:
        layer._hcu_qwen4_ar_hc = sessions
    logger.info("Qwen4 BF16 TP2 AR+HC enabled on %s for %s layers", arch, len(layers))


def _try_fusion(state, hidden_states, residual, forward_batch, group, *, attn):
    import torch
    from sglang.srt.layers.layer_boundary.layout import SumGroup, _sum_group
    from sglang.srt.layers.moe.utils import post_experts_output_is_complete
    from sglang.srt.runtime_context import get_parallel

    combine = state.attn_combine if attn else state.ffn_combine
    layer = getattr(combine, "__self__", None)
    sessions = getattr(layer, "_hcu_qwen4_ar_hc", None)
    norms = getattr(layer, "_hc_norms", None)
    if sessions is None or norms is None or state.gate_partials is not None:
        return None
    mode = forward_batch.forward_mode
    if mode.is_target_verify():
        phase = "verify"
    elif mode.is_decode():
        phase = "decode"
    else:
        return None
    if not torch.cuda.is_current_stream_capturing():
        return None
    if group is SumGroup.MOE_OUTPUT and post_experts_output_is_complete(is_tp_path=True):
        return None
    if tuple(_sum_group(group).ranks) != tuple(get_parallel().tp_group.ranks):
        return None
    hc = layer.attn_hyper_connection if attn else layer.mlp_hyper_connection
    norm = layer.mlp_hyper_connection.hc_norm if attn else norms.next_norm
    result = sessions.run(
        hidden_states, residual, state.normed, hc.block_inject_weight.weight,
        norm, phase, "attn" if attn else "ffn",
    )
    if result is None:
        return None
    raw, normalized = result
    if attn:
        norms.ffn_input = normalized
    else:
        norms.output = normalized
    return raw


def around_reduce_update_read(original, hidden_states, residual, forward_batch, norm, **kwargs):
    from sglang.srt.layers.layer_boundary.layout import SumGroup
    from sglang.srt.layers.layer_boundary.residual.gated import _AttnUpdate, _FfnReadout

    group = kwargs.get("group", SumGroup.ATTN_TP)
    read, update = kwargs.get("read"), kwargs.get("update")
    if (
        group is SumGroup.ATTN_TP
        and isinstance(update, _AttnUpdate) and isinstance(read, _FfnReadout)
        and read.state is update.state
        and not kwargs.get("gathers_residual") and residual is not None and norm is None
        and not kwargs.get("fusions") and not kwargs.get("read_fusions")
        and not kwargs.get("quant_format") and kwargs.get("post_residual_addition") is None
    ):
        state = update.state
        raw = _try_fusion(state, hidden_states, residual, forward_batch, group, attn=True)
        if raw is not None:
            return state._read(state.ffn_mix, raw, None)
    return original(hidden_states, residual, forward_batch, norm, **kwargs)


def around_complete_now(
    original, policy, hidden_states, residual, *, forward_batch,
    dp_step, steps, output_move, owes_sum,
):
    from sglang.srt.layers.layer_boundary.layout import SumGroup
    from sglang.srt.layers.layer_boundary.ops import keep_output
    from sglang.srt.layers.layer_boundary.residual.gated import _FfnUpdate

    update = steps.output.update
    if (
        owes_sum and residual is not None and isinstance(update, _FfnUpdate)
        and update.applied_at_exit and output_move is keep_output
        and dp_step is None and not steps.returns_over_dp
        and steps.output.transform is None
        and steps.output.group in (SumGroup.TP, SumGroup.MOE_OUTPUT)
    ):
        state = update.state
        raw = _try_fusion(state, hidden_states, residual, forward_batch, steps.output.group, attn=False)
        if raw is not None:
            state.clear_coefficients()
            return raw, None
    return original(policy, hidden_states, residual, forward_batch=forward_batch,
                    dp_step=dp_step, steps=steps, output_move=output_move, owes_sum=owes_sum)


def around_destroy(original, group, *args, **kwargs):
    sessions = getattr(group, GROUP_SESSIONS, ())
    for session in reversed(sessions):
        session.close()
    if sessions:
        delattr(group, GROUP_SESSIONS)
    return original(group, *args, **kwargs)


def register_hooks():
    from sglang.srt.environ import envs
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if not is_hcu() or not getattr(envs, ENV).get():
        return
    targets = {
        "sglang.srt.model_executor.model_runner.ModelRunner.init_cuda_graphs": around_init_cuda_graphs,
        "sglang.srt.layers.layer_boundary.prepare._reduce_update_read": around_reduce_update_read,
        "sglang.srt.layers.layer_boundary.exit.ExitPolicy._complete_now": around_complete_now,
        "sglang.srt.distributed.parallel_state.GroupCoordinator.destroy": around_destroy,
    }
    for target, hook in targets.items():
        HookRegistry.register(target, hook, HookType.AROUND)
