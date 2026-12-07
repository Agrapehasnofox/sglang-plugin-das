# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging

import torch

from hcu_sglang.layers.moe.mori_das import (
    MoriDasAutoDispatcher,
    MoriDasHighThroughputFuseMoEDispatcher,
    MoriFuseMoECombineInput,
    MoriFuseMoEDispatchOutput,
)


_LOGGED_CONFIGS = set()
logger = logging.getLogger(__name__)


def get_dispatcher(layer):
    dispatcher = getattr(layer, "dispatcher", None)
    if isinstance(dispatcher, MoriDasAutoDispatcher):
        dispatcher = dispatcher.normal
    if isinstance(dispatcher, MoriDasHighThroughputFuseMoEDispatcher):
        return dispatcher
    return None


def prepare_weights(layer):
    if getattr(layer, "_mori_fusemoe_weights_prepared", False):
        return
    dispatcher = get_dispatcher(layer)
    if dispatcher is None:
        raise ValueError("FuseMoE weights require a MoriDAS IntraNode FuseMoE dispatcher")
    from hcu_sglang.layers.moe.topk_source import is_expert_remapping_enabled

    if is_expert_remapping_enabled():
        raise ValueError(
            "MoriDAS FuseMoE requires contiguous expert placement: disable EPLB, "
            "set --init-expert-location trivial and --ep-num-redundant-experts 0"
        )
    w1, w2 = layer.w13_weight, layer.w2_weight
    experts, up_width, hidden = w1.shape
    intermediate = up_width // 2
    if (
        w1.dtype != torch.int8 or w2.dtype != torch.int8
        or up_width % 2 or w2.shape != (experts, hidden, intermediate)
        or experts != dispatcher.num_local_experts
        or layer.moe_runner_config.activation != "silu"
    ):
        raise ValueError("MoriDAS FuseMoE requires local channelwise INT8 SwiGLU weights")
    for scale, width in ((layer.w13_weight_scale, up_width), (layer.w2_weight_scale, hidden)):
        if scale.dtype != torch.float32 or scale.shape != (experts, width, 1):
            raise ValueError("MoriDAS FuseMoE requires FP32 per-output-channel weight scales")
    if (
        isinstance(layer.dispatcher, MoriDasAutoDispatcher)
        and layer.dispatcher.low_latency is not None
    ):
        raise ValueError("MoriDAS FuseMoE and low latency require distinct weight layouts")
    from aiter.moe import aiter_moe_shfl_weight

    layer._mori_fusemoe_shape = (experts, up_width, hidden)
    layer._mori_fusemoe_topk = dispatcher.topk
    config = _get_config(layer, 1)
    if config.need_shuffle_scale:
        raise ValueError("Unexpected scale shuffle for channelwise W8A8 INT8")
    if config.need_shuffle:
        packed_w1, _ = aiter_moe_shfl_weight(w1.detach(), None, config)
        layer.w13_weight = torch.nn.Parameter(packed_w1, requires_grad=False)
        del w1
        _, packed_w2 = aiter_moe_shfl_weight(None, w2.detach(), config)
        layer.w2_weight = torch.nn.Parameter(packed_w2, requires_grad=False)
    layer._mori_fusemoe_layout = _weight_layout(config)
    expert_map = torch.full((dispatcher.num_experts,), -1, dtype=torch.int32, device=layer.w13_weight.device)
    first = dispatcher.rank * experts
    expert_map[first:first + experts] = torch.arange(experts, dtype=torch.int32, device=layer.w13_weight.device)
    layer.register_buffer("_mori_fusemoe_expert_map", expert_map, persistent=False)
    layer._mori_fusemoe_weights_prepared = True


def _weight_layout(config):
    if not config.need_shuffle and not config.need_shuffle_scale:
        return None
    return (config.solution_type, config.need_shuffle, config.need_shuffle_scale,
            (config.config or {}).get("PADDED_K"))


def _get_config(layer, rows):
    from aiter.fused_moe_c import _moe_c_config_uses_moe_align
    from aiter.moe import MoeQuantType, MoeSolutionType, get_aiter_moe_config

    experts, up_width, hidden = layer._mori_fusemoe_shape
    ok, config = get_aiter_moe_config(
        M=rows, E=experts, N1=up_width, N2=hidden, K=hidden, top_k=layer._mori_fusemoe_topk,
        block_size=None, dtype=torch.bfloat16, quant_type=MoeQuantType.W8A8,
        activation="silu", spec_sol_type=MoeSolutionType.MOE_C,
    )
    if not ok or config.solution_type is None:
        raise RuntimeError(f"AITER has no W8A8 FuseMoE config for M={rows}, H={hidden}, I={up_width // 2}")
    if _moe_c_config_uses_moe_align(config.config, False):
        raise ValueError(f"MoriDAS unpacked FuseMoE requires a CK sorting mode for M={rows}: {config.config}")
    return config


def _select_config(layer, rows):
    experts, up_width, hidden = layer._mori_fusemoe_shape
    device = layer.w13_weight.device
    key = (rows, device)
    if getattr(layer, "_mori_fusemoe_config_key", None) != key:
        config = _get_config(layer, rows)
        if _weight_layout(config) != layer._mori_fusemoe_layout:
            raise RuntimeError(f"AITER selected an incompatible weight layout for M={rows}")
        layer._mori_fusemoe_config = config
        layer._mori_fusemoe_config_key = key
        log_key = (str(device), layer._mori_fusemoe_topk, experts, up_width, hidden, config.solution_type, repr(config.config))
        if log_key not in _LOGGED_CONFIGS:
            logger.info(
                "MoriDAS FuseMoE auto unpacked M=%d E=%d H=%d I=%d TopK=%d backend=%s config=%s",
                rows, experts, hidden, up_width // 2, layer._mori_fusemoe_topk, config.solution_type, config.config,
            )
            _LOGGED_CONFIGS.add(log_key)
    return layer._mori_fusemoe_config


@torch._dynamo.disable()
def run_moe_core(layer, dispatch_output):
    from aiter.moe import aiter_moe

    if not isinstance(dispatch_output, MoriFuseMoEDispatchOutput):
        raise TypeError("MoriDAS FuseMoE requires its own Dispatch output")
    if not getattr(layer, "_mori_fusemoe_weights_prepared", False):
        raise RuntimeError("MoriDAS FuseMoE weights were not prepared during model loading")
    dispatcher = get_dispatcher(layer)
    x, scales, ids, weights = dispatch_output
    rows, hidden = x.shape
    if x.dtype != torch.int8 or scales.dtype != torch.float32 or scales.shape != (rows, 1):
        raise ValueError("MoriDAS FuseMoE requires INT8 activations and per-token FP32 scales")
    if ids.shape != weights.shape or ids.shape != (rows, dispatcher.topk):
        raise ValueError("MoriDAS FuseMoE requires one global TopK table per received token")
    if rows == 0:
        return MoriFuseMoECombineInput(x.new_empty((0, hidden), dtype=torch.bfloat16))
    config = _select_config(layer, rows)
    down = aiter_moe(
        hidden_states=x, w1=layer.w13_weight, w2=layer.w2_weight,
        topk_weights=weights, topk_ids=ids, moe_config=config,
        activation="silu", w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale, a1_scale=scales,
        block_shape=None, global_num_experts=dispatcher.num_experts,
        expert_map=layer._mori_fusemoe_expert_map,
        use_weight_shuffle=config.need_shuffle, output_dtype=torch.bfloat16,
        gemm1_limit=layer.moe_runner_config.swiglu_limit,
    )
    return MoriFuseMoECombineInput(down)
