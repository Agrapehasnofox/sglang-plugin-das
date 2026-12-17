# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from functools import wraps

import torch
from torch.nn import Parameter

from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_wNa16_moe import (
    CompressedTensorsWNA16MoE,
    CompressedTensorsWNA16TritonMoE,
)

from hcu_sglang.utils.detection import is_hcu

logger = logging.getLogger(__name__)


def _packed_moe_scheme(config, layer, prefix):
    if config.quant_format != "pack-quantized" or prefix is None:
        return None
    config._add_fused_moe_to_target_scheme_map()
    schemes = [
        config.get_scheme_dict(layer, prefix + projection)
        for projection in (".0.gate_proj", ".0.up_proj", ".0.down_proj")
    ]
    scheme = schemes[0]
    if scheme is None or any(item != scheme for item in schemes[1:]):
        return None
    return scheme


def _channel_int4_token_int8(weight, activation):
    if weight is None or activation is None:
        return None
    if not (
        weight.num_bits == 4 and weight.type == "int"
        and weight.strategy == "channel" and weight.symmetric
        and not weight.dynamic and weight.group_size in (-1, None)
        and not weight.actorder
        and activation.num_bits == 8 and activation.type == "int"
        and activation.strategy == "token" and activation.symmetric
        and activation.dynamic
    ):
        return None
    return weight


def around_get_moe_scheme(original, config, layer, layer_name=None):
    scheme = _packed_moe_scheme(config, layer, layer_name) if is_hcu() else None
    if scheme is None:
        return original(config, layer, layer_name)
    weight, activation = scheme.get("weights"), scheme.get("input_activations")
    from sglang.srt.layers.moe import get_moe_runner_backend

    if (
        weight is not None and activation is None and not weight.dynamic
        and config._is_wna16_triton_moe_supported(weight)
        and get_moe_runner_backend().is_auto()
    ):
        logger.info("Using CompressedTensorsWNA16TritonMoE for %s (HCU auto)", layer_name)
        return CompressedTensorsWNA16TritonMoE(config, weight_quant=weight)
    if _channel_int4_token_int8(weight, activation) is None:
        return original(config, layer, layer_name)
    from sglang.srt.layers.moe import get_moe_a2a_backend
    from sglang.srt.runtime_context import get_parallel

    backend = get_moe_runner_backend()
    if not (backend.is_auto() or backend.is_triton()):
        raise ValueError("HCU channel W4A8 currently requires --moe-runner-backend triton")
    if get_moe_a2a_backend().value != "none" or get_parallel().moe_ep_size != 1:
        raise ValueError("HCU channel W4A8 currently requires standard dispatch and EP=1")
    logger.info("Using HCUCompressedTensorsW4A8Int8MoE for %s (channel INT4/token INT8)", layer_name)
    return HCUCompressedTensorsW4A8Int8MoE(config, weight)


def _transpose_loader(original):
    @wraps(original)
    def load(param, loaded_weight, *args, **kwargs):
        return original(param, loaded_weight.t().contiguous(), *args, **kwargs)

    return load


def _swap_nibbles(data):
    return ((data << 4) | (data >> 4))


def _parameter_like(old, data):
    new = Parameter(data, requires_grad=False)
    new.__dict__.update(old.__dict__)
    return new


class HCUCompressedTensorsW4A8Int8MoE(CompressedTensorsWNA16MoE):
    def create_weights(self, layer, num_experts, hidden_size,
                       intermediate_size_per_partition, params_dtype, **attrs):
        if hidden_size % 8 or intermediate_size_per_partition % 8:
            raise ValueError("HCU compressed W4A8 requires packed K dimensions divisible by 8")
        if attrs.get("with_bias", False):
            raise ValueError("HCU compressed W4A8 does not support expert bias")
        attrs["weight_loader"] = _transpose_loader(attrs["weight_loader"])
        super().create_weights(layer, num_experts, hidden_size,
                               intermediate_size_per_partition, torch.float32, **attrs)
        layer._hcu_w4a8_converted = False

    def create_moe_runner(self, layer, moe_runner_config):
        if not moe_runner_config.is_gated:
            raise ValueError("HCU compressed W4A8 requires gated expert projections")
        if moe_runner_config.activation not in ("silu", "gelu"):
            raise ValueError("HCU compressed W4A8 supports only SiLU or GELU")
        if moe_runner_config.swiglu_limit is not None and moe_runner_config.activation != "silu":
            raise ValueError("HCU compressed W4A8 swiglu_limit requires SiLU")
        from hcu_sglang.layers.quantization import slimquant_w4a8_marlin as q

        q._ensure_lightop_w4a8_triton_available()
        self.moe_runner_config = moe_runner_config
        self.runner = None

    def process_weights_after_loading(self, layer):
        if layer._hcu_w4a8_converted:
            return
        for name in ("w13_weight_packed", "w2_weight_packed"):
            old = getattr(layer, name)
            data = old.data.transpose(1, 2).contiguous().view(torch.uint8)
            data = (_swap_nibbles(data) ^ 0x88).view(torch.int8)
            setattr(layer, name, _parameter_like(old, data))
        for name in ("w13_weight_scale", "w2_weight_scale"):
            old = getattr(layer, name)
            data = old.data.transpose(1, 2).squeeze(-1).contiguous().float().div(16).unsqueeze(-1)
            setattr(layer, name, _parameter_like(old, data))
        layer._hcu_w4a8_converted = True

    def restore_weights_before_loading(self, layer):
        if not layer._hcu_w4a8_converted:
            return
        for name in ("w13_weight_packed", "w2_weight_packed"):
            old = getattr(layer, name)
            data = _swap_nibbles(old.data.view(torch.uint8) ^ 0x88).contiguous()
            data = data.view(torch.int32).transpose(1, 2).contiguous()
            setattr(layer, name, _parameter_like(old, data))
        for name in ("w13_weight_scale", "w2_weight_scale"):
            old = getattr(layer, name)
            setattr(layer, name, _parameter_like(old, old.data.mul(16).transpose(1, 2).contiguous()))
        layer._hcu_w4a8_converted = False

    def apply_weights(self, layer, dispatch_output):
        from sglang.srt.layers.moe.token_dispatcher import DispatchOutputChecker
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
        from sglang.srt.layers.moe.topk import apply_topk_weights_cpu
        from hcu_sglang.layers.quantization import slimquant_w4a8_marlin as q

        if not DispatchOutputChecker.format_is_standard(dispatch_output):
            raise ValueError("HCU compressed W4A8 Triton requires standard dispatch")
        x = dispatch_output.hidden_states
        if dispatch_output.hidden_states_scale is not None or x.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("HCU compressed W4A8 expects BF16/FP16 activations before INT8 quantization")
        if not layer._hcu_w4a8_converted:
            raise RuntimeError("HCU compressed W4A8 weights have not been finalized")
        config = self.moe_runner_config
        weights, ids, _ = dispatch_output.topk_output
        x, weights = apply_topk_weights_cpu(config.apply_router_weight_on_input, weights, x)
        w1, w2 = layer.w13_weight_packed, layer.w2_weight_packed
        cache = q.get_moe_cache(ids.shape[1], w1.shape[1], w2.shape[1], device=x.device, dtype=x.dtype)
        output = q.fused_experts_impl_w4a8_triton(
            x, w1, w2, weights, ids, cache, activation=config.activation,
            apply_router_weight_on_input=config.apply_router_weight_on_input,
            global_num_experts=config.num_experts, expert_map=None,
            w1_scale=layer.w13_weight_scale, w2_scale=layer.w2_weight_scale,
            routed_scaling_factor=1.0 if config.routed_scaling_factor is None else config.routed_scaling_factor,
            swiglu_limit=config.swiglu_limit,
        )
        return StandardCombineInput(hidden_states=output)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.quantization.compressed_tensors.compressed_tensors."
        "CompressedTensorsConfig.get_moe_scheme",
        around_get_moe_scheme, HookType.AROUND,
    )
