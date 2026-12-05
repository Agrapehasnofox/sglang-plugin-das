# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional, Tuple

import msgspec
import torch


class Int8PerTokenInput(msgspec.Struct, frozen=True):
    x: torch.Tensor
    q: torch.Tensor
    scale: torch.Tensor


@lru_cache(maxsize=1)
def is_lightop_sglang_rms_quant_available() -> bool:
    """Return whether the audited LightOp entry point can run on this host."""

    if torch.version.hip is None:
        return False
    try:
        import lightop
    except Exception:
        # This is a capability probe: a stale ABI, missing shared object, or
        # partially installed package must select the native fallback.
        return False
    return hasattr(lightop, "rms_norm_dynamic_per_token_quant_sglang") and hasattr(
        getattr(lightop, "op", None), "rms_norm_dynamic_per_token_quant_sglang"
    )


def supports_fused_rms_quant_input(
    input: torch.Tensor,
    weight: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
) -> bool:
    """Return whether the LightOp fast path can preserve the current semantics.

    The production GLM5-N path uses two-dimensional, contiguous BF16 tensors
    with hidden sizes 4096 and 1536.  Keep the initial integration deliberately
    narrow so an unsupported view falls back to native RMSNorm + quantization
    instead of silently taking one of LightOp's generic strided paths.
    """

    return is_lightop_sglang_rms_quant_available() and _is_narrow_rms_quant_input(
        input, weight, residual
    )


@lru_cache(maxsize=1)
def is_lightop_rms_fp8_quant_available() -> bool:
    if torch.version.hip is None:
        return False
    try:
        from lightop import norm
    except Exception:
        return False
    return hasattr(norm, "rms_norm_per_token_fp8_quant")


def supports_int8_quantized_input(linear) -> bool:
    return bool(
        getattr(linear.quant_method, "supports_prequantized_input", False)
        and (
            getattr(linear.quant_method, "supports_int8_quantized_input", False)
            or getattr(
                getattr(linear, "scheme", None), "supports_int8_quantized_input", False
            )
        )
    )


def _is_narrow_rms_quant_input(
    input: torch.Tensor,
    weight: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    *,
    allow_strided: bool = False,
    max_width: int = 8192,
) -> bool:
    if input.numel() == 0 or input.dim() != 2 or not input.is_cuda:
        return False
    if input.dtype not in (torch.float16, torch.bfloat16):
        return False
    if (
        weight.dtype != input.dtype
        or weight.device != input.device
        or weight.shape != (input.shape[-1],)
    ):
        return False
    if input.shape[-1] % 16 != 0 or input.shape[-1] > max_width:
        return False
    if not weight.is_contiguous():
        return False
    if allow_strided:
        if (
            input.stride(1) != 1
            or not input.shape[1] <= input.stride(0) <= 2147483647
            or input.stride(0) % 8
        ):
            return False
    elif not input.is_contiguous():
        return False
    if input.data_ptr() % 16 != 0 or weight.data_ptr() % 16 != 0:
        return False
    if residual is not None:
        if (
            residual.shape != input.shape
            or residual.dtype != input.dtype
            or residual.device != input.device
            or not residual.is_contiguous()
            or residual.data_ptr() % 16 != 0
            or residual.untyped_storage().data_ptr()
            == input.untyped_storage().data_ptr()
        ):
            return False
    return True


def fused_rms_norm_per_token_quant(
    *,
    input: torch.Tensor,
    rms_weight: torch.Tensor,
    epsilon: float,
    quant_dtype: torch.dtype = torch.int8,
    residual: Optional[torch.Tensor] = None,
    update_input: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run LightOp RMSNorm + dynamic per-token INT8 quantization.

    ``update_input=True`` is required when the normalized BF16/FP16 value has
    consumers in addition to the quantized GEMM (for example GLM5 KDA and its
    four projections).  LightOp also updates ``residual`` in place when one is
    supplied, matching the fused-add RMSNorm contract.
    """

    if quant_dtype != torch.int8:
        raise ValueError(f"Only torch.int8 is supported, got {quant_dtype}")
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError(f"epsilon must be finite and positive, got {epsilon}")
    if not supports_fused_rms_quant_input(input, rms_weight, residual):
        raise ValueError(
            "LightOp fused RMS+INT8 quant requires an aligned, contiguous 2D "
            "FP16/BF16 input and weight, with hidden size divisible by 16 and <= 8192"
        )

    # Import lazily so the environment switch remains optional and CPU-only
    # tooling can import SGLang without loading the HIP extension.
    from lightop import rms_norm_dynamic_per_token_quant_sglang

    return rms_norm_dynamic_per_token_quant_sglang(
        input=input,
        weight=rms_weight,
        epsilon=epsilon,
        quant_dtype=quant_dtype,
        residual=residual,
        update_input=update_input,
    )


@lru_cache(maxsize=1)
def is_lightop_sglang_mla_qkv_a_rms_quant_available() -> bool:
    """Return whether the packed MLA RMSNorm+INT8 entry point is available."""
    try:
        import lightop
    except Exception:
        return False
    name = "mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang"
    return bool(
        torch.version.hip is not None
        and hasattr(lightop, name)
        and hasattr(getattr(lightop, "op", None), name)
    )


def supports_fused_mla_qkv_a_rms_quant_input(
    packed_input: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
) -> bool:
    """Check the exact packed-layout and alignment contract of the MLA op."""
    weights = (q_weight, kv_weight)
    q_cols = q_weight.numel()
    kv_cols = kv_weight.numel()
    return bool(
        is_lightop_sglang_mla_qkv_a_rms_quant_available()
        and packed_input.numel() > 0
        and packed_input.dim() == 2
        and packed_input.is_cuda
        and packed_input.dtype in (torch.float16, torch.bfloat16)
        and packed_input.is_contiguous()
        and packed_input.data_ptr() % 16 == 0
        and packed_input.shape[-1] % 8 == 0
        and q_cols + kv_cols <= packed_input.shape[-1]
        and all(0 < weight.numel() <= 8192 for weight in weights)
        and all(weight.numel() % 16 == 0 for weight in weights)
        and all(weight.dim() == 1 for weight in weights)
        and all(weight.dtype == packed_input.dtype for weight in weights)
        and all(weight.device == packed_input.device for weight in weights)
        and all(weight.is_contiguous() for weight in weights)
        and all(weight.data_ptr() % 16 == 0 for weight in weights)
    )


def fused_mla_qkv_a_rms_norm_per_token_quant(
    *,
    packed_input: torch.Tensor,
    q_weight: torch.Tensor,
    kv_weight: torch.Tensor,
    q_epsilon: float,
    kv_epsilon: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Normalize packed MLA q/kv in place and return prequantized q."""

    if not all(
        math.isfinite(epsilon) and epsilon > 0 for epsilon in (q_epsilon, kv_epsilon)
    ):
        raise ValueError("q_epsilon and kv_epsilon must be finite and positive")
    if not supports_fused_mla_qkv_a_rms_quant_input(packed_input, q_weight, kv_weight):
        raise ValueError(
            "LightOp packed MLA fusion requires an aligned contiguous 2D "
            "FP16/BF16 [q_lora, kv_lora, q_rope] tensor and aligned weights"
        )

    from lightop import mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang

    return mla_qkv_a_rms_norm_dynamic_per_token_quant_sglang(
        packed_input=packed_input,
        q_weight=q_weight,
        kv_weight=kv_weight,
        q_epsilon=q_epsilon,
        kv_epsilon=kv_epsilon,
    )


@lru_cache(maxsize=1)
def _fp8_qnorm_provider():
    try:
        from lightop import rmsnorm
    except (ImportError, OSError, RuntimeError):
        return None, False
    if not hasattr(getattr(rmsnorm, "op", None), "rms_norm_fp8_quant"):
        return None, False
    return (
        getattr(rmsnorm, "rms_norm_per_token_fp8_quant", None),
        getattr(rmsnorm, "RMS_NORM_FP8_QUANT_VERSION", 1) >= 2,
    )


def dsv41_qnorm_fp8_operand(q, norm, use_strided):
    weight = norm.weight
    if (
        not q.is_cuda
        or q.ndim != 2
        or q.numel() == 0
        or q.dtype != torch.bfloat16
        or weight.dtype != q.dtype
        or weight.device != q.device
        or weight.shape != (q.shape[1],)
        or not weight.is_contiguous()
        or q.shape[1] % 16
        or q.shape[1] > 8192
        or q.stride(1) != 1
        or q.stride(0) < q.shape[1]
        or q.stride(0) % 8
        or q.shape[0] * q.stride(0) > 2147483647
        or q.data_ptr() % 16
        or weight.data_ptr() % 16
        or not math.isfinite(norm.variance_epsilon)
        or norm.variance_epsilon <= 0
    ):
        return None
    op, supports_strided = _fp8_qnorm_provider()
    if op is None:
        return None
    if use_strided and supports_strided and not q.is_contiguous():
        normalized = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        codes, scales = op(
            q, weight, epsilon=norm.variance_epsilon, fp8type=0,
            update_input=False, norm_output=normalized,
        )
    else:
        normalized = q.contiguous()
        codes, scales = op(
            normalized, weight, epsilon=norm.variance_epsilon,
            fp8type=0, update_input=True,
        )
    return normalized, (codes, scales, q.dtype)


def linear_takes_fp8_operand(linear) -> bool:
    return linear is not None and bool(
        getattr(
            getattr(linear, "scheme", None), "supports_fp8_prequantized_input", False
        )
    )


def rms_norm_fp8_operand(
    x: torch.Tensor, norm
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.dtype]]:
    if not (
        is_lightop_rms_fp8_quant_available()
        and _is_narrow_rms_quant_input(x, norm.weight)
    ):
        return None
    from lightop.norm import rms_norm_per_token_fp8_quant

    q, scale = rms_norm_per_token_fp8_quant(
        x,
        norm.weight,
        epsilon=norm.variance_epsilon,
        fp8type=0,
        residual=None,
        update_input=True,
    )
    return q, scale, x.dtype


def opt_into_int8_operand(linear, *, quantized_only=False) -> bool:
    from sglang.srt.layers.quantization.base_config import LinearMethodBase

    enabler = getattr(linear.quant_method, "enable_prequantized_input", None)
    return bool(
        isinstance(linear.quant_method, LinearMethodBase)
        and callable(enabler)
        and enabler(linear)
        and (not quantized_only or supports_int8_quantized_input(linear))
    )


def rms_norm_int8_operand(x: torch.Tensor, norm) -> Optional[Int8PerTokenInput]:
    if not supports_fused_rms_quant_input(x, norm.weight):
        return None
    q, scale = fused_rms_norm_per_token_quant(
        input=x,
        rms_weight=norm.weight,
        epsilon=norm.variance_epsilon,
        update_input=True,
    )
    return Int8PerTokenInput(x=x, q=q, scale=scale)


def _strided_rms_quant_op(quant_dtype):
    if torch.version.hip is None:
        return None
    try:
        from lightop import rmsnorm
    except Exception:
        return None
    if quant_dtype == torch.int8:
        version = getattr(rmsnorm, "RMS_NORM_INT8_QUANT_VERSION", 1)
        name = "rms_norm_dynamic_per_token_quant_sglang"
    else:
        version = getattr(rmsnorm, "RMS_NORM_FP8_QUANT_VERSION", 1)
        name = "rms_norm_per_token_fp8_quant"
    return getattr(rmsnorm, name, None) if version >= 2 else None


def _rms_norm_strided_quant(x, norm, quant_dtype):
    op = _strided_rms_quant_op(quant_dtype)
    max_width = 8192 if quant_dtype == torch.int8 else 16384
    if (
        op is None
        or not _is_narrow_rms_quant_input(
            x, norm.weight, allow_strided=True, max_width=max_width
        )
        or x.shape[0] * x.stride(0) > 2147483647
        or not math.isfinite(norm.variance_epsilon)
        or norm.variance_epsilon <= 0
    ):
        return None
    normalized = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    q, scale = op(
        x,
        norm.weight,
        epsilon=norm.variance_epsilon,
        update_input=False,
        norm_output=normalized,
    )
    return normalized, q, scale


def rms_norm_strided_int8_operand(x: torch.Tensor, norm) -> Optional[Int8PerTokenInput]:
    result = _rms_norm_strided_quant(x, norm, torch.int8)
    return Int8PerTokenInput(*result) if result is not None else None


def rms_norm_strided_fp8_operand(x: torch.Tensor, norm):
    result = _rms_norm_strided_quant(x, norm, torch.float8_e4m3fn)
    if result is None:
        return None
    normalized, q, scale = result
    return normalized, (q, scale, x.dtype)
