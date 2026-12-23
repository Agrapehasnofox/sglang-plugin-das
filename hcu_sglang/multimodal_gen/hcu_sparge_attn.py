# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    trailing_padding_used_len,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.sparge_attn import (
    SpargeAttentionBackend,
    SpargeAttentionImpl,
)
from sglang.multimodal_gen.runtime.server_args import get_global_server_args

from .sparge_config import parse_sparge_config


class HcuSpargeAttentionBackend(SpargeAttentionBackend):
    @staticmethod
    def get_impl_cls():
        return HcuSpargeAttentionImpl


class HcuSpargeAttentionImpl(SpargeAttentionImpl):
    def __init__(
        self, num_heads, head_size, softmax_scale, causal=False, num_kv_heads=None,
        prefix="", packed_trailing_padding=False, **kwargs,
    ):
        if head_size not in SpargeAttentionBackend.get_supported_head_sizes():
            raise ValueError("SpargeAttention requires head size 64 or 128")
        if num_kv_heads is not None and num_kv_heads != num_heads:
            raise ValueError("SpargeAttention does not support grouped-query attention")
        options = parse_sparge_config(
            get_global_server_args().attention_backend_config or {},
            head_size=head_size, causal=causal, scale=softmax_scale,
        )
        self.num_heads = num_heads
        self.head_size = head_size
        self.prefix = prefix
        self.packed_trailing_padding = packed_trailing_padding
        self.causal = options.pop("is_causal")
        self.softmax_scale = options.pop("scale")
        self.topk = options["topk"]
        self.output_dtype = {
            "query.dtype": None, "fp16": torch.float16, "float16": torch.float16,
            "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
        }[options.pop("output_dtype")]
        self.options = options
        self._vectors = {k: v for k, v in options.items() if isinstance(v, tuple)}
        self._head_cache = {}

    def _kernel_options(self, heads, device):
        if not self._vectors:
            return self.options
        key = (heads, device)
        if key not in self._head_cache:
            from sglang.multimodal_gen.runtime.distributed.parallel_state import (
                get_ulysses_ctx,
            )

            world, rank = get_ulysses_ctx()
            options = self.options.copy()
            for name, values in self._vectors.items():
                if len(values) == heads * world and world > 1:
                    values = values[rank * heads : (rank + 1) * heads]
                if len(values) != heads:
                    raise ValueError(
                        f"{name} expects {heads} local or {heads * world} pre-Ulysses heads"
                    )
                options[name] = torch.tensor(values, dtype=torch.float32, device=device)
            self._head_cache[key] = options
        return self._head_cache[key]

    def _attention_op(self, query, key, value, **kwargs):
        options = self._kernel_options(query.shape[-2], query.device)
        kwargs.update(options)
        result = spas_sage2_attn_meansim_topk_cuda(
            query, key, value, output_dtype=self.output_dtype or query.dtype, **kwargs
        )
        if options["return_sparsity"]:
            result, sparsity = result
            logging.getLogger(__name__).info(
                "SpargeAttention layer=%s tokens=%d sparsity=%.6f",
                self.prefix, query.shape[-3], sparsity,
            )
        return result.to(query.dtype)

    def forward_varlen(
        self, query, key, value, *, cu_seqlens, max_seqlen, cu_seqlens_host=None
    ):
        if (
            query.ndim != 3
            or query.shape != key.shape
            or query.shape != value.shape
            or query.shape[-1] != self.head_size
        ):
            raise ValueError("Expected matching packed [tokens, heads, head_dim] Q/K/V")
        if query.dtype not in (torch.float16, torch.bfloat16) or not (
            query.dtype == key.dtype == value.dtype
        ):
            raise ValueError("Expected matching FP16 or BF16 Q/K/V")
        if query.shape[0] == 0:
            return torch.empty_like(query)
        used = None
        if self.packed_trailing_padding and cu_seqlens.numel() == 3:
            bounds = (
                cu_seqlens_host if cu_seqlens_host is not None else cu_seqlens.tolist()
            )
            used = trailing_padding_used_len(query.shape[0], max_seqlen, bounds)
        if used == 0:
            return torch.zeros_like(query)
        if used is not None:
            cu_seqlens = cu_seqlens[:2]
        cu = cu_seqlens.to(device=query.device, dtype=torch.int32).contiguous()
        result = self._attention_op(
            query[:used].contiguous(),
            key[:used].contiguous(),
            value[:used].contiguous(),
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            is_causal=self.causal,
            scale=self.softmax_scale,
            tensor_layout="NHD",
            topk=self.topk,
        )
        if used is None:
            return result
        output = torch.zeros_like(query)
        output[:used] = result
        return output
