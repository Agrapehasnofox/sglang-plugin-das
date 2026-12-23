# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace

import torch


def main():
    rank = int(os.environ.get("LOCAL_RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    assert world in (1, 2)
    torch.cuda.set_device(rank)
    from sglang.multimodal_gen.runtime.platforms.plugins import apply_plugin_hooks

    apply_plugin_hooks()
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.multimodal_gen.runtime.models.dits.minimax_h3 import (
        MiniMaxH3Attention,
        _minimax_h3_attention_core_impl,
    )
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
    from sglang.multimodal_gen.runtime.server_args import set_global_server_args
    from spas_sage_attn import spas_sage2_attn_meansim_topk_cuda

    if world > 1:
        init_distributed_environment(world_size=world, rank=rank, local_rank=rank)
        initialize_model_parallel(sequence_parallel_degree=world, ulysses_degree=world)
    torch.manual_seed(123)
    cases = [((0, 1025, 1040), 1025, True), ((0, 129, 129, 642), 513, False),
             ((0, 38), 38, False)]
    if world == 1:
        cases.extend([((0, 0, 16), 0, True), ((0, 0), 0, False)])
    configs = [{"precision": p, "topk": 0.75} for p in ("int8_bf16", "int8", "int4")]
    configs.extend([
        {"precision": "int8_bf16", "cdfthreshd": [0.6, 0.7, 0.8, 0.9],
         "pvthreshd": [0.5, 5, 10, 50], "simthreshd1": -0.2, "smooth_k": False,
         "attention_sink": True, "return_sparsity": True, "is_causal": True,
         "scale": 0.1, "output_dtype": "fp16"},
        {"topk": [0.25, 0.5, 0.75, 1.0], "simthreshd1": [-0.1, 0.1, 0.2, 0.3]},
    ])
    for config in configs:
        reference = {
            k: torch.tensor(v, device="cuda") if isinstance(v, list) else v
            for k, v in config.items()
        }
        if "cdfthreshd" in config:
            reference["topk"] = None
        reference.setdefault("scale", 128**-0.5)
        reference["output_dtype"] = torch.float16 if "output_dtype" in config else torch.bfloat16
        set_global_server_args(SimpleNamespace(attention_backend_config=config))
        layer = MiniMaxH3Attention.__new__(MiniMaxH3Attention)
        torch.nn.Module.__init__(layer)
        layer.num_heads = 4
        layer.head_dim = 128
        layer.softmax_scale = 128**-0.5
        layer.prefix = "blocks.0"
        layer._attention_impl = None
        layer._selected_attention_backend = AttentionBackendEnum.SPARGE_ATTN
        layer._quant_config = None
        for bounds, maximum, padded in cases:
            cu = torch.tensor(bounds, device="cuda", dtype=torch.int32)
            qkv = torch.randn(
                bounds[-1], 3, 4, 128, dtype=torch.bfloat16, device="cuda"
            ).unbind(1)
            out = _minimax_h3_attention_core_impl(
                layer, *(x.chunk(world)[rank] for x in qkv),
                cu_seqlens=cu, cu_seqlens_host=bounds,
                max_seqlen=maximum, ulysses_active=world > 1,
            )
            live = maximum if padded else bounds[-1]
            offsets = cu[:2] if padded else cu
            ref = torch.zeros_like(qkv[0])
            if live:
                result = spas_sage2_attn_meansim_topk_cuda(
                    *(x[:live].contiguous() for x in qkv),
                    cu_seqlens_q=offsets, cu_seqlens_k=offsets,
                    **reference,
                )
                ref[:live] = result[0] if isinstance(result, tuple) else result
            torch.testing.assert_close(out, ref.chunk(world)[rank], atol=0, rtol=0)
            assert out.isfinite().all()
            print(f"PASS rank={rank} {config} {bounds}")
    if world > 1:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
