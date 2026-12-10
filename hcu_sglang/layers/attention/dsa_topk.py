"""HCU LightOp routing for legacy DSA fused Top-K transforms."""

from __future__ import annotations

from typing import Any, Callable, List, Optional

import torch

from hcu_sglang.utils.detection import is_hcu


def _hcu_ragged_topk_v2_supported(
    score: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    out_offsets: torch.Tensor,
    row_starts: Optional[torch.Tensor],
) -> bool:
    max_index = torch.iinfo(torch.int32).max
    if not (
        topk == 2048
        and score.is_cuda
        and score.dtype == torch.float32
        and score.dim() == 2
        and score.shape[0] <= max_index
        and 4096 <= score.shape[1] <= max_index
        and score.stride(1) == 1
        and score.stride(0) >= score.shape[1]
        and score.stride(0) % 4 == 0
        and score.data_ptr() % 16 == 0
    ):
        return False

    arch = getattr(torch.cuda.get_device_properties(score.device), "gcnArchName", "")
    return arch.split(":", 1)[0] == "gfx938" and all(
        tensor.device == score.device
        and tensor.shape == (score.shape[0],)
        and tensor.dtype == torch.int32
        and tensor.is_contiguous()
        for tensor in (lengths, out_offsets, row_starts)
        if tensor is not None
    )


def _uses_v2_transform(
    backend,
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    topk_transform_method,
    attn_metadata,
    topk_indices_offset: Optional[torch.Tensor],
    row_starts: Optional[torch.Tensor],
    batch_idx_list: Optional[List[int]],
) -> bool:
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    if not backend.should_use_topk_v2() or not 0 < topk <= 2048:
        return False
    if topk_transform_method == TopkTransformMethod.PAGED:
        return (
            (not is_hcu() or envs.SGLANG_HCU_TOPK_V2_PAGED.get())
            and row_starts is None
            and batch_idx_list is None
            and lengths.shape[0]
            == logits.shape[0]
            == attn_metadata.real_page_table.shape[0]
        )
    if topk_transform_method == TopkTransformMethod.RAGGED:
        if is_hcu():
            return (
                topk_indices_offset is not None
                and batch_idx_list is None
                and _hcu_ragged_topk_v2_supported(
                    logits, lengths, topk, topk_indices_offset, row_starts
                )
            )
        return (
            topk_indices_offset is not None
            and batch_idx_list is None
            and lengths.shape[0] == logits.shape[0] == topk_indices_offset.shape[0]
        )
    return False


def around_topk_transform(
    original: Callable[..., torch.Tensor],
    backend,
    logits: torch.Tensor,
    lengths: torch.Tensor,
    topk: int,
    topk_transform_method,
    attn_metadata,
    cu_seqlens_q_topk: Optional[torch.Tensor] = None,
    topk_indices_offset: Optional[torch.Tensor] = None,
    row_starts: Optional[torch.Tensor] = None,
    batch_idx_list: Optional[List[int]] = None,
    force_unfused_topk: bool = False,
) -> torch.Tensor:
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod

    _is_hcu = is_hcu()
    if (
        not _is_hcu
        or not backend.is_sgl_kernel()
        or not envs.SGLANG_DSA_FUSE_TOPK.get()
        or force_unfused_topk
    ):
        return original(
            backend,
            logits,
            lengths,
            topk,
            topk_transform_method,
            attn_metadata,
            cu_seqlens_q_topk,
            topk_indices_offset,
            row_starts,
            batch_idx_list,
            force_unfused_topk,
        )

    if _uses_v2_transform(
        backend,
        logits,
        lengths,
        topk,
        topk_transform_method,
        attn_metadata,
        topk_indices_offset,
        row_starts,
        batch_idx_list,
    ):
        if topk_transform_method == TopkTransformMethod.RAGGED:
            from sglang.kernels.ops.attention.dsv4.topk import topk_transform_ragged_hcu

            return topk_transform_ragged_hcu(
                logits,
                lengths,
                out_offsets=topk_indices_offset,
                row_starts=row_starts,
            )
        return original(
            backend,
            logits,
            lengths,
            topk,
            topk_transform_method,
            attn_metadata,
            cu_seqlens_q_topk,
            topk_indices_offset,
            row_starts,
            batch_idx_list,
            force_unfused_topk,
        )

    from lightop import (
        fast_topk_transform_fused,
        fast_topk_transform_ragged_fused,
    )

    if attn_metadata.page_table_1 is None:
        raise RuntimeError("Legacy DSA Top-K requires a page_size=1 page table")
    if topk_transform_method == TopkTransformMethod.PAGED:
        page_table_size_1 = (
            attn_metadata.page_table_1[batch_idx_list]
            if batch_idx_list is not None
            else attn_metadata.page_table_1
        )
        return fast_topk_transform_fused(
            score=logits,
            lengths=lengths,
            page_table_size_1=page_table_size_1,
            cu_seqlens_q=cu_seqlens_q_topk,
            topk=topk,
            row_starts=row_starts,
        )
    if topk_transform_method == TopkTransformMethod.RAGGED:
        if topk_indices_offset is None:
            raise RuntimeError(
                "RAGGED topk_transform requires topk_indices_offset; "
                "expected extend-without-speculative metadata."
            )
        if _is_hcu and topk == 2048 and row_starts is None:
            row_starts = torch.zeros_like(lengths)
        return fast_topk_transform_ragged_fused(
            score=logits,
            lengths=lengths,
            topk_indices_offset=topk_indices_offset,
            topk=topk,
            row_starts=row_starts,
        )
    raise RuntimeError(f"Unsupported topk transform method: {topk_transform_method}")


def register_hooks() -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.layers.attention.dsa.dsa_topk_backend."
        "DSATopKBackend.topk_transform",
        around_topk_transform,
        HookType.AROUND,
    )
