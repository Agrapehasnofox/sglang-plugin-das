from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _expand_ordered_blocks(
    blocks_ptr, positions_ptr, lengths_ptr, output_ptr,
    block_stride: tl.constexpr, position_stride: tl.constexpr,
    length_stride: tl.constexpr, output_stride: tl.constexpr,
    BLOCK_TOPK: tl.constexpr, RATIO: tl.constexpr,
    TOKEN_TOPK: tl.constexpr, FINAL_TOPK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr, OUTPUT_SIZE: tl.constexpr,
):
    row = tl.program_id(0)
    block_cols = tl.arange(0, BLOCK_SIZE)
    blocks = tl.load(blocks_ptr + row * block_stride + block_cols,
                     block_cols < BLOCK_TOPK, other=-1)
    blocks = tl.sort(blocks, descending=True)
    length = tl.load(lengths_ptr + row * length_stride)
    visible = tl.load(positions_ptr + row * position_stride) + 1
    tail_start = (visible // RATIO) * RATIO
    tail_count = tl.maximum(0, tl.minimum(visible, length) - tail_start)
    cols = tl.arange(0, OUTPUT_SIZE)
    expanded_cols = tl.maximum(cols - tail_count, 0)
    source_cols = tl.minimum(expanded_cols // RATIO, BLOCK_SIZE - 1)
    selected = tl.gather(blocks, source_cols, axis=0)
    tokens = selected * RATIO + RATIO - 1 - expanded_cols % RATIO
    valid = ((expanded_cols < TOKEN_TOPK) & (selected >= 0)
             & (tokens < length) & (cols >= tail_count))
    result = tl.where(cols < tail_count, tail_start + tail_count - 1 - cols,
                      tl.where(valid, tokens, -1))
    tl.store(output_ptr + row * output_stride + cols, result, cols < FINAL_TOPK)


def around_expand_blocks(original, block_indices, query_positions,
                         sequence_lengths, compress_ratio, token_topk):
    if (not block_indices.is_cuda or token_topk % compress_ratio
            or block_indices.shape[1] * compress_ratio != token_topk):
        result = original(block_indices, query_positions, sequence_lengths,
                          compress_ratio, token_topk)
        return result.sort(dim=-1, descending=True).values
    block_indices = block_indices.contiguous()
    query_positions = query_positions.to(device=block_indices.device)
    sequence_lengths = sequence_lengths.to(device=block_indices.device)
    rows, block_topk = block_indices.shape
    final_topk = token_topk + compress_ratio - 1
    if query_positions.numel() != rows or sequence_lengths.numel() != rows:
        raise ValueError('QSA positions and lengths must match selected block rows')
    output = torch.empty((rows, final_topk), dtype=torch.int32,
                         device=block_indices.device)
    if rows:
        _expand_ordered_blocks[(rows,)](
            block_indices, query_positions, sequence_lengths, output,
            block_indices.stride(0), query_positions.stride(0),
            sequence_lengths.stride(0), output.stride(0),
            BLOCK_TOPK=block_topk, RATIO=compress_ratio,
            TOKEN_TOPK=token_topk, FINAL_TOPK=final_topk,
            BLOCK_SIZE=triton.next_power_of_2(block_topk),
            OUTPUT_SIZE=triton.next_power_of_2(final_topk), num_warps=8,
        )
    return output
