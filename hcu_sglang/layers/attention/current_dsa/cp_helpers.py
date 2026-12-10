# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from typing import List, Tuple
import torch
from sglang.srt.runtime_context import get_parallel, process_model_config
from sglang.kernels.ops.attention.dsa.cp_split import dsa_cp_interleave_q_seqs_kernel as dsa_cp_round_robin_split_q_seqs_kernel
from hcu_sglang.models.deepseek.current_v4.hcu_backend.compat import is_dsa_prefill_cp_round_robin_split, dsa_cp_round_robin_split_data
from hcu_sglang.layers.attention.current_dsa.forward_batch_utils import effective_forward_mode
from hcu_sglang.utils.detection import is_hcu


def can_dsa_prefill_cp_round_robin_split(forward_batch: "ForwardBatch"):
    if (
        not effective_forward_mode(forward_batch).is_context_parallel_extend()
        or not is_dsa_prefill_cp_round_robin_split()
    ):
        return False
    cp_size = get_parallel().attn_cp_size
    if cp_size <= 1:
        return False

    from hcu_sglang.cp_token_counts import enable_cp_v2
    from sglang.srt.layers.cp.utils import is_cp_active

    if enable_cp_v2():
        return is_cp_active(forward_batch)
    if is_hcu():
        hf_config = process_model_config().hf_config
        architectures = getattr(hf_config, "architectures", None) or ()
        if architectures and architectures[0] == "Glm5NextForConditionalGeneration":
            return False
    seq_len = sum(forward_batch.extend_seq_lens_cpu)
    return seq_len >= cp_size and seq_len % cp_size == 0

def dsa_cp_round_robin_split_q_seqs_cpu(extend_seqs):
    cp_size = get_parallel().attn_cp_size
    cp_rank = get_parallel().attn_cp_rank
    extra_seq = 0
    q_seqs = []
    for cur_len in extend_seqs:
        cur_len += extra_seq
        cur_seq = cur_len // cp_size + int(cur_len % cp_size > cp_rank)
        q_seqs.append(cur_seq)
        extra_seq = cur_len - cur_seq * cp_size
    bs_idx = [i for i, q_len in enumerate(q_seqs) if q_len > 0]
    q_seqs = [q_len for q_len in q_seqs if q_len > 0]
    return q_seqs, bs_idx

def dsa_cp_round_robin_split_q_seqs(
    extend_seqs_cpu, extend_seqs
) -> Tuple[List, torch.Tensor, List, torch.Tensor]:
    cp_size = get_parallel().attn_cp_size
    cp_rank = get_parallel().attn_cp_rank
    ret_q_lens_cpu, bs_idx_cpu = dsa_cp_round_robin_split_q_seqs_cpu(extend_seqs_cpu)
    ret_q_lens = torch.empty(
        (len(bs_idx_cpu),), device=extend_seqs.device, dtype=extend_seqs.dtype
    )
    bs_idx = torch.empty(
        (len(bs_idx_cpu),), device=extend_seqs.device, dtype=torch.int32
    )
    dsa_cp_round_robin_split_q_seqs_kernel[(1,)](
        extend_seqs, ret_q_lens, bs_idx, len(extend_seqs), cp_size, cp_rank
    )
    return ret_q_lens_cpu, ret_q_lens, bs_idx_cpu, bs_idx
