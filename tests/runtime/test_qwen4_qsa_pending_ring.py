# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from hcu_sglang.models.qwen import qsa, qsa_mtp_ring
from sglang.srt.layers.attention.qsa import metadata


@pytest.mark.parametrize("verify_rows", [4, 5])
def test_verify_preserves_existing_group_members(verify_rows):
    ring = qsa_mtp_ring.pending_ring_size(4, verify_rows)
    request = torch.tensor([1])
    prior = torch.arange(12, 15)
    verify = torch.arange(15, 15 + verify_rows)
    pool = SimpleNamespace(qsa_ring_size=ring)
    indexer_metadata = SimpleNamespace(token_to_kv_pool=pool)

    def pending_slots(indexer, indexer_metadata, positions):
        return qsa.around_pending_ring_slots(
            metadata.build_pending_ring_slots,
            token_to_batch_idx=torch.zeros(len(positions), dtype=torch.int32),
            req_pool_indices=request,
            sequence_lengths=torch.tensor([15 + verify_rows]),
            logical_positions=positions,
            compress_ratio=4,
            is_extend=False,
        )

    def group_slots(indexer, indexer_metadata):
        return qsa_mtp_ring.around_group_slots(
            metadata.build_group_ring_slots,
            req_pool_indices=request,
            group_end_positions=torch.tensor([15]),
            sequence_ids=torch.tensor([0]),
            compress_ratio=4,
        )

    def write(indexer_metadata, positions):
        slots = qsa_mtp_ring.around_indexer_ring(
            pending_slots, None, indexer_metadata, positions,
        )
        state[slots] = positions

    assert ring == 8
    state = torch.zeros(2 * ring, dtype=torch.long)
    write(indexer_metadata, prior)
    write(indexer_metadata, verify)
    group = qsa_mtp_ring.around_indexer_ring(group_slots, None, indexer_metadata)
    torch.testing.assert_close(state[group], torch.tensor([[12, 13, 14, 15]]))

    legacy_pool = SimpleNamespace()
    legacy_metadata = SimpleNamespace(token_to_kv_pool=legacy_pool)
    write(legacy_metadata, prior)
    write(legacy_metadata, verify[:4])
    group = qsa_mtp_ring.around_indexer_ring(group_slots, None, legacy_metadata)
    torch.testing.assert_close(state[group], torch.tensor([[16, 17, 18, 15]]))


def test_explicit_core_ring_size_is_forwarded():
    def original(**kwargs):
        return kwargs["ring_size"]

    assert qsa.around_pending_ring_slots(
        original,
        token_to_batch_idx=torch.tensor([0]),
        req_pool_indices=torch.tensor([1]),
        sequence_lengths=torch.tensor([16]),
        logical_positions=torch.tensor([15]),
        compress_ratio=4,
        is_extend=False,
        ring_size=8,
    ) == 8


@pytest.mark.parametrize("verify", [True, False])
def test_ring_width_guard_covers_verify_and_draft_extend(verify):
    mode = SimpleNamespace(
        name="TARGET_VERIFY" if verify else "DRAFT_EXTEND_V2",
        is_target_verify=lambda: verify,
        is_draft_extend_v2=lambda: not verify,
    )
    backend = SimpleNamespace(
        compress_ratio=4,
        token_to_kv_pool=SimpleNamespace(qsa_ring_size=8),
    )
    width = "draft_token_num" if verify else "num_tokens_per_req"
    spec = SimpleNamespace(topk=1, **{width: 5})

    def original(*args):
        pytest.fail("the legacy guard was reached for a resized pool")

    qsa_mtp_ring.around_require_chain(original, backend, mode, spec)
    setattr(spec, width, 6)
    with pytest.raises(NotImplementedError, match="exceeds"):
        qsa_mtp_ring.around_require_chain(original, backend, mode, spec)

    if verify:
        spec.topk = 2
        with pytest.raises(NotImplementedError, match="topk=1"):
            qsa_mtp_ring.around_require_chain(original, backend, mode, spec)
