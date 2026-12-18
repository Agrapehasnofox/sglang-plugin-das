# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.skipif(
    os.getenv("HCU_PLUGIN_RUN_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="explicit GPU lane",
)
def test_long_paged_select_replay_and_fp8_prefill(monkeypatch):
    from hcu_sglang.environ import register_envs
    from hcu_sglang.models.qwen import qsa_prefill, qsa_select
    from hcu_sglang.utils.detection import get_gcn_arch
    from sglang.srt.runtime_context import get_parallel

    if get_gcn_arch().split(":")[0] not in ("gfx936", "gfx938"):
        pytest.skip("requires gfx936 or gfx938")
    register_envs()
    monkeypatch.setenv("SGLANG_HCU_QSA_PREFILL_KEY_SPAN", "0")
    torch.manual_seed(389)
    pages_per_req = 3907
    pages = torch.randperm(2 * pages_per_req, device="cuda", dtype=torch.int32).view(2, -1)
    lengths = torch.tensor([250000, 8455], device="cuda", dtype=torch.int32)
    req = torch.arange(2, device="cuda", dtype=torch.int32).repeat_interleave(5)
    pos = lengths[req].long() - 5 + torch.arange(5, device="cuda").repeat(2)
    query = torch.randn(10, 4, 128, device="cuda", dtype=torch.bfloat16)
    cache = torch.randn(2 * pages_per_req, 16, 1, 128, device="cuda", dtype=torch.bfloat16)
    indexer = SimpleNamespace(
        index_n_heads=4, compress_ratio=4, token_topk=2048,
        index_kv_heads=1, index_head_dim=128,
    )
    pool = SimpleNamespace(
        qsa_compressed_dtype=torch.bfloat16, qsa_compressed_page_size=16,
        qsa_index_kv_heads=1, qsa_index_head_dim=128,
        get_qsa_compressed_k_buffer=lambda layer: cache,
    )
    meta = SimpleNamespace(
        token_to_kv_pool=pool, is_cuda_graph=False, compress_ratio=4, block_topk=512,
        token_to_batch_idx=req, get_seqlens_int32=lambda: lengths,
    )

    def check_selection(indices):
        assert indices.shape == (10, 2051) and indices.dtype == torch.int32
        assert (indices >= -1).all()
        for i, row in enumerate(indices):
            end = int(pos[i]) + 1
            count = end // 4
            keys = cache[pages[req[i]].long()].reshape(-1, 128)[:count].float()
            scores = (keys @ query[i].float().T).relu().sum(1)
            groups = scores.topk(512).indices
            tokens = groups[:, None] * 4 + torch.arange(4, device="cuda")
            tail = torch.arange(count * 4, end, device="cuda")
            expected = torch.cat((tokens.flatten(), tail)).sort().values
            actual = row[row >= 0].long().sort().values
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def decode():
        return qsa_select.around_select_decode_tokens(
            None, indexer, query, cache, pages[req], (pos + 1) // 4, 250000, pos, lengths[req],
        )

    with get_parallel().override(attn_tp_size=1, attn_cp_size=1):
        sparse = SimpleNamespace(hcu_sparse_prefill=SimpleNamespace(page_table=pages))
        plan = qsa_select.prefill_plan(meta, sparse, pos, [250000, 8455])
        assert plan is not None
        inputs = qsa_select.PagedPrefillInputs(plan, meta, 0, pos, None)
        selected = qsa_select.select_prefill(None, indexer, query, inputs, pos, lengths[req])
        check_selection(selected)
        check_selection(decode())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = decode()
        query.normal_()
        pages.copy_(pages.flip(0))
        graph.replay()
        check_selection(captured)
        pages.copy_(pages.flip(0))

    k, v = [
        (torch.randn(2 * pages_per_req * 64, 2, 256, device="cuda", dtype=torch.bfloat16)
         * 0.3).to(torch.float8_e5m2)
        for _ in range(2)
    ]
    q = torch.randn(10, 24, 256, device="cuda", dtype=torch.bfloat16)
    storage = SimpleNamespace(
        page_size=64, kv_cache_layout="nhd",
        get_key_buffer=lambda layer: k, get_value_buffer=lambda layer: v,
    )
    backend = SimpleNamespace(token_to_kv_pool=storage)
    layer = SimpleNamespace(layer_id=0, head_dim=256, scaling=1 / 16)
    attn_plan = qsa_prefill.SparsePrefillPlan(
        None, None, (250000, 8455), (5, 5), "native-paged", pages, torch.ones(1, device="cuda"),
    )
    out = qsa_prefill.native_paged_prefill(backend, layer, q, selected, meta, attn_plan)
    assert backend._hcu_native_paged_logged
    for i, row in enumerate(selected):
        logical = row[row >= 0].long()
        slots = pages[req[i], logical // 64].long() * 64 + logical % 64
        scores = torch.einsum("hgd,nhd->hgn", q[i].float().reshape(2, 12, 256), k[slots].float())
        probs = (scores * layer.scaling).softmax(-1)
        ref = torch.einsum("hgn,nhd->hgd", probs, v[slots].float()).reshape(24, 256)
        torch.testing.assert_close(out[i].float(), ref, atol=0.002, rtol=0.015)
