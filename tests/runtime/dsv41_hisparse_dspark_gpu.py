import os
from types import SimpleNamespace as S
from unittest.mock import patch

import pytest
import torch

from hcu_sglang.hisparse.allocator import DeepSeekV41HiSparseTokenToKVPoolAllocator
from hcu_sglang.hisparse.coordinator import DeepSeekV41HiSparseCoordinator
from hcu_sglang.mem_cache.hcu_v4_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs

from dsv41_hisparse_gpu import fill_record, record


pytestmark = pytest.mark.skipif(os.environ.get("SGLANG_TEST_V41_HISPARSE_GPU") != "1", reason="opt-in GPU test")


@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.parametrize("prefixes", [(3, 8), (4097, 8193)])
@pytest.mark.parametrize("width,top_k", [(5, 64), (6, 512)])
def test_fixed_width_verify_swap_and_accepted_commit(graph_mode, prefixes, width, top_k):
    reset_context()
    publish(ServerArgs(model_path="dummy", page_size=256, enable_hisparse=True,
        hisparse_config='{"host_to_device_ratio": 2}'), role="tokenizer")
    coordinator = None
    try:
        pool = DeepSeekV4TokenToKVPool(
            max_num_reqs=4, swa_size=1024, c4_size=0, c128_size=0,
            c4_state_pool_size=0, c128_state_pool_size=0, page_size=256,
            swa_page_size=256, dtype=torch.float8_e4m3fn,
            c4_state_dtype=torch.float32, c128_state_dtype=torch.float32,
            qk_nope_head_dim=448, qk_rope_head_dim=64, indexer_head_dim=128,
            layer_num=4, device="cuda", enable_memory_saver=False,
            compression_ratios=[1, 2, 1, 2], kv_source_layers=[0, 1],
            full_size=65536, enable_hisparse=True,
        )
        logical = PagedTokenToKVPoolAllocator(65536, 256, pool.dtype, "cuda", pool, need_sort=False)
        allocator = DeepSeekV41HiSparseTokenToKVPoolAllocator(logical)
        req_pool = S(req_to_token=torch.zeros((4, 16384), dtype=torch.int64, device="cuda"), max_context_len=16384)
        with patch("torch.distributed.get_world_size", return_value=1):
            coordinator = DeepSeekV41HiSparseCoordinator(
                req_pool, allocator, top_k, max(256, 2 * top_k), "cuda", None, num_draft_tokens=width,
            )
        before = {r: a.hisparse_attn_allocator.available_size() for r, a in allocator.ratio_allocators.items()}
        reqs = torch.full((4,), 2**30, dtype=torch.int64, device="cuda")
        positions = torch.zeros(4 * width, dtype=torch.int64, device="cuda")
        lens = torch.ones(4, dtype=torch.int64, device="cuda")
        topk = {r: torch.full((4 * width, top_k), -1, dtype=torch.int32, device="cuda") for r in (1, 2)}
        coordinator.init_cuda_graph_state(4)
        graphs = {}
        if graph_mode:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for layer, ratio in ((0, 1), (1, 2)):
                    coordinator.swap_in_selected_pages(reqs, lens, topk[ratio], layer, positions=positions)
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            for layer, ratio in ((0, 1), (1, 2)):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    output = coordinator.swap_in_selected_pages(reqs, lens, topk[ratio], layer, positions=positions)
                graphs[ratio] = graph, output
                graph.replay()
                assert torch.all(output == -1)
        reqs[:2] = torch.arange(2, device="cuda")
        requests, allocations = [], []
        for rid, prefix in enumerate(prefixes):
            slots = logical.alloc((prefix + 3 * width + 255) // 256 * 256)
            slots = slots.view(-1, 256).flip(0).reshape(-1)
            allocations.append(slots)
            req_pool.req_to_token[rid, :slots.numel()] = slots
            requests.append(S(rid=f"spec-{rid}", extend_end=prefix, kv=S(req_pool_idx=rid, kv_allocated_len=prefix)))
        for child in coordinator.pools.values():
            for host in child.mem_pool_host.kv_buffer:
                host.copy_(torch.randint(0, 200, host.shape, dtype=torch.uint8))
        for req in requests:
            coordinator.admit_request_direct(req)
        prefix = torch.tensor(prefixes, dtype=torch.int64, device="cuda")
        for iteration in range(2):
            host_prefixes = prefix.tolist()
            verify_locs = torch.cat([req_pool.req_to_token[rid, n:n + width] for rid, n in enumerate(host_prefixes)])
            positions[:2 * width].copy_((prefix[:, None] + torch.arange(width, device="cuda")).reshape(-1))
            lens[:2].copy_(prefix + width)
            coordinator.prepare_spec_verify(reqs[:2], prefix, verify_locs)
            coordinator.num_real_reqs.fill_(2)
            for ratio, child in coordinator.pools.items():
                layout, page = child.mem_pool_device.kv_layout, child.page_size
                for rid, n in enumerate(host_prefixes):
                    for step in range(width):
                        if (n + step + 1) % ratio:
                            continue
                        logical_slot = int(verify_locs[rid * width + step]) // ratio
                        hot = int(child.mem_pool_device.full_to_hisparse_device_index_mapping[logical_slot])
                        for buffer in child.mem_pool_device.kv_buffer:
                            fill_record(buffer, hot, page, layout, 50 + 30 * rid + 16 * iteration + step)
                for row in range(2 * width):
                    count = (int(positions[row]) + 1) // ratio
                    values = torch.arange(max(0, count - top_k), count, dtype=torch.int32, device="cuda")
                    topk[ratio][row].fill_(-1)
                    topk[ratio][row, :values.numel()].copy_(values)
                layer = 0 if ratio == 1 else 1
                if graph_mode:
                    graph, output = graphs[ratio]
                    graph.replay()
                    assert torch.all(output[2 * width:] == -1)
                else:
                    output = coordinator.swap_in_selected_pages(reqs, lens, topk[ratio], layer, positions=positions)
                torch.cuda.synchronize()
                snapshot = child.mem_pool_device.kv_buffer[0].cpu()
                output_cpu = output.cpu()
                for row in range(2 * width):
                    rid = row // width
                    for column, index in enumerate(topk[ratio][row].tolist()):
                        if index < 0:
                            assert int(output_cpu[row, column]) == -1
                            continue
                        got = record(snapshot, int(output_cpu[row, column]), page, layout)
                        if index >= host_prefixes[rid] // ratio:
                            step = index * ratio + ratio - 1 - host_prefixes[rid]
                            value = 50 + 30 * rid + 16 * iteration + step
                            assert torch.all(got[:layout.data_bytes] == value)
                            assert torch.all(got[layout.data_bytes:] == value + 1)
                        else:
                            host_slot = int(child.req_to_host_pool[rid, index])
                            torch.testing.assert_close(got, record(child.mem_pool_host.kv_buffer[0], host_slot, page, layout))
            accepted = torch.tensor([2, width], dtype=torch.int64, device="cuda")
            coordinator.commit_spec_verify(reqs[:2], prefix, verify_locs, accepted)
            torch.cuda.synchronize()
            for ratio, child in coordinator.pools.items():
                for rid, n in enumerate(host_prefixes):
                    for step in range(width):
                        if (n + step + 1) % ratio:
                            continue
                        slot = int(verify_locs[rid * width + step]) // ratio
                        assert int(child.mem_pool_device.full_to_hisparse_device_index_mapping[slot]) == 0
                        if step < int(accepted[rid]):
                            got = record(child.mem_pool_host.kv_buffer[0], slot, child.page_size, child.mem_pool_device.kv_layout)
                            assert torch.all(got[:child.mem_pool_device.kv_layout.data_bytes] == 50 + 30 * rid + 16 * iteration + step)
                        else:
                            assert int(child.req_to_host_pool[rid, (n + step + 1) // ratio - 1]) == -1
            prefix = prefix + accepted
        for req, slots in zip(requests, allocations):
            coordinator.request_finished(req)
            allocator.free(slots)
        for spec in coordinator.spec_pools.values():
            for state in spec.states:
                assert torch.all(state.cache_index[:2] == -1)
                assert torch.all(state.cache_policy[:3] == 0)
        assert logical.available_size() == 65536
        assert before == {r: a.hisparse_attn_allocator.available_size() for r, a in allocator.ratio_allocators.items()}
    finally:
        if coordinator is not None:
            coordinator.destroy()
        reset_context()
