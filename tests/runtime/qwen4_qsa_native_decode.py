import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

GPU = os.environ.get("HCU_PLUGIN_RUN_GPU_TESTS") == "1" and torch.cuda.is_available()


@unittest.skipUnless(GPU, "explicit HCU GPU lane")
class NativePagedDecodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from hcu_sglang.environ import register_envs
        register_envs()

    def setUp(self):
        from sglang.srt.runtime_context import get_parallel
        self.enterContext(get_parallel().override(attn_cp_size=1))

    def make_backend(self, dtype, hcu_layout=True, kv_heads=2, topk=128):
        from hcu_sglang.mem_cache.hcu_mha_pool import HCUMHATokenToKVPool
        from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
        from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        pool = QSATokenToKVPool(
            size=1024, page_size=64, dtype=dtype, head_num=kv_heads, head_dim=256,
            full_attention_layer_ids=[0], device="cuda", mamba_pool=None,
            qsa_index_kv_heads=2, qsa_index_head_dim=128, qsa_compress_ratio=4,
            qsa_token_topk=topk, num_request_slots=4,
            full_kv_pool_class=HCUMHATokenToKVPool if hcu_layout else MHATokenToKVPool,
        )
        torch.manual_seed(32)
        for buffer in (pool.get_key_buffer(0), pool.get_value_buffer(0)):
            buffer.copy_((torch.randn(buffer.shape, device="cuda") * .15).to(dtype))
        pages = torch.tensor([[0, 0, 0, 0], [6, 2, 4, 8], [1, 7, 3, 5], [9, 10, 11, 12]], device="cuda")
        table = (pages[:, :, None] * 64 + torch.arange(64, device="cuda")).reshape(4, 256).to(torch.int32)
        runner = SimpleNamespace(token_to_kv_pool=pool, device="cuda", is_draft_worker=False,
                                 model_config=SimpleNamespace(context_len=256, hf_config=None),
                                 req_to_token_pool=SimpleNamespace(req_to_token=table))
        backend = QwenSparseAttnBackend(runner)
        layer = SimpleNamespace(layer_id=0, scaling=256**-.5, tp_q_head_num=24,
                                head_dim=256, k_scale_float=.5, v_scale_float=1.5)
        return backend, layer

    def batch(self, speculative=False, repeats=1):
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        requests = torch.tensor([1, 2], device="cuda", dtype=torch.int32).repeat(repeats)
        positions = torch.tensor([126, 130], device="cuda", dtype=torch.int64).repeat(repeats)
        if speculative:
            positions = (positions[:, None] + torch.arange(4, device="cuda")).flatten()
        return SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY if speculative else ForwardMode.DECODE,
            batch_size=requests.numel(),
            input_ids=torch.zeros(positions.numel(), dtype=torch.int64, device="cuda"),
            req_pool_indices=requests,
            seq_lens=torch.tensor([127, 131], dtype=torch.int32, device="cuda").repeat(repeats),
            seq_lens_cpu=torch.tensor([127, 131], dtype=torch.int32).repeat(repeats), positions=positions,
            out_cache_loc=torch.zeros_like(positions), mrope_positions=None,
            spec_info=SimpleNamespace(topk=1, draft_token_num=4) if speculative else None,
            num_padding=0,
        )

    def reference(self, backend, layer, q, indices):
        meta = backend.forward_metadata
        k, v = backend.token_to_kv_pool.get_key_buffer(0), backend.token_to_kv_pool.get_value_buffer(0)
        table = backend.req_to_token_pool.req_to_token
        outputs = []
        for row in range(q.shape[0]):
            valid = (indices[row] >= 0) & (indices[row] < meta.sequence_lengths[row])
            slots = table[meta.row_req_pool_indices[row].long(), indices[row, valid].long()].long()
            key = (k[slots] if k.ndim == 3 else k[slots // 64, :, slots % 64, :]).float()
            value = (v[slots] if v.ndim == 3 else v[slots // 64, :, slots % 64, :]).float()
            if k.dtype != torch.bfloat16:
                key *= layer.k_scale_float
                value *= layer.v_scale_float
            scores = torch.einsum("hgd,nhd->hgn", q[row].float().reshape(2, -1, 256), key) * layer.scaling
            outputs.append(torch.einsum("hgn,nhd->hgd", scores.softmax(-1), value).reshape(q.shape[1], 256))
        return torch.stack(outputs).flatten(1)

    def check_case(self, dtype, speculative, graph, hcu_layout=True, group_size=12):
        from hcu_sglang.models.qwen import qsa_kv as K
        from sglang.srt.layers.attention import qwen_sparse_attn_backend as N

        backend, layer = self.make_backend(dtype, hcu_layout)
        layer.tp_q_head_num = 2 * group_size
        batch = self.batch(speculative)
        backend.init_forward_metadata(batch)
        rows = batch.positions.numel()
        indices = torch.arange(128, device="cuda", dtype=torch.int32).repeat(rows, 1)
        indices[:, 100:] = -1
        indices[:, 95:100] = 200
        q = torch.randn(rows, layer.tp_q_head_num, 256, device="cuda", dtype=torch.bfloat16) * .15
        original = N.QwenSparseAttnBackend._forward_paged_attention
        def run():
            return K.around_paged_attention(original, backend, q, layer, batch, indices)
        for _ in range(3):
            output = run()
        torch.testing.assert_close(output.float(), self.reference(backend, layer, q, indices), atol=2e-3, rtol=.015)
        self.assertTrue(getattr(backend, "_hcu_native_decode_logged", False))
        if not graph:
            indices.fill_(-1)
            self.assertTrue(torch.isnan(run()).all())
            return
        with patch.object(N, "get_spec", return_value=SimpleNamespace(speculative_num_draft_tokens=4)):
            backend.init_cuda_graph_state(2, rows)
        backend.init_forward_metadata_out_graph(batch, in_capture=True)
        self.assertEqual(backend.forward_metadata.token_slot_table.shape[-1], 1)
        for _ in range(3):
            run()
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            output = run()
        old = output.clone()
        q.copy_(torch.randn_like(q) * .2)
        indices[:, :95] = torch.arange(95, device="cuda", dtype=torch.int32).flip(0) + 4
        batch.req_pool_indices.copy_(torch.tensor([2, 3], device="cuda", dtype=torch.int32))
        batch.seq_lens.add_(8)
        batch.seq_lens_cpu.add_(8)
        batch.positions.add_(8)
        backend.init_forward_metadata_out_graph(batch, in_capture=False)
        backend.req_to_token_pool.req_to_token[3, :64] = torch.arange(64, device="cuda", dtype=torch.int32) + 13 * 64
        captured.replay()
        torch.cuda.synchronize()
        self.assertFalse(torch.equal(output, old))
        torch.testing.assert_close(output.float(), self.reference(backend, layer, q, indices), atol=2e-3, rtol=.015)

    def test_eager_dtypes_scales_and_empty_rows(self):
        for dtype in (torch.bfloat16, torch.float8_e5m2, torch.float8_e4m3fn):
            for speculative in (False, True):
                for hcu_layout in (False, True):
                    with self.subTest(dtype=dtype, speculative=speculative, hcu_layout=hcu_layout):
                        self.check_case(dtype, speculative, False, hcu_layout)

    def test_graph_request_page_query_and_index_changes(self):
        for speculative in (False, True):
            for hcu_layout in (False, True):
                with self.subTest(speculative=speculative, hcu_layout=hcu_layout):
                    self.check_case(torch.float8_e5m2, speculative, True, hcu_layout)

    def test_fp8_graph_at_model_head_ratios(self):
        for group_size in (4, 8):
            with self.subTest(group_size=group_size):
                self.check_case(torch.float8_e4m3fn, True, True, group_size=group_size)

    def test_fp8_ratio_above_packed_attention_limit(self):
        self.check_case(torch.float8_e4m3fn, False, False, group_size=17)

    def test_qwen4_verify_epilogue_matches_reference_in_eager_and_graph(self):
        from hcu_sglang.models.qwen import qsa_kv as K, qwen4_verify_attention as verify
        from sglang.kernels.ops.elementwise.elementwise import fused_sigmoid_mul
        from sglang.srt.layers.attention import qwen_sparse_attn_backend as N

        for rows in (8, 32, 128):
            with self.subTest(rows=rows):
                backend, layer = self.make_backend(
                    torch.float8_e5m2, hcu_layout=False, kv_heads=1, topk=2048,
                )
                layer.tp_q_head_num = 8
                batch = self.batch(speculative=True, repeats=rows // 8)
                with patch.object(N, "get_spec", return_value=SimpleNamespace(speculative_num_draft_tokens=4)):
                    backend.init_cuda_graph_state(batch.batch_size, rows)
                backend.init_forward_metadata_out_graph(batch, in_capture=True)
                requests = backend.forward_metadata.row_req_pool_indices
                table = backend.req_to_token_pool.req_to_token
                block_table = (table[requests.long(), ::64] // 64).contiguous()
                row_ids = torch.arange(rows, dtype=torch.int32, device="cuda")
                indices = torch.empty((rows, 2051), dtype=torch.int32, device="cuda")
                q = torch.empty((rows, 8, 256), dtype=torch.bfloat16, device="cuda")
                gate = torch.empty((rows, 2048), dtype=q.dtype, device=q.device)
                pool = backend.token_to_kv_pool
                key = pool.get_key_buffer(0).view(-1, 64, 1, 256)
                value = pool.get_value_buffer(0).view(-1, 64, 1, 256)
                k_scale = torch.tensor([layer.k_scale_float], dtype=torch.float32, device=q.device)
                v_scale = torch.tensor([layer.v_scale_float], dtype=torch.float32, device=q.device)
                attention = K.resolve_paged_attention(key.dtype)

                def update(step):
                    q.normal_().mul_(0.15)
                    gate.normal_()
                    indices.fill_(-1)
                    for group, column in enumerate((0, 1979, 2048 + step)):
                        indices[(group + step) % 4 :: 4, column] = 8 * step + group

                def run():
                    scope = verify._VerifyAttentionInputs(indices, block_table, row_ids, gate)
                    token = verify._verify_attention_inputs.set(scope)
                    try:
                        result = K.around_paged_attention(
                            N.QwenSparseAttnBackend._forward_paged_attention, backend, q, layer, batch, indices,
                        )
                        self.assertTrue(scope.epilogue_applied)
                        return result
                    finally:
                        verify._verify_attention_inputs.reset(token)

                def reference():
                    raw = attention(q, key, value, indices, block_table, row_ids,
                                    k_scale=k_scale, v_scale=v_scale)
                    empty = (indices.cpu() < 0).all(dim=-1).to(q.device)
                    raw.masked_fill_(empty[:, None, None], float("nan"))
                    return fused_sigmoid_mul(raw.flatten(1), gate, inplace=True)

                update(0)
                self.assertTrue(torch.equal(run().view(torch.int16), reference().view(torch.int16)))
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    output = run()
                for step in (1, 2):
                    update(step)
                    graph.replay()
                    expected = reference()
                    torch.testing.assert_close(output.view(torch.int16), expected.view(torch.int16), atol=0, rtol=0)

    def test_cpu_uses_current_original_without_loading_fa(self):
        from hcu_sglang.models.qwen import qsa_kv as K
        sentinel = object()
        output = K.around_paged_attention(lambda *args: sentinel, None, torch.zeros(1, 24, 256), None, None, None)
        self.assertIs(output, sentinel)

    def test_fallback_and_provider_failure(self):
        from hcu_sglang.models.qwen import qsa_kv as K
        from sglang.srt.layers.attention import qwen_sparse_attn_backend as N
        from sglang.srt.runtime_context import get_parallel

        backend, layer = self.make_backend(torch.float8_e5m2)
        batch = self.batch()
        backend.init_forward_metadata(batch)
        indices = torch.arange(128, device="cuda", dtype=torch.int32).repeat(2, 1)
        q = torch.randn(2, 24, 256, device="cuda", dtype=torch.bfloat16)
        original = N.QwenSparseAttnBackend._forward_paged_attention

        def check_triton(query):
            with patch.object(N, "sparse_gqa_packed_decode_triton",
                              return_value=torch.zeros_like(query)) as packed:
                actual = K.around_paged_attention(original, backend, query, layer, batch, indices)
            self.assertEqual(actual.shape, (2, query.shape[1] * 256))
            packed.assert_called_once()

        check_triton(q[:, :11])
        with patch("flash_attn.flash_attn_interface.sparse_gqa_paged_attn_fp8_func", None):
            check_triton(q)
        with get_parallel().override(attn_cp_size=2):
            check_triton(q)
        with patch("hcu_sglang.utils.detection.get_gcn_arch", return_value="gfx938"):
            check_triton(q)
        with patch(
            "flash_attn.flash_attn_interface.sparse_gqa_paged_attn_fp8_func",
            side_effect=RuntimeError("provider sentinel"),
        ):
            with self.assertRaisesRegex(RuntimeError, "provider sentinel"):
                K.around_paged_attention(original, backend, q, layer, batch, indices)

    def test_empty_decode_batch(self):
        from hcu_sglang.models.qwen import qsa_kv as K

        backend, layer = self.make_backend(torch.bfloat16)
        batch = self.batch()
        backend.init_forward_metadata(batch)
        q = torch.empty(0, 24, 256, device="cuda", dtype=torch.bfloat16)
        output = K.around_paged_attention(None, backend, q, layer, batch,
                                         torch.empty(0, 128, device="cuda", dtype=torch.int32))
        self.assertEqual(output.shape, (0, 6144))


if __name__ == "__main__":
    unittest.main()
