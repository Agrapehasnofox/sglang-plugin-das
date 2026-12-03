from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from hcu_sglang.models.qwen import qsa_kv


class FusedSelectionReaderTests(unittest.TestCase):
    def setUp(self):
        self.indices = torch.tensor([[3, -1, 2, 3, 9, -1, 4]], dtype=torch.int32)
        self.expected = torch.tensor([[3, 2, 3, 4, -1, -1, -1]], dtype=torch.int32)
        self.meta = SimpleNamespace(sequence_lengths=torch.tensor([8], dtype=torch.int32))
        self.layer = SimpleNamespace(layer_id=0, scaling=1.0)
        self.batch = SimpleNamespace(req_pool_indices=None)
        self.q = SimpleNamespace(is_cuda=True, dtype=torch.bfloat16, device=torch.device('cpu'), shape=(1, 12, 256))
        self.q.contiguous = lambda: self.q
        context = patch.object(qsa_kv, 'envs', SimpleNamespace(
            SGLANG_HCU_QSA_DECODE_IMPL=SimpleNamespace(get=lambda: 'native-paged'),
            SGLANG_HCU_QSA_FUSED_SELECT=SimpleNamespace(get=lambda: True),
        ))
        self.addCleanup(context.stop)
        context.start()

    def backend(self, shape):
        cache = torch.empty(shape, dtype=torch.bfloat16)
        return SimpleNamespace(
            token_to_kv_pool=SimpleNamespace(get_key_buffer=lambda _layer: cache, get_value_buffer=lambda _layer: cache),
            req_to_token_pool=SimpleNamespace(req_to_token=None),
            _resolve_metadata=lambda _batch: self.meta,
            _expand_block_indices=lambda indices, _meta: indices,
        )

    def test_native_reader_receives_original_positions(self):
        backend = self.backend((64, 1, 256))
        with patch.object(qsa_kv, 'native_paged_decode', return_value=torch.ones(1, 12, 256)) as native:
            output = qsa_kv.around_paged_attention(None, backend, self.q, self.layer, self.batch, self.indices)
        self.assertIs(native.call_args.args[6], self.indices)
        self.assertEqual(output.shape, (1, 3072))

    def test_nhd_fallback_receives_compact_positions(self):
        backend = self.backend((64, 1, 256))
        def original(_backend, _q, _layer, _batch, indices):
            torch.testing.assert_close(indices, self.expected)
            return indices

        with patch.object(qsa_kv, 'native_paged_decode', return_value=None):
            output = qsa_kv.around_paged_attention(original, backend, self.q, self.layer, self.batch, self.indices)
        torch.testing.assert_close(output, self.expected)
        self.assertEqual(self.indices[0, 1].item(), -1)

    def test_bhsd_fallback_passes_compact_positions_to_gather(self):
        backend = self.backend((1, 1, 64, 256))
        self.meta.is_cuda_graph = False
        self.meta.row_req_pool_indices = None

        def count(_lengths, indices, counts, cu_k, _batch, _topk):
            torch.testing.assert_close(indices, self.expected)
            counts.fill_(4)
            cu_k.copy_(torch.tensor([0, 4]))

        with (patch.object(qsa_kv, 'native_paged_decode', return_value=None),
              patch.object(qsa_kv, 'graph_safe_scratch', return_value=(None, None)),
              patch.object(qsa_kv.N, 'qwen_sparse_fa2_cu_seqlens_triton', side_effect=count),
              patch.object(qsa_kv, 'qwen_sparse_kv_extraction_compact_hcu_fa_triton') as gather,
              patch.object(qsa_kv.N, 'sparse_gqa_packed_decode_triton', return_value=torch.zeros(1, 12, 256))):
            qsa_kv.around_paged_attention(None, backend, self.q, self.layer, self.batch, self.indices)
        torch.testing.assert_close(gather.call_args.args[4], self.expected)


if __name__ == '__main__':
    unittest.main()
