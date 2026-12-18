import gc
from types import SimpleNamespace
import unittest
import weakref

import torch

from hcu_sglang.models.qwen.qsa_kv import graph_safe_scratch
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend


class QSAScratchTests(unittest.TestCase):
    def backend(self):
        backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
        backend._fa2_scratch = {}
        return backend

    def test_graph_owned_views_outlive_eager_growth(self):
        backend = self.backend()
        args = (2, 128, torch.bfloat16, torch.device('cpu'))
        k, v = graph_safe_scratch(backend, SimpleNamespace(is_cuda_graph=True), 512, *args)
        refs = weakref.ref(k), weakref.ref(v)
        del k, v
        graph_safe_scratch(backend, SimpleNamespace(is_cuda_graph=False), 1024, *args)
        gc.collect()
        self.assertTrue(all(ref() is not None for ref in refs))
        del backend
        gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))

    @unittest.skipUnless(torch.cuda.is_available(), 'GPU required')
    def test_captured_writes_do_not_corrupt_allocations_after_eager_growth(self):
        backend = self.backend()
        args = (8, 128, torch.bfloat16, torch.device('cuda'))
        meta = SimpleNamespace(is_cuda_graph=True)
        graph_safe_scratch(backend, meta, 4096, *args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            k, v = graph_safe_scratch(backend, meta, 4096, *args)
            k.fill_(1)
            v.fill_(2)
        shape = k.shape
        del k, v
        graph_safe_scratch(backend, SimpleNamespace(is_cuda_graph=False), 8192, *args)
        others = [torch.zeros(shape, dtype=torch.bfloat16, device='cuda') for _ in range(4)]
        for _ in range(20):
            graph.replay()
        torch.cuda.synchronize()
        self.assertTrue(all(torch.count_nonzero(t).item() == 0 for t in others))


if __name__ == '__main__':
    unittest.main()
