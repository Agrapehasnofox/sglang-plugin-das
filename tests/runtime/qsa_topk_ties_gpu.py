import os
import tempfile
import unittest
from pathlib import Path

import torch

from hcu_sglang import jit_overlay_loader
from sglang.kernels.ops.attention.fast_topk import _jit_fast_topk_module, fast_topk
from sglang.kernels.jit.utils import load_jit, make_cpp_args
from sglang.srt.plugins.hook_registry import HookRegistry


@unittest.skipUnless(os.environ.get('HCU_PLUGIN_RUN_GPU_TESTS') == '1', 'GPU lane disabled')
class QSATopKTieTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        HookRegistry.reset()
        jit_overlay_loader.register_hooks()
        HookRegistry.apply_hooks()

    def verify(self, score, lengths, starts, topk, output):
        score = score.cpu()
        for row, (length, start) in enumerate(zip(lengths.cpu().tolist(), starts.cpu().tolist())):
            count = min(length, topk)
            values = score[row, start:start + length].tolist()
            expected = sorted(range(length), key=lambda i: (values[i], i), reverse=True)[:count]
            expected += [-1] * (topk - count)
            actual = output[row].cpu().sort().values
            torch.testing.assert_close(actual, torch.tensor(sorted(expected), dtype=torch.int32), rtol=0, atol=0)

    def data(self, topk):
        score = torch.full((5, 9056), -17., device='cuda', dtype=torch.float32)
        starts = torch.tensor([17, 0, 11, 7, 23], device='cuda', dtype=torch.int32)
        lengths = torch.tensor([8192, 0, topk - 1, topk + 13, 9000], device='cuda', dtype=torch.int32)
        score[0].fill_(1.)
        score[2, 11:11 + topk - 1] = 2.
        score[3, 7:7 + topk - 1] = 2.
        score[3, 7 + topk - 1:7 + topk + 2] = 1.
        score[4] = torch.arange(9056, device='cuda').remainder(37).float() - 18.
        return score, lengths, starts

    def test_implicit_zero_row_starts(self):
        for topk in (512, 2048):
            scores, lengths, starts = self.data(topk)
            output = fast_topk(scores, lengths, topk)
            self.verify(scores, lengths, torch.zeros_like(starts), topk, output)

    def test_cutoff_ties_ragged_rows_and_candidate_overflow(self):
        for topk in (512, 2048):
            data = self.data(topk)
            for _ in range(12):
                output = fast_topk(data[0], data[1], topk, data[2])
                self.verify(*data, topk, output)

    def test_signed_zero_ties_use_logical_index(self):
        score = torch.zeros((1, 9000), device="cuda", dtype=torch.float32)
        score[:, ::2] = -0.0
        starts = torch.tensor([7], device="cuda", dtype=torch.int32)
        lengths = torch.tensor([8192], device="cuda", dtype=torch.int32)
        for topk in (512, 2048):
            self.verify(score, lengths, starts, topk, fast_topk(score, lengths, topk, starts))

    def test_graph_replay_changes_scores_lengths_and_starts(self):
        for topk in (512, 2048):
            score, lengths, starts = self.data(topk)
            for _ in range(3):
                fast_topk(score, lengths, topk, starts)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = fast_topk(score, lengths, topk, starts)
            for shift in (1, 19):
                score.copy_(score.roll(shift, -1))
                starts.add_(1)
                lengths[1] = topk + shift
                graph.replay()
                self.verify(score, lengths, starts, topk, output)

    def test_long_decode_guarded_output_and_repeated_graph_replay(self):
        repeats = int(os.environ.get('HCU_TOPK_STRESS_REPEATS', '200'))
        for topk in (512, 2048):
            for batch in (12, 16, 32):
                width = 67584
                score = torch.empty((batch, width), device='cuda', dtype=torch.float32)
                starts = torch.arange(batch, device='cuda', dtype=torch.int32).remainder(29)
                lengths = torch.full((batch,), 65536, device='cuda', dtype=torch.int32)
                guard_size = 4096
                sentinel = -123456789
                storage = torch.full((batch * topk + 2 * guard_size,), sentinel,
                                     device='cuda', dtype=torch.int32)
                output = storage[guard_size:-guard_size].view(batch, topk)
                module = _jit_fast_topk_module(topk)
                score.fill_(1.)
                module.fast_topk(score, starts, output, lengths)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    module.fast_topk(score, starts, output, lengths)
                columns = torch.arange(width, device='cuda', dtype=torch.float32)
                for mode in range(4):
                    if mode == 0:
                        score.fill_(1.)
                    elif mode == 1:
                        score.copy_((columns.remainder(19) * (2. ** -20) + 1.).expand_as(score))
                    elif mode == 2:
                        score.copy_((columns.remainder(37) - 18.).expand_as(score))
                    else:
                        score.fill_(-float('inf'))
                    starts.add_(1)
                    lengths.sub_(17)
                    storage.fill_(sentinel)
                    for _ in range(repeats):
                        graph.replay()
                    torch.cuda.synchronize()
                    self.assertTrue(bool((storage[:guard_size] == sentinel).all()))
                    self.assertTrue(bool((storage[-guard_size:] == sentinel).all()))
                    self.verify(score, lengths, starts, topk, output)

    def test_streaming_threshold_reader_warp_skew(self):
        header_path = os.environ.get('HCU_TOPK_TEST_HEADER')
        source = (Path(header_path) if header_path else
                  jit_overlay_loader._OVERLAY_ROOT / 'csrc/elementwise/fast_topk.cuh').read_text()
        anchor = '    remaining -= histogram[0][threshold + 1];'
        delay = '''    if (tx >= 256) {
      const auto begin = clock64();
      while (clock64() - begin < 100000) {}
    }
    asm volatile("" ::: "memory");
'''
        self.assertEqual(source.count(anchor), 1)
        with tempfile.TemporaryDirectory() as folder:
            header = Path(folder) / 'fast_topk_skew.cuh'
            header.write_text(source.replace(anchor, delay + anchor))
            args = make_cpp_args(512, False)
            module = load_jit('fast_topk_warp_skew', *args, cuda_files=[str(header)],
                              cuda_wrappers=[('fast_topk', f'FastTopKKernel<{args}>::run')])
            score = torch.ones((16, 67584), device='cuda', dtype=torch.float32)
            score[:, :100] = 1. + (2. ** -14)
            score[:, 100:512] = 1. + (2. ** -20)
            starts = torch.zeros(16, device='cuda', dtype=torch.int32)
            lengths = torch.full((16,), 65519, device='cuda', dtype=torch.int32)
            sentinel = -123456789
            guard_size = 131072
            storage = torch.full((16 * 512 + 2 * guard_size,), sentinel,
                                 device='cuda', dtype=torch.int32)
            output = storage[guard_size:-guard_size].view(16, 512)
            module.fast_topk(score, starts, output, lengths)
            torch.cuda.synchronize()
            self.assertTrue(bool((storage[:guard_size] == sentinel).all()))
            self.assertTrue(bool((storage[-guard_size:] == sentinel).all()))
            self.verify(score, lengths, starts, 512, output)


if __name__ == '__main__':
    unittest.main()
