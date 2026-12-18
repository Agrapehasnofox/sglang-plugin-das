import unittest
from unittest.mock import patch

import torch

from hcu_sglang.models.qwen.qsa_order import around_expand_blocks
from sglang.srt.layers.attention.qsa.kernel import torch_expand_qsa_block_indices


class QSAFusedOrderTests(unittest.TestCase):
    def reference(self, blocks, positions, lengths, ratio, topk):
        return torch_expand_qsa_block_indices(blocks, positions, lengths, ratio, topk).sort(dim=-1, descending=True).values

    def run_case(self, blocks, positions, lengths, ratio=4):
        topk = blocks.shape[1] * ratio
        expected = self.reference(blocks, positions, lengths, ratio, topk)
        before = blocks.clone()
        output = around_expand_blocks(torch_expand_qsa_block_indices, blocks, positions, lengths, ratio, topk)
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
        torch.testing.assert_close(blocks, before, rtol=0, atol=0)
        return output

    def data(self, device, width=512):
        blocks = torch.full((8, width), -1, dtype=torch.int32, device=device)
        positions = torch.tensor([0, 1, 2, 3, 2048, 9001, 9002, 9003], dtype=torch.int64, device=device)
        lengths = positions + 1
        for row, count in enumerate([0, 0, 0, 1, width, width - 3, width, width]):
            if count:
                blocks[row, :count] = torch.randperm(int(positions[row].cpu()) // 4 + 1, device=device)[:count].to(torch.int32)
                blocks[row].masked_fill_(blocks[row] >= lengths[row] // 4, -1)
        return blocks, positions, lengths

    def test_cpu_and_non_divisible_fallback_preserve_effective_provider(self):
        self.run_case(*self.data('cpu'))
        blocks = torch.tensor([[0, 1, -1]], dtype=torch.int32)
        positions, lengths = torch.tensor([9]), torch.tensor([10])
        self.assertTrue(torch.equal(
            around_expand_blocks(torch_expand_qsa_block_indices, blocks, positions, lengths, 4, 9),
            self.reference(blocks, positions, lengths, 4, 9)))

    @unittest.skipUnless(torch.cuda.is_available(), 'GPU required')
    def test_fused_unique_blocks_short_empty_padding_and_all_tails(self):
        for ratio in (2, 4, 8):
            for width in (8, 512):
                blocks, positions, lengths = self.data('cuda', width)
                blocks.masked_fill_(blocks >= lengths[:, None] // ratio, -1)
                self.run_case(blocks, positions, lengths, ratio)
        blocks, positions, lengths = self.data("cuda")
        strided = torch.full((8, 1024), -1, dtype=torch.int32, device="cuda")
        strided[:, ::2] = blocks
        self.run_case(strided[:, ::2], positions, lengths)
        self.run_case(blocks, positions.cpu(), lengths.cpu())
        empty = torch.empty((0, 512), dtype=torch.int32, device='cuda')
        self.run_case(empty, torch.empty(0, dtype=torch.int64, device='cuda'), torch.empty(0, dtype=torch.int64, device='cuda'))

    @unittest.skipUnless(torch.cuda.is_available(), 'GPU required')
    def test_graph_replay_tracks_current_blocks_and_positions(self):
        blocks, positions, lengths = self.data('cuda')
        for _ in range(3):
            self.run_case(blocks, positions, lengths)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            output = around_expand_blocks(None, blocks, positions, lengths, 4, 2048)
        for shift in range(4):
            blocks.copy_(blocks.roll(17, -1))
            positions[4:].add_(1)
            lengths.copy_(positions + 1)
            graph.replay()
            torch.testing.assert_close(output, self.reference(blocks, positions, lengths, 4, 2048), rtol=0, atol=0)

    def test_hook_reaches_prefill_and_deferred_decode_consumers(self):
        from sglang.srt.layers.attention.qsa import kernel, qsa_indexer
        from sglang.srt.layers.attention import qwen_sparse_attn_backend as backend
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
        with patch.object(kernel, "expand_qsa_block_indices", kernel.expand_qsa_block_indices), patch.object(qsa_indexer, "expand_qsa_block_indices", qsa_indexer.expand_qsa_block_indices), patch.object(backend, "expand_qsa_block_indices", backend.expand_qsa_block_indices):
            HookRegistry.reset()
            HookRegistry.register("sglang.srt.layers.attention.qsa.kernel.expand_qsa_block_indices", around_expand_blocks, HookType.AROUND)
            HookRegistry.apply_hooks()
            self.assertIs(kernel.expand_qsa_block_indices, qsa_indexer.expand_qsa_block_indices)
            self.assertIs(kernel.expand_qsa_block_indices, backend.expand_qsa_block_indices)
            blocks, positions, lengths = self.data("cpu")
            torch.testing.assert_close(qsa_indexer.expand_qsa_block_indices(blocks, positions, lengths, 4, 2048), self.reference(blocks, positions, lengths, 4, 2048), rtol=0, atol=0)

    def test_native_aliases_receive_the_registered_expansion(self):
        from hcu_sglang.models.qwen import qwen4_exp
        from sglang.srt.plugins.hook_registry import HookRegistry
        with patch.object(HookRegistry, 'register') as register:
            qwen4_exp.register_hooks()
        calls = [c for c in register.call_args_list if c.args[0] == 'sglang.srt.layers.attention.qsa.kernel.expand_qsa_block_indices']
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0].args[1], around_expand_blocks)


if __name__ == '__main__':
    unittest.main()
