import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hcu_sglang.models.deepseek.deepseek_common.methods import attention_backend_handler as handler
from hcu_sglang.models.deepseek.deepseek_v2.methods import attention


class TestHcuMlaGraph(unittest.TestCase):
    def test_dispatch(self):
        for graph, extend, cp in ((True, True, False), (False, True, False),
                                  (True, False, False), (True, True, True)):
            mode = SimpleNamespace(is_extend_without_speculative=lambda: extend)
            batch = SimpleNamespace(forward_mode=mode)
            with patch.object(handler, 'is_in_breakable_cuda_graph', return_value=graph), \
                    patch.object(handler, 'is_cp_active', return_value=cp), \
                    patch.object(handler, '_handle_attention_backend', return_value='original'):
                result = handler.handle_attention_hcu_mla(None, batch)
                expected = handler.AttnForwardMethod.MHA_CHUNKED_KV if graph and extend and not cp else 'original'
                self.assertEqual(result, expected)

    def test_live_rows(self):
        x = torch.arange(12).reshape(4, 3).float()
        out = torch.empty_like(x)
        batch = SimpleNamespace(global_num_token_non_padded_cpu=0)
        with patch('sglang.srt.model_executor.runner_utils.forward_batch.get_forward_batch', return_value=batch), \
                patch.object(attention, '_chunked_mha_core', side_effect=lambda _, q, k, v, b, gate: q + gate) as core:
            for n in (4, 2, 0):
                out.fill_(float('nan'))
                batch.global_num_token_non_padded_cpu = n
                attention._bcg_chunked_mha(None, x, x, x, x, out)
                torch.testing.assert_close(out[:n], x[:n] * 2)
                self.assertEqual(out[n:].count_nonzero().item(), 0)
            self.assertEqual(core.call_count, 2)


if __name__ == '__main__':
    unittest.main()
