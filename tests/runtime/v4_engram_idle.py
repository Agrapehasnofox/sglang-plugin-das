# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os
from contextlib import ExitStack
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.compat.aiter import bootstrap_aiter_compat

bootstrap_aiter_compat()
from hcu_sglang.environ import register_envs

register_envs()
from hcu_sglang.models.deepseek.current_v4.execution import core as C
from sglang.srt.model_executor.forward_batch_info import ForwardMode


class EmbeddingReached(Exception):
    pass


class EngramIdleTests(unittest.TestCase):
    def run_to_embedding(self, mode, rows, *, breakable=False, cp=False):
        device = os.environ.get("ENGRAM_TEST_DEVICE", "cpu")
        ids = torch.arange(rows, device=device)
        hidden = torch.zeros((rows, 2, 4), device=device)
        history = torch.arange(24, device=device).reshape(8, 3)
        history_before = history.clone()
        hasher = Mock()
        hasher.primes = torch.empty((2, 3), device=device)
        hasher.offsets = torch.empty((2, 6), device=device)
        hasher.history = history
        expected = torch.arange(rows * 12, device=device).reshape(rows, 2, 6)
        hasher.return_value = expected
        graph_hash = Mock(return_value=expected)
        captured = {}

        def embedding(x, hashes, batch, **kwargs):
            captured.update(x=x, hashes=hashes, batch=batch, kwargs=kwargs)
            raise EmbeddingReached()

        engram = Mock(side_effect=embedding)
        engram.layer_hash_index = 1
        model = S(
            pp_group=S(world_size=1), engram_hasher=hasher,
            start_layer=0, end_layer=1, late_layer_start=None,
            decoder_replay_tail=None, layers=[S(engram=engram)],
        )
        batch = S(forward_mode=mode, input_ids=ids)
        with ExitStack() as stack:
            for name, value in (("_is_cuda", False), ("_is_hcu", True)):
                stack.enter_context(patch.object(C, name, value))
            stack.enter_context(patch.object(C, "dsa_use_prefill_cp", return_value=cp))
            stack.enter_context(patch.object(C, "is_in_breakable_cuda_graph", return_value=breakable))
            stack.enter_context(patch.object(C, "bcg_deepseek_v4_engram_hash_ids", graph_hash))
            stack.enter_context(patch.object(C, "get_forward", return_value=S(sp_active=False)))
            stack.enter_context(patch.object(C, "get_parallel", return_value=S(attn_cp_rank=0, attn_cp_size=1)))
            with self.assertRaises(EmbeddingReached):
                C.DeepseekV4Model._forward_layers_hc_pre_from_prev(
                    model, positions=ids, hidden_states=hidden,
                    forward_batch=batch, input_ids=ids,
                    capture_dspark=False, dspark_layers_to_capture=[],
                    dspark_aux_hidden_states=[], input_ids_global=ids,
                )
        self.assertTrue(torch.equal(history, history_before))
        self.assertIs(batch.forward_mode, mode)
        self.assertIs(captured["x"], hidden)
        self.assertIs(captured["batch"], batch)
        self.assertEqual(captured["kwargs"]["cp_all_tokens"], cp and mode.is_extend())
        if C._engram_takes_input_ids:
            self.assertIs(captured["kwargs"]["input_ids"], ids)
        return captured["hashes"], hasher, graph_hash, expected[:, 1]

    def test_idle_with_and_without_dp_padding_reaches_embedding_without_hashing(self):
        for rows in (0, 1, 5, 80, 160):
            with self.subTest(rows=rows):
                hashes, hasher, graph_hash, _ = self.run_to_embedding(ForwardMode.IDLE, rows)
                self.assertEqual(hashes.shape, (rows, 6))
                self.assertEqual(hashes.dtype, torch.int64)
                self.assertEqual(hashes.device, hasher.history.device)
                self.assertEqual(hashes.count_nonzero().item(), 0)
                hasher.assert_not_called()
                graph_hash.assert_not_called()

    def test_live_request_modes_keep_hasher(self):
        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            with self.subTest(mode=mode):
                hashes, hasher, graph_hash, expected = self.run_to_embedding(mode, 5)
                hasher.assert_called_once()
                graph_hash.assert_not_called()
                self.assertTrue(torch.equal(hashes, expected))

    def test_breakable_prefill_keeps_graph_hash_path(self):
        hashes, hasher, graph_hash, expected = self.run_to_embedding(ForwardMode.EXTEND, 5, breakable=True)
        hasher.assert_not_called()
        graph_hash.assert_called_once()
        self.assertTrue(torch.equal(hashes, expected))

    def test_cp_prefill_keeps_hash_path(self):
        hashes, hasher, graph_hash, expected = self.run_to_embedding(ForwardMode.EXTEND, 5, cp=True)
        hasher.assert_called_once()
        graph_hash.assert_not_called()
        self.assertTrue(torch.equal(hashes, expected))


if __name__ == "__main__":
    unittest.main()
