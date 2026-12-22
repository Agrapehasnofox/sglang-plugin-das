# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from hcu_sglang import sampling
from hcu_sglang import sampling_penalties as penalties


def _row(output=()):
    return penalties._History(0.25, 1.5, 1.25, 4, (3, 6), output)


class _Info(SimpleNamespace):
    def __len__(self):
        return len(self.temperatures)


def _info(rows):
    return _Info(
        _hcu_history=rows,
        temperatures=torch.ones(len(rows), 1),
        vocab_size=16,
        grammar_mask=None,
        logit_bias=None,
        has_custom_logit_processor=False,
    )


def _forward(info):
    return penalties.around_copy(lambda x: _Info(**vars(x)), info)


def _reference(logits, row, output):
    counts = Counter(output)
    result = logits.clone()
    for token, count in counts.items():
        value = result[token] - row.frequency * count - row.presence
        result[token] = value * row.repetition if value < 0 else value / row.repetition
    if len(output) < row.minimum:
        result[list(row.stops)] = -torch.inf
    return result


class TestSamplingPenalties(unittest.TestCase):
    def test_eagle_tree_and_committed_bonus(self):
        rows = [_row((7, 7)), _row((8,))]
        forward = _forward(_info(rows))
        tokens = torch.tensor([[7, 8, 9, 10, 9], [8, 4, 3, 4, 6]])
        tree = SimpleNamespace(
            draft_token=tokens.flatten(),
            tree_topk=2,
            max_tree_depth=3,
            retrieve_next_token=torch.tensor([[1, 3, 4, -1, -1]] * 2),
            retrieve_next_sibling=torch.tensor([[-1, 2, -1, -1, -1]] * 2),
        )
        logits = torch.arange(-8, 8, dtype=torch.float32).repeat(10, 1)
        output = SimpleNamespace(
            next_token_logits=logits, next_token_logits_vocab_shard=None
        )
        expected = []
        for i, history in enumerate([[7, 7], [8]]):
            for path in ([], [1], [2], [1, 3], [2, 4]):
                ids = history + [int(tokens[i, t]) for t in path]
                expected.append(_reference(logits[0], rows[i], ids))
        batch = SimpleNamespace(sampling_info=forward)
        base = forward.acc_additive_penalties

        def sample(verify, b, out):
            self.assertIsNone(b.sampling_info.acc_additive_penalties)
            self.assertIsNone(b.sampling_info.acc_scaling_penalties)
            torch.testing.assert_close(out.next_token_logits, torch.stack(expected))
            return (
                torch.tensor([9, 13, 9, 12, 5, 4, 7, 12, 10, 3]),
                torch.tensor([3, 2]),
                torch.tensor([[0, 2, 4], [5, 6, -1]]),
            )

        penalties.around_eagle(sample, tree, batch, output)
        self.assertIs(forward.acc_additive_penalties, base)
        for i, history in enumerate([[7, 7, 9, 9, 5], [8, 4, 7]]):
            self.assertEqual(forward._hcu_step.counts[i, -1], len(history))
            torch.testing.assert_close(
                forward._hcu_step.counts[i, :-1],
                torch.bincount(torch.tensor(history), minlength=16).int(),
            )

    def test_non_spec_commit_filter_merge_and_no_penalty(self):
        info = _info([_row(), _row((2,))])
        first = _forward(info)
        ids = torch.tensor([3, 8])
        with patch.object(sampling, "is_hcu", return_value=True):
            out = SimpleNamespace(next_token_logits=torch.empty(2, 16))
            sampled = sampling.around_forward(
                Mock(return_value=ids), None, out, first, False, None, None, None
            )
        self.assertIs(sampled, ids)
        info.temperatures = torch.ones(1, 1)
        penalties.around_filter(Mock(), info, [1], torch.tensor([1]))
        plain = _Info(temperatures=torch.ones(1, 1))
        info.temperatures = torch.ones(2, 1)
        penalties.around_merge(Mock(), info, plain)
        new = _forward(info)
        self.assertEqual(new.acc_additive_penalties[0, 8], -1.75)
        self.assertEqual(new.acc_additive_penalties[0, 2], -1.75)
        self.assertEqual(new.acc_scaling_penalties[0, 8], 1.25)
        self.assertFalse(new.acc_additive_penalties[1].any())
        penalties.around_filter(Mock(), info, [1], torch.tensor([1]))
        self.assertIsNone(info._hcu_history)

    def test_chain_mask_padding_and_repetition(self):
        rows = [_row((1,)), penalties._History(-0.5, -0.75, 0.8, 2, (15,), (8,))]
        info = _forward(_info(rows))
        info.logit_bias = torch.ones(2, 16) * 0.25
        block = torch.tensor([[1, 1, 1, 9], [8, 8, 8, 2]])
        batch = SimpleNamespace(sampling_info=info)
        penalties.around_prepare(Mock(), SimpleNamespace(draft_token=block), batch)
        self.assertFalse(penalties.around_noop(Mock(return_value=True), info))
        logits = torch.linspace(-3, 3, 16).repeat(8, 1)
        expected = torch.stack(
            [
                _reference(logits[0], rows[i], block[i, : j + 1].tolist()) + 0.25
                for i in range(2)
                for j in range(4)
            ]
        )
        penalties.around_adjust(
            Mock(), next_token_logits=logits, sampling_info=info, draft_token_num=4
        )
        torch.testing.assert_close(logits, expected)
        result = SimpleNamespace(
            next_token_ids=torch.tensor([1, 5, 9, 9, 8, 8, 3, 9]),
            accept_lens=torch.tensor([2, 3]),
        )
        penalties.around_chain_forward(Mock(return_value=result), None, batch)
        self.assertEqual(info._hcu_step.counts[:, -1].tolist(), [3, 4])
        self.assertEqual(info._hcu_step.counts[:, 9].tolist(), [0, 0])

    def test_invalid_ids_never_advance_minimum(self):
        step = penalties._Step([_row((-1, 20, 3))], 16, "cpu")
        step.commit(torch.tensor([[0, 16, -1, 1]]), torch.tensor([3]))
        self.assertEqual(step.counts[0, -1], 2)
        logits = torch.zeros(4, 16)
        step.verify(logits, torch.tensor([[3, 17, 4, 5]]))
        self.assertTrue(torch.isneginf(logits[:3, 3]).all())
        self.assertTrue(torch.isfinite(logits[3, 3]))

    def test_effective_fallback_and_exception_restore(self):
        original = Mock()
        plain = SimpleNamespace(sampling_info=_Info())
        penalties.around_eagle(original, None, plain, None)
        original.assert_called_once_with(None, plain, None)
        info = _forward(_info([_row((7,))]))
        backup = info.acc_scaling_penalties
        tree = SimpleNamespace(draft_token=torch.tensor([7]), tree_topk=1)
        out = SimpleNamespace(
            next_token_logits=torch.zeros(1, 16), next_token_logits_vocab_shard=None
        )
        with self.assertRaisesRegex(ValueError, "sample"):
            penalties.around_eagle(
                Mock(side_effect=ValueError("sample")),
                tree,
                SimpleNamespace(sampling_info=info),
                out,
            )
        self.assertIs(info.acc_scaling_penalties, backup)
        self.assertEqual(info._hcu_step.counts[0, -1], 1)

    def test_readmission_and_stop_token_union(self):
        req = SimpleNamespace(
            output_ids=[3, 1, 1],
            origin_input_ids=[10],
            sampling_params=SimpleNamespace(
                presence_penalty=1.5,
                frequency_penalty=0.25,
                repetition_penalty=1.5,
                min_new_tokens=5,
                stop_token_ids={11, 88},
            ),
            eos_token_ids={12, None},
            tokenizer=SimpleNamespace(
                eos_token_id=13, additional_stop_token_ids={14, 15}
            ),
        )
        batch = SimpleNamespace(
            reqs=[req], spec_algorithm=SimpleNamespace(name="EAGLE")
        )
        info = _Info(
            temperatures=torch.ones(1, 1),
            vocab_size=16,
            penalizer_orchestrator=Mock(is_required=True),
        )
        penalties.around_init(Mock(), info, batch, 16)
        info.penalizer_orchestrator.release.assert_called_once()
        req.output_ids.append(10)
        first = _forward(info)
        self.assertEqual(first.acc_additive_penalties[0, 1], -2)
        self.assertEqual(first.acc_additive_penalties[0, 10], 0)
        self.assertTrue(torch.isneginf(first.acc_additive_penalties[0, 11:]).all())
        first._hcu_step.commit(torch.tensor([[2, 3]]), torch.tensor([2]))
        self.assertFalse(_forward(info).acc_additive_penalties[0, 11:].any())

    def test_existing_sampling_policy_runs_once(self):
        from functools import partial

        from hcu_sglang import eagle_sampling

        for enabled in (False, True):
            info = _forward(_info([_row((7,))]))
            tree = SimpleNamespace(draft_token=torch.tensor([7]), tree_topk=1)
            out = SimpleNamespace(
                next_token_logits=torch.zeros(1, 16), next_token_logits_vocab_shard=None
            )
            original = Mock(
                return_value=(torch.tensor([8]), torch.tensor([1]), torch.tensor([[0]]))
            )
            with patch.object(
                eagle_sampling, "_use_native_target_sampling", return_value=enabled
            ):
                policy = partial(eagle_sampling.around_eagle_sample, original)
                penalties.around_eagle(
                    policy, tree, SimpleNamespace(sampling_info=info), out
                )
            self.assertEqual(original.call_count, 1)
            self.assertIsNone(eagle_sampling._sample_context.get())
            self.assertEqual(info._hcu_step.counts[0, -1], 2)
            self.assertEqual(info._hcu_step.counts[0, 8], 1)
