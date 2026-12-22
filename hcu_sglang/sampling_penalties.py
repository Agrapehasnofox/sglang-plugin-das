# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class _History:
    frequency: float
    presence: float
    repetition: float
    minimum: int
    stops: tuple[int, ...]
    output: tuple[int, ...]
    counts: torch.Tensor | None = None

    @classmethod
    def from_request(cls, req, vocab):
        p = req.sampling_params
        stops = set()
        if p.min_new_tokens:
            tokenizer = req.tokenizer
            stops.update(p.stop_token_ids or ())
            stops.update(req.eos_token_ids or ())
            stops.update(getattr(tokenizer, "additional_stop_token_ids", None) or ())
            stops.add(getattr(tokenizer, "eos_token_id", None))
        return cls(
            p.frequency_penalty,
            p.presence_penalty,
            p.repetition_penalty,
            p.min_new_tokens,
            tuple(t for t in stops if t is not None and 0 <= t < vocab),
            tuple(req.output_ids),
        )


def _paths(tree, tokens):
    width = tokens.size(1)
    nodes = torch.arange(width, device=tokens.device)
    if tree is None or tree.tree_topk == 1:
        return (nodes[:, None] >= nodes[None, :]).expand(len(tokens), -1, -1)

    def invert(links, default):
        out = torch.cat((default, torch.zeros_like(default[:, :1])), dim=1)
        out.scatter_(
            1,
            links.long().where((links >= 0) & (links < width), width),
            nodes.expand_as(links),
        )
        return out[:, :width]

    prev = invert(tree.retrieve_next_sibling, nodes.expand_as(tokens))
    for _ in range((width - 1).bit_length()):
        prev = prev.gather(1, prev)
    parent = invert(tree.retrieve_next_token, torch.zeros_like(tokens)).gather(1, prev)
    cursor = nodes.expand_as(tokens)
    mask = cursor[:, :, None] == nodes
    for _ in range(tree.max_tree_depth - 1):
        cursor = parent.gather(1, cursor)
        mask |= cursor[:, :, None] == nodes
    return mask


class _Step:
    def __init__(self, rows, vocab, device):
        self.vocab = vocab
        self.counts = torch.zeros(
            (len(rows), vocab + 1), dtype=torch.int32, device=device
        )
        self.has_frequency = any(r.frequency for r in rows)
        self.has_presence = any(r.presence for r in rows)
        self.has_repetition = any(r.repetition != 1.0 for r in rows)
        params = [(r.frequency, r.presence, r.repetition) for r in rows]
        self.frequency, self.presence, self.repetition = (
            torch.tensor(params, dtype=torch.float32, device=device)
            .view(len(rows), 1, 3)
            .split(1, dim=2)
        )
        self.stop_ids = None
        max_stops = max(len(r.stops) for r in rows)
        if max_stops:
            stops = [
                r.stops
                + (r.stops[0] if r.stops else vocab,) * (max_stops - len(r.stops))
                for r in rows
            ]
            self.stop_ids = torch.tensor(stops, dtype=torch.long, device=device)
            self.minimum = torch.tensor(
                [r.minimum for r in rows], dtype=torch.int32, device=device
            )[:, None]
        for row, counts in zip(rows, self.counts.unbind()):
            if row.counts is not None:
                counts.copy_(row.counts)
            elif row.output:
                ids = [t for t in row.output if 0 <= t < vocab]
                index = torch.tensor(ids, dtype=torch.long, device=device)
                counts.scatter_add_(0, index, torch.ones_like(index, dtype=torch.int32))
                counts[vocab] = len(ids)
                row.output = ()
            row.counts = counts

    def commit(self, ids, lengths=None):
        ids = ids.reshape(len(self.counts), -1).long()
        valid = (ids >= 0) & (ids < self.vocab)
        if lengths is not None:
            valid &= torch.arange(ids.size(1), device=ids.device) < lengths[:, None]
        self.counts[:, -1].add_(valid.sum(1, dtype=torch.int32))
        self.counts.scatter_add_(1, ids.masked_fill(~valid, 0), valid.int())

    def tables(self, tokens=None, tree=None):
        counts = self.counts[:, None, :-1]
        lengths = self.counts[:, -1:]
        if tokens is not None:
            paths = _paths(tree, tokens)[:, :, 1:]
            draft = tokens[:, None, 1:].expand_as(paths)
            valid = paths & (draft >= 0) & (draft < self.vocab)
            counts = counts.expand(-1, tokens.size(1), -1).clone()
            counts.scatter_add_(2, draft.masked_fill(~valid, 0), valid.int())
            if self.stop_ids is not None:
                lengths = lengths + valid.sum(-1, dtype=torch.int32)
        additive = torch.zeros_like(counts, dtype=torch.float32)
        if self.has_frequency:
            additive.addcmul_(counts, self.frequency, value=-1)
        if self.has_presence or self.has_repetition:
            seen = counts > 0
        if self.has_presence:
            additive.addcmul_(seen, self.presence, value=-1)
        if self.stop_ids is not None:
            ids = self.stop_ids[:, None, :].expand(-1, counts.size(1), -1)
            mask = (lengths < self.minimum).unsqueeze(-1) & (ids < self.vocab)
            ids = ids.clamp_max(self.vocab - 1)
            values = additive.gather(2, ids)
            additive.scatter_(2, ids, values.masked_fill(mask, -torch.inf))
        scaling = (
            torch.where(seen, self.repetition, 1.0) if self.has_repetition else None
        )
        return additive, scaling

    def verify(self, logits, tokens, tree=None):
        additive, scaling = self.tables(tokens.long(), tree)
        rows = logits.view_as(additive)
        rows.add_(additive)
        if scaling is not None:
            rows.copy_(torch.where(rows < 0, rows * scaling, rows / scaling))


def around_init(original, self, batch, vocab_size):
    result = original(self, batch, vocab_size)
    algo = getattr(batch.spec_algorithm, "name", None)
    if self.penalizer_orchestrator.is_required and algo in {
        "NONE",
        "EAGLE",
        "EAGLE3",
        "STANDALONE",
        "NGRAM",
        "DFLASH",
        "DSPARK",
    }:
        self._hcu_history = [
            _History.from_request(req, vocab_size) for req in batch.reqs
        ]
        self.penalizer_orchestrator.release()
    return result


def around_filter(original, self, keep_indices, keep_indices_device):
    result = original(self, keep_indices, keep_indices_device)
    rows = getattr(self, "_hcu_history", None)
    if rows is not None:
        kept = [rows[i] for i in keep_indices]
        self._hcu_history = (
            kept
            if any(
                r.frequency or r.presence or r.repetition != 1 or r.minimum
                for r in kept
            )
            else None
        )
        self._hcu_step = None
    return result


def _empty_rows(size):
    return [_History(0, 0, 1, 0, (), ()) for _ in range(size)]


def around_merge(original, self, other):
    result = original(self, other)
    left = getattr(self, "_hcu_history", None)
    right = getattr(other, "_hcu_history", None)
    if left is not None or right is not None:
        self._hcu_history = (left or _empty_rows(len(self) - len(other))) + (
            right or _empty_rows(len(other))
        )
        self._hcu_step = None
    return result


def around_copy(original, self):
    forward = original(self)
    rows = getattr(self, "_hcu_history", None)
    if rows:
        step = getattr(self, "_hcu_step", None)
        if step is None:
            step = self._hcu_step = _Step(
                rows, self.vocab_size, self.temperatures.device
            )
        forward._hcu_step = step
        additive, scaling = step.tables()
        forward.acc_additive_penalties = additive[:, 0]
        forward.acc_scaling_penalties = None if scaling is None else scaling[:, 0]
    return forward


def around_eagle(original, verify_input, batch, logits_output, *args, **kwargs):
    info = batch.sampling_info
    step = getattr(info, "_hcu_step", None)
    if step is None or not verify_input.draft_token.numel():
        return original(verify_input, batch, logits_output, *args, **kwargs)
    tokens = verify_input.draft_token.reshape(len(info), -1)
    if logits_output.next_token_logits_vocab_shard is not None:
        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.speculative.sharded_verify import gather_full_logits

        logits_output.next_token_logits = gather_full_logits(
            logits_output.next_token_logits,
            logits_output.next_token_logits_vocab_shard,
            get_parallel().tp_group,
        )
        logits_output.next_token_logits_vocab_shard = None
    step.verify(logits_output.next_token_logits, tokens, verify_input)
    additive, scaling = info.acc_additive_penalties, info.acc_scaling_penalties
    info.acc_additive_penalties = info.acc_scaling_penalties = None
    try:
        result = original(verify_input, batch, logits_output, *args, **kwargs)
    finally:
        info.acc_additive_penalties, info.acc_scaling_penalties = additive, scaling
    predict, lengths, indices = result
    committed = predict.reshape(-1)[indices.clamp_min(0).long()]
    step.commit(committed, lengths)
    return result


def around_prepare(original, self, batch, *args, **kwargs):
    info = batch.sampling_info
    if getattr(info, "_hcu_step", None) is not None and not hasattr(info, "_hcu_chain"):
        info._hcu_chain = self.draft_token
    return original(self, batch, *args, **kwargs)


def around_compact(original, self, *, batch, draft_block_ids, draft_tokens, **kwargs):
    info = batch.sampling_info
    if getattr(info, "_hcu_step", None) is not None:
        info._hcu_chain = torch.cat((draft_block_ids[:, :1], draft_tokens), dim=1)
    return original(
        self,
        batch=batch,
        draft_block_ids=draft_block_ids,
        draft_tokens=draft_tokens,
        **kwargs,
    )


def around_adjust(original, *, next_token_logits, sampling_info, draft_token_num):
    step = getattr(sampling_info, "_hcu_step", None)
    if step is None:
        return original(
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            draft_token_num=draft_token_num,
        )
    tokens = sampling_info._hcu_chain.reshape(len(sampling_info), draft_token_num)
    step.verify(next_token_logits, tokens)
    if sampling_info.grammar_mask is not None:
        sampling_info.grammar_mask.apply(next_token_logits)
    if sampling_info.logit_bias is not None:
        next_token_logits.view(*tokens.shape, -1).add_(
            sampling_info.logit_bias[:, None]
        )
    if sampling_info.has_custom_logit_processor:
        from sglang.srt.speculative.dflash_utils import apply_custom_logit_processor

        apply_custom_logit_processor(
            next_token_logits, sampling_info, num_tokens_in_batch=draft_token_num
        )


def around_noop(original, sampling_info):
    return getattr(sampling_info, "_hcu_step", None) is None and original(sampling_info)


def around_chain_forward(original, self, batch, *args, **kwargs):
    info = batch.sampling_info
    result = original(self, batch, *args, **kwargs)
    step = getattr(info, "_hcu_step", None)
    if (
        step is not None
        and hasattr(info, "_hcu_chain")
        and result.accept_lens is not None
    ):
        step.commit(result.next_token_ids, result.accept_lens)
    return result


def register_hooks():
    from importlib.util import find_spec

    if find_spec("sglang.srt.sampling.penaltylib") is None:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    for target, hook in (
        (
            "sampling.sampling_batch_info.SamplingBatchInfo.adjusted_from_schedule_batch",
            around_init,
        ),
        (
            "sampling.sampling_batch_info.SamplingBatchInfo.adjusted_filter_batch",
            around_filter,
        ),
        (
            "sampling.sampling_batch_info.SamplingBatchInfo.adjusted_merge_batch",
            around_merge,
        ),
        (
            "sampling.sampling_batch_info.SamplingBatchInfo.copy_for_forward",
            around_copy,
        ),
        ("speculative.eagle_utils.eagle_sample", around_eagle),
        (
            "speculative.dflash_info.DFlashVerifyInput.prepare_for_verify",
            around_prepare,
        ),
        (
            "speculative.dflash_utils.apply_dflash_verify_logits_adjustments",
            around_adjust,
        ),
        ("speculative.dflash_worker_v2._verify_logits_unadjusted", around_noop),
        (
            "speculative.dflash_worker_v2.DFlashWorkerV2.forward_batch_generation",
            around_chain_forward,
        ),
        (
            "speculative.dspark_components.dspark_verify.TargetVerifyExecutor.run_compact",
            around_compact,
        ),
        (
            "speculative.dspark_components.dspark_verify.verify_logits_adjustments_are_noop",
            around_noop,
        ),
        (
            "speculative.dspark_components.dspark_worker_v2.DSparkWorkerV2.forward_batch_generation",
            around_chain_forward,
        ),
    ):
        HookRegistry.register("sglang.srt." + target, hook, HookType.AROUND)
