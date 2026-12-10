# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import contextlib

import torch

from hcu_sglang.draft_prefill_plan import (
    get_draft_prefill_plan,
    maybe_plan_draft_prefill,
)
from hcu_sglang.utils.detection import is_hcu


def _vocab_parallel_forward_cp_local(self, forward_batch, strategy):
    if not is_hcu():
        return None
    module = torch.nn.modules.module
    if (
        self._forward_hooks
        or self._forward_pre_hooks
        or module._global_forward_hooks
        or module._global_forward_pre_hooks
    ):
        return None

    from sglang.srt.layers.cp.padding import pad_local_rows

    metadata = forward_batch.attn_cp_metadata
    num_tokens = metadata.total_seq_lens
    local_ids = strategy.shard_local_tokens(forward_batch.input_ids[:num_tokens])
    return pad_local_rows(self(local_ids), metadata, dim=0)


def _index_topk_consumes_only_seed_rows(self) -> bool:
    return (
        getattr(self._forward_batch, "eagle_hidden_is_cp_sharded", False)
        and not self.enabled
        and self._seed_buf is not None
    )


def _index_topk_gather_cp_seed_rows(self, indices: torch.Tensor) -> torch.Tensor:
    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
    from sglang.srt.layers.cp.utils import cp_last_token_rows, get_cp_strategy
    from sglang.srt.model_executor.forward_context import get_attn_backend

    batch = self._forward_batch
    backend = get_attn_backend()
    row_bases = None
    if (
        getattr(backend, "use_fused_topk", False)
        and backend.get_topk_transform_method(batch.forward_mode)
        == TopkTransformMethod.RAGGED
    ):
        row_bases = backend.forward_metadata.topk_indices_offset
        if row_bases is not None:
            batch.spec_info.dsa_seed_topk_request_relative = True
    return get_cp_strategy().gather_rows(
        indices, cp_last_token_rows(batch), row_bases=row_bases
    )


def _around_index_topk_update(
    original, self, topk_indices, *, already_gathered: bool = False
):
    if is_hcu() and already_gathered:
        self._topk_indices = topk_indices
        return
    return original(self, topk_indices)


def _around_index_topk_publish(
    original, self, *, seed_rows_gathered: bool = False
):
    if not is_hcu() or not seed_rows_gathered:
        return original(self)
    if self._topk_indices is None or not self.should_publish:
        return
    if self.enabled:
        self._forward_batch.spec_info.dsa_topk_indices = self._topk_indices
    seed_buf = self._seed_buf
    if seed_buf is not None:
        src = self._topk_indices[: seed_buf.shape[0]]
        seed_buf[: src.shape[0]].copy_(src)


def _around_execute_extend_cp(original, self, forward_batch, kwargs):
    if not is_hcu():
        return original(self, forward_batch, kwargs)

    from sglang.srt.layers.cp.interleave import InterleaveCPStrategy
    from sglang.srt.layers.cp.padding import pad_local_rows
    from sglang.srt.layers.cp.utils import (
        cp_gather_after_forward,
        cp_last_token_rows,
        cp_shard_model_inputs,
        get_cp_strategy,
    )
    from sglang.srt.layers.logits_processor import (
        LogitsMetadata,
        LogitsProcessor,
        LogitsProcessorOutput,
    )
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
    from sglang.srt.utils.nvtx_utils import profile_range

    model = self.model_runner.model
    strategy = get_cp_strategy()
    if (
        getattr(model, "prepare_cp_inputs", None) is not None
        or getattr(model, "logits_from_body_output", None) is not None
        or getattr(forward_batch, "return_pooled_hidden_states", False)
        or (
            getattr(getattr(model, "config", None), "model_type", None)
            == "deepseek_v41"
            and getattr(model, "supports_mm_embed", False)
        )
        or not isinstance(strategy, InterleaveCPStrategy)
        or getattr(forward_batch, "multi_item_delimiter_indices", None) is not None
        or getattr(forward_batch, "token_indices_to_pool", None) is not None
    ):
        return original(self, forward_batch, kwargs)

    prefill_plan = get_draft_prefill_plan(forward_batch)
    input_embeds = kwargs.get("input_embeds")
    input_embeds_cp_sharded = False
    if input_embeds is None and kwargs.get("pp_proxy_tensors") is None:
        embed_tokens = model.get_input_embeddings()
        if (
            isinstance(embed_tokens, VocabParallelEmbedding)
            and embed_tokens.tp_size == 1
        ):
            input_embeds = embed_tokens.forward_cp_local(forward_batch, strategy)
            input_embeds_cp_sharded = input_embeds is not None
        if input_embeds is None:
            input_embeds = embed_tokens(forward_batch.input_ids)

    positions = forward_batch.positions
    model_kwargs = {}
    if (pp_proxy_tensors := kwargs.get("pp_proxy_tensors")) is not None:
        model_kwargs["pp_proxy_tensors"] = pp_proxy_tensors

    with cp_shard_model_inputs(
        input_embeds,
        positions,
        forward_batch,
        forward_batch.input_ids,
        input_embeds_cp_sharded=input_embeds_cp_sharded,
    ) as (sharded_input_embeds, sharded_positions, model_input_ids):
        model_kwargs["input_embeds"] = sharded_input_embeds
        hidden_states = model.model(
            model_input_ids,
            sharded_positions,
            forward_batch,
            **model_kwargs,
        )

    capture_aux_hidden_states = getattr(model, "capture_aux_hidden_states", False)
    aux_hidden_states = None
    if capture_aux_hidden_states:
        hidden_states, aux_hidden_states = hidden_states

    if not model.pp_group.is_last_rank:
        return (
            (hidden_states, aux_hidden_states)
            if capture_aux_hidden_states
            else hidden_states
        )

    if prefill_plan is not None:
        with profile_range(
            f"draft_prefill_tail_rows batch={len(prefill_plan.complete)} "
            f"complete={prefill_plan.num_queries} local={prefill_plan.num_local_queries} "
            f"sharded_hidden={getattr(forward_batch, 'eagle_hidden_is_cp_sharded', False)}"
        ):
            hidden_states = prefill_plan.gather(hidden_states)
        if prefill_plan.num_queries == 0:
            return LogitsProcessorOutput(
                next_token_logits=hidden_states.new_empty(
                    (0, model.config.vocab_size), dtype=torch.float32
                ),
                hidden_states=hidden_states,
            )
        logits_metadata = LogitsMetadata.from_forward_batch(forward_batch)
        logits_metadata.prefill_last_rows_gathered = True
        return model.logits_processor(
            forward_batch.input_ids, hidden_states, model.lm_head, logits_metadata
        )

    logits_from_body_output = getattr(model, "logits_from_body_output", None)
    logits_processor = getattr(model, "logits_processor", None)
    target_handoff = getattr(forward_batch, "accept_cp_sharded_eagle_hidden", False)
    if (
        (target_handoff or getattr(forward_batch, "eagle_hidden_is_cp_sharded", False))
        and not capture_aux_hidden_states
        and logits_from_body_output is None
        and isinstance(logits_processor, LogitsProcessor)
        and isinstance(hidden_states, torch.Tensor)
        and not forward_batch.return_logprob
        and not forward_batch.return_pooled_hidden_states
        and not getattr(forward_batch, "pd_hidden_capture_layer_ids", None)
        and forward_batch.multi_item_delimiter_indices is None
        and all(length > 0 for length in forward_batch.extend_seq_lens_cpu)
    ):
        last_hidden = (
            hidden_states[:0]
            if target_handoff
            and getattr(forward_batch, "skip_extend_logits_and_sample", False)
            else strategy.gather_rows(
                hidden_states, cp_last_token_rows(forward_batch)
            )
        )
        logits_metadata = LogitsMetadata.from_forward_batch(forward_batch)
        logits_metadata.prefill_last_rows_gathered = True
        if target_handoff:
            logits_metadata.capture_hidden_mode = CaptureHiddenMode.NULL
        output = logits_processor(
            forward_batch.input_ids, last_hidden, model.lm_head, logits_metadata
        )
        if target_handoff:
            metadata = forward_batch.attn_cp_metadata
            logical_lens = (
                metadata.per_rank_logical_token or metadata.per_rank_actual_token
            )
            logical_rows = logical_lens[strategy.cp_rank]
            output.cp_sharded_eagle_hidden = pad_local_rows(
                hidden_states[:logical_rows], metadata, dim=0
            )
        return output

    stream = torch.cuda.current_stream()
    hidden_states = cp_gather_after_forward(hidden_states, forward_batch, stream)
    if aux_hidden_states is not None:
        if isinstance(aux_hidden_states, torch.Tensor):
            aux_hidden_states = cp_gather_after_forward(
                aux_hidden_states, forward_batch, stream
            )
        else:
            aux_hidden_states = [
                cp_gather_after_forward(aux, forward_batch, stream)
                for aux in aux_hidden_states
            ]
    logits_kwargs = {}
    if isinstance(hidden_states, tuple):
        hidden_states, hidden_states_before_norm = hidden_states
        if aux_hidden_states is None:
            logits_kwargs["hidden_states_before_norm"] = hidden_states_before_norm
    return model.logits_processor(
        forward_batch.input_ids,
        hidden_states,
        model.lm_head,
        forward_batch,
        aux_hidden_states,
        **logits_kwargs,
    )


def _around_model_runner_sample(original, self, logits_output, forward_batch):
    if is_hcu() and getattr(forward_batch, "skip_extend_logits_and_sample", False):
        from sglang.srt.utils.common import is_pin_memory_available
        from sglang.srt.utils.nvtx_utils import profile_range

        device = forward_batch.input_ids.device
        with profile_range(
            "prefill_skip_intermediate_target_lm_head_and_sample"
        ):
            return torch.tensor(
                forward_batch.extend_next_prompt_tokens,
                dtype=torch.long,
                pin_memory=is_pin_memory_available(device),
            ).to(device, non_blocking=True)
    return original(self, logits_output, forward_batch)


def _around_forward_prefill_batch(
    original,
    self,
    batch,
    on_publish=None,
    pp_proxy_tensors=None,
    coordination_plan=None,
):
    if not is_hcu():
        return original(
            self,
            batch,
            on_publish=on_publish,
            pp_proxy_tensors=pp_proxy_tensors,
            coordination_plan=coordination_plan,
        )

    from sglang.srt.environ import envs
    from sglang.srt.layers.cp.interleave import InterleaveCPStrategy
    from sglang.srt.layers.cp.utils import enable_cp_v2, get_cp_strategy
    from sglang.srt.layers.moe.utils import (
        speculative_moe_a2a_backend_context,
        speculative_moe_backend_context,
    )
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardBatch,
        get_server_return_hidden_states_mode,
    )
    from sglang.srt.runtime_context import get_exec, get_parallel
    from sglang.srt.speculative.spec_utils import draft_tp_context, spec_stage_span

    target_capture_mode = (
        CaptureHiddenMode.NULL
        if self.speculative_algorithm.is_standalone()
        else CaptureHiddenMode.FULL
    )
    if not (
        envs.SGLANG_HCU_PREFILL_CP_SHARDED_EAGLE.get()
        and enable_cp_v2()
        and self._draft_worker is not None
        and coordination_plan is None
        and batch.forward_mode.is_context_parallel_extend()
        and isinstance(get_cp_strategy(), InterleaveCPStrategy)
        and get_parallel().pp_size == 1
        and self.server_args.dp_size == 1
        and target_capture_mode == CaptureHiddenMode.FULL
        and batch.return_hidden_states_mode == CaptureHiddenMode.NULL
        and get_server_return_hidden_states_mode() == CaptureHiddenMode.NULL
        and not getattr(self, "need_hidden_states_before_norm", False)
        and getattr(
            getattr(self.draft_worker.draft_runner.model, "model", None),
            "supports_cp_sharded_eagle_hidden",
            False,
        )
        and not getattr(
            self.draft_worker.draft_runner.prefill_cuda_graph_runner,
            "enable_cp_bcg_capture",
            False,
        )
        and not getattr(
            self.draft_worker.draft_runner.prefill_cuda_graph_runner,
            "enable_cp_v2_bcg_capture",
            False,
        )
        and not get_exec().features.enable_encoder_swa_bounded_replay
    ):
        batch_output = original(
            self,
            batch,
            on_publish=on_publish,
            pp_proxy_tensors=pp_proxy_tensors,
            coordination_plan=coordination_plan,
        )
        prefill_output_valid = getattr(
            getattr(batch_output, "next_draft_input", None),
            "_prefill_output_valid",
            None,
        )
        if prefill_output_valid is not None:
            batch_output.prefill_output_valid = prefill_output_valid
        return batch_output

    target_runner = self.target_worker.model_runner
    self.target_worker.set_hicache_consumer(batch.hicache_consumer_index)
    forward_batch = ForwardBatch.init_new(
        batch,
        target_runner,
        capture_hidden_mode=target_capture_mode,
        return_hidden_states_before_norm=False,
    )
    forward_batch.accept_cp_sharded_eagle_hidden = True
    batch_output = self.target_worker.forward_batch_generation(
        None,
        forward_batch=forward_batch,
        return_kv_loc_plan=self._draft_worker is not None,
    )
    kv_loc_plan, batch_output.kv_loc_plan = batch_output.kv_loc_plan, None

    batch_output.new_seq_lens = batch.seq_lens
    if on_publish is not None:
        on_publish(batch_output.new_seq_lens)

    if self._draft_worker is None:
        return batch_output

    if coordination_plan is not None:
        coordination_plan.apply(
            batch,
            "draft_extend",
            get_parallel().attn_dp_rank,
            local_only=(
                len(batch.global_num_tokens) == 1
                or self.draft_worker.draft_owns_attention
            ),
        )

    with (
        draft_tp_context(self.draft_worker.draft_owns_attention),
        speculative_moe_backend_context(),
        speculative_moe_a2a_backend_context(),
        spec_stage_span("draft_extend"),
    ):
        cp_sharded_eagle_hidden = getattr(
            batch_output.logits_output, "cp_sharded_eagle_hidden", None
        )
        draft_input = self.draft_worker._draft_extend_for_prefill(
            batch,
            batch_output.logits_output.hidden_states,
            batch_output.next_token_ids,
            batch_output.logits_output.mm_input_embeds,
            kv_loc_plan=kv_loc_plan,
            cp_sharded_eagle_hidden=cp_sharded_eagle_hidden,
        )
        batch_output.next_draft_input = draft_input
        prefill_output_valid = getattr(draft_input, "_prefill_output_valid", None)
        if prefill_output_valid is not None:
            batch_output.prefill_output_valid = prefill_output_valid
        if cp_sharded_eagle_hidden is not None:
            batch_output.logits_output.cp_sharded_eagle_hidden = None
        return batch_output


def _around_draft_extend_for_prefill(
    original,
    self,
    batch,
    target_hidden_states,
    next_token_ids,
    mm_input_embeds=None,
    kv_loc_plan=None,
    *,
    cp_sharded_eagle_hidden=None,
):
    if not is_hcu():
        return original(
            self,
            batch,
            target_hidden_states,
            next_token_ids,
            mm_input_embeds,
            kv_loc_plan=kv_loc_plan,
        )

    prefill_plan = maybe_plan_draft_prefill(
        batch,
        self.draft_runner,
        topk=self.topk,
        hidden_before_norm=getattr(self, "need_hidden_states_before_norm", False),
    )
    if prefill_plan is None and cp_sharded_eagle_hidden is None:
        return original(
            self,
            batch,
            target_hidden_states,
            next_token_ids,
            mm_input_embeds,
            kv_loc_plan=kv_loc_plan,
        )

    from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardBatch,
    )
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative import eagle_worker_v2 as EW
    from sglang.srt.speculative.eagle_info import (
        EagleDraftExtendInput,
        EagleDraftInput,
    )

    if not batch.forward_mode.is_idle():
        if prefill_plan is None:
            tail_tokens = EW._eagle_prefill_tail_tokens(batch, next_token_ids)
        else:
            tail_tokens = next_token_ids.to(batch.input_ids.dtype)
            if prefill_plan.num_queries < len(prefill_plan.complete):
                tail_tokens = tail_tokens.clone()
                for i, token in enumerate(prefill_plan.next_prompt_tokens):
                    if token is not None:
                        tail_tokens[i : i + 1].fill_(token)

        new_input_ids = torch.empty_like(batch.input_ids)
        if mm_input_embeds is not None:
            rotated_mm = torch.empty_like(mm_input_embeds)
        pt = 0
        for i, extend_len in enumerate(batch.extend_lens):
            input_ids = batch.input_ids[pt : pt + extend_len]
            new_input_ids[pt : pt + extend_len].copy_(
                torch.cat((input_ids[1:], tail_tokens[i].reshape(1)))
            )
            if mm_input_embeds is not None:
                rotated_mm[pt : pt + extend_len - 1].copy_(
                    mm_input_embeds[pt + 1 : pt + extend_len]
                )
            pt += extend_len
        assert pt == batch.input_ids.numel()
        batch.input_ids = new_input_ids
        if mm_input_embeds is not None:
            mm_input_embeds = rotated_mm

    batch.spec_info = EagleDraftExtendInput(
        hidden_states=(
            cp_sharded_eagle_hidden
            if cp_sharded_eagle_hidden is not None
            else target_hidden_states
        ),
        prefill_plan=prefill_plan,
        num_tokens_per_req=1,
        num_tokens_for_logprob_per_req=1,
    )

    capture_hidden_mode = (
        CaptureHiddenMode.NULL
        if self.speculative_algorithm.is_standalone()
        else CaptureHiddenMode.LAST
    )
    forward_batch = ForwardBatch.init_new(
        batch,
        self.draft_runner,
        capture_hidden_mode=capture_hidden_mode,
        return_hidden_states_before_norm=False,
        kv_loc_plan=kv_loc_plan,
    )
    forward_batch.return_logprob = False
    forward_batch.eagle_hidden_is_cp_sharded = cp_sharded_eagle_hidden is not None
    if mm_input_embeds is not None:
        forward_batch.mm_input_embeds = mm_input_embeds

    prefill_plan = get_draft_prefill_plan(forward_batch)

    seed_from_extend = (
        self.seed_dsa_topk_from_draft_extend
        and not forward_batch.forward_mode.is_idle()
    )
    if seed_from_extend:
        bs = forward_batch.batch_size
        forward_batch.spec_info.dsa_seed_topk_capture = (
            self._get_dsa_extend_topk_buf(bs)
        )
        forward_batch.spec_info.dsa_seed_topk_select = (
            (torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1).long()
            if prefill_plan is None
            else None
        )
        if prefill_plan is not None:
            forward_batch.spec_info.dsa_seed_topk_capture.fill_(-1)

    canary_ctx = (
        EW.context_tuple(
            c.with_ops_outside_graph(
                single_forward_indices=[0],
                maybe_inaccurate_forward_batch=forward_batch,
            ),
            c.with_active_single_forward_manager(0),
        )
        if (c := self.draft_runner.canary_manager) is not None
        else contextlib.nullcontext()
    )
    with canary_ctx:
        logits_output = self.draft_runner.forward(forward_batch).logits_output
    EW.maybe_detect_nan(logits_output.next_token_logits, "draft_extend_for_prefill")
    EW.maybe_detect_inf(logits_output.next_token_logits, "draft_extend_for_prefill")

    prefill_dsa_topk = None
    if seed_from_extend:
        prefill_dsa_topk = self.dsa_extend_topk_buf[:bs].clone()
        backend = getattr(
            self, "draft_extend_attn_backend", self.draft_runner.attn_backend
        )
        request_relative = getattr(
            forward_batch.spec_info, "dsa_seed_topk_request_relative", False
        )
        native_ifb_seed = getattr(
            getattr(self.draft_runner.model, "model", None),
            "hcu_native_draft_topk_seed",
            False,
        )
        if (prefill_plan is None or prefill_plan.num_queries > 0) and (
            request_relative
            or (
                not native_ifb_seed
                and getattr(backend, "use_fused_topk", False)
                and backend.get_topk_transform_method(forward_batch.forward_mode)
                == TopkTransformMethod.RAGGED
            )
        ):
            valid = prefill_dsa_topk >= 0
            if not request_relative:
                seq_lens = forward_batch.seq_lens[:bs]
                kv_starts = torch.cumsum(seq_lens, dim=0) - seq_lens
                prefill_dsa_topk = prefill_dsa_topk - kv_starts[:, None]
            logical_positions = torch.where(valid, prefill_dsa_topk, 0).long()
            physical_slots = self.req_to_token_pool.req_to_token[
                forward_batch.req_pool_indices[:bs, None].long(),
                logical_positions,
            ]
            prefill_dsa_topk = torch.where(valid, physical_slots, -1).to(
                torch.int32
            )

    use_rejection_sampling = get_spec().speculative_use_rejection_sampling
    probs = None
    if prefill_plan is not None and prefill_plan.num_queries == 0:
        topk_p = logits_output.next_token_logits.new_empty((0, self.topk))
        topk_index = next_token_ids.new_empty((0, self.topk), dtype=torch.int64)
    else:
        probs = EW.renorm_draft_probs(
            logits_output.next_token_logits,
            batch.sampling_info,
            use_rejection_sampling,
        )
        if use_rejection_sampling:
            topk_p, topk_index = EW.fast_sample(probs, num_samples=1)
        else:
            topk_p, topk_index = EW.fast_topk(probs, self.topk, dim=-1)
    hidden_states = logits_output.hidden_states
    if prefill_plan is not None:
        topk_p = prefill_plan.scatter_requests(topk_p)
        topk_index = prefill_plan.scatter_requests(topk_index)
        hidden_states = prefill_plan.scatter_requests(hidden_states)
    draft_input = EagleDraftInput(
        topk_p=topk_p,
        topk_index=topk_index,
        draft_probs=probs if use_rejection_sampling else None,
        hidden_states=hidden_states,
        bonus_tokens=next_token_ids,
        num_tokens_per_req=1,
        num_tokens_for_logprob_per_req=1,
        dsa_topk_indices=prefill_dsa_topk,
        cuda_graph_compatible=not (seed_from_extend and prefill_dsa_topk is None),
    )
    if prefill_plan is not None:
        draft_input._prefill_output_valid = prefill_plan.complete
    return draft_input


def register_hooks() -> None:
    if not is_hcu():
        return
    from sglang.srt.layers.attention.index_topk_share import IndexTopKShareState
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
    from sglang.srt.models.deepseek_nextn import DeepseekModelNextN
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    VocabParallelEmbedding.forward_cp_local = _vocab_parallel_forward_cp_local
    DeepseekModelNextN.supports_cp_sharded_eagle_hidden = True

    IndexTopKShareState.consumes_only_seed_rows = property(
        _index_topk_consumes_only_seed_rows
    )
    IndexTopKShareState.gather_cp_seed_rows = _index_topk_gather_cp_seed_rows
    HookRegistry.register(
        "sglang.srt.layers.attention.index_topk_share.IndexTopKShareState.update",
        _around_index_topk_update,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.attention.index_topk_share.IndexTopKShareState.publish",
        _around_index_topk_publish,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.runner.eager_runner.EagerRunner._execute_extend_cp",
        _around_execute_extend_cp,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.model_executor.model_runner.ModelRunner.sample",
        _around_model_runner_sample,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_v2.EAGLEWorkerV2._forward_prefill_batch",
        _around_forward_prefill_batch,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker._draft_extend_for_prefill",
        _around_draft_extend_for_prefill,
        HookType.AROUND,
    )
