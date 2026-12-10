# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# Modified by Hygon Information Technology Co., Ltd., 2026.

# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""A scheduler that manages a tensor parallel GPU worker."""

from __future__ import annotations

import dataclasses
from typing import Any, Optional

import torch


def init_disaggregation(self):
    from sglang.srt.managers import scheduler as native
    from hcu_sglang.disagg.utils import (
        all_reduce_cpu_flags,
        resolve_disagg_metadata_config,
    )

    self.mm_receiver = None
    self.disagg_prefill_bootstrap_queue = None
    self.disagg_prefill_inflight_queue = None
    self.disagg_decode_prealloc_queue = None
    self.disagg_decode_transfer_queue = None
    self.pd_hidden_capture_disabled = False

    self.disaggregation_mode = native.DisaggregationMode(native.get_disagg().disaggregation_mode)
    self.transfer_backend = native.TransferBackend(
        native.get_disagg().disaggregation_transfer_backend
    )

    # Dedicated Gloo group for epoch-tagged StepInfo/MLPSync all-gather.
    # Do not mix recv-control or model-forward collectives into it.
    # A process-group timeout is replica-fatal; no plain-barrier fallback.
    self.dp_scheduler_cpu_group = None
    self._dp_scheduler_epoch = 0
    if (
        self.disaggregation_mode == native.DisaggregationMode.DECODE
        and native.get_parallel().attn_dp_enabled
    ):
        if not self.require_mlp_sync:
            raise RuntimeError("PD Decode DP sync requires require_mlp_sync=True")
        if native.get_parallel().pp_size != 1:
            raise RuntimeError(
                "PD Decode DP sync currently supports pp_size=1 only"
            )
        # if get_parallel().attn_tp_size != 1 or get_parallel().attn_cp_size != 1:
        #     raise RuntimeError(
        #         "PD Decode DP sync currently supports attn_tp_size=1 and "
        #         "attn_cp_size=1 only"
        #     )

        tp_ranks = list(self.tp_group.ranks)
        expected_world = (
            native.get_parallel().attn_dp_size
            * native.get_parallel().attn_tp_size
            * native.get_parallel().attn_cp_size
        )
        default_world = native.torch.distributed.get_world_size()
        if len(tp_ranks) != expected_world or len(tp_ranks) != default_world:
            raise RuntimeError(
                "PD Decode DP sync topology check failed: "
                f"tp_ranks={len(tp_ranks)} expected={expected_world} "
                f"default_world={default_world}. "
                "Supported only on PP1 DP-attention Decode topology."
            )
        expected_ranks = list(range(default_world))
        if tp_ranks != expected_ranks:
            raise RuntimeError(
                "PD Decode DP sync requires tp_group.ranks to be the ordered "
                f"full default world: actual={tp_ranks} "
                f"expected={expected_ranks}"
            )

        from datetime import timedelta

        # Dedicated scheduler-group timeout for PD Decode DP sync.
        timeout_s = 60.0
        self.dp_scheduler_cpu_group = native.torch.distributed.new_group(
            ranks=tp_ranks,
            backend="gloo",
            timeout=timedelta(seconds=timeout_s),
        )
        if native.get_parallel().tp_rank == 0:
            native.logger.info(
                "PD Decode single-clock enabled: dedicated Gloo scheduler "
                "group, world=%s timeout=%.1fs",
                len(tp_ranks),
                timeout_s,
            )

    self._init_waiting_queue_prefetch_runtime()

    # The external-KV abort/cleanup bookkeeping is initialised by the Hygon
    # internal fork's Scheduler.__init__; official v0.5.22 has no such state.
    # This module's prefill hooks add, discard and test these two sets
    # unconditionally, so establish them here for every mode.
    if not hasattr(self, "_external_kv_abort_rids"):
        self._external_kv_abort_rids = set()
    if not hasattr(self, "_external_kv_cleanup_rids"):
        self._external_kv_cleanup_rids = set()

    # In rust-server mode the KV bootstrap registry is already serving on
    # the rust api listener (maybe_init_rust_server runs before this
    # method — the PrefillBootstrapQueue's KVManager below registers to it
    # synchronously, and a failed registration only retries ~60s then logs,
    # leaving every PD request unroutable). Only the ascend config store,
    # which start_disagg_service would otherwise create, is left to do.
    if (
        self.disaggregation_mode == native.DisaggregationMode.PREFILL
        and self._hosts_rust_server()
    ):
        native.maybe_create_ascend_config_store(
            transfer_backend=self.transfer_backend,
        )

    # todo: should we fix this when enabling mtp or it doesn't matter since we only enable mtp in decode node thus we don't transfer draft kvs between P and D?
    draft_token_to_kv_pool = (
        self.draft_worker.primary_draft_kv_pool
        if self.draft_worker is not None
        else None
    )

    if self.spec_algorithm.carries_draft_hidden_states():
        # Derive the rank-uniform PD wire schema from config because only the
        # last prefill PP stage owns a draft runner.
        draft_model_config = native.ModelConfig.from_server_args(
            self.server_args,
            model_path=native.get_spec().speculative_draft_model_path,
            model_revision=native.get_spec().speculative_draft_model_revision,
            is_draft_model=True,
        )
        disagg_hidden_size, disagg_hidden_states_dtype = (
            native.get_draft_recurrent_hidden_state_spec_from_config(
                draft_model_config, self.spec_algorithm
            )
        )
    else:
        disagg_hidden_size = 16  # minimal padding size for RDMA
        disagg_hidden_states_dtype = native.torch.float32

    # DSpark PD hidden-state transfer widens the metadata buffers and adds
    # its own receive pool. NULL mode has no PD wire to size, and resolving
    # it there would inspect speculative workers that need not exist.
    metadata_buffer_kwargs = {}
    if self.disaggregation_mode != native.DisaggregationMode.NULL:
        disagg_metadata_config = resolve_disagg_metadata_config(
            hidden_size=disagg_hidden_size,
            hidden_states_dtype=disagg_hidden_states_dtype,
            disaggregation_mode=self.disaggregation_mode,
            transfer_backend=self.transfer_backend,
            spec_algorithm=self.spec_algorithm,
            model_config=self.model_config,
            server_args=self.server_args,
            model_runner=self.tp_worker.model_runner,
            pp_rank=native.get_parallel().pp_rank,
            pp_size=native.get_parallel().pp_size,
            gpu_id=native.get_device().gpu_id,
            max_prefill_tokens=self.max_prefill_tokens,
        )
        disagg_hidden_size = disagg_metadata_config.hidden_size
        disagg_hidden_states_dtype = disagg_metadata_config.hidden_states_dtype
        metadata_buffer_kwargs = disagg_metadata_config.metadata_buffer_kwargs

    # The PD metadata wire schema must match on P and D even when only D
    # enables spec decoding; a seedless prefill writes the invalid sentinel.
    output_dsa_topk_indices_dim = native.get_dsa_seed_metadata_dim(
        self.model_config.hf_config
    )

    if (
        self.disaggregation_mode == native.DisaggregationMode.DECODE
    ):  # *8 headroom for MiniMax-M3; *2 for other models.
        buffer_multiplier = (
            8 if native.is_minimax_sparse(self.model_config.hf_config) else 2
        )
        buffer_size = (self.req_to_token_pool.size) * buffer_multiplier
        self.req_to_metadata_buffer_idx_allocator = native.ReqToMetadataIdxAllocator(
            buffer_size
        )
        self.disagg_metadata_buffers = native.MetadataBuffers(
            buffer_size,
            hidden_size=disagg_hidden_size,
            hidden_states_dtype=disagg_hidden_states_dtype,
            max_sampling_mask_tokens=self.server_args.sampling_mask_max_tokens,
            custom_mem_pool=self.token_to_kv_pool_allocator.get_kvcache().maybe_get_custom_mem_pool(),
            output_dsa_topk_indices_dim=output_dsa_topk_indices_dim,
            kv_checksum_enabled=native.get_disagg().disaggregation_enable_kv_checksum,
            **metadata_buffer_kwargs,
        )

        # The decode requests polling kv cache
        self.disagg_decode_transfer_queue = native.DecodeTransferQueue(
            req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
            metadata_buffers=self.disagg_metadata_buffers,
            scheduler=self,
            tree_cache=self.tree_cache,
        )

        # The decode requests pending for pre-allocation
        self.disagg_decode_prealloc_queue = native.DecodePreallocQueue(
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            draft_token_to_kv_pool=draft_token_to_kv_pool,
            req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
            metadata_buffers=self.disagg_metadata_buffers,
            scheduler=self,
            transfer_queue=self.disagg_decode_transfer_queue,
            tree_cache=self.tree_cache,
            gpu_id=native.get_device().gpu_id,
            bootstrap_port=native.get_disagg().disaggregation_bootstrap_port,
            max_total_num_tokens=self.max_total_num_tokens,
            num_reserved_decode_tokens=native.get_disagg().num_reserved_decode_tokens,
            transfer_backend=self.transfer_backend,
        )

    elif self.disaggregation_mode == native.DisaggregationMode.PREFILL:
        # *2 for the headroom.
        buffer_size = self.max_running_requests * 2
        self.req_to_metadata_buffer_idx_allocator = native.ReqToMetadataIdxAllocator(
            buffer_size
        )
        self.disagg_metadata_buffers = native.MetadataBuffers(
            buffer_size,
            hidden_size=disagg_hidden_size,
            hidden_states_dtype=disagg_hidden_states_dtype,
            max_sampling_mask_tokens=self.server_args.sampling_mask_max_tokens,
            custom_mem_pool=self.token_to_kv_pool_allocator.get_kvcache().maybe_get_custom_mem_pool(),
            output_dsa_topk_indices_dim=output_dsa_topk_indices_dim,
            kv_checksum_enabled=native.get_disagg().disaggregation_enable_kv_checksum,
            **metadata_buffer_kwargs,
        )

        self.disagg_prefill_bootstrap_queue = native.PrefillBootstrapQueue(
            token_to_kv_pool=self.token_to_kv_pool_allocator.get_kvcache(),
            draft_token_to_kv_pool=draft_token_to_kv_pool,
            req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
            metadata_buffers=self.disagg_metadata_buffers,
            gpu_id=native.get_device().gpu_id,
            bootstrap_port=native.get_disagg().disaggregation_bootstrap_port,
            max_total_num_tokens=self.max_total_num_tokens,
            scheduler=self,
            scheduler_stage_metrics=self.scheduler_stage_metrics,
            transfer_backend=self.transfer_backend,
        )
        self.pd_hidden_capture_disabled = False
        if (
            native.get_parallel().attn_dp_size == 1
            and self.server_args.dp_size == 1
        ):
            (supports_pd_hidden,) = all_reduce_cpu_flags(
                [self.disagg_prefill_bootstrap_queue.supports_pd_hidden_transfer],
                (self.attn_cp_cpu_group,),
                native.torch.distributed.ReduceOp.MAX,
            )
            self.pd_hidden_capture_disabled = not supports_pd_hidden
        # The prefill requests that are in the middle of kv sending
        self.disagg_prefill_inflight_queue: native.List[native.Req] = []
        # Requests with a sent chunk that are not yet on the inflight queue.
        self.disagg_prefill_pending_chunk_rids: native.Set[str] = set()

        self.enable_staging = native.envs.SGLANG_DISAGG_STAGING_BUFFER.get()

    if (
        self.enable_unified_memory
        and self.disaggregation_mode != native.DisaggregationMode.NULL
    ):
        self.token_to_kv_pool_allocator.set_disagg_move_gate(
            native.unified_memory_disagg_move_gate(self)
        )

    # Init mm receiver for EPD disaggregation mode
    if native.get_disagg().language_only and native.get_disagg().encoder_transfer_backend in [
        "zmq_to_scheduler",
        "mooncake",
    ]:
        self.mm_receiver = native.create_mm_receiver(
            self.server_args,
            dtype=self.model_config.dtype,
            hf_config=self.model_config.hf_config,
            scheduler=self,
        )



@torch.profiler.record_function("copy_result_to_cpu")
def copy_to_cpu(
    self,
    return_logprob: bool,
    return_hidden_states: bool = True,
    *,
    prefill_handoff_rows: tuple[int, ...] = (),
):
    try:
        from sglang.srt.utils.common import async_d2h as _async_d2h
    except ImportError:
        from sglang.srt.managers.utils import _async_d2h

    if return_logprob and self.logits_output is not None:
        if self.logits_output.next_token_logprobs is not None:
            self.logits_output.next_token_logprobs = _async_d2h(
                self.logits_output.next_token_logprobs
            )
        if self.logits_output.input_token_logprobs is not None:
            self.logits_output.input_token_logprobs = _async_d2h(
                self.logits_output.input_token_logprobs
            )
        if self.logits_output.next_token_top_logprobs_val is not None:
            self.logits_output.next_token_top_logprobs_val = [
                _async_d2h(v) if torch.is_tensor(v) else v
                for v in self.logits_output.next_token_top_logprobs_val
            ]
        if self.logits_output.next_token_top_logprobs_idx is not None:
            self.logits_output.next_token_top_logprobs_idx = [
                _async_d2h(x) if torch.is_tensor(x) else x
                for x in self.logits_output.next_token_top_logprobs_idx
            ]
        if self.logits_output.next_token_token_ids_logprobs_val is not None:
            self.logits_output.next_token_token_ids_logprobs_val = [
                _async_d2h(v) if torch.is_tensor(v) else v
                for v in self.logits_output.next_token_token_ids_logprobs_val
            ]
    if (
        return_hidden_states
        and self.logits_output is not None
        and self.logits_output.hidden_states is not None
    ):
        self.logits_output.hidden_states = _async_d2h(
            self.logits_output.hidden_states
        )
    if self.next_token_ids is not None:
        self.next_token_ids = _async_d2h(self.next_token_ids)

    if self.accept_lens is not None:
        self.accept_lens = _async_d2h(self.accept_lens)

    if self.block_accept_lens is not None:
        self.block_accept_lens = _async_d2h(self.block_accept_lens)

    if self.cap_lens is not None:
        self.cap_lens = _async_d2h(self.cap_lens)

    sampling_mask_output = (
        self.logits_output.sampling_mask_output
        if self.logits_output is not None
        else None
    )
    for holder in (
        sampling_mask_output,
        self.routed_experts_output,
        self.indexer_topk_output,
        self.expert_distribution_metrics,
    ):
        if holder is not None:
            holder.map_device_tensors(_async_d2h)

    draft = self.next_draft_input
    if prefill_handoff_rows and draft is not None:
        self.prefill_draft_cpu_rows = {
            row: i for i, row in enumerate(prefill_handoff_rows)
        }
        first, last = prefill_handoff_rows[0], prefill_handoff_rows[-1]
        rows = None
        if last - first + 1 != len(prefill_handoff_rows):
            ref = next(
                (
                    t
                    for t in (
                        draft.topk_p,
                        draft.topk_index,
                        draft.hidden_states,
                        draft.dsa_topk_indices,
                    )
                    if t is not None
                ),
                None,
            )
            if ref is not None:
                rows = torch.tensor(
                    prefill_handoff_rows,
                    dtype=torch.long,
                    pin_memory=ref.is_cuda,
                ).to(ref.device, non_blocking=True)

        def copy_handoff_rows(tensor: Optional[torch.Tensor]):
            if tensor is None:
                return None
            selected = (
                tensor[first : last + 1]
                if rows is None
                else tensor.index_select(0, rows)
            )
            return _async_d2h(selected)

        self.prefill_draft_input_cpu = dataclasses.replace(
            draft,
            topk_p=copy_handoff_rows(draft.topk_p),
            topk_index=copy_handoff_rows(draft.topk_index),
            hidden_states=copy_handoff_rows(draft.hidden_states),
            dsa_topk_indices=copy_handoff_rows(draft.dsa_topk_indices),
        )

    self.copy_auxiliary_output_to_cpu()

    self.copy_done.record()


def run_batch(
    self,
    batch,
    pp_proxy_tensors=None,
):
    from sglang.srt.managers import scheduler as native

    self.metrics_reporter.record_scheduler_active(native.time.monotonic_ns())
    self.forward_ct += 1
    batch.forward_iter = self.forward_ct
    batch.launch_ts = native.time.monotonic()
    is_split_prefill = batch.forward_mode.is_split_prefill()
    if not is_split_prefill or batch.split_index == 0:
        batch.after_idle_gap = self._sched_idled
        if is_split_prefill:
            batch.split_prefill_start = (batch.forward_iter, batch.launch_ts)
    self._sched_idled = False

    if batch.extend_num_tokens:
        self.processed_tokens_counter += batch.extend_num_tokens

    if self.scripted_scheduler_hook is not None:
        self.scripted_scheduler_hook.on_run_batch(batch)

    self.profiler_manager._profile_batch_predicate(batch)
    if self.forward_sleep_time is not None:
        native.logger.info(f"Scheduler.run_batch sleep {self.forward_sleep_time}s")
        native.time.sleep(self.forward_sleep_time)

    if batch.forward_mode.is_prebuilt():
        return self._run_batch_prebuilt(batch)

    if self.disaggregation_mode == native.DisaggregationMode.PREFILL:
        batch.pd_hidden_capture_disabled = getattr(
            self, "pd_hidden_capture_disabled", False
        )
        for req in batch.reqs:
            self.maybe_send_cached_prefix_chunk(req)

    if self.is_generation:
        if self.enable_overlap:
            self.future_map.resolve_seq_lens_cpu(batch)
            if self._confidence_budget_prepare is not None:
                self._confidence_budget_prepare(batch, self.future_map)

            with self.forward_stream_ctx:
                self.forward_stream.wait_stream(self.schedule_stream)
                native.resolve_forward_inputs(batch, self.future_map)

                with self._forward_isolation(batch, overlap=True):
                    future_indices = batch.req_pool_indices

                    fwd_kwargs = {}
                    if not batch.spec_algorithm.is_none():
                        fwd_kwargs["on_publish"] = native.partial(
                            self.future_map.publish, future_indices
                        )
                        if batch.spec_algorithm.supports_grammar_overlap():
                            fwd_kwargs["grammar_barrier"] = (
                                self._advance_pending_grammar
                            )

                    batch_result = self.model_worker.forward_batch_generation(
                        batch, **fwd_kwargs
                    )
                    if (
                        self.disaggregation_mode == native.DisaggregationMode.PREFILL
                        and batch.forward_mode.is_extend()
                    ):
                        batch_result.kv_write_done_event = (
                            self.device_module.Event()
                        )
                        batch_result.kv_write_done_event.record(self.forward_stream)
                    if batch.spec_algorithm.is_none():
                        self.future_map.publish(future_indices, batch.seq_lens + 1)
                    if batch_result.extra_keep_alive_refs:
                        self.batch_record_buf[self.batch_record_ct].extend(
                            batch_result.extra_keep_alive_refs
                        )
                    if self.enable_unified_memory:
                        allocator = self.token_to_kv_pool_allocator
                        forward_done = self.device_module.Event()
                        forward_done.record(stream=self.forward_stream)
                        allocator.set_latest_forward_done_event(forward_done)
                        allocator.set_inflight_forward(
                            forward_done,
                            batch.out_cache_loc,
                        )
                    batch_result.copy_done = self.device_module.Event()
                    if batch_result.delay_sample_func is None:
                        self._relay_forward_payload(
                            batch, future_indices, batch_result
                        )
                        prefill_handoff_rows = ()
                        if (
                            batch_result.kv_write_done_event is not None
                            and batch.spec_algorithm.is_eagle()
                            and batch_result.next_draft_input is not None
                        ):
                            prefill_handoff_rows = tuple(
                                i
                                for i, req in enumerate(batch.reqs)
                                if req is not batch.chunked_req
                                and not req.finished()
                            )
                        if native._is_hip:
                            batch_result.copy_to_cpu(
                                return_logprob=batch.return_logprob,
                                return_hidden_states=batch.return_hidden_states,
                                prefill_handoff_rows=prefill_handoff_rows,
                            )
                        else:
                            self.copy_stream.wait_stream(self.forward_stream)
                            with self.copy_stream_ctx:
                                batch_result.copy_to_cpu(
                                    return_logprob=batch.return_logprob,
                                    return_hidden_states=batch.return_hidden_states,
                                    prefill_handoff_rows=prefill_handoff_rows,
                                )
                    else:
                        batch_result.future_indices = future_indices

            batch.input_ids = None

            if not batch.spec_algorithm.is_none():
                batch.spec_info = batch_result.next_draft_input
                batch.spec_info.future_dsa_topk_indices_available = (
                    batch.spec_info.dsa_topk_indices is not None
                )
                batch.spec_info.future_indices = future_indices
        elif self.enable_pdmux and batch.forward_mode.is_split_prefill():
            native.resolve_forward_inputs(batch, self.future_map)
            batch_result = self.tp_worker.forward_batch_split_prefill(batch)
            self._relay_forward_payload(batch, batch.req_pool_indices, batch_result)
            batch.input_ids = None
            self._copy_auxiliary_output_to_cpu(batch, batch_result)
        elif not batch.spec_algorithm.is_none():
            is_verify_round = native.get_parallel().pp_size > 1 and not (
                batch.forward_mode.is_extend() or batch.is_extend_in_batch
            )
            relay_input = batch.spec_info if is_verify_round else None
            if is_verify_round:
                self._pp_spec_rebuild_verify_input(batch)
            if not self.pp_group.is_last_rank:
                native.resolve_forward_inputs(batch, self.future_map)
                if is_verify_round:
                    from sglang.srt.speculative.eagle_utils import (
                        eagle_prepare_for_verify,
                    )

                    with self._forward_isolation(batch, overlap=False):
                        verify_forward_batch, can_run_cuda_graph = (
                            eagle_prepare_for_verify(
                                batch.spec_info,
                                self.req_to_token_pool,
                                batch,
                                self.tp_worker,
                            )
                        )
                        batch_result = self.tp_worker.forward_batch_generation(
                            batch=None,
                            forward_batch=verify_forward_batch,
                            pp_proxy_tensors=pp_proxy_tensors,
                            is_verify=True,
                        )
                    batch_result.can_run_cuda_graph = can_run_cuda_graph
                    batch_result.spec_verify_out_cache_loc = (
                        verify_forward_batch.out_cache_loc
                    )
                else:
                    batch_result = self.model_worker.forward_batch_generation(
                        batch, pp_proxy_tensors=pp_proxy_tensors
                    )
                batch.input_ids = None
                batch.spec_info = relay_input
            else:
                native.resolve_forward_inputs(batch, self.future_map)
                with self._forward_isolation(batch, overlap=False):
                    batch_result = self.model_worker.forward_batch_generation(
                        batch, pp_proxy_tensors=pp_proxy_tensors
                    )
                batch.spec_info = (
                    relay_input
                    if is_verify_round
                    else batch_result.next_draft_input
                )
                new_seq_lens = batch_result.new_seq_lens
                if new_seq_lens is not None and new_seq_lens is not batch.seq_lens:
                    batch.seq_lens = new_seq_lens
                    if batch.seq_lens_cpu is not None:
                        batch.seq_lens_cpu = new_seq_lens.to("cpu")
                        batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
                batch.input_ids = None
                self.update_cache_from_scheduler(batch, batch_result)
                batch_result.copy_done = self.device_module.Event()
                if (
                    batch_result.has_sampled_token_ids
                    and native.get_parallel().pp_size == 1
                ):
                    batch_result.copy_to_cpu(
                        return_logprob=batch.return_logprob,
                        return_hidden_states=batch.return_hidden_states,
                    )
        else:
            kwargs = (
                {"pp_proxy_tensors": pp_proxy_tensors}
                if self.spec_algorithm.is_none()
                else {}
            )
            native.resolve_forward_inputs(batch, self.future_map)
            batch_result = self.model_worker.forward_batch_generation(
                batch, **kwargs
            )
            if batch_result.has_sampled_token_ids:
                self._relay_forward_payload(
                    batch, batch.req_pool_indices, batch_result
                )
                batch.input_ids = None
            self.update_cache_from_scheduler(batch, batch_result)
            self._copy_auxiliary_output_to_cpu(batch, batch_result)

        if batch.return_logprob or batch.return_hidden_states:
            batch_result.extend_input_len_per_req = (
                list(batch.extend_lens) if batch.forward_mode.is_extend() else None
            )
        else:
            batch_result.extend_input_len_per_req = None

        if batch.return_logprob:
            batch_result.extend_logprob_start_len_per_req = (
                batch.extend_logprob_start_lens
            )
        else:
            batch_result.extend_logprob_start_len_per_req = None

        ret = batch_result
    else:
        if self.enable_overlap:
            self.record_batch_in_overlap(batch)
            with self.forward_stream_ctx:
                self.forward_stream.wait_stream(self.schedule_stream)
                native.resolve_forward_inputs(batch, self.future_map)
                pooler_output, can_run_cuda_graph = (
                    self.tp_worker.forward_batch_embedding(batch)
                )
                ret = native.EmbeddingBatchResult(
                    embeddings=pooler_output.embeddings,
                    pooled_hidden_states=pooler_output.pooled_hidden_states,
                    can_run_cuda_graph=can_run_cuda_graph,
                )
                ret.copy_to_cpu()
        else:
            native.resolve_forward_inputs(batch, self.future_map)
            pooler_output, can_run_cuda_graph = (
                self.tp_worker.forward_batch_embedding(batch)
            )
            ret = native.EmbeddingBatchResult(
                embeddings=pooler_output.embeddings,
                pooled_hidden_states=pooler_output.pooled_hidden_states,
                can_run_cuda_graph=can_run_cuda_graph,
            )

    if getattr(self, "enable_unified_cache_external_linker", False):
        failed = self.tree_cache.finish_external_linker_loads(batch.reqs)
        if self.chunked_req in failed:
            self._pending_chunked_abort_req = self.chunked_req

    self._maybe_report_active_ranks()

    return ret


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu
    if not is_hcu():
        return
    from sglang.srt.managers import scheduler as native
    from sglang.srt.managers import utils as manager_utils
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    def _waiting_queue_prefetch_runtime_default(self):
        import logging

        logging.getLogger(__name__).warning(
            "Scheduler._init_waiting_queue_prefetch_runtime is not provided"
            " by this sglang build; waiting-queue prefetch stays disabled"
        )

    if not hasattr(native.Scheduler, "_init_waiting_queue_prefetch_runtime"):
        native.Scheduler._init_waiting_queue_prefetch_runtime = (
            _waiting_queue_prefetch_runtime_default
        )

    # get_next_disagg_prefill_batch_to_run calls _begin_scheduler_iteration before
    # any mode check. That hook exists only in the Hygon-internal fork, where it
    # drains background cache-prefetch acknowledgements and opens the next prefetch
    # epoch. Neither this repository nor official sglang ships the external cache
    # linker prefetch path, so on official v0.5.22 every PD prefill launch dies at
    # the first scheduler iteration with AttributeError. Install a no-op default at
    # hook-registration time; a host build that provides the method keeps it.
    def _begin_scheduler_iteration_default(self):
        return None

    if not hasattr(native.Scheduler, "_begin_scheduler_iteration"):
        native.Scheduler._begin_scheduler_iteration = (
            _begin_scheduler_iteration_default
        )

    # event_loop_normal_disagg_prefill replays the requests that the Hygon-internal
    # forward-ingress thread deferred while a forward was running. That ingress
    # path (`_forward_with_waiting_queue_ingress`, `_forward_deferred_reqs`) exists
    # only in the internal fork, so official v0.5.22 dies at the first scheduler
    # iteration with AttributeError. Nothing is deferred without the ingress
    # thread, so the fallback is a no-op; a host build with the method keeps it.
    def _process_deferred_reqs_default(self):
        deferred_reqs = getattr(self, "_forward_deferred_reqs", None)
        if not deferred_reqs:
            return
        self._forward_deferred_reqs = []
        self.process_input_requests(deferred_reqs)

    if not hasattr(native.Scheduler, "_process_deferred_reqs"):
        native.Scheduler._process_deferred_reqs = _process_deferred_reqs_default

    if not hasattr(native.ScheduleBatch, "pd_hidden_capture_disabled"):
        native.ScheduleBatch.pd_hidden_capture_disabled = False

    from hcu_sglang.draft_prefill_plan import _ensure_dataclass_field

    for attr in (
        "kv_write_done_event",
        "prefill_draft_input_cpu",
        "prefill_draft_cpu_rows",
        "prefill_output_valid",
    ):
        _ensure_dataclass_field(manager_utils.GenerationBatchResult, attr, Optional[Any], None)

    HookRegistry.register(
        "sglang.srt.managers.utils.GenerationBatchResult.copy_to_cpu",
        copy_to_cpu,
        HookType.REPLACE,
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.init_disaggregation",
        init_disaggregation,
        HookType.REPLACE,
    )
    try:
        from sglang.srt.observability.scheduler_stage_metrics import (
            SCHEDULER_STAGE_RUN_BATCH,
            scheduler_stage_method,
        )
    except ImportError:
        scheduler_stage_method = getattr(native, "scheduler_stage_method", None)
        SCHEDULER_STAGE_RUN_BATCH = getattr(native, "SCHEDULER_STAGE_RUN_BATCH", None)
    run_batch_hook = (
        scheduler_stage_method(SCHEDULER_STAGE_RUN_BATCH)(run_batch)
        if scheduler_stage_method is not None and SCHEDULER_STAGE_RUN_BATCH is not None
        else run_batch
    )
    HookRegistry.register(
        "sglang.srt.managers.scheduler.Scheduler.run_batch",
        run_batch_hook,
        HookType.REPLACE,
    )
