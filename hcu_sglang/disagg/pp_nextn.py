# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from contextvars import ContextVar
from types import MethodType

_draft_group = ContextVar("hcu_pd_draft_group", default=None)


def _pd_eagle():
    from sglang.srt.runtime_context import get_disagg, get_spec

    return (
        get_disagg().disaggregation_mode == "prefill"
        and get_spec().speculative_algorithm == "EAGLE"
    )


def prepare_cp_inputs(model, batch, input_embeds=None, pp_proxy_tensors=None, **kwargs):
    if pp_proxy_tensors is None:
        raise ValueError("A non-first GLM pipeline stage needs PP proxy tensors")
    return None, batch.positions, {"pp_proxy_tensors": pp_proxy_tensors}


def after_glm_init(result, model, *args, **kwargs):
    from sglang.srt.runtime_context import get_disagg

    if model.pp_group.is_first_rank or get_disagg().disaggregation_mode != "prefill":
        return result
    if not hasattr(model, "prepare_cp_inputs"):
        model.prepare_cp_inputs = MethodType(prepare_cp_inputs, model)
    if model.pp_group.is_last_rank and _pd_eagle() and model.config.tie_word_embeddings:
        model.lm_head = model.model.embed_tokens
    return result


def load_tail_embedding(original, model, weights, is_nextn=False):
    if (
        is_nextn
        or model.pp_group.is_first_rank
        or not model.pp_group.is_last_rank
        or not _pd_eagle()
    ):
        return original(model, weights, is_nextn)
    from sglang.srt.model_loader.weight_utils import default_weight_loader

    params = dict(model.named_parameters())

    def remaining():
        for name, weight in weights:
            if ".embed_tokens." in name and name in params:
                param = params[name]
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
            else:
                yield name, weight

    return original(model, remaining(), is_nextn)


def draft_init(original, worker, *args, **kwargs):
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    if parallel.pp_size == 1 or not _pd_eagle():
        return original(worker, *args, **kwargs)
    if not parallel.pp_group.is_last_rank:
        raise ValueError("Only the last prefill stage can initialize an EAGLE draft")
    token = _draft_group.set(parallel.tp_group)
    try:
        return original(worker, *args, **kwargs)
    finally:
        _draft_group.reset(token)


def available_memory(
    original, device, gpu_id, distributed=False, empty_cache=True, cpu_group=None
):
    group = _draft_group.get()
    if distributed and group is not None:
        cpu_group = group.cpu_group
        distributed = group.world_size > 1
    return original(
        device,
        gpu_id,
        distributed=distributed,
        empty_cache=empty_cache,
        cpu_group=cpu_group,
    )


def can_skip_output(original, batch):
    return original(batch) and not _pd_eagle()


def write_seed(original, forward_batch, seed_buf, topk_indices):
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha import (
        resolve_attn_backend,
    )
    from sglang.srt.runtime_context import get_disagg

    select = getattr(forward_batch.spec_info, "dsa_seed_topk_select", None)
    if select is None or get_disagg().disaggregation_mode != "prefill":
        return original(forward_batch, seed_buf, topk_indices)
    backend = resolve_attn_backend(forward_batch)
    use_fused = getattr(backend, "_use_fused_topk", None)
    if not (
        use_fused(forward_batch)
        if use_fused
        else getattr(backend, "use_fused_topk", False)
    ):
        return original(forward_batch, seed_buf, topk_indices)
    method = backend.get_topk_transform_method(forward_batch.forward_mode)
    if method.name != "RAGGED":
        return original(forward_batch, seed_buf, topk_indices)
    rows = topk_indices.index_select(0, select)
    bases = backend.forward_metadata.cu_seqlens_k[:-1].reshape(-1, 1)
    if rows.shape[0] != bases.shape[0]:
        raise ValueError("PD draft seed must have one last-token row per request")
    seed_buf[: rows.shape[0]].copy_((rows - bases).masked_fill(rows < 0, -1))


def clear_seedless_metadata(buffers, req):
    if req.hidden_states_tensor is not None:
        return
    reset_seed(buffers, req.metadata_buffer_index)


def reset_seed(buffers, idx):
    buffers.output_topk_p[idx].zero_()
    buffers.output_topk_index[idx].zero_()
    buffers.output_hidden_states[idx].zero_()
    if buffers.output_dsa_topk_indices is not None:
        buffers.output_dsa_topk_indices[idx].fill_(-1)


def exchange_aux_item_lens(result, manager, *args, **kwargs):
    from sglang.srt.runtime_context import get_disagg

    if get_disagg().disaggregation_transfer_backend == "mooncake":
        manager.exchange_aux_item_lens = True
    return result


def _init_draft_history(pool, table, req):
    row = req.kv.req_pool_idx
    start = req.kv.cache_protected_len
    end = req.kv.kv_committed_len
    if start % pool.page_size and start < end:
        raise ValueError("Seedless MTP requires a page-aligned shared prefix")
    slots = table[row, start:end].long()
    for buffer in pool.kv_buffer:
        if buffer.numel():
            buffer.index_fill_(0, slots, 0)
    pages = slots[:: pool.page_size] // pool.page_size
    indices = (
        pool.index_k_with_scale_buffer
        if pool.use_scaled_index_k_cache
        else pool.index_k_buffer
    )
    for buffer in indices:
        if buffer.numel():
            buffer.index_fill_(0, pages, 0)
    if pool.kpool_use_compress:
        for layer in range(pool.start_layer, pool.start_layer + pool.layer_num):
            for buffer in pool.get_compress_tail_buffers(layer):
                if buffer.numel():
                    buffer[row].zero_()


def prepare_seedless_draft(result, scheduler, batch):
    from sglang.srt.disaggregation.utils import _is_fake_transfer
    from sglang.srt.runtime_context import get_spec

    from .kv_storage import _view

    spec = get_spec()
    if spec.speculative_algorithm != "EAGLE":
        return result
    queue = scheduler.disagg_decode_prealloc_queue
    if not getattr(queue.kv_manager.kv_args, "hcu_glm_dsa", False):
        return result
    draft = queue.draft_token_to_kv_pool
    pool = _view(draft) if draft is not None else None
    for req in batch.reqs:
        if _is_fake_transfer(req) or req.output_topk_p[0].item() != 0:
            continue
        if not hasattr(pool, "get_index_k_cache_transfer_abi"):
            raise ValueError("Seedless GLM MTP requires a separate DSA draft KV pool")
        if (
            spec.speculative_eagle_topk != 1
            or spec.enable_multi_layer_eagle
            or pool.rows_are_dcp_collapsed
            or scheduler.enable_hisparse
        ):
            raise ValueError(
                "Seedless GLM MTP requires single-layer top-1 EAGLE without DCP or HiSparse"
            )
        _init_draft_history(pool, batch.req_to_token_pool.req_to_token, req)
        req.hidden_states_tensor.zero_()
        req.output_dsa_topk_indices = None
        req.output_topk_index[0] = req.output_ids[-1]
        req.output_topk_p[0] = 1
    return result


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.disaggregation.utils.MetadataBuffers.set_buf",
        clear_seedless_metadata,
        HookType.BEFORE,
    )
    HookRegistry.register(
        "sglang.srt.disaggregation.utils.MetadataBuffers.clear_slot",
        reset_seed,
        HookType.BEFORE,
    )
    HookRegistry.register(
        "sglang.srt.disaggregation.common.conn.CommonKVManager.__init__",
        exchange_aux_item_lens,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.disaggregation.decode.SchedulerDisaggregationDecodeMixin._verify_kv_checksums",
        prepare_seedless_draft,
        HookType.AFTER,
    )
    glm = "sglang.srt.models.glm4_moe.GlmMoeDsaForCausalLM."
    draft = "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker."
    HookRegistry.register(glm + "__init__", after_glm_init, HookType.AFTER)
    for target, hook in (
        (glm + "load_weights", load_tail_embedding),
        (draft + "__init__", draft_init),
        (draft + "init_cuda_graphs", draft_init),
        ("sglang.srt.utils.device.get_available_gpu_memory", available_memory),
        (
            "sglang.srt.managers.scheduler_pp_mixin._pp_can_skip_output_comm",
            can_skip_output,
        ),
        ("hcu_sglang.layers.attention.index_topk_share.write_mtp_seed", write_seed),
    ):
        HookRegistry.register(target, hook, HookType.AROUND)
