# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations


def _view(pool):
    return pool.layer_router.wrapped_view() or pool


def _owned(pool, layer):
    return not pool.layer_shard_enabled or pool._is_layer_owned(layer)


def _checked(ids, ptrs, label):
    if len(ids) != len(ptrs):
        raise ValueError(f"{label} has {len(ptrs)} buffers for {len(ids)} layer IDs")
    return tuple(ids)


def after_owner_region(region, token_to_kv_pool):
    from msgspec.structs import replace

    pool = _view(token_to_kv_pool)
    if not hasattr(pool, "get_index_k_cache_transfer_abi"):
        return region
    ids = pool.get_kv_layer_ids()
    ids = _global_ids(token_to_kv_pool, pool, ids)
    return replace(region, layer_ids=_checked(ids, region.ptrs, "MLA"))


def _global_ids(pool, view, ids):
    mapping = getattr(pool, "full_attention_layer_id_mapping", {})
    if not mapping:
        return ids
    global_ids = {view.start_layer + local: gid for gid, local in mapping.items()}
    return [global_ids[layer] for layer in ids]


def _index_region(pools, total, *, tail):
    from sglang.srt.mem_cache.kv.decl import Region

    ids, ptrs, lens, items = [], [], [], []
    for draft, pool in enumerate(pools):
        view = _view(pool)
        if tail and not view.kpool_use_compress:
            continue
        if draft and total is None:
            raise ValueError("Draft Index-K requires total_kv_layers")
        if tail:
            buffers = view.get_compress_tail_buf_infos()
            layers = (
                list(range(view.start_layer, view.start_layer + view.layer_num)) * 2
            )
        else:
            buffers = view.get_state_buf_infos()
            layers = view.get_state_layer_ids()
            if len(layers) != len(buffers[0]):
                layers = [layer for layer in layers if _owned(view, layer)]
        local_ids = []
        for layer, ptr, size, stride in zip(layers, *buffers, strict=True):
            if not _owned(view, layer):
                continue
            local_ids.append(layer)
            ptrs.append(ptr)
            lens.append(size)
            items.append(stride)
        if draft:
            ids.extend(total + layer - view.start_layer for layer in local_ids)
        else:
            ids.extend(_global_ids(pool, view, local_ids))
    return Region(
        ptrs=tuple(ptrs), lens=tuple(lens), item_lens=tuple(items), layer_ids=tuple(ids)
    )


def after_static_entries(
    result, token_to_kv_pool, *, draft_token_to_kv_pool, total_kv_layers, state_pool
):
    from msgspec.structs import replace
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.mem_cache.kv.plan import WireEntry

    owner = result.owner_view
    if not hasattr(owner, "get_index_k_cache_transfer_abi"):
        return result
    pools = [token_to_kv_pool]
    if draft_token_to_kv_pool is not None:
        draft = _view(draft_token_to_kv_pool)
        if hasattr(draft, "get_index_k_cache_transfer_abi"):
            if (
                owner.get_index_k_cache_transfer_abi()
                != draft.get_index_k_cache_transfer_abi()
            ):
                raise ValueError("Target and draft Index-K layouts differ")
            pools.append(draft_token_to_kv_pool)
    entries = list(result.wire_entries)
    regions = dict(result.regions)
    for state_type in (StateType.DSA, StateType.DSA_TAIL):
        tail = state_type == StateType.DSA_TAIL
        if tail and not any(_view(pool).kpool_use_compress for pool in pools):
            continue
        entry = next((e for e in entries if e.state_type == state_type), None)
        if entry is None:
            entry = WireEntry(
                sub_pool=f"state{len(entries)}", part="", state_type=state_type
            )
            entries.append(entry)
        regions[entry.sub_pool] = _index_region(pools, total_kv_layers, tail=tail)
    return replace(result, regions=regions, wire_entries=tuple(entries))


def build_kv_layer_ids(
    original,
    *,
    token_to_kv_pool,
    draft_token_to_kv_pool,
    num_draft_entries,
    num_hidden_layers,
    storage,
):
    region = storage.regions(storage.owner)
    if region.layer_ids:
        _checked(region.layer_ids, region.ptrs, "KV owner")
    if (
        draft_token_to_kv_pool is not None
        and hasattr(_view(token_to_kv_pool), "get_index_k_cache_transfer_abi")
        and not region.ptrs
    ):
        from sglang.srt.disaggregation.utils import (
            _draft_entry_layer_ids,
            remap_draft_layer_ids,
        )

        if not num_draft_entries:
            return []
        draft_ids = _draft_entry_layer_ids(
            pool=draft_token_to_kv_pool, num_entries=num_draft_entries
        )
        return remap_draft_layer_ids(draft_ids, num_hidden_layers)
    ids = original(
        token_to_kv_pool=token_to_kv_pool,
        draft_token_to_kv_pool=draft_token_to_kv_pool,
        num_draft_entries=num_draft_entries,
        num_hidden_layers=num_hidden_layers,
        storage=storage,
    )
    if ids and len(ids) != len(region.layer_ids) + num_draft_entries:
        raise ValueError("Missing target or draft layer IDs")
    return ids


def setup_state_kv_args(
    original,
    kv_args,
    storage,
    draft_token_to_kv_pool=None,
    total_kv_layers=None,
    window_tails=None,
    draft_kv_ring=None,
    empty_draft_kv_ring=False,
):
    owner = storage.view(storage.owner)
    abi = getattr(owner, "get_index_k_cache_transfer_abi", None)
    if abi is not None:
        kv_args.hcu_glm_dsa = True
        kv_args.kv_layout = abi()
        if owner.index_kpool == 1:
            if not hasattr(owner, "use_fp4_indexer"):
                owner.use_fp4_indexer = False
            if not hasattr(owner, "index_bytes_per_token"):
                from hcu_sglang.mem_cache.dsa_index_cache_mode import (
                    index_k_cache_bytes_per_token,
                )

                owner.index_bytes_per_token = index_k_cache_bytes_per_token(
                    owner.index_k_cache_mode
                )
    result = original(
        kv_args,
        storage,
        draft_token_to_kv_pool,
        total_kv_layers,
        window_tails=window_tails,
        draft_kv_ring=draft_kv_ring,
        empty_draft_kv_ring=empty_draft_kv_ring,
    )
    if (
        abi is not None
        and owner.index_kpool == 1
        and not owner.use_scaled_index_k_cache
    ):
        kv_args.dsa_index_k_token_bytes = (owner.index_bytes_per_token, 0)
    for ids, ptrs in zip(kv_args.state_layer_ids, kv_args.state_data_ptrs, strict=True):
        if ids:
            _checked(ids, ptrs, "KV state")
    return result


def around_send_kvcache(
    original,
    manager,
    mooncake_session_id,
    prefill_kv_indices,
    dst_kv_ptrs,
    dst_kv_indices,
    executor,
    dst_layer_ids=None,
    dst_device_kv_indices=None,
    dst_kv_item_len=None,
    dst_attn_tp_size=None,
):
    if (
        dst_device_kv_indices is not None
        and manager.kv_args.mla_compression_ratios is None
        and manager.kv_args.num_draft_entries == 0
        and manager.kv_args.kv_layer_ids
        and dst_layer_ids
        and len(manager.kv_args.kv_layer_ids) < len(dst_layer_ids) == len(dst_kv_ptrs)
    ):
        from sglang.srt.runtime_context import get_spec, process_model_config

        if get_spec().speculative_algorithm is not None:
            main_layers = process_model_config().num_hidden_layers
            if max(manager.kv_args.kv_layer_ids) < main_layers <= max(dst_layer_ids):
                dst_device_kv_indices = None
    return original(
        manager,
        mooncake_session_id,
        prefill_kv_indices,
        dst_kv_ptrs,
        dst_kv_indices,
        executor,
        dst_layer_ids=dst_layer_ids,
        dst_device_kv_indices=dst_device_kv_indices,
        dst_kv_item_len=dst_kv_item_len,
        dst_attn_tp_size=dst_attn_tp_size,
    )


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from . import pp_nextn, storage_queues

    storage = "sglang.srt.mem_cache.static_kv_storage."
    utils = "sglang.srt.disaggregation.utils."
    HookRegistry.register(
        storage + "_static_owner_region", after_owner_region, HookType.AFTER
    )
    HookRegistry.register(
        storage + "_static_state_entries", after_static_entries, HookType.AFTER
    )
    HookRegistry.register(
        utils + "build_kv_layer_ids", build_kv_layer_ids, HookType.AROUND
    )
    HookRegistry.register(
        utils + "setup_state_kv_args", setup_state_kv_args, HookType.AROUND
    )
    HookRegistry.register(
        "sglang.srt.disaggregation.mooncake.conn.MooncakeKVManager.send_kvcache",
        around_send_kvcache,
        HookType.AROUND,
    )
    storage_queues.register_hooks()
    pp_nextn.register_hooks()


def _pairs(args, info, i):
    from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

    return build_transfer_entry_pairs(
        args.state_layer_ids[i],
        info.dst_state_layer_ids[i],
        len(args.state_data_ptrs[i]),
        len(info.dst_state_data_ptrs[i]),
    )


def _linear_shard(manager, info):
    src, dst = manager.state_tp_size, info.dst_attn_tp_size
    if min(src, dst) <= 0 or max(src, dst) % min(src, dst):
        raise ValueError("Incompatible GLM linear state TP sizes")
    rank = manager.kv_args.engine_rank % src
    peer = info.dst_tp_rank % dst
    return rank * dst // src == peer if src >= dst else peer * src // dst == rank


def validate_peer(original, manager, registration_info):
    from sglang.srt.disaggregation.base.conn import StateType

    args, info = manager.kv_args, registration_info
    if not getattr(args, "hcu_glm_dsa", False):
        return original(manager, info)
    try:
        for i, kind in enumerate(args.state_types):
            if kind not in (StateType.MAMBA, StateType.DSA, StateType.DSA_TAIL):
                continue
            if kind == StateType.MAMBA and not _linear_shard(manager, info):
                continue
            for a, b in _pairs(args, info, i):
                size, other = args.state_item_lens[i][a], info.dst_state_item_lens[i][b]
                if (
                    kind == StateType.MAMBA
                    and manager.state_tp_size != info.dst_attn_tp_size
                ):
                    x = args.state_dim_per_tensor[i][a]
                    y = info.dst_state_dim_per_tensor[i][b]
                    outer = args.state_slice_outer_counts[i]
                    rows = outer[a] if outer else 1
                    if (
                        x < 0
                        or y < 0
                        or rows <= 0
                        or (x and size % (rows * x))
                        or (y and other % (rows * y))
                        or x * manager.state_tp_size != y * info.dst_attn_tp_size
                        or size * y != other * x
                    ):
                        raise ValueError("Incompatible GLM linear state slice metadata")
                    if x or y:
                        continue
                if kind == StateType.DSA and (
                    not size or not other or info.requires_dcp_relayout
                ):
                    continue
                if size != other:
                    raise ValueError(
                        f"GLM {kind.value} strides differ: {size} vs {other}"
                    )
    except (AttributeError, IndexError, TypeError, ValueError, RuntimeError) as exc:
        return False, f"Incompatible GLM state layout or missing slice metadata: {exc}"
    return original(manager, info)


def send_extra(
    original,
    manager,
    req,
    prefill_state_indices,
    executor,
    target_rank_registration_info=None,
):
    from copy import copy

    from sglang.srt.disaggregation.base.conn import StateType

    args, info = manager.kv_args, target_rank_registration_info
    if not getattr(args, "hcu_glm_dsa", False) or info is None:
        return original(manager, req, prefill_state_indices, executor, info)
    indices = list(prefill_state_indices)
    for i, kind in enumerate(args.state_types):
        if i >= len(indices) or indices[i] is None:
            continue
        if not args.state_data_ptrs[i]:
            indices[i] = None
            continue
        if kind == StateType.MAMBA:
            if not _linear_shard(manager, info):
                indices[i] = None
            continue
        if kind not in (StateType.DSA, StateType.DSA_TAIL):
            continue
        if (
            getattr(manager, "_hcu_glm_cp_state", False)
            and manager.attn_cp_rank != 0
            and not manager._hcu_glm_layer_split
        ):
            indices[i] = None
        elif kind == StateType.DSA_TAIL:
            pairs = _pairs(args, info, i)
            info = copy(info)
            for name in (
                "dst_state_data_ptrs",
                "dst_state_item_lens",
                "dst_state_layer_ids",
            ):
                components = list(getattr(info, name))
                components[i] = [components[i][j] for _, j in pairs]
                setattr(info, name, components)
    return original(manager, req, indices, executor, info)
