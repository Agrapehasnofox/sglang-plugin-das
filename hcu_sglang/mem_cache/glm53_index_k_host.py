# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from fractions import Fraction

from msgspec.structs import replace


def _dsa_pool(pool):
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, HybridLinearKVPool

    if isinstance(pool, HybridLinearKVPool):
        pool = pool.full_kv_pool
    return pool if isinstance(pool, DSATokenToKVPool) else None


def around_prepare_host_pool_config(original, *, root, packed_draft_device_pools=(), **kwargs):
    pool = _dsa_pool(root)
    if pool is None or not pool.layer_shard_enabled:
        return original(root=root, packed_draft_device_pools=packed_draft_device_pools, **kwargs)

    drafts = packed_draft_device_pools
    remote_drafts = ()
    if len(drafts) == 1:
        draft = _dsa_pool(drafts[0])
        if (
            draft is not None
            and draft.layer_shard_enabled
            and not draft._is_layer_owned(draft.start_layer)
        ):
            remote_drafts = (draft,)
            drafts = ()
    config = original(root=root, packed_draft_device_pools=drafts, **kwargs)
    return replace(
        config,
        packed_draft_device_pools=remote_drafts or config.packed_draft_device_pools,
        sidecars=tuple(c for c in config.sidecars if c.buffer_info.buffers),
    )


def around_mla_host_init(
    original,
    host,
    buffer_info,
    host_to_device_ratio,
    host_size,
    page_size,
    layout,
    *args,
    **kwargs,
):
    if kwargs.get("layer_shard_enabled") and layout in (
        "layer_first",
        "page_first",
        "page_first_direct",
    ):
        owned = len(buffer_info.layer_indices)
        if owned:
            drafts = kwargs.get("draft_buffer_infos", ())
            owned_drafts = tuple(info for info in drafts if info.layer_indices)
            if host_size > 0 and kwargs.get("host_token_capacity") is None:
                from sglang.srt.mem_cache.pool_host.base import sync_fixed_hicache_size

                reserved = kwargs["target_layer_num"] + len(drafts)
                width = kwargs.get("override_kv_cache_dim") or (
                    buffer_info.kv_lora_rank + buffer_info.qk_rope_head_dim
                )
                token_bytes = reserved * width * buffer_info.dtype.itemsize
                tokens = Fraction(str(host_size)) * 1_000_000_000 // token_bytes
                tokens = sync_fixed_hicache_size(tokens, host_size)
                page = page_size // kwargs.get("dcp_size", 1)
                kwargs["host_token_capacity"] = (tokens // page + 1) * page
            kwargs.update(
                target_layer_num=owned, draft_buffer_infos=owned_drafts, layer_shard_enabled=False
            )
    return original(
        host, buffer_info, host_to_device_ratio, host_size, page_size, layout, *args, **kwargs
    )


def around_mla_transfer_views(original, host, *args, **kwargs):
    if host.layout != "page_first_direct":
        return original(host, *args, **kwargs)
    pages = host.kv_buffer
    host.kv_buffer = pages.transpose(0, 1)
    try:
        return original(host, *args, **kwargs)
    finally:
        host.kv_buffer = pages


def around_build_sidecar_host_pool(original, *, config, root, root_host_pool):
    from sglang.srt.mem_cache.device_pool_info import IndexKeyLayout

    pool = _dsa_pool(root)
    info = config.buffer_info
    rows = info.key_layout is IndexKeyLayout.KEY_ROWS
    if pool is None or not (pool.layer_shard_enabled or rows):
        return original(config=config, root=root, root_host_pool=root_host_pool)

    from sglang.srt.layers.dcp.layout import dsa_shards_index_k
    from sglang.srt.mem_cache.pool_host.common import get_allocator_type
    from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost

    if not rows and info.kernel_page_bytes != info.page_bytes:
        info = replace(info, kernel_page_size=info.page_size // info.compress_ratio)
    sharded = dsa_shards_index_k()
    pages_per_key = 1 if sharded else root_host_pool.dcp_size
    host = DSAIndexerPoolHost(
        info,
        layer_mapping=config.device_to_host_layer,
        target_device_layer_num=pool.layer_num,
        num_host_pages=root_host_pool.page_num * pages_per_key,
        transfer_page_size=root_host_pool.page_size,
        layout=root_host_pool.layout,
        buffer_device=pool.device,
        dtype=pool.store_dtype,
        dcp_size=root_host_pool.dcp_size if sharded else 1,
        dcp_rank=root_host_pool.dcp_rank if sharded else 0,
        storage_pages_per_key=pages_per_key,
        allocator_type=get_allocator_type(),
    )
    if rows:
        host.packed_device_index_buffers = list(info.page_views())
    host.start_layer, host.end_layer = pool.start_layer, pool.end_layer
    return host


def before_attach_storage(controller, *args, **kwargs):
    pool = _dsa_pool(controller.mem_pool_host.anchor_entry.device_pool)
    if pool is not None and pool.layer_shard_enabled:
        raise NotImplementedError("DSA LayerSplit only supports HiCache L1/L2")


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.mem_cache.hybrid_cache.host_pool_config.prepare_host_pool_config",
        around_prepare_host_pool_config,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.pool_host.mla.MLATokenToKVPoolHost.__init__",
        around_mla_host_init,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.pool_host.mla.MLATokenToKVPoolHost._initialize_transfer_views",
        around_mla_transfer_views,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler._build_sidecar_host_pool",
        around_build_sidecar_host_pool,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller.HybridCacheController.attach_storage_backend",
        before_attach_storage,
        HookType.BEFORE,
    )
