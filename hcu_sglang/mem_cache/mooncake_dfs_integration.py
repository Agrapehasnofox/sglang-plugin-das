import logging
import os
import time

from hcu_sglang.mem_cache.mooncake_dfs_health import (
    DFS_HEALTH_CONFIG_KEY,
    MooncakeDfsHealthManager,
)

logger = logging.getLogger(__name__)


def around_warmup(original, store):
    if os.environ.get("MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR") != "distributed_storage_backend":
        return original(store)

    import torch
    from sglang.srt.runtime_context import get_server_args

    from hcu_sglang.mem_cache.mooncake_dfs_health import resolve_dfs_health_config

    config = getattr(store, "_hcu_storage_config", None)
    extra = getattr(config, "extra_config", None) or {}
    try:
        args = get_server_args()
    except ValueError:
        args = None
    distributed = torch.distributed.is_initialized() and any(
        getattr(config, field, 1) > 1 for field in ("tp_size", "attn_cp_size", "pp_size")
    )
    manager = MooncakeDfsHealthManager(
        store.store,
        resolve_dfs_health_config(extra.get(DFS_HEALTH_CONFIG_KEY), args),
        defer_policy_application=distributed,
    )
    store._hcu_dfs_health = manager
    try:
        result = original(store)
    except BaseException:
        manager.close()
        store._hcu_dfs_health = None
        raise
    manager.start()
    return result


def around_close(original, store):
    manager = getattr(store, "_hcu_dfs_health", None)
    if manager is not None:
        manager.close()
        store._hcu_dfs_health = None
    return original(store)


def observe_timeout(store, result, capability):
    manager = getattr(store, "_hcu_dfs_health", None)
    code = {"read": -1607, "write": -1606}[capability]
    if manager is not None and (
        result == code if isinstance(result, int) else result is not None and code in result
    ):
        try:
            manager.report_operation_timeout(capability, code)
        except Exception:
            logger.exception("Mooncake DFS timeout policy application failed")


def after_read(result, store, *args, **kwargs):
    observe_timeout(store, result, "read")
    return result


def after_write(result, store, *args, **kwargs):
    observe_timeout(store, result, "write")
    return result


def synchronize_policy(store, groups, reduce_attention=None):
    manager = getattr(store, "_hcu_dfs_health", None)
    if manager is None:
        return

    import torch

    target = torch.tensor(manager.local_policy(), dtype=torch.int, device="cpu")
    if reduce_attention is not None:
        reduce_attention(target, torch.distributed.ReduceOp.MIN)
    for group in groups:
        if group is not None and torch.distributed.get_world_size(group) > 1:
            torch.distributed.all_reduce(
                target, op=torch.distributed.ReduceOp.MIN, group=group
            )
    policy = tuple(bool(value) for value in target.tolist())
    previous, failures, retry_at = getattr(store, "_hcu_dfs_policy_retry", (None, 0, 0))
    now = time.monotonic()
    if previous == policy and now < retry_at:
        return
    try:
        manager.apply_effective_policy(*policy)
    except Exception:
        failures = failures + 1 if previous == policy else 1
        store._hcu_dfs_policy_retry = (
            policy,
            failures,
            now + min(2 ** min(failures - 1, 5), 30),
        )
        if not getattr(store, "_hcu_dfs_warning_at", None) or now >= store._hcu_dfs_warning_at:
            store._hcu_dfs_warning_at = now + 30
            logger.warning("Mooncake DFS policy update failed for %s", policy, exc_info=True)
    else:
        store._hcu_dfs_policy_retry = (None, 0, 0)


def before_cache_check(cache):
    if cache.linker is not None:
        store = getattr(cache.linker.cache_linker, "storage", None)
    else:
        store = getattr(getattr(cache, "cache_controller", None), "storage_backend", None)
    synchronize_policy(store, (cache.pp_group,), cache._all_reduce_attn_groups)


def before_decode_check(manager):
    controller = manager.cache_controller
    synchronize_policy(
        controller.storage_backend,
        (manager.tp_group, getattr(controller, "attn_cp_group", None), getattr(controller, "pp_group", None)),
    )


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from hcu_sglang.mem_cache.cpu_cache import _make_hook
    from hcu_sglang.mem_cache.cpu_cache_methods import MooncakeStore

    store_module = "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store"
    store = store_module + ".MooncakeStore"
    store_init = _make_hook(store_module, "MooncakeStore", MooncakeStore, "__init__", ())
    for target, fn, kind in (
        (store + ".__init__", store_init, HookType.AROUND),
        (store + ".warmup", around_warmup, HookType.AROUND),
        (store + ".close", around_close, HookType.AROUND),
        (store + "._get_batch_zero_copy_impl", after_read, HookType.AFTER),
        (store + "._put_batch_zero_copy_impl", after_write, HookType.AFTER),
        (
            "sglang.srt.mem_cache.unified_radix_cache.UnifiedRadixCache.check_hicache_events",
            before_cache_check,
            HookType.BEFORE,
        ),
        (
            "sglang.srt.disaggregation.decode_kvcache_offload_manager.DecodeKVCacheOffloadManager.check_offload_progress",
            before_decode_check,
            HookType.BEFORE,
        ),
    ):
        HookRegistry.register(target, fn, kind)
