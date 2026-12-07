import logging
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import RLock
from typing import NamedTuple

from hcu_sglang.mem_cache.mooncake_compat import supports_feature
from hcu_sglang.mem_cache.mooncake_dfs_integration import observe_timeout
from hcu_sglang.mem_cache.mooncake_load_back import _all_ranks

logger = logging.getLogger(__name__)


class PrefetchResult(NamedTuple):
    keys: tuple
    ready_at: float


class WaitingQueuePrefetch:
    def __init__(self, storage, max_requests, workers, metrics=None):
        self.storage = storage
        self.store = storage.store
        self.metrics = metrics
        self.max_requests = max_requests
        self.executor = ThreadPoolExecutor(max_workers=min(workers, max_requests))
        self.jobs = {}
        self.claimed = set()
        self.refs = Counter()
        self.lock = RLock()

    def acquire(self, keys, *, with_sources=False):
        keys = tuple(dict.fromkeys(keys))
        with self.lock:
            new = [key for key in keys if key not in self.refs]
            cached = [key for key in keys if key in self.refs]
            if cached and list(self.store.batch_get_session_refresh(cached)) != [0] * len(cached):
                raise RuntimeError("Mooncake session refresh failed")
            if not new:
                self.refs.update(keys)
                return keys, []
            try:
                if with_sources:
                    results, sources = self.store.batch_get_session_start_with_sources(new)
                    sources = list(sources)
                else:
                    results = self.store.batch_get_session_start(new)
                    sources = ()
                results = list(results)
                if results != [0] * len(new):
                    raise RuntimeError(f"Mooncake session start failed with {results!r}")
            except BaseException:
                self.store.batch_get_session_end(new)
                raise
            self.refs.update(keys)
            dfs_keys = [
                key for index, key in enumerate(new)
                if index >= len(sources) or str(sources[index]).lower() in ("dfs", "unknown")
            ]
            return keys, dfs_keys

    def release(self, keys):
        with self.lock:
            ended = []
            for key in keys:
                self.refs[key] -= 1
                if self.refs[key] == 0:
                    del self.refs[key]
                    ended.append(key)
            if ended:
                self.store.batch_get_session_end(ended)

    def _prefetch(self, keys, submitted):
        acquired = ()
        retained = False
        status = "failed"
        try:
            acquired, dfs_keys = self.acquire(keys, with_sources=True)
            if not dfs_keys:
                status = "no_prefetch_needed"
                return PrefetchResult((), 0)
            results = list(self.store.batch_get_session_prefetch(dfs_keys))
            observe_timeout(self.storage, results, "read")
            retained = results == [0] * len(dfs_keys)
            if retained:
                status = "dfs_prefetched"
                return PrefetchResult(acquired, time.monotonic())
            return PrefetchResult((), 0)
        except Exception:
            logger.warning("Mooncake waiting-queue prefetch failed", exc_info=True)
            return PrefetchResult((), 0)
        finally:
            if not retained and acquired:
                self.release(acquired)
            if self.metrics is not None:
                self.metrics.result(status, time.monotonic() - submitted)

    def submit(self, rid, keys):
        if rid in self.jobs or len(self.jobs) >= self.max_requests or not keys:
            return False
        self.jobs[rid] = self.executor.submit(self._prefetch, keys, time.monotonic())
        if self.metrics is not None:
            self.metrics.event("submitted")
        return True

    def pending(self, rid):
        future = self.jobs.get(rid)
        return future is not None and not future.done()

    def claim(self, rid):
        future = self.jobs.get(rid)
        if future is None or not future.done() or future.exception() is not None:
            return
        result = future.result()
        if not result.keys or rid in self.claimed:
            return
        self.claimed.add(rid)
        if self.metrics is not None:
            self.metrics.claim(time.monotonic() - result.ready_at)

    def release_request(self, rid):
        future = self.jobs.pop(rid, None)
        claimed = rid in self.claimed
        self.claimed.discard(rid)
        if future is None:
            return
        if future.cancel():
            if self.metrics is not None:
                self.metrics.result("cancelled", 0)
            return

        def end_session(done):
            try:
                keys = done.result().keys
                if keys and not claimed and self.metrics is not None:
                    self.metrics.event("discarded_ready")
                self.release(keys)
            except Exception:
                logger.exception("Mooncake prefetched session cleanup failed for %s", rid)

        future.add_done_callback(end_session)

    def reset(self):
        for rid in tuple(self.jobs):
            self.release_request(rid)

    def close(self):
        self.reset()
        self.executor.shutdown(wait=True, cancel_futures=True)


def _reduce_groups(groups, tensor, op):
    import torch

    for group in groups:
        if group is not None and torch.distributed.get_world_size(group) > 1:
            torch.distributed.all_reduce(tensor, op=op, group=group)


def _attention_groups(cp, tp, fallback):
    import torch

    if not torch.distributed.is_initialized():
        return ()
    return tuple(dict.fromkeys(
        g for g in (cp, tp) if g is not None and torch.distributed.get_world_size(g) > 1
    )) or ((fallback,) if fallback is not None else ())


def initialize(linker, server_args, params):
    if not getattr(server_args, "_hcu_mooncake_enable_waiting_queue_dfs_prefetch", False):
        return

    import torch
    from sglang.srt.runtime_context import get_schedule

    maximum = server_args._hcu_mooncake_waiting_queue_dfs_prefetch_max_requests
    workers = server_args._hcu_mooncake_waiting_queue_dfs_prefetch_workers
    store = linker.storage.store
    capable = params.pp_size == 1 and get_schedule().schedule_policy == "fcfs"
    capable = capable and supports_feature(store, "dfs_prefetch")
    try:
        capable = capable and bool(store.dfs_prefetch_arena_available())
    except Exception:
        logger.warning("Mooncake prefetch arena inspection failed", exc_info=True)
        capable = False
    groups = _attention_groups(
        params.attn_cp_cache_group, params.attn_tp_cache_group, params.tp_cache_group
    )
    flag = torch.tensor(int(capable), dtype=torch.int)
    _reduce_groups(groups, flag, torch.distributed.ReduceOp.MIN)
    if flag.item():
        linker._hcu_waiting_queue = WaitingQueuePrefetch(
            linker.storage, maximum, workers, linker._hcu_l4_metrics
        )
    else:
        logger.warning("Mooncake waiting-queue prefetch disabled by rank capability or topology")


def _matching_keys(wrapper, scheduler, req):
    from sglang.srt.mem_cache.unified_cache.components import LinkerTransferPhase

    req.init_next_round_input(scheduler.tree_cache, cow_mamba=False)
    hit = wrapper.hit_markers.get(req.rid)
    if hit is None:
        return ()
    transfers = [
        component.build_external_linker_transfer(LinkerTransferPhase.LOOKUP, None, hit.tail_hashes)
        for component in wrapper._components
    ]
    if any(item is None for item in transfers):
        return ()
    linker = wrapper.cache_linker
    keys = []
    for transfer in linker.pool_group.resolve_transfers(transfers):
        components, _ = linker.storage._get_hybrid_page_component_keys(
            list(transfer.keys), transfer
        )
        keys.extend(linker.storage._tag_keys(components))
    return tuple(dict.fromkeys(keys))


def around_build_prefill(original, scheduler, prefill_delayer_single_pass, running_batch):
    from sglang.srt.disaggregation.utils import DisaggregationMode

    wrapper = getattr(scheduler.tree_cache, "linker", None)
    queue = getattr(getattr(wrapper, "cache_linker", None), "_hcu_waiting_queue", None)
    if queue is None or scheduler.disaggregation_mode == DisaggregationMode.DECODE:
        return original(scheduler, prefill_delayer_single_pass, running_batch)

    import torch

    snapshot = tuple(scheduler.waiting_queue)
    groups = _attention_groups(
        scheduler.attn_cp_cpu_group, scheduler.attn_tp_cpu_group,
        getattr(scheduler, "tp_cpu_group", None),
    )
    rank_rids = {torch.distributed.get_rank(): tuple(req.rid for req in snapshot)} if groups else {}
    for group in groups:
        gathered = [None] * torch.distributed.get_world_size(group)
        torch.distributed.all_gather_object(gathered, rank_rids, group=group)
        rank_rids = {rank: rids for rank_set in gathered for rank, rids in rank_set.items()}
    if rank_rids and len(set(rank_rids.values())) != 1:
        common = set.intersection(*(set(rids) for rids in rank_rids.values()))
        canonical = tuple(rid for rid in min(rank_rids.values()) if rid in common)
        snapshot_by_rid = {req.rid: req for req in snapshot}
        candidates = [snapshot_by_rid[rid] for rid in canonical]
    else:
        candidates = snapshot

    withheld = set()
    for req in candidates:
        rid = req.rid
        if rid not in queue.jobs and not getattr(req, "_hcu_l4_prefetch_attempted", False):
            req._hcu_l4_prefetch_attempted = True
            if queue.metrics is not None:
                queue.metrics.scheduler("enqueued")
            eligible = len(queue.jobs) < queue.max_requests
            accepted = False
            if _all_ranks(wrapper.cache, eligible):
                try:
                    keys = _matching_keys(wrapper, scheduler, req)
                except Exception:
                    logger.exception("Mooncake prefetch lookup failed for request %s", rid)
                    keys = ()
                if _all_ranks(wrapper.cache, bool(keys)):
                    submitted = queue.submit(rid, keys)
                    accepted = _all_ranks(wrapper.cache, submitted)
                    if not accepted:
                        queue.release_request(rid)
            if queue.metrics is not None:
                queue.metrics.scheduler("submitted" if accepted else "skipped")
        if not _all_ranks(wrapper.cache, not queue.pending(rid)):
            withheld.add(id(req))

    if not withheld:
        return original(scheduler, prefill_delayer_single_pass, running_batch)

    scheduler.waiting_queue = [req for req in snapshot if id(req) not in withheld]
    try:
        return original(scheduler, prefill_delayer_single_pass, running_batch)
    finally:
        remaining = {id(req) for req in scheduler.waiting_queue}
        original_ids = {id(req) for req in snapshot}
        scheduler.waiting_queue = [
            req for req in snapshot if id(req) in remaining or id(req) in withheld
        ] + [req for req in scheduler.waiting_queue if id(req) not in original_ids]


def before_release(wrapper, rid):
    queue = getattr(wrapper.cache_linker, "_hcu_waiting_queue", None)
    if queue is not None:
        queue.release_request(rid)


def around_finish(original, wrapper):
    rids = tuple(wrapper.inflight_load_rids)
    try:
        return original(wrapper)
    finally:
        for rid in rids:
            before_release(wrapper, rid)


def before_reset(linker):
    queue = getattr(linker, "_hcu_waiting_queue", None)
    if queue is not None:
        queue.reset()


def before_close(linker):
    queue = getattr(linker, "_hcu_waiting_queue", None)
    if queue is not None:
        queue.close()


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    wrapper = "sglang.srt.mem_cache.unified_cache.unified_cache_linker.UnifiedCacheLinkerWrapper"
    linker = "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker.MooncakeDirectLinker"
    for target, fn, kind in (
        ("sglang.srt.managers.scheduler.Scheduler._get_new_batch_prefill_raw",
         around_build_prefill, HookType.AROUND),
        (wrapper + ".release_request", before_release, HookType.BEFORE),
        (wrapper + ".finish_loads", around_finish, HookType.AROUND),
        (linker + ".reset", before_reset, HookType.BEFORE),
        (linker + ".close", before_close, HookType.BEFORE),
    ):
        HookRegistry.register(target, fn, kind)
