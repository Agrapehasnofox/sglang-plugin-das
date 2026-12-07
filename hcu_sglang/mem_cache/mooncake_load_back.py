import logging

logger = logging.getLogger(__name__)


def _all_ranks(cache, success):
    import torch

    flag = torch.tensor(int(success), dtype=torch.int)
    cache._all_reduce_attn_groups(flag, torch.distributed.ReduceOp.MIN)
    return bool(flag.item())


def _still_restorable(linker, transfers):
    expanded = linker.pool_group.resolve_transfers(
        transfers, allow_partial=True, allow_missing_kv=True
    )
    keys = []
    for transfer in expanded:
        component_keys, _ = linker.storage._get_hybrid_page_component_keys(
            list(transfer.keys), transfer
        )
        keys.extend(linker.storage._tag_keys(component_keys))
    if not keys:
        return False
    states = list(linker.storage._batch_exist(keys))
    return len(states) == len(keys) and all(state == 1 for state in states)


def around_load_back(original, self, req):
    from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
        MooncakeDirectLinker,
    )
    from sglang.srt.mem_cache.unified_cache.components import (
        ComponentType,
        ExternalLinkerLoadPhase,
        LinkerTransferPhase,
    )

    linker = self.cache_linker
    if not isinstance(linker, MooncakeDirectLinker):
        return original(self, req)

    hit = self.hit_markers.pop(req.rid, None)
    if hit is None:
        return 0, req.last_node

    cache = self.cache
    prefix_len = hit.device_hit_len + len(hit.tail_hashes) * cache.page_size
    transfers = []
    for component in self._components:
        transfer = None
        error = None
        try:
            transfer = component.build_external_linker_transfer(
                LinkerTransferPhase.LOAD, None, hit.tail_hashes
            )
        except Exception as exc:
            error = exc
        if transfer is not None:
            transfers.append((component, transfer))
        if not _all_ranks(cache, transfer is not None and error is None):
            self._update_load(
                ExternalLinkerLoadPhase.ABORT, req, transfers, prefix_len
            )
            if error is not None:
                logger.error("Mooncake load-back construction failed for %s: %s", req.rid, error)
            return 0, req.last_node

    spans = [transfer for _, transfer in transfers]
    queued = False
    try:
        if _still_restorable(linker, spans):
            queued = linker.load(req.rid, spans)
    except Exception:
        logger.exception("Mooncake load-back could not prepare request %s", req.rid)
    if not _all_ranks(cache, queued):
        if queued:
            linker.cancel_queued_load(req.rid)
        self._update_load(
            ExternalLinkerLoadPhase.ABORT, req, transfers, prefix_len
        )
        return 0, req.last_node
    self._update_load(ExternalLinkerLoadPhase.PREPARE, req, transfers, prefix_len)

    if self._skip_swa:
        if req.kv is None:
            from sglang.srt.managers.schedule_batch import ReqKvInfo

            req.kv = ReqKvInfo(kv_allocated_len=prefix_len)
        req.kv.set_evicted_seqlen(
            ComponentType.SWA,
            max(req.kv.get_evicted_seqlen(ComponentType.SWA), prefix_len),
        )
    if req.swa_branching_seqlen is not None and req.swa_branching_seqlen <= prefix_len:
        req.swa_branching_seqlen = None

    indices = transfers[0][1].device_indices
    self.private_load_indices[req.rid] = indices
    self.inflight_load_rids.append(req.rid)
    queue = getattr(linker, "_hcu_waiting_queue", None)
    if queue is not None:
        queue.claim(req.rid)
    return len(indices), req.last_node


def register_hooks():
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.mem_cache.unified_cache.unified_cache_linker.UnifiedCacheLinkerWrapper.load_back",
        around_load_back,
        HookType.AROUND,
    )
