# SPDX-License-Identifier: Apache-2.0

from contextlib import contextmanager
from functools import lru_cache
import inspect
import logging
from types import SimpleNamespace

import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.srt.eplb.expert_distribution import (
    _ExpertDistributionRecorderNoop,
    get_global_expert_distribution_recorder,
)
from sglang.srt.runtime_context import get_exec, get_parallel

from hcu_sglang.models.deepseek.current_v4.hcu_backend.compat import is_capturing


H, I, E, WORLD, TOPK = 5120, 2304, 48, 8, 6
FULL_ROWS, TAIL_ROWS, ALIGN = 4096, 16, 64
logger = logging.getLogger(__name__)
_arenas = {}
_tail_pools = {}


def _dispatcher(expert):
    inners = getattr(expert.dispatcher, "_inners", (expert.dispatcher,))
    if len(inners) == 1 and getattr(inners[0], "_dsv41_prefill_graphs", False):
        return inners[0]
    return None


@lru_cache(None)
def _supported_device(device):
    props = torch.cuda.get_device_properties(device)
    return props.gcnArchName.split(":")[0] == "gfx936" and props.multi_processor_count == 80


@triton.jit
def _compact_live_rows(MI, COUNT, BANDS: tl.constexpr, BLOCK: tl.constexpr):
    band = tl.arange(0, BLOCK)
    valid = tl.load(MI + band * 64, band < BANDS, -1) >= 0
    end = tl.max(tl.where(valid, band + 1, 0), 0)
    tl.store(COUNT, end * 64)


class _NormalArena:
    def __init__(self, device):
        self.cap = triton.cdiv(WORLD * FULL_ROWS * TOPK + E * (ALIGN - 1), ALIGN) * ALIGN
        self.a = torch.empty((self.cap, H), device=device, dtype=torch.int8)
        self.scale = torch.empty((self.cap, 1), device=device, dtype=torch.float32)
        self.down = torch.empty((self.cap, H), device=device, dtype=torch.bfloat16)
        self.mi = torch.full((self.cap,), -1, device=device, dtype=torch.int32)
        self.oi = torch.empty((WORLD * FULL_ROWS, TOPK), device=device, dtype=torch.int32)
        self.live = torch.empty((1,), device=device, dtype=torch.int32)
        self.q = self.a.view(-1)[: self.cap * I].view(self.cap, I)
        self.gate = self.down.view(-1)[: self.cap * 2 * I].view(self.cap, 2 * I)
        self.fixed = torch.empty((FULL_ROWS, H), device=device, dtype=torch.bfloat16)
        self.result = torch.empty_like(self.fixed)
        self.count = None
        self.pool = None
        self.recv_ids = self.recv_weights = None
        self.active = False
        self.event = torch.cuda.Event()
        self.stream = None
        self._compact()

    def _compact(self):
        bands = self.cap // ALIGN
        _compact_live_rows[(1,)](
            self.mi, self.live, bands, triton.next_power_of_2(bands), num_warps=1
        )

    def dispatch(self, normal, x, ids, weights, previous):
        from hcu_sglang.layers.moe.deepep_current import DeepEPConfig

        if not (
            isinstance(x, tuple)
            and x[0].shape == (FULL_ROWS, H)
            and x[0].dtype == torch.int8
            and x[1].dtype == torch.float32
            and ids.shape == (FULL_ROWS, TOPK)
            and ids.dtype == torch.int64
        ):
            raise RuntimeError("Unexpected Unified Prefill fixed dispatch input")
        buffer = normal._get_buffer()
        pr, pd, pe, mask, previous = buffer.get_dispatch_layout(
            ids, E * WORLD, previous_event=previous, async_finish=normal.async_finish,
            allocate_on_comm_stream=previous is not None,
        )
        recv, self.recv_ids, self.recv_weights, counts, handle, event = buffer.dispatch_scatter(
            x, self.a, self.oi, self.scale, self.mi,
            topk_idx=ids, topk_weights=weights,
            num_tokens_per_rank=pr, num_tokens_per_rdma_rank=pd,
            num_tokens_per_expert=pe, is_token_in_rank=mask,
            expert_alignment=ALIGN, config=DeepEPConfig.get_instance().normal_dispatch_config,
            previous_event=previous, async_finish=normal.async_finish,
            allocate_on_comm_stream=previous is not None and normal.async_finish,
            num_worst_tokens=WORLD * FULL_ROWS,
        )
        if counts is not None and not (isinstance(counts, list) and not counts):
            raise RuntimeError("Fixed-capacity dispatch returned host expert counts")
        normal.handle = handle
        return recv, self.recv_ids, self.recv_weights, counts, event

    def experts(self, expert):
        from deepgemm import m_grouped_w4a8_gemm_nt_contiguous_hipc as gemm
        from lightop import fuse_silu_mul_clamp_quant

        gemm(
            (self.a, self.scale), (expert.w13_weight, expert.w13_weight_scale),
            self.gate, self.mi, config={"MODE": 1002},
        )
        self._compact()
        fuse_silu_mul_clamp_quant(
            self.gate, 10.0, output=self.q, scales=self.scale, num_local_tokens_tensor=self.live,
        )
        gemm(
            (self.q, self.scale), (expert.w2_weight, expert.w2_weight_scale),
            self.down, self.mi, config={"MODE": 1002},
        )
        return self.down

    def combine(self, normal, x, previous):
        from hcu_sglang.layers.moe.deepep_current import DeepEPConfig

        if x.data_ptr() != self.down.data_ptr() or x.shape != self.down.shape:
            raise RuntimeError("Fixed-capacity combine received an unexpected workspace")
        result, _, event = normal._get_buffer().combine_gather(
            x, normal.handle, self.oi, self.recv_ids, self.recv_weights,
            config=DeepEPConfig.get_instance().normal_combine_config,
            previous_event=previous, async_finish=normal.async_finish,
            allocate_on_comm_stream=previous is not None,
        )
        return result, event


def reserve_for_model(model):
    from hcu_sglang.layers.moe.deepep_current import Buffer, Config, DeepEPConfig

    if getattr(model.config, "model_type", None) != "deepseek_v41":
        return
    for module in model.modules():
        if getattr(module, "is_nextn", True) or not hasattr(module, "experts"):
            continue
        expert = module.experts
        if _dispatcher(expert) is None or not getattr(expert, "_hcu_slimquant_w4a8_contiguous_hipc", False):
            continue
        device = expert.w13_weight.device
        if not _supported_device(device.index):
            return
        cfg = DeepEPConfig.get_instance().normal_combine_config or Buffer.get_combine_config(WORLD)
        required = Config(24, 4, 512, 6, 128).get_nvl_buffer_size_hint(H * 2, WORLD)
        if cfg.get_nvl_buffer_size_hint(H * 2, WORLD) < required:
            raise RuntimeError("Unified Prefill M4096 requires the DAS enlarged DeepEP NVL buffer")
        if device.index not in _arenas:
            from deepgemm import (
                m_grouped_w4a8_gemm_nt_contiguous_hipc,
                m_grouped_w4a8_gemm_nt_masked_hipc,
            )

            if not all("config" in inspect.signature(op).parameters for op in (
                m_grouped_w4a8_gemm_nt_contiguous_hipc, m_grouped_w4a8_gemm_nt_masked_hipc,
            )):
                raise RuntimeError("Unified Prefill requires configurable DeepGEMM HIPC kernels")
            _arenas[device.index] = _NormalArena(device)
            logger.info("DSV41 Unified Prefill reserved Normal Graph arena before KV planning")
        return


@contextmanager
def _borrow_workspace(x, rows, width, dtype):
    arena = _arenas.get(x.device.index) if x.is_cuda else None
    if (
        arena is None
        or arena.active
        or x.ndim not in (2, 3)
        or x.shape[-1] != width
        or x.dtype != dtype
        or not x.is_contiguous()
        or x.requires_grad
        or arena.down.device != x.device
        or not 0 < rows <= arena.down.shape[0]
        or x.untyped_storage().data_ptr() in (
            arena.a.untyped_storage().data_ptr(),
            arena.down.untyped_storage().data_ptr(),
        )
        or is_capturing()
        or torch.cuda.is_current_stream_capturing()
    ):
        yield None
        return
    stream = torch.cuda.current_stream(x.device)
    if arena.stream is not None and arena.stream != stream.cuda_stream:
        stream.wait_event(arena.event)
    arena.active = True
    try:
        yield arena
    finally:
        try:
            stream = torch.cuda.current_stream(x.device)
            arena.event.record(stream)
            arena.stream = stream.cuda_stream
        finally:
            arena.active = False


@contextmanager
def reusable_contiguous_workspace(x, scales, rows, gate_width, down_width):
    if (
        not x.is_cuda
        or x.ndim != 2
        or (gate_width, down_width) != (2 * I, H)
        or (arena := _arenas.get(x.device.index)) is None
        or scales.untyped_storage().data_ptr() == arena.scale.untyped_storage().data_ptr()
    ):
        yield None
        return
    with _borrow_workspace(x, rows, H, torch.int8) as workspace:
        if workspace is None:
            yield None
        else:
            yield workspace.a[:rows], workspace.scale[:rows], workspace.gate[:rows], workspace.down[:rows]


@contextmanager
def reusable_masked_gate_workspace(layer, x):
    if (
        x.ndim != 3
        or x.shape[0] != E
        or getattr(layer, "_dsv41_tail_graph", False)
        or tuple(layer.w13_weight_scale.shape) != (E, 2 * I, 1)
        or tuple(layer.w2_weight_scale.shape) != (E, H, 1)
    ):
        yield None
        return
    rows = x.shape[0] * x.shape[1]
    with _borrow_workspace(x, rows, H, torch.int8) as workspace:
        yield None if workspace is None else workspace.gate[:rows].view(*x.shape[:2], 2 * I)


@contextmanager
def reusable_cp_workspace(x, cp_size):
    if not x.is_cuda or x.ndim != 2 or x.shape[1] not in (H, 3 * H) or cp_size != WORLD:
        yield None
        return
    from sglang.srt.distributed.device_communicators.pynccl_allocator import is_symmetric_memory_enabled
    from sglang.srt.layers.dp_attention import is_allocation_symmetric
    from sglang.srt.layers.moe import is_tbo_enabled

    parallel = get_parallel()
    if (
        is_tbo_enabled()
        or (is_allocation_symmetric() and is_symmetric_memory_enabled())
        or parallel.attn_cp_size != WORLD
        or parallel.moe_ep_size != WORLD
        or parallel.tp_group.ranks != parallel.attn_cp_group.ranks
        or parallel.tp_group.ranks != parallel.moe_ep_group.ranks
    ):
        yield None
        return
    rows, width = x.shape[0] * cp_size, x.shape[1]
    capacity = rows * (width // H)
    with _borrow_workspace(x, capacity, width, torch.bfloat16) as workspace:
        yield None if workspace is None else workspace.down[:capacity].view(rows, width)


def _warmup_capture(run, pool, result=None):
    run()
    reference = run().clone()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool):
        value = run()
        if result is None:
            result = value
        else:
            result.copy_(value)
        del value
    graph.replay()
    matches = torch.tensor(int(torch.equal(result, reference)), dtype=torch.int32, device="cpu")
    dist.all_reduce(matches, op=dist.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
    if not matches.item():
        raise RuntimeError("DSV41 Unified Prefill Graph does not match eager output")
    return graph, result


def _static_batch(forward_batch, count):
    return SimpleNamespace(
        forward_mode=forward_batch.forward_mode,
        moe_num_token_non_padded=lambda: count,
        contains_image_inputs=lambda: False,
        hcu_moe_valid_token_mask=None,
    )


@contextmanager
def _normal_context(module, normal, arena):
    if arena.active:
        raise RuntimeError("Concurrent use of the DSV41 Normal Graph arena")
    arena.active = True
    module._dsv41_graph_active = True
    normal._dsv41_fixed_graph = module.experts._dsv41_fixed_graph = arena
    try:
        buffer = normal._get_buffer()
        if buffer.runtime.get_num_rdma_ranks() != 1:
            raise RuntimeError("DSV41 fixed Normal Graph requires intranode EP8")
        yield buffer
    finally:
        normal._dsv41_fixed_graph = module.experts._dsv41_fixed_graph = None
        arena.recv_ids = arena.recv_weights = None
        module._dsv41_graph_active = arena.active = False


def _normal_forward(module, x, batch, count, dispatcher, arena):
    expert = module.experts
    normal = dispatcher._normal_dispatcher
    if (
        dispatcher._get_impl() is not normal
        or not getattr(expert, "_hcu_slimquant_w4a8_contiguous_hipc", False)
        or expert.moe_runner_config.swiglu_limit != 10.0
        or expert.w4a8_padded_intermediate_size != I
        or tuple(expert.w13_weight_scale.shape) != (E, 2 * I, 1)
        or tuple(expert.w2_weight_scale.shape) != (E, H, 1)
        or not normal.quant_config.get("hcu_w4a8_int8_dispatch", False)
    ):
        return None
    graph = getattr(module, "_dsv41_normal_graph", None)
    stream = torch.cuda.current_stream(x.device)
    if arena.stream is not None and arena.stream != stream.cuda_stream:
        stream.wait_event(arena.event)
    if count is not None:
        if arena.count is None:
            arena.count = count.clone()
        else:
            arena.count.copy_(count)
    with _normal_context(module, normal, arena) as buffer:
        if getattr(buffer, "_hcu_fixed_dispatch_pending", False) and graph is None:
            buffer._hcu_fixed_dispatch_event.synchronize()
            buffer._hcu_fixed_dispatch_pending = False
        arena.fixed.copy_(x)
        if graph is None:
            if arena.pool is None:
                arena.pool = torch.cuda.graph_pool_handle()
            static_batch = _static_batch(batch, arena.count if count is not None else None)
            graph, _ = _warmup_capture(
                lambda: module.forward_deepep(arena.fixed, static_batch),
                arena.pool, arena.result,
            )
            module._dsv41_normal_graph = graph
            module._dsv41_normal_count_dtype = None if count is None else count.dtype
            logger.info("DSV41 Normal Graph captured layer=%d M=%d", module.layer_id, FULL_ROWS)
        else:
            if module._dsv41_normal_count_dtype != (None if count is None else count.dtype):
                raise RuntimeError("DSV41 Normal Graph live-count contract changed")
            graph.replay()
        arena.event.record(stream)
        arena.stream = stream.cuda_stream
        buffer._hcu_fixed_dispatch_event = arena.event
        buffer._hcu_fixed_dispatch_pending = True
    return arena.result


@contextmanager
def _tail_context(module, dispatcher):
    ll = dispatcher._low_latency_dispatcher
    module._dsv41_graph_active = module.experts._dsv41_tail_graph = True
    dispatcher._dsv41_tail_active = True
    capacity = ll.num_max_dispatch_tokens_per_rank
    try:
        ll.num_max_dispatch_tokens_per_rank = TAIL_ROWS
        ll._get_buffer()
        yield
    finally:
        ll.num_max_dispatch_tokens_per_rank = capacity
        dispatcher._dsv41_tail_active = False
        module._dsv41_graph_active = module.experts._dsv41_tail_graph = False


def _tail_forward(module, x, batch, count, dispatcher):
    from sglang.srt.model_executor.forward_context import get_attn_backend

    tail = getattr(get_attn_backend().forward_metadata, "late_layer_tail", None)
    meta = getattr(tail, "cp_metadata", None)
    ll = dispatcher._low_latency_dispatcher
    if (
        meta is None
        or max(meta.per_rank_actual_token) != TAIL_ROWS
        or ll.num_max_dispatch_tokens_per_rank != TAIL_ROWS
        or not getattr(module.experts, "_hcu_slimquant_w4a8_hipc", False)
        or not ll.quant_config.get("hcu_w4a8_int8_dispatch", False)
    ):
        return None

    entry = getattr(module, "_dsv41_tail_entry", None)
    if entry is False:
        return None
    if entry is None:
        mem = torch.tensor(torch.cuda.mem_get_info(x.device)[0], dtype=torch.int64, device="cpu")
        dist.all_reduce(mem, op=dist.ReduceOp.MIN, group=get_parallel().tp_group.cpu_group)
        if mem.item() < 256 << 20:
            module._dsv41_tail_entry = False
            return None
    if x.device not in _tail_pools:
        _tail_pools[x.device] = (torch.empty_like(x), torch.cuda.graph_pool_handle())
    fixed, pool = _tail_pools[x.device]
    fixed.copy_(x)
    with _tail_context(module, dispatcher):
        if entry is None:
            static_count = count.clone() if count is not None else None
            static_batch = _static_batch(batch, static_count)
            graph, result = _warmup_capture(
                lambda: module.forward_deepep(fixed, static_batch), pool,
            )
            entry = module._dsv41_tail_entry = (graph, result, static_count)
            logger.info("DSV41 Low Latency Graph captured layer=%d M=%d", module.layer_id, TAIL_ROWS)
        else:
            graph, _, static_count = entry
            if (count is None) != (static_count is None) or (
                count is not None and count.dtype != static_count.dtype
            ):
                raise RuntimeError("DSV41 Low Latency Graph live-count contract changed")
            if count is not None:
                static_count.copy_(count)
            graph.replay()
    return entry[1]


def maybe_forward(module, x, batch):
    if (
        getattr(module, "_dsv41_graph_active", False)
        or batch is None
        or batch.batch_size != 1
        or not batch.forward_mode.is_context_parallel_extend()
        or tuple(batch.extend_seq_lens_cpu) != (WORLD * FULL_ROWS,)
        or getattr(batch, "hcu_moe_valid_token_mask", None) is not None
        or module.is_hash
        or module.gate.e_score_correction_bias_vl is not None
        or getattr(module, "_shared_expert_input_quant_args", None) is not None
        or not x.is_cuda
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or is_capturing()
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    parallel = get_parallel()
    if (
        parallel.attn_cp_size != WORLD
        or parallel.moe_ep_size != WORLD
        or parallel.tp_group.ranks != parallel.attn_cp_group.ranks
        or parallel.tp_group.ranks != parallel.moe_ep_group.ranks
        or get_exec().moe.enable_eplb
        or not isinstance(get_global_expert_distribution_recorder(), _ExpertDistributionRecorderNoop)
    ):
        return None
    inner = _dispatcher(module.experts)
    arena = _arenas.get(x.device.index)
    if inner is None or arena is None:
        return None
    normal = 0 <= module.layer_id < 21 and x.shape == (FULL_ROWS, H)
    tail = 21 <= module.layer_id < 40 and x.shape == (TAIL_ROWS, H)
    if not (normal or tail):
        return None
    count = batch.moe_num_token_non_padded()
    if count is not None and (count.device != x.device or count.numel() != 1):
        raise RuntimeError("DSV41 Prefill Graph requires a device scalar live count")
    if normal:
        return _normal_forward(module, x, batch, count, inner, arena)
    return _tail_forward(module, x, batch, count, inner)
