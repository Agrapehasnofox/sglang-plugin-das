import math
import socket

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ...tp2_gemma_quant.hip import HipRuntime
from ...tp2_gemma_quant.runtime import AllReduceGemmaRMSNormPerTokenQuant
from ...tp2_gemma_quant.shared import _add_ftz, _peer_timeout


HIDDEN = 2048
RESIDUAL_WIDTH = 4 * HIDDEN
MAX_CTAS = 1024
DEFAULT_CTAS = 128
DEFAULT_WAVES = 8



@gluon.jit
def _parallel_gate_halves(products, WAVES: gl.constexpr):
    # Each group is an independent (HC branch, HIP source wave) dot product.
    # Four columns of 512 from a branch's source wave give 32 values/lane.
    group_lanes: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [WAVES, 1], [1, 0])
    lanes = gl.arange(0, 64, layout=gl.SliceLayout(0, group_lanes))
    vectors = gl.permute(gl.reshape(products, (16, 4, 64, 8)), (0, 2, 1, 3))
    even, odd = gl.split(gl.reshape(vectors, (16, 64, 16, 2)))
    pairs = even + odd
    pair_layout: gl.constexpr = pairs.type.layout
    accum = gl.full((16, 64, 1), 0.0, gl.float32, pair_layout)
    for i in gl.static_range(16):
        index = gl.full((16, 64, 1), i, gl.int32, pair_layout)
        accum += gl.gather(pairs, index, axis=2)

    sums = gl.convert_layout(gl.reshape(accum, (16, 64)), group_lanes)
    for stage in gl.static_range(5):
        address = (lanes ^ (16 >> stage)) * 4
        shuffled = gl.inline_asm_elementwise(
            "ds_bpermute_b32 $0, $1, $2\n\ts_waitcnt lgkmcnt(0)",
            "=&v,v,v",
            [address[None, :], sums],
            gl.float32,
            is_pure=True,
            pack=1,
        )
        sums += shuffled

    # Use lane 0 and 32, matching the HIP wave32 subgroups exactly.
    lo_index = gl.full((16, 1), 0, gl.int32, group_lanes)
    hi_index = gl.full((16, 1), 32, gl.int32, group_lanes)
    return (
        gl.reshape(gl.gather(sums, lo_index, axis=1), (4, 4)),
        gl.reshape(gl.gather(sums, hi_index, axis=1), (4, 4)),
    )


@gluon.jit
def _ready_and_ack(dst, src, ack, generation, thread, POLL_LIMIT: gl.constexpr):
    status, saved_exec, counter = gl.inline_asm_elementwise(
        f"""
        v_mov_b32 $0, 0
        v_cmp_eq_u32_e32 vcc, 0, $6
        s_and_saveexec_b64 $1, vcc
        s_cbranch_execz 4f
        s_waitcnt vmcnt(0) lgkmcnt(0)
        global_store_dword $3, $5, off
        s_mov_b32 $2, {POLL_LIMIT}
    1:
        global_load_dword $0, $4, off glc
        s_waitcnt vmcnt(0)
        buffer_wbinvl1_vol
        v_cmp_eq_u32_e32 vcc, $5, $0
        s_cbranch_vccnz 2f
        s_sub_u32 $2, $2, 1
        s_cmp_lg_u32 $2, 0
        s_cbranch_scc1 1b
        v_mov_b32 $0, 1
        s_branch 4f
    2:
        global_store_dword $7, $5, off
        v_mov_b32 $0, 0
    4:
        s_mov_b64 exec, $1
        """,
        "=&v,=&s,=&s,v,v,v,v,v,~{vcc},~{scc},~{memory}",
        [dst, src, generation, thread, ack],
        (gl.uint32, gl.uint64, gl.uint32),
        is_pure=False,
        pack=1,
    )
    return status


@gluon.jit
def _wait_ack(src, generation, thread, ready_status, WAVES: gl.constexpr, POLL_LIMIT: gl.constexpr):
    status, saved_exec, counter = gl.inline_asm_elementwise(
        f"""
        v_mov_b32 $0, $6
        v_cmp_eq_u32_e32 vcc, 0, $5
        s_and_saveexec_b64 $1, vcc
        s_cbranch_execz 4f
        v_cmp_ne_u32_e32 vcc, 0, $6
        s_cbranch_vccnz 4f
        s_waitcnt vmcnt(0) lgkmcnt(0)
        s_mov_b32 $2, {POLL_LIMIT}
    1:
        global_load_dword $0, $3, off glc
        s_waitcnt vmcnt(0)
        buffer_wbinvl1_vol
        v_cmp_eq_u32_e32 vcc, $4, $0
        s_cbranch_vccnz 2f
        s_sub_u32 $2, $2, 1
        s_cmp_lg_u32 $2, 0
        s_cbranch_scc1 1b
        v_mov_b32 $0, 2
        s_branch 4f
    2:
        v_mov_b32 $0, 0
    4:
        s_mov_b64 exec, $1
        """,
        "=&v,=&s,=&s,v,v,v,v,~{vcc},~{scc},~{memory}",
        [src, generation, thread, ready_status],
        (gl.uint32, gl.uint64, gl.uint32),
        is_pure=False,
        pack=1,
    )
    matrix = gl.reshape(status, (WAVES, 64))
    lane_zero = gl.full((WAVES, 1), 0, gl.int32, matrix.type.layout)
    first = gl.reshape(gl.gather(matrix, lane_zero, axis=1), (WAVES,))
    only = gl.gather(first, gl.full((1,), 0, gl.int32, first.type.layout), axis=0)
    return gl.sum(only, axis=0)


@gluon.jit
def _local_gate(row, normed_residual_ptr, inject_weight_ptr, WAVES: gl.constexpr):
    HIDDEN: gl.constexpr = 2048
    RESIDUAL_WIDTH: gl.constexpr = 8192
    group_data: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [WAVES, 1], [1, 0])
    branch_data: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [4, WAVES // 4], [1, 0])
    gate_reduce: gl.constexpr = gl.BlockedLayout([1, 4], [1, 64], [4, WAVES // 4], [1, 0])
    group = gl.arange(0, 16, layout=gl.SliceLayout(1, group_data))
    group_columns = gl.arange(0, HIDDEN, layout=gl.SliceLayout(0, group_data))
    base = row * RESIDUAL_WIDTH

    offset = (group % 4)[:, None] * 512
    offset = offset + (group_columns // 512)[None, :] * HIDDEN + (group_columns % 512)[None, :]
    normed = gl.load(normed_residual_ptr + base + offset).to(gl.float32)
    weight_offset = (group // 4)[:, None] * RESIDUAL_WIDTH + offset
    weights = gl.load(inject_weight_ptr + weight_offset).to(gl.float32)
    lo, hi = _parallel_gate_halves(normed * weights, WAVES)
    lo = gl.convert_layout(lo, gate_reduce)
    hi = gl.convert_layout(hi, gate_reduce)

    # A wider CTA may compute more groups concurrently, but their FP32
    # combination must preserve the stock source-wave and lower/upper order.
    total = gl.full((4, 1), 0.0, gl.float32, gate_reduce)
    for source_wave in gl.static_range(4):
        idx = gl.full((4, 1), source_wave, gl.int32, gate_reduce)
        total = (total + gl.gather(lo, idx, axis=1)) + gl.gather(hi, idx, axis=1)
    gate_dot = gl.reshape(total, (4,))
    gate = gl.div_rn(2.0, 1.0 + gl.extra.libdevice.exp(-0.25 * gate_dot))
    gate = gl.convert_layout(gate, gl.SliceLayout(1, branch_data))

    return gate


@gluon.jit
def _combine_row(
    row,
    local,
    remote,
    residual_ptr,
    gate,
    norm_weight_ptr,
    out_ptr,
    norm_out_ptr,
    epsilon,
    columns,
    WAVES: gl.constexpr,
):
    HIDDEN: gl.constexpr = 2048
    branch_data: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [4, WAVES // 4], [1, 0])
    base = row * 8192
    peer = gl.load(remote + row * HIDDEN + columns)
    reduced = _add_ftz(local.to(gl.float32), peer.to(gl.float32)).to(gl.bfloat16)
    ar = gl.convert_layout(reduced, gl.SliceLayout(0, branch_data)).to(gl.float32)
    branch = gl.arange(0, 4, layout=gl.SliceLayout(1, branch_data))
    column = gl.arange(0, HIDDEN, layout=gl.SliceLayout(0, branch_data))
    offsets = branch[:, None] * HIDDEN + column[None, :]
    row_offsets = base + offsets
    residual = gl.load(residual_ptr + row_offsets).to(gl.float32)
    updated = gl.fma(gate[:, None], ar[None, :], residual).to(gl.bfloat16)
    gl.store(out_ptr + row_offsets, updated)

    norm_input = updated.to(gl.float32)
    square_sum = gl.sum(norm_input * norm_input, 1)
    rstd = gl.rsqrt(square_sum * (1.0 / HIDDEN) + epsilon)
    norm_weight = gl.load(norm_weight_ptr + offsets).to(gl.float32)
    normalized = (norm_input * rstd[:, None]) * (1.0 + norm_weight)
    gl.store(norm_out_ptr + row_offsets, normalized.to(gl.bfloat16))


@gluon.jit(do_not_specialize=["rows", "epsilon"])
def _allreduce_hc_parallel_gates_gfx936(
    input_ptr,
    residual_ptr,
    normed_residual_ptr,
    inject_weight_ptr,
    norm_weight_ptr,
    out_ptr,
    norm_out_ptr,
    failed_ptr,
    stage_self,
    stage_peer,
    signal_self,
    signal_peer,
    rows,
    epsilon,
    SLOT_ELEMENTS: gl.constexpr,
    EPOCH_WIDTH: gl.constexpr,
    WAVES: gl.constexpr,
    SINGLE: gl.constexpr,
):
    HIDDEN: gl.constexpr = 2048
    data_layout: gl.constexpr = gl.BlockedLayout([8], [64], [WAVES], [0])
    pack_layout: gl.constexpr = gl.BlockedLayout([1], [64], [WAVES], [0])
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    columns = gl.arange(0, HIDDEN, layout=data_layout)

    start_self = gl.cast(signal_self, gl.pointer_type(gl.uint32))
    start_peer = gl.cast(signal_peer, gl.pointer_type(gl.uint32))
    own_epoch = start_self + 2 * EPOCH_WIDTH + pid
    generation = gl.load(own_epoch, volatile=True) + 1
    slot = generation & 1
    staging = gl.multiple_of(
        gl.cast(stage_self, gl.pointer_type(gl.bfloat16)) + slot * SLOT_ELEMENTS, 16
    )
    remote = gl.multiple_of(
        gl.cast(stage_peer, gl.pointer_type(gl.bfloat16)) + slot * SLOT_ELEMENTS, 16
    )

    index = pid * HIDDEN + columns
    local = gl.load(input_ptr + index)
    gl.store(staging + index, local)
    if not SINGLE:
        for row in range(pid + grid, rows, grid):
            index = row * HIDDEN + columns
            gl.store(staging + index, gl.load(input_ptr + index))

    if grid < EPOCH_WIDTH:
        inactive = grid + pid + gl.arange(0, EPOCH_WIDTH, layout=pack_layout) * grid
        mask = inactive < EPOCH_WIDTH
        gl.store(start_self + 2 * EPOCH_WIDTH + inactive, generation, mask)
        inactive_idx = 2 * inactive + slot
        gl.store(start_self + inactive_idx, generation, mask)
        gl.store(start_self + 3 * EPOCH_WIDTH + inactive_idx, generation, mask)
    threads = gl.arange(0, 64 * WAVES, layout=pack_layout)
    gl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0) lgkmcnt(0)\n\tbuffer_wbinvl1_vol\n\tv_mov_b32 $0, $1",
        "=v,v,~{memory}",
        [threads],
        gl.int32,
        is_pure=False,
        pack=1,
    )
    gl.barrier()
    POLL_LIMIT: gl.constexpr = 1 << 20
    signal_idx = 2 * pid + slot
    ack_idx = 3 * EPOCH_WIDTH + signal_idx
    ready_status = _ready_and_ack(
        start_peer + signal_idx, start_self + signal_idx, start_peer + ack_idx,
        generation, threads, POLL_LIMIT,
    )
    gate = _local_gate(pid, normed_residual_ptr, inject_weight_ptr, WAVES)
    failed = _wait_ack(
        start_self + ack_idx, generation, threads, ready_status, WAVES, POLL_LIMIT,
    )
    if failed == 0:
        gl.barrier()
        gl.store(own_epoch, generation)
        _combine_row(
            pid, local, remote, residual_ptr, gate,
            norm_weight_ptr, out_ptr, norm_out_ptr, epsilon, columns, WAVES,
        )
        if not SINGLE:
            for row in range(pid + grid, rows, grid):
                value = gl.load(input_ptr + row * HIDDEN + columns)
                row_gate = _local_gate(row, normed_residual_ptr, inject_weight_ptr, WAVES)
                _combine_row(
                    row, value, remote, residual_ptr, row_gate,
                    norm_weight_ptr, out_ptr, norm_out_ptr, epsilon, columns, WAVES,
                )
    if failed != 0:
        _peer_timeout(failed_ptr, pid)


class Qwen4ArHc(AllReduceGemmaRMSNormPerTokenQuant):
    """TP2 gfx936 AllReduce, gated residual, and grouped Gemma RMSNorm."""

    def __init__(self, group, device, max_rows=4096, *, waves=DEFAULT_WAVES, max_ctas=DEFAULT_CTAS, exact_norm=False):
        if not 1 <= max_rows <= 8192:
            raise ValueError("max_rows must be in 1..8192")
        if waves not in (8, 16) or not 1 <= max_ctas <= MAX_CTAS:
            raise ValueError("unsupported gfx936 launch configuration")
        self.waves = waves
        self.max_ctas = max_ctas
        self._epoch_width = 1 << (max_ctas - 1).bit_length()
        if exact_norm:
            raise ValueError('wave-parallel prototype uses the fast grouped RMSNorm')
        super().__init__(group, device, max_rows, quant_dtype=torch.int8)

    def _export(self, device, weight_dtype, norm_input_dtype):
        self.device = torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Qwen4 AR + HC requires a HIP device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(self.device):
            props = torch.cuda.get_device_properties(self.device)
            if props.gcnArchName.split(":", 1)[0] != "gfx936":
                raise ValueError("Qwen4 AR + HC prototype requires gfx936")
            if torch.cuda.is_current_stream_capturing():
                raise ValueError("initialize HIP IPC before Graph capture")
            self._slot_elements = self.max_rows * HIDDEN
            self._hip = HipRuntime()
            signal_size = 5 * self._epoch_width * 4
            signal = self._hip.allocate(signal_size)
            self._local.append(signal)
            self._hip.check(self._hip.lib.hipMemset(signal, 0, signal_size), "hipMemset")
            self._local.append(self._hip.allocate(2 * self._slot_elements * 2))
            torch.cuda.synchronize(self.device)
            handles = tuple(self._hip.export(pointer) for pointer in self._local)
            config = (socket.gethostname(), "gfx936", "parallel_gates_ack_v1", self.max_rows, self.waves, self.max_ctas)
            return config, self._hip.pci_bus(self.device), handles

    def _open_and_warmup(self, peer_bus, handles):
        with torch.cuda.device(self.device):
            self._hip.check_peer_access(self.device, peer_bus)
            for handle in handles:
                self._mapped.append(self._hip.open(handle))
            self._ipc_buffers = (self._local[1], self._mapped[1], self._local[0], self._mapped[0])
            self._failures = torch.zeros(self._epoch_width, dtype=torch.int32, device=self.device)
            return self._prepare_kernels()

    def _kernel_args(self, x, residual, normed_residual, inject_weight, norm_weight, out, norm_out, eps):
        return (
            x, residual, normed_residual, inject_weight, norm_weight, out, norm_out, self._failures,
            *self._ipc_buffers, x.shape[0], float(eps), self._slot_elements, self._epoch_width, self.waves,
        )

    def _prepare_kernels(self):
        x = torch.empty((1, HIDDEN), dtype=torch.bfloat16, device=self.device)
        residual = torch.empty((1, RESIDUAL_WIDTH), dtype=torch.bfloat16, device=self.device)
        weight = torch.empty((4, RESIDUAL_WIDTH), dtype=torch.bfloat16, device=self.device)
        norm_weight = torch.empty(RESIDUAL_WIDTH, dtype=torch.bfloat16, device=self.device)
        args = self._kernel_args(x, residual, residual, weight, norm_weight, residual, residual, 1e-6)
        units = torch.cuda.get_device_properties(self.device).multi_processor_count
        limits = {}
        self.occupancy = {}
        for single in (True, False):
            binary = _allreduce_hc_parallel_gates_gfx936.warmup(
                *args, single, grid=(1,), num_warps=self.waves, enable_fp_fusion=False,
            )
            per_cu = self._hip.occupancy(binary, self.waves)
            resident = per_cu * units
            if resident == 0:
                raise RuntimeError("no resident CTAs for Qwen4 AR + HC")
            # Keep one eighth of the calculated capacity unused during the peer wait.
            safe_limit = max(1, resident * 7 // 8)
            limits[single] = min(safe_limit, self.max_ctas)
            stats = {
                'device': self.device.index,
                'path': 'single' if single else 'loop',
                'cus': units,
                'resident_per_cu': per_cu,
                'resident': resident,
                'safe_limit': safe_limit,
                'requested_limit': self.max_ctas,
                'local_launch_limit': limits[single],
                'epoch_width': self._epoch_width,
                'vgpr': getattr(binary, 'n_regs', None),
                'spills': getattr(binary, 'n_spills', None),
                'lds_bytes': binary.metadata.shared,
            }
            self.occupancy[single] = stats
        return limits

    def forward(
        self, x, residual, normed_residual, inject_weight, norm_weight,
        *, out=None, norm_out=None, eps=1e-6,
    ):
        if not self._ready:
            raise RuntimeError("Qwen4 AR + HC requires an open IPC session")
        rows = x.shape[0]
        if not 1 <= rows <= self.max_rows:
            raise ValueError("unsupported row count")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError('epsilon must be positive and finite')
        with torch.cuda.device(self.device):
            if out is None:
                out = torch.empty_like(residual)
            if norm_out is None:
                norm_out = torch.empty_like(residual)
            for tensor, shape in (
                (x, (rows, HIDDEN)),
                (residual, (rows, RESIDUAL_WIDTH)),
                (normed_residual, (rows, RESIDUAL_WIDTH)),
                (inject_weight, (4, RESIDUAL_WIDTH)),
                (norm_weight, (RESIDUAL_WIDTH,)),
                (out, (rows, RESIDUAL_WIDTH)),
                (norm_out, (rows, RESIDUAL_WIDTH)),
            ):
                if (
                    tensor.shape != shape
                    or tensor.dtype != torch.bfloat16
                    or tensor.device != self.device
                    or not tensor.is_contiguous()
                    or tensor.data_ptr() % 16
                ):
                    raise ValueError("Qwen4 AR + HC requires aligned contiguous BF16 operands")
            input_ptrs = {value.data_ptr() for value in (x, residual, normed_residual, inject_weight, norm_weight)}
            output_ptrs = {out.data_ptr(), norm_out.data_ptr()}
            if len(output_ptrs) != 2 or output_ptrs & input_ptrs:
                raise ValueError('outputs must not alias each other or any input')
            single = rows <= self._limits[True]
            grid = rows if single else min(rows, self._limits[False])
            args = self._kernel_args(x, residual, normed_residual, inject_weight, norm_weight, out, norm_out, eps)
            _allreduce_hc_parallel_gates_gfx936[(grid,)](
                *args, single, num_warps=self.waves, enable_fp_fusion=False,
            )
        return out, norm_out

    def check_status(self):
        self.check_quant_status()
