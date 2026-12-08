import math
import socket

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from ...tp2_gemma_quant.hip import HipRuntime
from ...tp2_gemma_quant.runtime import AllReduceGemmaRMSNormPerTokenQuant
from ...tp2_gemma_quant.shared import _add_ftz, _peer_timeout, _publish_wait


HIDDEN = 2048
RESIDUAL_WIDTH = 4 * HIDDEN
MAX_CTAS = 1024
DEFAULT_CTAS = 160
DEFAULT_WAVES = 4



@gluon.jit
def _parallel_gate_halves(products, WAVES: gl.constexpr):
    # Each group is an independent HIP source wave for this branch.
    # Four columns of 512 from a branch's source wave give 32 values/lane.
    group_lanes: gl.constexpr = gl.BlockedLayout([1, 1], [1, 64], [WAVES, 1], [1, 0])
    lanes = gl.arange(0, 64, layout=gl.SliceLayout(0, group_lanes))
    vectors = gl.permute(gl.reshape(products, (4, 4, 64, 8)), (0, 2, 1, 3))
    even, odd = gl.split(gl.reshape(vectors, (4, 64, 16, 2)))
    pairs = even + odd
    pair_layout: gl.constexpr = pairs.type.layout
    accum = gl.full((4, 64, 1), 0.0, gl.float32, pair_layout)
    for i in gl.static_range(16):
        index = gl.full((4, 64, 1), i, gl.int32, pair_layout)
        accum += gl.gather(pairs, index, axis=2)

    sums = gl.convert_layout(gl.reshape(accum, (4, 64)), group_lanes)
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
    lo_index = gl.full((4, 1), 0, gl.int32, group_lanes)
    hi_index = gl.full((4, 1), 32, gl.int32, group_lanes)
    return (
        gl.reshape(gl.gather(sums, lo_index, axis=1), (4,)),
        gl.reshape(gl.gather(sums, hi_index, axis=1), (4,)),
    )


@gluon.jit
def _combine_branch(
    work, local, remote, residual_ptr, normed_residual_ptr, inject_weight_ptr,
    norm_weight_ptr, out_ptr, norm_out_ptr, epsilon, columns,
):
    HIDDEN: gl.constexpr = 2048
    RES_WIDTH: gl.constexpr = 8192
    WAVES: gl.constexpr = 4
    wave_data: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [4, 1], [1, 0])
    gate_order: gl.constexpr = gl.BlockedLayout([4], [64], [4], [0])
    row = work // 4
    branch = work % 4
    row_base = row * RES_WIDTH
    source = gl.arange(0, 4, layout=gl.SliceLayout(1, wave_data))
    dot_columns = gl.arange(0, HIDDEN, layout=gl.SliceLayout(0, wave_data))
    offset = source[:, None] * 512
    offset = offset + (dot_columns // 512)[None, :] * HIDDEN + (dot_columns % 512)[None, :]
    normed = gl.load(normed_residual_ptr + row_base + offset).to(gl.float32)
    weight = gl.load(inject_weight_ptr + branch * RES_WIDTH + offset).to(gl.float32)
    lo, hi = _parallel_gate_halves(normed * weight, WAVES)
    lo = gl.convert_layout(lo, gate_order)
    hi = gl.convert_layout(hi, gate_order)
    total = gl.full((1,), 0.0, gl.float32, gate_order)
    for sw in gl.static_range(4):
        idx = gl.full((1,), sw, gl.int32, gate_order)
        total = (total + gl.gather(lo, idx, axis=0)) + gl.gather(hi, idx, axis=0)
    gate_dot = gl.sum(total, axis=0)
    gate = gl.div_rn(2.0, 1.0 + gl.extra.libdevice.exp(-0.25 * gate_dot))

    peer = gl.load(remote + work * HIDDEN + columns)
    reduced = _add_ftz(local.to(gl.float32), peer.to(gl.float32)).to(gl.bfloat16)
    offsets = branch * HIDDEN + columns
    row_offsets = row_base + offsets
    residual = gl.load(residual_ptr + row_offsets).to(gl.float32)
    updated = gl.fma(gate, reduced.to(gl.float32), residual).to(gl.bfloat16)
    gl.store(out_ptr + row_offsets, updated)

    norm_input = updated.to(gl.float32)
    square_sum = gl.sum(norm_input * norm_input, 0)
    rstd = gl.rsqrt(square_sum * (1.0 / HIDDEN) + epsilon)
    norm_weight = gl.load(norm_weight_ptr + offsets).to(gl.float32)
    normalized = (norm_input * rstd) * (1.0 + norm_weight)
    gl.store(norm_out_ptr + row_offsets, normalized.to(gl.bfloat16))


@gluon.jit(do_not_specialize=["rows", "epsilon"])
def _allreduce_hc_branch_cta_gfx936(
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
    work_items = rows * 4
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

    local = gl.load(input_ptr + pid // 4 * HIDDEN + columns)
    gl.store(staging + pid * HIDDEN + columns, local)
    if not SINGLE:
        for work in range(pid + grid, work_items, grid):
            row = work // 4
            gl.store(staging + work * HIDDEN + columns, gl.load(input_ptr + row * HIDDEN + columns))

    if grid < EPOCH_WIDTH:
        inactive = grid + pid + gl.arange(0, EPOCH_WIDTH, layout=pack_layout) * grid
        mask = inactive < EPOCH_WIDTH
        gl.store(start_self + 2 * EPOCH_WIDTH + inactive, generation, mask)
        gl.store(start_self + 2 * inactive + slot, generation, mask)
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
    failed = _publish_wait(
        start_peer + 2 * pid + slot, start_self + 2 * pid + slot, generation, threads, WAVES
    )
    if failed == 0:
        gl.barrier()
        gl.store(own_epoch, generation)
        _combine_branch(
            pid, local, remote, residual_ptr, normed_residual_ptr, inject_weight_ptr,
            norm_weight_ptr, out_ptr, norm_out_ptr, epsilon, columns,
        )
        if not SINGLE:
            for work in range(pid + grid, work_items, grid):
                value = gl.load(input_ptr + work // 4 * HIDDEN + columns)
                _combine_branch(
                    work, value, remote, residual_ptr, normed_residual_ptr, inject_weight_ptr,
                    norm_weight_ptr, out_ptr, norm_out_ptr, epsilon, columns,
                )
    else:
        _peer_timeout(failed_ptr, pid)


class Qwen4ArHc(AllReduceGemmaRMSNormPerTokenQuant):
    """TP2 gfx936 AllReduce, gated residual, and grouped Gemma RMSNorm."""

    def __init__(self, group, device, max_rows=4096, *, waves=DEFAULT_WAVES, max_ctas=DEFAULT_CTAS, exact_norm=False):
        if not 1 <= max_rows <= 8192:
            raise ValueError("max_rows must be in 1..8192")
        if waves != 4 or not 1 <= max_ctas <= MAX_CTAS:
            raise ValueError("unsupported gfx936 launch configuration")
        self.waves = waves
        self.max_ctas = max_ctas
        self._epoch_width = 1 << (max_ctas - 1).bit_length()
        if exact_norm:
            raise ValueError('wave-parallel prototype uses the fast grouped RMSNorm')
        super().__init__(group, device, max_rows, quant_dtype=torch.int8)
        print(f'QWEN4_BRANCH_CTA_COMMON_LIMIT device={self.device.index} limits={self._limits}', flush=True)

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
            self._slot_elements = self.max_rows * 4 * HIDDEN
            self._hip = HipRuntime()
            signal_size = 3 * self._epoch_width * 4
            signal = self._hip.allocate(signal_size)
            self._local.append(signal)
            self._hip.check(self._hip.lib.hipMemset(signal, 0, signal_size), "hipMemset")
            self._local.append(self._hip.allocate(2 * self._slot_elements * 2))
            torch.cuda.synchronize(self.device)
            handles = tuple(self._hip.export(pointer) for pointer in self._local)
            config = (socket.gethostname(), "gfx936", "branch_cta", self.max_rows, self.waves, self.max_ctas)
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
            binary = _allreduce_hc_branch_cta_gfx936.warmup(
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
            print(f'QWEN4_BRANCH_CTA_OCCUPANCY {stats}', flush=True)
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
            work_items = rows * 4
            single = work_items <= self._limits[True]
            grid = work_items if single else min(work_items, self._limits[False])
            args = self._kernel_args(x, residual, normed_residual, inject_weight, norm_weight, out, norm_out, eps)
            _allreduce_hc_branch_cta_gfx936[(grid,)](
                *args, single, num_warps=self.waves, enable_fp_fusion=False,
            )
        return out, norm_out

    def check_status(self):
        self.check_quant_status()
