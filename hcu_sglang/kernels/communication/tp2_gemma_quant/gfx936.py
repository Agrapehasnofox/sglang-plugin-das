from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .shared import (
    _add_ftz,
    _broadcast15,
    _dpp_row16_max,
    _dpp_row16_sum,
    _dpp_wave_max,
    _dpp_wave_sum,
    _ftz,
    _onepack_sum,
    _over_columns,
    _read_partials,
    _save_partial,
)


@gluon.jit
def _publish_generation_and_wait(dst, src, generation, thread):
    gl.inline_asm_elementwise(
        """
        v_mov_b32 $0, 0
        v_cmp_eq_u32_e32 vcc, 0, $5
        s_and_saveexec_b64 $1, vcc
        s_cbranch_execz 2f
        s_waitcnt vmcnt(0) lgkmcnt(0)
        global_store_dword $2, $4, off
    1:
        global_load_dword $0, $3, off glc
        s_waitcnt vmcnt(0)
        buffer_wbinvl1_vol
        v_cmp_eq_u32_e32 vcc, $4, $0
        s_cbranch_vccz 1b
    2:
        s_mov_b64 exec, $1
        """,
        "=&v,=&s,v,v,v,v,~{vcc},~{scc},~{memory}",
        [dst, src, generation, thread],
        (gl.uint32, gl.uint64),
        is_pure=False,
        pack=1,
    )


@gluon.jit
def _wait_atomic_generation(flag, generation, thread):
    flag_address = gl.cast(flag, gl.uint64)
    compare = generation.to(gl.uint64)
    compare_swap = compare | (compare << 32)
    gl.inline_asm_elementwise(
        """
        v_mov_b32 $0, 0
        v_cmp_eq_u32_e32 vcc, 0, $5
        s_and_saveexec_b64 $1, vcc
        s_cbranch_execz 2f
    1:
        global_atomic_cmpswap $0, $2, $3, off glc
        s_waitcnt vmcnt(0)
        buffer_wbinvl1_vol
        v_cmp_eq_u32_e32 vcc, $4, $0
        s_cbranch_vccz 1b
    2:
        s_mov_b64 exec, $1
        """,
        "=&v,=&s,v,v,v,v,~{vcc},~{scc},~{memory}",
        [flag_address, compare_swap, generation, thread],
        (gl.uint32, gl.uint64),
        is_pure=False,
        pack=1,
    )


@gluon.jit(do_not_specialize=["rows", "epsilon"])
def _allreduce_gemma_int8_atomic(
    input_ptr,
    residual_ptr,
    weight_ptr,
    q_ptr,
    scales_ptr,
    residual_out,
    normalized_out,
    failed_ptr,
    stage_self,
    stage_peer,
    signal_self,
    signal_peer,
    rows,
    epsilon,
    SLOT_ELEMENTS: gl.constexpr,
    FP32_NORM_INPUT: gl.constexpr,
):
    WIDTH: gl.constexpr = 5120
    WAVES: gl.constexpr = 16
    EPOCH_WIDTH: gl.constexpr = 128
    data_layout: gl.constexpr = gl.BlockedLayout([8], [64], [WAVES], [0])
    pack_layout: gl.constexpr = gl.BlockedLayout([1], [64], [WAVES], [0])
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    # One thread holds eight adjacent BF16 values. Only ten waves contain row data.
    packs = gl.arange(0, 1024, layout=pack_layout)
    shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    sums = gl.allocate_shared_memory(gl.float32, [16], shared_layout)
    maxima = sums if q_ptr is None else gl.allocate_shared_memory(gl.float32, [16], shared_layout)
    start_self = gl.cast(signal_self, gl.pointer_type(gl.uint32))
    start_peer = gl.cast(signal_peer, gl.pointer_type(gl.uint32))
    own_epoch = start_self + 512 + pid
    generation = gl.load(own_epoch, volatile=True) + 1
    slot = generation & 1
    staging = gl.cast(stage_self, gl.pointer_type(gl.bfloat16)) + slot * SLOT_ELEMENTS
    staging = gl.multiple_of(staging, 16)
    remote = gl.cast(stage_peer, gl.pointer_type(gl.bfloat16)) + slot * SLOT_ELEMENTS
    remote = gl.multiple_of(remote, 16)
    stage_columns = gl.arange(0, 8192, layout=data_layout)
    for row in range(pid, rows, grid):
        indices = row * WIDTH + stage_columns
        data = gl.load(input_ptr + indices, stage_columns < WIDTH, 0)
        gl.store(staging + indices, data, stage_columns < WIDTH)
    # Keep unused CTA epochs in phase when a later launch picks a larger grid.
    if grid < EPOCH_WIDTH:
        inactive = grid + pid + gl.arange(0, EPOCH_WIDTH, layout=pack_layout) * grid
        mask = inactive < EPOCH_WIDTH
        gl.store(start_self + 512 + inactive, generation, mask)
        gl.store(start_self + 2 * inactive + slot, generation, mask)
    # Every wave completes its staging stores before lane zero publishes readiness.
    threads = gl.arange(0, 64 * WAVES, layout=pack_layout)
    gl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0)\n\tv_mov_b32 $0, $1",
        "=v,v,~{memory}",
        [threads],
        gl.int32,
        is_pure=False,
        pack=1,
    )
    gl.barrier()
    gl.atomic_xchg(start_peer + 2 * pid + slot, generation, sem="release", scope="sys")
    flag = start_self + 2 * pid + slot
    _wait_atomic_generation(flag, generation, threads)
    gl.barrier()
    gl.store(own_epoch, generation)
    elements = gl.arange(0, 8192, layout=data_layout)
    use = elements < WIDTH
    for row in range(pid, rows, grid):
        index = row * WIDTH + elements
        local = gl.load(input_ptr + index, use, 0)
        _finish_row(
            row,
            local,
            residual_ptr,
            remote,
            weight_ptr,
            q_ptr,
            scales_ptr,
            residual_out,
            normalized_out,
            epsilon,
            elements,
            packs,
            sums,
            maxima,
            WAVES,
            False,
            FP32_NORM_INPUT,
            False,
        )
        if row + grid < rows:
            gl.barrier()


@gluon.jit
def _finish_row(
    row,
    local,
    residual_ptr,
    remote,
    weight_ptr,
    q_ptr,
    scales_ptr,
    residual_out,
    normalized_out,
    epsilon,
    elements,
    packs,
    sums,
    maxima,
    WAVES: gl.constexpr,
    HW_FTZ: gl.constexpr,
    FP32_NORM_INPUT: gl.constexpr,
    FAST_RSTD: gl.constexpr,
):
    WIDTH: gl.constexpr = 5120
    matrix_layout: gl.constexpr = gl.BlockedLayout([1, 8], [64, 1], [WAVES, 1], [1, 0])
    data_layout: gl.constexpr = gl.BlockedLayout([8], [64], [WAVES], [0])
    pack_layout: gl.constexpr = gl.BlockedLayout([1], [64], [WAVES], [0])
    lane = packs & 63
    use = elements < WIDTH
    index = row * WIDTH + elements
    local = local.to(gl.float32)
    peer = gl.load(remote + index, use, 0).to(gl.float32)
    old = gl.load(residual_ptr + index, use, 0).to(gl.float32)
    if HW_FTZ:
        ar = _add_ftz(local, peer).to(gl.bfloat16).to(gl.float32)
    else:
        ar = _ftz(_ftz(local) + _ftz(peer)).to(gl.bfloat16).to(gl.float32)
    added = ar + old
    updated = added.to(gl.bfloat16)
    gl.store(residual_out + index, updated, use)
    squares = _onepack_sum(added * added, pack_layout)
    # Keep wave sums and maxima in separate LDS regions until all readers finish.
    _save_partial(_dpp_wave_sum(squares), sums)
    gl.barrier()
    ss = _broadcast15(_dpp_row16_sum(_read_partials(lane, sums)))
    if FAST_RSTD:
        rstd_pack = gl.rsqrt(ss * (1.0 / WIDTH) + epsilon)
    else:
        rstd_pack = gl.div_rn(1.0, gl.sqrt(gl.div_rn(ss, WIDTH * 1.0) + epsilon))
    rstd = _over_columns(rstd_pack, matrix_layout, data_layout)
    w = gl.load(weight_ptr + elements, use, 0).to(gl.float32)
    numerator = added if FP32_NORM_INPUT else updated.to(gl.float32)
    normalized = ((numerator * rstd) * (1.0 + w)).to(gl.bfloat16)
    if normalized_out is not None:
        gl.store(normalized_out + index, normalized, use)
    if q_ptr is not None:
        norm = normalized.to(gl.float32)
        abs_norm = gl.where(norm == norm, gl.abs(norm), 0.0)
        norms = gl.convert_layout(
            gl.reshape(abs_norm, (1024, 8)), matrix_layout, assert_trivial=True
        )
        localmax = gl.convert_layout(gl.max(norms, axis=1), pack_layout, assert_trivial=True)
        _save_partial(_dpp_wave_max(localmax), maxima)
        gl.barrier()
        top = gl.maximum(_broadcast15(_dpp_row16_max(_read_partials(lane, maxima))), 1e-10)
        gl.store(
            scales_ptr + row + gl.full((1024,), 0, gl.int32, pack_layout),
            gl.div_rn(top, 127.0),
            packs == 0,
        )
        scaled = norm * _over_columns(gl.div_rn(127.0, top), matrix_layout, data_layout)
        q = gl.inline_asm_elementwise(
            "v_rndne_f32 $0, $1", "=v,v", [scaled], gl.float32, is_pure=True, pack=1
        ).to(gl.int8)
        gl.store(q_ptr + index, q, use)


@gluon.jit(do_not_specialize=["rows", "epsilon"])
def _allreduce_gemma_int8(
    input_ptr,
    residual_ptr,
    weight_ptr,
    q_ptr,
    scales_ptr,
    residual_out,
    normalized_out,
    failed_ptr,
    stage_self,
    stage_peer,
    signal_self,
    signal_peer,
    rows,
    epsilon,
    SLOT_ELEMENTS: gl.constexpr,
    FP32_NORM_INPUT: gl.constexpr,
    WAVES: gl.constexpr,
    SINGLE: gl.constexpr,
    HW_FTZ: gl.constexpr,
    FAST_RSTD: gl.constexpr = False,
):
    WIDTH: gl.constexpr = 5120
    EPOCH_WIDTH: gl.constexpr = 128
    data_layout: gl.constexpr = gl.BlockedLayout([8], [64], [WAVES], [0])
    pack_layout: gl.constexpr = gl.BlockedLayout([1], [64], [WAVES], [0])
    pid = gl.program_id(0)
    grid = gl.num_programs(0)
    packs = gl.arange(0, 1024, layout=pack_layout)
    shared_layout: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [0])
    sums = gl.allocate_shared_memory(gl.float32, [16], shared_layout)
    maxima = sums if q_ptr is None else gl.allocate_shared_memory(gl.float32, [16], shared_layout)
    start_self = gl.cast(signal_self, gl.pointer_type(gl.uint32))
    start_peer = gl.cast(signal_peer, gl.pointer_type(gl.uint32))
    own_epoch = start_self + 512 + pid
    generation = gl.load(own_epoch, volatile=True) + 1
    slot = generation & 1
    staging = gl.cast(stage_self, gl.pointer_type(gl.bfloat16)) + slot * SLOT_ELEMENTS
    staging = gl.multiple_of(staging, 16)
    remote = gl.cast(stage_peer, gl.pointer_type(gl.bfloat16)) + slot * SLOT_ELEMENTS
    remote = gl.multiple_of(remote, 16)
    stage_columns = gl.arange(0, 8192, layout=data_layout)
    use = stage_columns < WIDTH
    if SINGLE:
        index = pid * WIDTH + stage_columns
        local = gl.load(input_ptr + index, use, 0)
        gl.store(staging + index, local, use)
    else:
        for row in range(pid, rows, grid):
            index = row * WIDTH + stage_columns
            value = gl.load(input_ptr + index, use, 0)
            gl.store(staging + index, value, use)
    # Keep unused CTA epochs in phase when a later launch picks a larger grid.
    if grid < EPOCH_WIDTH:
        inactive = grid + pid + gl.arange(0, EPOCH_WIDTH, layout=pack_layout) * grid
        mask = inactive < EPOCH_WIDTH
        gl.store(start_self + 512 + inactive, generation, mask)
        gl.store(start_self + 2 * inactive + slot, generation, mask)
    # Match the gfx936 HIP system fence before publishing any CTA readiness.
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
    _publish_generation_and_wait(
        start_peer + 2 * pid + slot, start_self + 2 * pid + slot, generation, threads
    )
    gl.barrier()
    gl.store(own_epoch, generation)
    if SINGLE:
        _finish_row(
            pid,
            local,
            residual_ptr,
            remote,
            weight_ptr,
            q_ptr,
            scales_ptr,
            residual_out,
            normalized_out,
            epsilon,
            stage_columns,
            packs,
            sums,
            maxima,
            WAVES,
            HW_FTZ,
            FP32_NORM_INPUT,
            FAST_RSTD,
        )
    else:
        for row in range(pid, rows, grid):
            index = row * WIDTH + stage_columns
            local = gl.load(input_ptr + index, use, 0)
            _finish_row(
                row,
                local,
                residual_ptr,
                remote,
                weight_ptr,
                q_ptr,
                scales_ptr,
                residual_out,
                normalized_out,
                epsilon,
                stage_columns,
                packs,
                sums,
                maxima,
                WAVES,
                HW_FTZ,
                FP32_NORM_INPUT,
                FAST_RSTD,
            )
            if row + grid < rows:
                gl.barrier()


def launch_config(rows, fp8, *, quantize=True):
    if rows > 2048:
        return _allreduce_gemma_int8_atomic, 64, 16, ()
    if rows <= 80:
        grid = rows
        waves = 16 if rows <= 8 else 8
    elif not quantize and rows <= 128:
        grid, waves = (rows + 1) // 2, 8
    elif 129 <= rows <= 160:
        grid, waves = 80, 8
    elif not quantize and 161 <= rows <= 192:
        grid, waves = 128, 8
    else:
        # Spread the rows evenly within the measured CTA cap.
        cap = 80 if 161 <= rows <= 256 else 64
        visits = (rows + cap - 1) // cap
        grid = (rows + visits - 1) // visits
        waves = 16
    options = (waves, rows == grid, rows <= 640)
    if not quantize and rows <= 256 and hasattr(gl, "rsqrt"):
        options += (True,)
    return _allreduce_gemma_int8, grid, waves, options
