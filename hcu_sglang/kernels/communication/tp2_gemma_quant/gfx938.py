from triton.experimental import gluon
from triton.experimental.gluon import language as gl

from .shared import (
    _add_ftz,
    _broadcast15,
    _dpp_row16_max,
    _dpp_row16_sum,
    _dpp_wave_max,
    _dpp_wave_sum,
    _onepack_sum,
    _over_columns,
    _peer_timeout,
    _publish_wait,
    _read_partials,
    _save_partial,
)


@gluon.jit
def _e4m3x4(x):
    return gl.inline_asm_elementwise(
        "v_cvt_pk_fp8_f32 $0, $1, $2, 0\n\tv_cvt_pk_fp8_f32 $0, $3, $4, $0 op_sel:[0,0,0,1]",
        "=&v,v,v,v,v",
        [x],
        gl.uint8,
        is_pure=True,
        pack=4,
    )


@gluon.jit
def _bf16_canonical(value):
    bits = value.to(gl.bfloat16).to(gl.uint16, bitcast=True)
    return gl.where(value == value, bits, 0x7FFF).to(gl.uint16).to(gl.bfloat16, bitcast=True)


@gluon.jit
def _pack_fp32_pairs(value):
    even, odd = gl.split(gl.reshape(value.to(gl.uint32, bitcast=True), (4096, 2)))
    return even.to(gl.uint64) | (odd.to(gl.uint64) << 32)


@gluon.jit
def _packed_add_ftz(x, y):
    a = _pack_fp32_pairs(x)
    b = _pack_fp32_pairs(y)
    z = gl.inline_asm_elementwise(
        """
        s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0
        s_nop 1
        v_pk_add_f32 $0, $4, $8
        v_pk_add_f32 $1, $5, $9
        v_pk_add_f32 $2, $6, $10
        v_pk_add_f32 $3, $7, $11
        s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 3
        s_nop 1
        """,
        "=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v",
        [a, b],
        gl.uint64,
        is_pure=True,
        pack=4,
    )
    lo = z.to(gl.uint32).to(gl.float32, bitcast=True)
    hi = (z >> 32).to(gl.uint32).to(gl.float32, bitcast=True)
    return gl.convert_layout(
        gl.reshape(gl.join(lo, hi), (8192,)), x.type.layout, assert_trivial=True
    )


@gluon.jit
def _finish_row(
    row,
    local,
    residual_ptr,
    remote,
    weight_ptr,
    cached_weight,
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
    FP8: gl.constexpr,
    CACHE_W: gl.constexpr,
    PACKED: gl.constexpr,
    DIRECT_MAX: gl.constexpr,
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
    if PACKED:
        ar = _packed_add_ftz(local, peer).to(gl.bfloat16).to(gl.float32)
    else:
        ar = _add_ftz(local, peer).to(gl.bfloat16).to(gl.float32)
    added = ar + old
    updated = _bf16_canonical(added)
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
    if CACHE_W:
        w = cached_weight.to(gl.float32)
    else:
        w = gl.load(weight_ptr + elements, use, 0).to(gl.float32)
    numerator = added if FP32_NORM_INPUT else updated.to(gl.float32)
    value = (numerator * rstd) * (1.0 + w)
    if FP8:
        normalized = _bf16_canonical(value)
    else:
        normalized = value.to(gl.bfloat16)
    if normalized_out is not None:
        gl.store(normalized_out + index, normalized, use)
    if q_ptr is not None:
        norm = normalized.to(gl.float32)
        abs_norm = gl.where(norm == norm, gl.abs(norm), 0.0)
        if DIRECT_MAX:
            peak = gl.max(abs_norm, axis=0)
            if FP8:
                scale = gl.div_rn(peak, 448.0)
                inv = gl.where(peak == 0.0, 0.0, gl.div_rn(448.0, peak))
                q = _e4m3x4(norm * inv)
            else:
                top = gl.maximum(peak, 1e-10)
                scale = gl.div_rn(top, 127.0)
                scaled = norm * gl.div_rn(127.0, top)
                q = gl.inline_asm_elementwise(
                    "v_rndne_f32 $0, $1", "=v,v", [scaled], gl.float32, is_pure=True, pack=1
                ).to(gl.int8)
            gl.store(scales_ptr + row, scale)
        else:
            norms = gl.convert_layout(
                gl.reshape(abs_norm, (1024, 8)), matrix_layout, assert_trivial=True
            )
            localmax = gl.convert_layout(gl.max(norms, axis=1), pack_layout, assert_trivial=True)
            _save_partial(_dpp_wave_max(localmax), maxima)
            gl.barrier()
            peak = _broadcast15(_dpp_row16_max(_read_partials(lane, maxima)))
            if FP8:
                scale = gl.div_rn(peak, 448.0)
                inv = gl.where(peak == 0.0, 0.0, gl.div_rn(448.0, peak))
                q = _e4m3x4(norm * _over_columns(inv, matrix_layout, data_layout))
            else:
                top = gl.maximum(peak, 1e-10)
                scale = gl.div_rn(top, 127.0)
                scaled = norm * _over_columns(gl.div_rn(127.0, top), matrix_layout, data_layout)
                q = gl.inline_asm_elementwise(
                    "v_rndne_f32 $0, $1", "=v,v", [scaled], gl.float32, is_pure=True, pack=1
                ).to(gl.int8)
            gl.store(
                scales_ptr + row + gl.full((1024,), 0, gl.int32, pack_layout), scale, packs == 0
            )
        gl.store(q_ptr + index, q, use)


@gluon.jit(do_not_specialize=["rows", "epsilon"])
def _allreduce_gemma_quant_gfx938(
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
    FP8: gl.constexpr,
    CACHE_W: gl.constexpr,
    FIRST: gl.constexpr,
    PACKED: gl.constexpr,
    DIRECT_MAX: gl.constexpr,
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
    if SINGLE or FIRST:
        index = pid * WIDTH + stage_columns
        local = gl.load(input_ptr + index, use, 0)
        gl.store(staging + index, local, use)
    if not SINGLE:
        start = (pid + grid) if FIRST else pid
        for row in range(start, rows, grid):
            index = row * WIDTH + stage_columns
            value = gl.load(input_ptr + index, use, 0)
            gl.store(staging + index, value, use)
    # Keep unused CTA epochs in phase when a later launch picks a larger grid.
    if grid < EPOCH_WIDTH:
        inactive = grid + pid + gl.arange(0, EPOCH_WIDTH, layout=pack_layout) * grid
        mask = inactive < EPOCH_WIDTH
        gl.store(start_self + 512 + inactive, generation, mask)
        gl.store(start_self + 2 * inactive + slot, generation, mask)
    # Match the gfx938 HIP system fence before publishing any CTA readiness.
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
        if CACHE_W:
            cached_weight = gl.load(weight_ptr + stage_columns, use, 0)
        else:
            cached_weight = gl.full((8192,), 0, gl.bfloat16, data_layout)
        if SINGLE:
            _finish_row(
                pid,
                local,
                residual_ptr,
                remote,
                weight_ptr,
                cached_weight,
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
                FP8,
                CACHE_W,
                PACKED,
                DIRECT_MAX,
                FP32_NORM_INPUT,
                FAST_RSTD,
            )
        else:
            for row in range(pid, rows, grid):
                index = row * WIDTH + stage_columns
                if FIRST:
                    if row == pid:
                        value = local
                    else:
                        value = gl.load(input_ptr + index, use, 0)
                else:
                    value = gl.load(input_ptr + index, use, 0)
                _finish_row(
                    row,
                    value,
                    residual_ptr,
                    remote,
                    weight_ptr,
                    cached_weight,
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
                    FP8,
                    CACHE_W,
                    PACKED,
                    DIRECT_MAX,
                    FP32_NORM_INPUT,
                    FAST_RSTD,
                )
                if row + grid < rows:
                    gl.barrier()
    else:
        _peer_timeout(failed_ptr, pid)


def launch_config(rows, fp8, *, quantize=True):
    single_row_limit = 98 if fp8 and not quantize else 80
    if rows <= 8:
        grid, waves = rows, 16
    elif rows <= single_row_limit:
        grid, waves = rows, 8
    elif 129 <= rows <= 144:
        grid, waves = 80, 8
    else:
        visits = (rows + 63) // 64
        grid = (rows + visits - 1) // visits
        waves = 16
    large_fp8 = fp8 and rows > 2048
    cache_weight = keep_first_row = packed_add = not large_fp8
    direct_max = waves == 8 or (rows > 1024 and not large_fp8)
    options = (waves, grid == rows, fp8, cache_weight, keep_first_row, packed_add, direct_max)
    if fp8 and not quantize and rows <= 256 and hasattr(gl, "rsqrt"):
        options += (True,)
    return _allreduce_gemma_quant_gfx938, grid, waves, options
