from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _ftz(value):
    bits = value.to(gl.uint32, bitcast=True)
    return gl.where((bits & 0x7FFFFFFF) < 0x00800000, bits & 0x80000000, bits).to(
        gl.float32, bitcast=True
    )


@gluon.jit
def _onepack_sum(square, layout: gl.constexpr):
    even, odd = gl.split(gl.reshape(square, (1024, 4, 2)))
    c04, c26 = gl.split(gl.reshape(even, (1024, 2, 2)))
    c15, c37 = gl.split(gl.reshape(odd, (1024, 2, 2)))
    c0, c4 = gl.split(c04)
    c1, c5 = gl.split(c15)
    c2, c6 = gl.split(c26)
    c3, c7 = gl.split(c37)
    total = ((((((c0 + c1) + c2) + c3) + c4) + c5) + c6) + c7
    return gl.convert_layout(total, layout, assert_trivial=True)


@gluon.jit
def _dpp_wave_sum(x):
    return gl.inline_asm_elementwise(
        "s_nop 4\n\tv_add_f32_dpp $0, $1, $1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1",
        "=&v,v",
        [x],
        gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _dpp_row16_sum(x):
    return gl.inline_asm_elementwise(
        "s_nop 4\n\tv_add_f32_dpp $0, $1, $1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_add_f32_dpp $0, $0, $0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
        "=&v,v",
        [x],
        gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _dpp_wave_max(x):
    return gl.inline_asm_elementwise(
        "s_nop 4\n\tv_max_f32_dpp $0, $1, $1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_bcast:15 row_mask:0xa bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_bcast:31 row_mask:0xf bank_mask:0xf bound_ctrl:1",
        "=&v,v",
        [x],
        gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _dpp_row16_max(x):
    return gl.inline_asm_elementwise(
        "s_nop 4\n\tv_max_f32_dpp $0, $1, $1 row_shr:8 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_shr:4 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_shr:2 row_mask:0xf bank_mask:0xf bound_ctrl:1\n\t"
        "s_nop 1\n\tv_max_f32_dpp $0, $0, $0 row_shr:1 row_mask:0xf bank_mask:0xf bound_ctrl:1",
        "=&v,v",
        [x],
        gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _save_partial(partial, scratch):
    by_wave = gl.reshape(partial, (16, 64))
    indices = gl.full((16, 1), 63, gl.int32, by_wave.type.layout)
    ends = gl.gather(by_wave, indices, axis=1)
    scratch.store(gl.reshape(ends, (16,)))


@gluon.jit
def _read_partials(lane, scratch):
    values = scratch.gather(gl.minimum(lane, 9), axis=0)
    return gl.where(lane < 10, values, 0.0)


@gluon.jit
def _broadcast15(x):
    result, spare = gl.inline_asm_elementwise(
        "v_readlane_b32 $1, $2, 15\n\tv_mov_b32 $0, $1",
        "=v,=&s,v",
        [x],
        (gl.float32, gl.int32),
        is_pure=True,
        pack=1,
    )
    return result


@gluon.jit
def _over_columns(x, matrix: gl.constexpr, data: gl.constexpr):
    x = gl.convert_layout(x, gl.SliceLayout(1, matrix), assert_trivial=True)
    x = gl.expand_dims(x, 1) + gl.full((1024, 8), 0.0, gl.float32, matrix)
    return gl.convert_layout(gl.reshape(x, (8192,)), data, assert_trivial=True)


@gluon.jit
def _publish_wait(dst, src, generation, thread, WAVES: gl.constexpr):
    # Only CTA lane zero publishes. Its bounded acquire loop returns one on timeout.
    status, saved_exec, counter = gl.inline_asm_elementwise(
        """
        v_mov_b32 $0, 0
        v_cmp_eq_u32_e32 vcc, 0, $6
        s_and_saveexec_b64 $1, vcc
        s_cbranch_execz 4f
        s_waitcnt vmcnt(0) lgkmcnt(0)
        global_store_dword $3, $5, off
        s_mov_b32 $2, 262144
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
        v_mov_b32 $0, 0
    4:
        s_mov_b64 exec, $1
        """,
        "=&v,=&s,=&s,v,v,v,v,~{vcc},~{scc},~{memory}",
        [dst, src, generation, thread],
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
def _add_ftz(x, y):
    # The AR path flushes denormals for the AR add. Restore the JIT FP mode for RMSNorm.
    return gl.inline_asm_elementwise(
        """
        s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 0
        s_nop 1
        v_add_f32 $0, $8, $16
        v_add_f32 $1, $9, $17
        v_add_f32 $2, $10, $18
        v_add_f32 $3, $11, $19
        v_add_f32 $4, $12, $20
        v_add_f32 $5, $13, $21
        v_add_f32 $6, $14, $22
        v_add_f32 $7, $15, $23
        s_setreg_imm32_b32 hwreg(HW_REG_MODE, 4, 2), 3
        s_nop 1
        """,
        "=&v,=&v,=&v,=&v,=&v,=&v,=&v,=&v,v,v,v,v,v,v,v,v,v,v,v,v,v,v,v,v",
        [x, y],
        gl.float32,
        is_pure=True,
        pack=8,
    )


@gluon.jit
def _peer_timeout(failed_ptr, pid):
    gl.store(failed_ptr + pid, 1)
    gl.inline_asm_elementwise(
        "s_trap 2\n\tv_mov_b32 $0, $1",
        "=v,v,~{memory}",
        [pid],
        gl.int32,
        is_pure=False,
        pack=1,
    )
