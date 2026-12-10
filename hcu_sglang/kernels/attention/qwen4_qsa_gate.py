import torch
import triton
import triton.language as tl


@triton.jit
def _and(a, b):
    return a & b


@triton.jit
def _sigmoid(gate):
    # Scale before the reciprocal so values near the FP32 subnormal boundary
    # are corrected while normal. This preserves the final BF16 product bits.
    denominator = (1.0 + tl.exp2(gate * -1.4426950408889634)) * 0.125
    reciprocal = tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1", "=v,v", [denominator], tl.float32, True, 1
    )
    error = tl.fma(-denominator, reciprocal, 1.0)
    corrected = tl.fma(reciprocal, error, reciprocal)
    return tl.where(denominator == float("inf"), 0.0, corrected) * 0.125


@triton.jit
def _qwen4_qsa_gate(
    Attention, Gate, Indices, BLOCK: tl.constexpr, BOUNDARY_PROBE: tl.constexpr,
):
    row = tl.program_id(0)
    output = row * 2048 + tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    index_row = Indices + row * 2051
    attention = tl.load(Attention + output).to(tl.float32)
    gate = tl.load(Gate + output).to(tl.float32)
    scale = _sigmoid(gate)

    valid = tl.full((), False, tl.int1)
    if BOUNDARY_PROBE:
        boundary = tl.arange(0, 4)
        offset = tl.where(boundary == 0, 0, 2047 + boundary)
        valid = tl.max(tl.load(index_row + offset), 0) >= 0
    if not valid:
        keys = tl.load(index_row + tl.arange(0, 2048))
        tail = tl.arange(0, 4)
        last = tl.load(index_row + 2048 + tail, tail < 3, other=-1)
        valid = (tl.reduce(keys, 0, _and) & tl.reduce(last, 0, _and)) >= 0

    if BOUNDARY_PROBE and not valid:
        tl.store(Attention.to(tl.pointer_type(tl.uint16)) + output, 0x7fff)
    else:
        attention = tl.where(valid, attention, float("nan"))
        tl.store(Attention + output, attention * scale)


def try_qwen4_qsa_gate(attention, gate, indices):
    rows = indices.shape[0]
    if (not 0 < rows <= 256 or attention.shape != (rows, 8, 256)
            or gate.shape != (rows, 2048) or indices.shape != (rows, 2051)
            or attention.dtype != torch.bfloat16 or gate.dtype != torch.bfloat16
            or indices.dtype != torch.int32 or not indices.is_cuda
            or attention.device != indices.device or gate.device != indices.device
            or not all(t.is_contiguous() for t in (attention, gate, indices))):
        return False
    if rows <= 8:
        block = 256
    elif rows <= 64:
        block = 1024
    else:
        block = 2048
    _qwen4_qsa_gate[(rows, 2048 // block)](
        attention, gate, indices, block, rows > 64, num_warps=4,
    )
    return True
