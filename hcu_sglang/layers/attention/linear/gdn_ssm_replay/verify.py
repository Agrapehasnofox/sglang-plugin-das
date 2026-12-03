"""Standalone VERIFY4 over the prenormalized Log4 interface."""
from functools import lru_cache

import torch
import triton
import triton.language as tl

from hcu_sglang.utils.detection import get_gcn_arch

@triton.jit
def _verify(Q, K, V, Beta, Gamma, Live, Slots, Deltas, Output,
            CAP: tl.constexpr, ROWS: tl.constexpr):
    req = tl.program_id(2)
    head = tl.program_id(1)
    khead = head // 3
    slot = tl.load(Slots + req).to(tl.int64)
    if slot < 0 or slot >= CAP:
        return
    r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, 128)
    idx = head * 128 * 128 + r[None, :] * 128 + c[:, None]
    state = tl.load(Live + slot * (24 * 128 * 128) + idx)
    for step in tl.range(4, loop_unroll_factor=1):
        t = req * 4 + step
        g = tl.load(Gamma + t * 24 + head)
        beta = tl.load(Beta + t * 24 + head)
        addr = (t * 8 + khead) * 128 + c
        k = tl.load(K + addr)
        q = tl.load(Q + addr)
        vaddr = (t * 24 + head) * 128 + r
        v = tl.load(V + vaddr).to(tl.float32)
        state = state * g
        pred = tl.sum(state * k[:, None], axis=0)
        delta = (v - pred) * beta
        state = tl.fma(k[:, None], delta[None, :], state)
        tl.store(Deltas + vaddr, delta)
        tl.store(Output + vaddr, tl.sum(state * q[:, None], axis=0))

@lru_cache(maxsize=None)
def _launch_tile(device_index: int) -> tuple[int, int]:
    if get_gcn_arch(device_index).split(":", 1)[0] == "gfx938":
        return 32, 4
    return 8, 1


def launch(inputs, state, slots):
    """Verify four speculative candidates."""
    q, k, v, _, beta = inputs
    out = torch.empty_like(v)
    if slots.numel():
        rows, warps = _launch_tile(v.device.index)
        grid = (128 // rows, 24, slots.numel())
        _verify[grid](
            q, k, v, beta, state.log4_decay, state.temporal, slots,
            state.log4_delta, out, state.temporal.shape[0], rows,
            num_warps=warps, num_stages=1, enable_fp_fusion=False,
        )
    return out
