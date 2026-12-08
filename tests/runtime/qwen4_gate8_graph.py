import ctypes
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from hcu_sglang.kernels.communication.qwen4_hc.gfx936.qwen4_ar_hc_norm_parallel_gates8_bw46 import (
    Qwen4ArHc,
)


def check_replay(session, rank, device):
    width = session._epoch_width
    signals = (ctypes.c_uint32 * (5 * width))()
    local = ctypes.c_void_p(session._ipc_buffers[2])
    hip = session._hip
    copy = hip.lib.hipMemcpy
    copy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    for i in range(2 * width, 3 * width):
        signals[i] = 0xFFFFFFFD
    hip.check(copy(local, signals, ctypes.sizeof(signals), 1), "seed epochs")

    def zeros(*shape):
        return torch.zeros(shape, dtype=torch.bfloat16, device=device)

    x = zeros(129, 2048)
    residual = zeros(129, 8192)
    gate = zeros(4, 8192)
    weight = zeros(8192)
    captures = {}
    for rows in (72, 80, 128, 129):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs = session.forward(x[:rows], residual[:rows], residual[:rows], gate, weight)
        captures[rows] = graph, outputs

    torch.cuda.synchronize()
    dist.barrier()
    for step, rows in enumerate((72, 72, 80, 128, 72, 129, 80)):
        graph, (raw, norm) = captures[rows]
        x.fill_(rank + step + 1)
        graph.replay()
        torch.cuda.synchronize()
        dist.barrier()
        hip.check(copy(signals, local, ctypes.sizeof(signals), 2), "read handshake")
        generation = (0xFFFFFFFE + step) & 0xFFFFFFFF
        slot = generation & 1
        for pid in range(width):
            idx = 2 * pid + slot
            state = (signals[idx], signals[2 * width + pid], signals[3 * width + idx])
            if state != (generation,) * 3:
                raise AssertionError((rank, rows, pid, generation, state))
        torch.testing.assert_close(raw, torch.full_like(raw, 2 * step + 3), rtol=0, atol=0)
        torch.testing.assert_close(norm, torch.ones_like(norm), rtol=0, atol=0)
        session.check_status()
        dist.barrier()


if __name__ == "__main__":
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=120))
    try:
        device = torch.device("cuda", rank)
        session = Qwen4ArHc(dist.group.WORLD, device, max_rows=192)
        try:
            check_replay(session, rank, device)
        finally:
            session.close()
    finally:
        dist.destroy_process_group()
