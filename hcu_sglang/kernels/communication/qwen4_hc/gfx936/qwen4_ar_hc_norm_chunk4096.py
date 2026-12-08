import math
import os

import torch

from .qwen4_ar_hc_norm_wave import (
    DEFAULT_WAVES,
    HIDDEN,
    MAX_CTAS,
    RESIDUAL_WIDTH,
    Qwen4ArHc as WaveArHc,
    _allreduce_hc_gfx936,
)


class Qwen4ArHc(WaveArHc):
    """Run contiguous tiles through the same wave kernel and one IPC session."""

    def __init__(
        self,
        group,
        device,
        max_rows=256,
        *,
        waves=DEFAULT_WAVES,
        max_ctas=MAX_CTAS,
        exact_norm=False,
        chunk_rows=None,
    ):
        if not 1 <= max_rows <= 8192:
            raise ValueError("max_rows must be in 1..8192")
        if chunk_rows is None:
            chunk_rows = int(os.environ.get("QWEN4_AR_HC_CHUNK_ROWS", "512"))
        if chunk_rows not in (512, 1024):
            raise ValueError("chunk_rows must be 512 or 1024")
        self.max_total_rows = max_rows
        self.chunk_rows = chunk_rows
        super().__init__(
            group,
            device,
            min(max_rows, chunk_rows),
            waves=waves,
            max_ctas=max_ctas,
            exact_norm=exact_norm,
        )

    def _export(self, device, weight_dtype, norm_input_dtype):
        config, bus, handles = super()._export(device, weight_dtype, norm_input_dtype)
        return (*config, "chunk", self.max_total_rows, self.chunk_rows), bus, handles

    def forward(
        self,
        x,
        residual,
        normed_residual,
        inject_weight,
        norm_weight,
        *,
        out=None,
        norm_out=None,
        eps=1e-6,
    ):
        if not self._ready:
            raise RuntimeError("Qwen4 AR + HC requires an open IPC session")
        rows = x.shape[0]
        if not 1 <= rows <= self.max_total_rows:
            raise ValueError("unsupported row count")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("epsilon must be positive and finite")
        if rows <= self.chunk_rows:
            return super().forward(
                x, residual, normed_residual, inject_weight, norm_weight,
                out=out, norm_out=norm_out, eps=eps,
            )

        with torch.cuda.device(self.device):
            if out is None:
                out = torch.empty_like(residual)
            if norm_out is None:
                norm_out = torch.empty_like(residual)
            inputs = (
                (x, (rows, HIDDEN)),
                (residual, (rows, RESIDUAL_WIDTH)),
                (normed_residual, (rows, RESIDUAL_WIDTH)),
                (inject_weight, (4, RESIDUAL_WIDTH)),
                (norm_weight, (RESIDUAL_WIDTH,)),
            )
            outputs = (
                (out, (rows, RESIDUAL_WIDTH)),
                (norm_out, (rows, RESIDUAL_WIDTH)),
            )
            for tensor, shape in (*inputs, *outputs):
                if (
                    tensor.shape != shape
                    or tensor.dtype != torch.bfloat16
                    or tensor.device != self.device
                    or not tensor.is_contiguous()
                    or tensor.data_ptr() % 16
                ):
                    raise ValueError("Qwen4 AR + HC requires aligned contiguous BF16 operands")

            read_ranges = [self._byte_range(tensor) for tensor, _ in inputs]
            for tensor, _ in outputs:
                start, stop = self._byte_range(tensor)
                if any(start < read_stop and read_start < stop for read_start, read_stop in read_ranges):
                    raise ValueError("outputs must not alias each other or any input")
                read_ranges.append((start, stop))

            for start in range(0, rows, self.chunk_rows):
                stop = min(start + self.chunk_rows, rows)
                tile = slice(start, stop)
                tile_rows = stop - start
                single = tile_rows <= self._limits[True]
                grid = tile_rows if single else min(tile_rows, self._limits[False])
                args = self._kernel_args(
                    x[tile], residual[tile], normed_residual[tile], inject_weight,
                    norm_weight, out[tile], norm_out[tile], eps,
                )
                _allreduce_hc_gfx936[(grid,)](
                    *args, single, num_warps=self.waves, enable_fp_fusion=False,
                )
        return out, norm_out

    @staticmethod
    def _byte_range(tensor):
        start = tensor.data_ptr()
        return start, start + tensor.numel() * tensor.element_size()
