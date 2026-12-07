import socket

import torch
import torch.distributed as dist

from .hip import HipRuntime


class AllReduceGemmaRMSNormPerTokenQuant:
    """All ranks call the same mode and shape on one ordered stream."""

    def __init__(
        self,
        group,
        device,
        max_rows=8192,
        *,
        quant_dtype,
        weight_dtype=None,
        norm_input_dtype=torch.bfloat16,
    ):
        if group is None or dist.get_world_size(group) != 2 or dist.get_backend(group) != "gloo":
            raise ValueError("TP2 Gluon requires a two-rank CPU Gloo group")
        self.group = group
        self.max_rows = max_rows
        self.quant_dtype = quant_dtype
        self._local = []
        self._mapped = []
        self._limits = {}
        self._ready = False
        mapping_started = False

        try:
            offers = self._collective_setup(self._export, device, weight_dtype, norm_input_dtype)
            if offers[0][0] != offers[1][0] or offers[0][1] == offers[1][1]:
                raise RuntimeError("TP2 Gluon needs identical settings on different local devices")
            mapping_started = True
            _, peer_bus, handles = offers[1 - dist.get_rank(group)]
            limits = self._collective_setup(self._open_and_warmup, peer_bus, handles)
            self._limits = {key: min(rank[key] for rank in limits) for key in limits[0]}
            self._ready = True
        except BaseException:
            self._release(mapping_started)
            raise

    def _collective_setup(self, operation, *args):
        try:
            report = (None, operation(*args))
        except Exception as exc:
            report = (f"{type(exc).__name__}: {exc}", None)
        reports = [None, None]
        dist.all_gather_object(reports, report, group=self.group)
        errors = [error for error, _ in reports if error is not None]
        if errors:
            raise RuntimeError(f"TP2 Gluon initialization failed: {errors}")
        return [value for _, value in reports]

    def _export(self, device, weight_dtype, norm_input_dtype):
        self.device = (
            torch.device("cuda", device) if isinstance(device, int) else torch.device(device)
        )
        if self.device.type != "cuda":
            raise ValueError("TP2 Gluon requires a CUDA/HIP device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        with torch.cuda.device(self.device):
            self.arch = torch.cuda.get_device_properties(self.device).gcnArchName.split(":", 1)[0]
            if self.arch == "gfx936":
                from .gfx936 import launch_config
            elif self.arch == "gfx938":
                from .gfx938 import launch_config
            else:
                raise ValueError(f"unsupported architecture {self.arch}")
            self._launch_config = launch_config
            self._fp8 = self.quant_dtype == torch.float8_e4m3fn
            if self.quant_dtype not in (None, torch.int8) and not (
                self._fp8 and self.arch == "gfx938"
            ):
                raise ValueError(f"unsupported quantization {self.quant_dtype} on {self.arch}")
            self._use_fp8_config = self._fp8 or (self.quant_dtype is None and self.arch == "gfx938")
            weight_types = (torch.bfloat16, torch.float32)
            if weight_dtype is not None and weight_dtype not in weight_types:
                raise ValueError(f"unsupported Gemma weight dtype {weight_dtype}")
            if norm_input_dtype not in (torch.bfloat16, torch.float32):
                raise ValueError(f"unsupported norm input dtype {norm_input_dtype}")
            self._weight_types = weight_types if weight_dtype is None else (weight_dtype,)
            self._fp32_norm_input = norm_input_dtype == torch.float32
            if not 1 <= self.max_rows <= 8192 or torch.cuda.is_current_stream_capturing():
                raise ValueError("initialization needs 1..8192 rows and must precede graph capture")
            self._slot_elements = self.max_rows * 5120
            self._hip = HipRuntime()
            signal_bytes = 1 << 16
            signal = self._hip.allocate(signal_bytes)
            self._local.append(signal)
            self._hip.check(self._hip.lib.hipMemset(signal, 0, signal_bytes), "hipMemset")
            self._local.append(self._hip.allocate(2 * self._slot_elements * 2))
            torch.cuda.synchronize(self.device)
            handles = tuple(self._hip.export(ptr) for ptr in self._local)
            config = (
                socket.gethostname(),
                self.arch,
                self.max_rows,
                self.quant_dtype,
                self._weight_types,
                norm_input_dtype,
            )
            return config, self._hip.pci_bus(self.device), handles

    def _open_and_warmup(self, peer_bus, handles):
        with torch.cuda.device(self.device):
            self._hip.check_peer_access(self.device, peer_bus)
            for handle in handles:
                self._mapped.append(self._hip.open(handle))
            self._ipc_buffers = (self._local[1], self._mapped[1], self._local[0], self._mapped[0])
            self._failures = torch.zeros(128, dtype=torch.int32, device=self.device)
            return self._prepare_kernels()

    def _prepare_kernels(self):
        x = torch.empty((1, 5120), dtype=torch.bfloat16, device=self.device)
        modes = ((False, True),)
        q = scale = None
        if self.quant_dtype is not None:
            modes = ((True, False), (True, True), (False, True))
            q = torch.empty_like(x, dtype=torch.uint8 if self._fp8 else torch.int8)
            scale = torch.empty((1, 1), dtype=torch.float32, device=self.device)
        cu_count = torch.cuda.get_device_properties(self.device).multi_processor_count
        specs = {}
        extra_norm_specs = {}
        self._norm_launches = {}
        for rows in range(1, self.max_rows + 1):
            baseline = self._launch_config(rows, self._use_fp8_config)
            kernel, _, waves, options = baseline
            specs[kernel.__name__, waves, options] = kernel
            if self._fp32_norm_input:
                tuned = self._launch_config(rows, self._use_fp8_config, quantize=False)
                if tuned != baseline:
                    self._norm_launches[rows] = tuned
                    tuned_kernel, _, tuned_waves, tuned_options = tuned
                    extra_norm_specs[tuned_kernel.__name__, tuned_waves, tuned_options] = tuned_kernel
        limits = {}
        for dtype in self._weight_types:
            weight = torch.empty(5120, dtype=dtype, device=self.device)
            for quantize, emit_bf16 in modes:
                mode = (dtype, quantize, emit_bf16)
                args = self._arguments(
                    x,
                    x,
                    weight,
                    1e-6,
                    q if quantize else None,
                    scale if quantize else None,
                    x,
                    x if emit_bf16 else None,
                )
                caps = []
                mode_specs = specs if quantize else specs | extra_norm_specs
                for spec, kernel in mode_specs.items():
                    _, waves, options = spec
                    binary = kernel.warmup(
                        *args, *options, grid=(1,), num_warps=waves, enable_fp_fusion=False
                    )
                    capacity = self._hip.occupancy(binary, waves) * cu_count
                    if spec in specs:
                        caps.append(capacity)
                    if not quantize:
                        limits[mode + spec] = capacity
                limits[mode] = min(caps)
        return limits

    def _arguments(self, x, residual, weight, eps, q, scale, updated, normalized):
        return (
            x,
            residual,
            weight,
            q,
            scale,
            updated,
            normalized,
            self._failures,
            *self._ipc_buffers,
            x.shape[0],
            float(eps),
            self._slot_elements,
            self._fp32_norm_input,
        )

    @staticmethod
    def _aligned(tensor):
        if not tensor.is_contiguous():
            return tensor.contiguous()
        if tensor.data_ptr() % 16:
            return tensor.clone()
        return tensor

    def try_forward(self, x, residual, weight, eps, *, emit_bf16=False, quantize=True):
        if not self._ready or not all(
            isinstance(arg, torch.Tensor) for arg in (x, residual, weight)
        ):
            return None
        emit_bf16 = emit_bf16 or not quantize
        mode = (weight.dtype, quantize, emit_bf16)
        resident_limit = self._limits.get(mode, 0)
        if not (
            x.ndim == 2
            and x.shape[1] == 5120
            and 1 <= x.shape[0] <= self.max_rows
            and x.dtype == torch.bfloat16
            and residual.shape == x.shape
            and residual.dtype == x.dtype
            and weight.shape == (5120,)
            and resident_limit
            and all(
                t.device == self.device and t.layout == torch.strided for t in (x, residual, weight)
            )
        ):
            return None
        rows = x.shape[0]
        kernel, grid, waves, options = self._launch_config(rows, self._use_fp8_config)
        tuned = self._norm_launches.get(rows) if not quantize else None
        if tuned is not None:
            tuned_kernel, tuned_grid, tuned_waves, tuned_options = tuned
            tuned_limit = self._limits.get(
                mode + (tuned_kernel.__name__, tuned_waves, tuned_options), 0
            )
            if tuned_grid <= tuned_limit:
                kernel, grid, waves, options = tuned
                resident_limit = tuned_limit
        if grid > resident_limit:
            return None
        with torch.cuda.device(self.device):
            x = self._aligned(x)
            residual = self._aligned(residual)
            weight = self._aligned(weight)
            updated = torch.empty_like(residual)
            normalized = torch.empty_like(x) if emit_bf16 else None
            q = scale = None
            if quantize:
                quantized = torch.empty_like(x, dtype=self.quant_dtype)
                q = quantized.view(torch.uint8) if self._fp8 else quantized
                scale = torch.empty((rows, 1), dtype=torch.float32, device=self.device)
            args = self._arguments(x, residual, weight, eps, q, scale, updated, normalized)
            kernel[(grid,)](*args, *options, num_warps=waves, enable_fp_fusion=False)
        if not quantize:
            return normalized, updated
        if emit_bf16:
            return quantized, scale, updated, normalized
        return quantized, scale, updated

    def check_quant_status(self):
        if self._failures.any().item():
            raise RuntimeError("TP2 Gluon peer readiness timed out")

    def _release(self, mapping_started):
        errors = []
        if self._mapped:
            with torch.cuda.device(self.device):
                for ptr in self._mapped:
                    status = self._hip.lib.hipIpcCloseMemHandle(ptr)
                    if status:
                        errors.append(f"hipIpcCloseMemHandle: {status}")
                self._mapped.clear()
        if mapping_started:
            reports = [None, None]
            dist.all_gather_object(reports, errors, group=self.group)
            if any(reports):
                raise RuntimeError(f"failed to unmap TP2 peer memory: {reports}")
        if self._local:
            with torch.cuda.device(self.device):
                for ptr in self._local:
                    status = self._hip.lib.hipFree(ptr)
                    if status:
                        errors.append(f"hipFree: {status}")
                self._local.clear()
        if errors:
            raise RuntimeError(f"failed to release TP2 memory: {errors}")

    def close(self):
        if self._ready:
            torch.cuda.synchronize(self.device)
            dist.barrier(group=self.group)
            self._ready = False
            self._release(True)
