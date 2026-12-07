from argparse import ArgumentParser
from contextlib import ExitStack
from datetime import timedelta
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from hcu_sglang.kernels.communication.tp2_gemma_quant import AllReduceGemmaRMSNormPerTokenQuant


WIDTH = 5120
EPS = 1e-6
DEFAULT_NORM_WEIGHT = "model.language_model.layers.0.post_attention_layernorm.weight"


def inputs(rows, device, rank, step, random_inputs=False):
    if random_inputs:
        generator = torch.Generator(device=device)
        generator.manual_seed(3463 + step + 541 * rank)
        partial = torch.randn(
            rows, WIDTH, device=device, dtype=torch.bfloat16, generator=generator
        )
        generator.manual_seed(5303 + step)
        residual = torch.randn(
            rows, WIDTH, device=device, dtype=torch.bfloat16, generator=generator
        )
        return partial, residual
    row = torch.arange(rows, device=device)[:, None]
    col = torch.arange(WIDTH, device=device)[None, :]
    partial = ((col * (rank + 1) + row + 3 * step) % 11 - 5) * 0.25
    residual = ((col + row * 2 + step) % 7 - 3) * 0.125
    return partial.bfloat16(), residual.bfloat16()


def split_reference(x, residual, weight, fp8, group):
    from lightop.quant import per_token_quant_fp8, per_token_quant_int8
    from sgl_kernel import gemma_fused_add_rmsnorm

    reduced = x.clone()
    dist.all_reduce(reduced, group=group)
    updated = residual.clone()
    gemma_fused_add_rmsnorm(reduced, updated, weight, EPS)
    if fp8:
        codes, scales = per_token_quant_fp8(reduced, dtype=torch.float8_e4m3fn)
    else:
        codes, scales = per_token_quant_int8(reduced)
    return codes, scales, updated, reduced


def quant_codes(tensor):
    if tensor.dtype == torch.int8:
        return tensor.short()
    bits = tensor.view(torch.uint8).short()
    return torch.where(bits < 128, bits, 128 - bits)


def check(outputs, expected, group, label, random_inputs):
    if len(outputs) == 2:
        names = ("norm", "residual")
        expected = (expected[3], expected[2])
    else:
        names = ("q", "scale", "residual", "norm")
    counts = {}
    for name, value, reference in zip(names, outputs, expected):
        peer = value.view(torch.uint8).clone()
        dist.broadcast(peer, src=0, group=group)
        counts[name + "_peer"] = torch.count_nonzero(
            peer != value.view(torch.uint8)
        ).item()
        if value.dtype != reference.dtype or value.shape != reference.shape:
            counts[name + "_metadata"] = True
        else:
            bits_dtype = {torch.float32: torch.int32, torch.bfloat16: torch.int16}.get(
                value.dtype, torch.uint8
            )
            counts[name + "_reference"] = (
                (value.view(bits_dtype) != reference.view(bits_dtype))
                .count_nonzero()
                .item()
            )
            if name == "norm":
                observed_bits = value.view(torch.int16).int()
                expected_bits = reference.view(torch.int16).int()
                observed = torch.where(observed_bits < 0, -32768 - observed_bits, observed_bits)
                reference_codes = torch.where(expected_bits < 0, -32768 - expected_bits, expected_bits)
                counts["max_norm_ulp"] = (observed - reference_codes).abs().max().item()
                counts["max_norm_error"] = (value.float() - reference.float()).abs().max().item()
    if len(outputs) != 2:
        counts["max_code_delta"] = (
            (quant_codes(outputs[0]) - quant_codes(expected[0])).abs().max().item()
        )
        counts["max_scale_delta"] = (outputs[1] - expected[1]).abs().max().item()
    reports = [None, None]
    dist.all_gather_object(reports, counts)
    if dist.get_rank() == 0:
        print(json.dumps(dict(case=label, ranks=reports)), flush=True)
    for result in reports:
        errors = dict(result)
        if random_inputs and "q_reference" in errors:
            errors.pop("q_reference")
            errors["max_code_delta"] = errors["max_code_delta"] > 1
        if random_inputs and "norm_reference" in errors:
            errors.pop("norm_reference")
            errors.pop("max_norm_error")
            errors["max_norm_ulp"] = errors["max_norm_ulp"] > 1
        if any(errors.values()):
            return False
    return True


def load_weight(model, device, key):
    from safetensors import safe_open

    index = json.loads((model / "model.safetensors.index.json").read_text())
    with safe_open(model / index["weight_map"][key], framework="pt") as shard:
        return shard.get_tensor(key).to(device)


def main():
    parser = ArgumentParser(
        description="Run via torchrun --standalone --nproc-per-node 2"
    )
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 9, 81, 161, 2048, 2049])
    parser.add_argument("--dtype", choices=("int8", "fp8"), default="int8")
    parser.add_argument("--all-outputs", action="store_true")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Use a checkpoint norm weight and random BF16 inputs",
    )
    parser.add_argument("--norm-weight", default=DEFAULT_NORM_WEIGHT)
    args = parser.parse_args()

    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    fp8 = args.dtype == "fp8"
    with ExitStack() as cleanup:
        dist.init_process_group("gloo", timeout=timedelta(minutes=3))
        cleanup.callback(dist.destroy_process_group)
        if dist.get_world_size() != 2:
            raise ValueError("This test requires exactly two local ranks")
        group = dist.new_group(backend="nccl", timeout=timedelta(minutes=3))
        cleanup.callback(dist.destroy_process_group, group)
        from sgl_kernel.layernorm import _resolve_fused_add_impl

        norm_backend = _resolve_fused_add_impl()
        norm_input_dtype = {"triton": torch.bfloat16, "lightop": torch.float32}[norm_backend]
        if rank == 0:
            print(f"Gemma reference backend={norm_backend}, norm_input_dtype={norm_input_dtype}", flush=True)
        comm = AllReduceGemmaRMSNormPerTokenQuant(
            dist.group.WORLD,
            device,
            quant_dtype=torch.float8_e4m3fn if fp8 else torch.int8,
            weight_dtype=torch.bfloat16,
            norm_input_dtype=norm_input_dtype,
        )
        cleanup.callback(comm.close)
        random_inputs = args.checkpoint is not None
        modes = [("quant", {})]
        if args.all_outputs:
            modes += [
                ("quant-and-norm", {"emit_bf16": True}),
                ("norm", {"quantize": False}),
            ]
        failed = []
        weight = (
            load_weight(args.checkpoint, device, args.norm_weight)
            if random_inputs
            else ((torch.arange(WIDTH, device=device) % 5 - 2) * 0.125).bfloat16()
        )
        for rows in args.rows:
            x, residual = inputs(rows, device, rank, 0, random_inputs)
            if rank == 0:
                offset_view = x.new_empty(x.numel() + 1)[1:].view_as(x)
                offset_view.copy_(x)
                x = offset_view
            with torch.no_grad():
                reference = split_reference(x, residual, weight, fp8, group)
                actual = [
                    comm.try_forward(x, residual, weight, EPS, **kwargs)
                    for _, kwargs in modes
                ]
                decisions = [None, None]
                dist.all_gather_object(decisions, all(value is not None for value in actual))
                if decisions != [True, True]:
                    raise AssertionError(f"Independently aligned input storage, rank decisions: {decisions}")
                for (mode, _), value in zip(modes, actual):
                    case = (rows, args.dtype, "eager", mode)
                    if not check(value, reference, group, case, random_inputs):
                        failed.append(case)
                torch.cuda.synchronize()
                dist.barrier()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = [
                        comm.try_forward(x, residual, weight, EPS, **kwargs)
                        for _, kwargs in modes
                    ]
                for step in (1, 2):
                    changed, changed_residual = inputs(
                        rows, device, rank, step, random_inputs
                    )
                    x.copy_(changed)
                    residual.copy_(changed_residual)
                    reference = split_reference(x, residual, weight, fp8, group)
                    graph.replay()
                    for (mode, _), value in zip(modes, captured):
                        case = (rows, args.dtype, "graph", step, mode)
                        if not check(value, reference, group, case, random_inputs):
                            failed.append(case)
                comm.check_quant_status()
            if rank == 0:
                print(
                    f"{args.dtype} M={rows} checked eager and 2 changed-input graph replays on both ranks",
                    flush=True,
                )
        if failed:
            raise AssertionError(f"Reference or cross-rank check failed: {failed}")


if __name__ == "__main__":
    main()
