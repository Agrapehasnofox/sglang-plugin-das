# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.common import is_pin_memory_available
from hcu_sglang.utils.detection import is_hcu

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


@dataclass
class DraftPrefillPlan:
    complete: tuple[bool, ...]
    next_prompt_tokens: tuple[int | None, ...]
    request_indices: torch.Tensor
    local_rows: torch.Tensor
    local_query_lens: list[int]
    max_rank_rows: int
    gather_rows: torch.Tensor

    @property
    def num_queries(self) -> int:
        return self.request_indices.numel()

    @property
    def num_local_queries(self) -> int:
        return self.local_rows.numel()

    @classmethod
    def build(cls, lengths, complete, successors, cp_size, cp_rank, device):
        requests, local_rows, gather_locations = [], [], []
        counts = [0] * cp_size
        query_lens = [0] * len(complete)
        for i, (end, done) in enumerate(zip(accumulate(lengths), complete)):
            if done:
                row, owner = divmod(end - 1, cp_size)
                requests.append(i)
                gather_locations.append((owner, counts[owner]))
                counts[owner] += 1
                if owner == cp_rank:
                    local_rows.append(row)
                    query_lens[i] = 1
        max_rows = max(counts)
        pin = is_pin_memory_available(device)

        def indices(values):
            return torch.tensor(values, dtype=torch.long, pin_memory=pin).to(
                device, non_blocking=True
            )

        return cls(
            tuple(complete),
            tuple(successors),
            indices(requests),
            indices(local_rows),
            query_lens,
            max_rows,
            indices([rank * max_rows + row for rank, row in gather_locations]),
        )

    def select_local(self, value: torch.Tensor) -> torch.Tensor:
        if value.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
            return (
                value.view(torch.uint8)
                .index_select(0, self.local_rows)
                .view(value.dtype)
            )
        return value.index_select(0, self.local_rows)

    def gather(self, value: torch.Tensor) -> torch.Tensor:
        assert value.shape[0] == self.num_local_queries
        if self.num_queries == 0:
            return value
        from sglang.srt.distributed.device_communicators.pynccl_allocator import (
            use_symmetric_memory,
        )
        from sglang.srt.layers.dp_attention import is_allocation_symmetric
        from sglang.srt.runtime_context import get_parallel

        group = get_parallel().attn_cp_group
        padded = value.new_zeros((self.max_rank_rows, *value.shape[1:]))
        padded[: value.shape[0]].copy_(value)
        with use_symmetric_memory(group, disabled=not is_allocation_symmetric()):
            gathered = value.new_empty(
                (group.world_size * self.max_rank_rows, *value.shape[1:])
            )
        group.all_gather_into_tensor(gathered, padded)
        return gathered.index_select(0, self.gather_rows)

    def scatter_requests(self, value: torch.Tensor, fill_value=0) -> torch.Tensor:
        result = value.new_full((len(self.complete), *value.shape[1:]), fill_value)
        return result.index_copy_(0, self.request_indices, value)


def get_draft_prefill_plan(forward_batch) -> DraftPrefillPlan | None:
    spec_info = getattr(forward_batch, "spec_info", None)
    return getattr(spec_info, "prefill_plan", None)


def _projection_supports_tail_rows(proj) -> bool:
    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW8A8Fp8,
        CompressedTensorsW8A8Int8,
    )
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    scheme = getattr(proj, "scheme", None)
    if isinstance(scheme, (CompressedTensorsW8A8Fp8, CompressedTensorsW8A8Int8)):
        return (
            str(scheme.strategy) == "channel"
            and not scheme.is_static_input_scheme
        )
    qmethod = getattr(proj, "quant_method", None)
    if isinstance(qmethod, UnquantizedLinearMethod):
        weight = getattr(proj, "weight", None)
        return getattr(weight, "dtype", None) == torch.bfloat16
    from hcu_sglang.layers.quantization.slimquant_w4a8 import (
        SlimQuantW4A8Int8LinearMethod,
    )

    return isinstance(qmethod, SlimQuantW4A8Int8LinearMethod)


def supports_tail_row_quantization(model_body) -> bool:
    from sglang.srt.runtime_context import get_model

    attn, experts = model_body.decoder.self_attn, model_body.decoder.mlp.experts
    projections = (attn.fused_qkv_a_proj_with_mqa, attn.q_b_proj, attn.o_proj)
    quant, method = experts.quant_config, experts.quant_method
    if quant is None:
        return (
            get_model().quantization
            in (
                "slimquant_w4a8_marlin",
                "slimquant_w4a8",
                "compressed_tensors",
                "compressed-tensors",
            )
            and getattr(getattr(experts, "w13_weight", None), "dtype", None)
            == torch.bfloat16
            and getattr(getattr(experts, "w2_weight", None), "dtype", None)
            == torch.bfloat16
            and all(
                getattr(getattr(p, "weight", None), "dtype", None)
                == torch.bfloat16
                for p in projections
            )
        )

    quant_name = quant.get_name()
    if quant_name == "compressed_tensors":
        from sglang.srt.layers.quantization.compressed_tensors.schemes import (
            CompressedTensorsW8A8Fp8MoE,
        )
        from hcu_sglang.layers.quantization.compressed_moe_marlin import (
            CompressedTensorsW8A8Int8MarlinMoEMethod,
        )
        from hcu_sglang.layers.quantization.compressed_w4a8 import (
            _HCUW4A8Int8MoEMethod,
        )
        from hcu_sglang.layers.quantization.compressed_w4a8_int8_moe import (
            HCUCompressedTensorsW4A8Int8MoE,
        )
        from hcu_sglang.layers.quantization.compressed_w4a8_tp import (
            HCUCompressedTensorsW4A8Int8DynamicMoE,
        )
        from hcu_sglang.layers.quantization.compressed_w8a8_int8_moe import (
            CompressedTensorsW8A8Int8MoE,
        )

        if not all(_projection_supports_tail_rows(p) for p in projections):
            return False
        if isinstance(
            method,
            (_HCUW4A8Int8MoEMethod, CompressedTensorsW8A8Int8MarlinMoEMethod),
        ):
            return True
        scheme = getattr(experts, "scheme", None)
        if isinstance(
            scheme,
            (
                HCUCompressedTensorsW4A8Int8MoE,
                HCUCompressedTensorsW4A8Int8DynamicMoE,
            ),
        ):
            return True
        return (
            isinstance(
                scheme, (CompressedTensorsW8A8Fp8MoE, CompressedTensorsW8A8Int8MoE)
            )
            and str(scheme.weight_quant.strategy) == "channel"
            and not scheme.static_input_scales
        )

    if quant_name not in ("slimquant_w4a8_marlin", "slimquant_w4a8") or getattr(
        experts, "use_w4a16_marlin", False
    ):
        return False

    from hcu_sglang.layers.quantization.compressed_moe_marlin import (
        CompressedTensorsW8A8Int8MarlinMoEMethod,
    )
    from hcu_sglang.layers.quantization.slimquant_w4a8 import (
        SlimQuantW4A8Int8MoEMethod,
    )
    from hcu_sglang.layers.quantization.slimquant_w4a8_marlin import (
        HCUW4A8Int8DeepEPMoEMethod,
        SlimQuantW4A8Int8AiterMoEMethod,
        SlimQuantW4A8Int8MarlinMoEMethod,
        SlimQuantW4A8Int8TritonMoEMethod,
        _use_int4_w4a8,
        _use_lightop_w4a8_marlin_moe,
    )

    if not all(_projection_supports_tail_rows(p) for p in projections):
        return False
    if isinstance(
        method,
        (
            CompressedTensorsW8A8Int8MarlinMoEMethod,
            HCUW4A8Int8DeepEPMoEMethod,
            SlimQuantW4A8Int8MoEMethod,
        ),
    ):
        return True
    create_weights = getattr(type(method), "create_weights", None)
    if create_weights is SlimQuantW4A8Int8MarlinMoEMethod.create_weights:
        return not getattr(experts, "deprecate_flag", False) or (
            _use_int4_w4a8 or _use_lightop_w4a8_marlin_moe
        )
    return create_weights in (
        SlimQuantW4A8Int8AiterMoEMethod.create_weights,
        SlimQuantW4A8Int8TritonMoEMethod.create_weights,
    )


def _has_lplb_solver(layer_id: int) -> bool:
    from hcu_sglang.eplb.lplb_solver import (
        get_global_lplb_solver as get_hcu_lplb_solver,
    )

    if get_hcu_lplb_solver(layer_id) is not None:
        return True
    try:
        from sglang.srt.eplb.lplb_solver import get_global_lplb_solver
    except ImportError:
        return False
    return get_global_lplb_solver(layer_id) is not None


def maybe_plan_draft_prefill(
    batch: ScheduleBatch, runner: ModelRunner, *, topk: int, hidden_before_norm: bool
) -> DraftPrefillPlan | None:
    if not is_hcu() or not envs.SGLANG_GLM_DRAFT_PREFILL_TAIL_ROWS.get():
        return None

    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
    from sglang.srt.layers.cp.interleave import InterleaveCPStrategy
    from sglang.srt.layers.cp.padding import get_cp_padding_align_size
    from sglang.srt.layers.cp.utils import enable_cp_v2, get_cp_strategy
    from sglang.srt.layers.moe.utils import get_deepep_mode, get_moe_a2a_backend
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.runner.eager_runner import EagerRunner
    from sglang.srt.runtime_context import get_exec, get_parallel, get_spec
    from sglang.srt.utils.common import ceil_align
    from hcu_sglang.layers.moe.mega_moe import get_hcu_mega_moe_runtime

    model, backend, args = runner.model, runner.attn_backend, runner.server_args
    lengths = batch.extend_lens
    complete = getattr(batch, "draft_prefill_complete", None)
    successors = getattr(batch, "draft_prefill_next_prompt_tokens", None)
    parallel, spec, execution = get_parallel(), get_spec(), get_exec()
    cp = parallel.attn_cp_size
    if not (
        args.disaggregation_mode == "prefill"
        and type(model).__name__ == "GlmMoeDsaForCausalLMNextN"
        and (model.config.hidden_size, model.config.num_hidden_layers) == (6144, 78)
        and runner.layer_info.num_effective_layers == 1
        and parallel.tp_size == cp == parallel.moe_ep_size == 8
        and parallel.attn_tp_size == parallel.moe_tp_size == parallel.pp_size == 1
        and parallel.attn_dp_size == parallel.moe_dp_size == 1
        and not parallel.dcp_enabled
        and parallel.attn_cp_group.ranks == parallel.moe_ep_group.ranks
        and batch.forward_mode == ForwardMode.EXTEND
        and enable_cp_v2()
        and isinstance(get_cp_strategy(), InterleaveCPStrategy)
        and getattr(parallel, "dsa_prefill_cp_mode", "round-robin-split")
        == "round-robin-split"
        and complete
        and lengths
        and min(lengths) >= cp
        and not (
            args.enable_torch_compile
            or args.enable_lora
            or execution.overlap.enable_two_batch_overlap
        )
        and (
            runner.prefill_cuda_graph_runner is None
            or isinstance(runner.prefill_cuda_graph_runner, EagerRunner)
        )
        and isinstance(backend, DeepseekSparseAttnBackend)
        and not backend.enable_auto_select_prefill_impl
        and backend.dsa_prefill_impl == "flashmla_sparse"
        and backend.dsa_topk_backend.is_sgl_kernel()
        and backend.hisparse_coordinator is None
        and backend.dsa_kv_cache_store_fp8
        and backend.kv_cache_dim == 656
        and runner.dtype == torch.bfloat16
        and not (
            batch.is_prefill_only
            or hidden_before_norm
            or spec.enable_multi_layer_eagle
            or spec.speculative_use_rejection_sampling
        )
        and topk == 1
        and batch.input_embeds is None
        and not any(req.multimodal_inputs is not None for req in batch.reqs)
        and not (
            execution.features.enable_return_indexer_topk
            or execution.features.enable_return_routed_experts
        )
        and not model.logits_processor.use_tp_lm_head_all_to_all
        and execution.moe.ep_dispatch_algorithm in (None, "static")
        and not (
            execution.moe.enable_eplb or envs.SGLANG_SIMULATED_EXPERT_BALANCE.get()
        )
    ):
        return None

    decoder = model.model.decoder
    experts, a2a = decoder.mlp.experts, get_moe_a2a_backend()
    if a2a.is_megamoe():
        rank_rows = ceil_align(
            (sum(lengths) + cp - 1) // cp, get_cp_padding_align_size()
        )
        if not (
            getattr(experts, "_mega_moe_weights_built", False)
            and getattr(experts, "_mega_moe_hcu_w4a8_weights", False)
            and get_hcu_mega_moe_runtime() == "megamoe"
            and rank_rows
            <= envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
        ):
            return None
    elif not (a2a.is_deepep() and get_deepep_mode().resolve(True).is_normal()):
        return None
    if _has_lplb_solver(decoder.mlp.layer_id) or not supports_tail_row_quantization(
        model.model
    ):
        return None
    return DraftPrefillPlan.build(
        lengths, complete, successors, cp, parallel.attn_cp_rank, batch.input_ids.device
    )


def _ensure_dataclass_field(cls, name: str, tp: object, default: object) -> None:
    from hcu_sglang.forward_batch import _ensure_dataclass_fields

    _ensure_dataclass_fields(cls, {name: (tp, default)})


def register_hooks() -> None:
    if not is_hcu():
        return
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.models.deepseek_nextn import DeepseekModelNextN
    from sglang.srt.speculative.eagle_info import EagleDraftExtendInput

    _ensure_dataclass_field(
        EagleDraftExtendInput,
        "prefill_plan",
        Optional[DraftPrefillPlan],
        None,
    )
    _ensure_dataclass_field(
        GenerationBatchResult,
        "prefill_output_valid",
        Optional[tuple[bool, ...]],
        None,
    )
    DeepseekModelNextN.supports_tail_row_quantization = (
        supports_tail_row_quantization
    )
