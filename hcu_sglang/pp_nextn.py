# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from copy import copy
from dataclasses import replace
from types import MethodType

from hcu_sglang.utils.detection import is_hcu
from sglang.srt.arg_groups.model_override_base import ResolvedView, model_config_of
from sglang.srt.arg_groups.overrides import (
    declare_resolution,
    resolved_view,
    resolving_view,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def bundled_pp_nextn(cfg):
    if (
        cfg.pp_size == 1
        or cfg.speculative_algorithm != "EAGLE"
        or envs.SGLANG_ENABLE_PP_SPEC.get()
        or cfg.disaggregation_mode not in ("null", "prefill")
        or cfg.enable_multi_layer_eagle
        or cfg.speculative_eagle_topk != 1
        or cfg.speculative_draft_model_path != cfg.model_path
        or (cfg.speculative_draft_model_revision or "main") != (cfg.revision or "main")
    ):
        return False
    model = model_config_of(cfg)
    return model.num_nextn_predict_layers == 1 and model.hf_config.architectures[0] in (
        "GlmMoeDsaForCausalLM",
        "DeepseekV3ForCausalLM",
        "DeepseekV32ForCausalLM",
    )


def resolve_speculative(server_args, previous):
    result = previous(server_args)
    cfg = resolving_view(server_args)
    if bundled_pp_nextn(cfg):
        graph = cfg.cuda_graph_config
        for phase in Phase.ALL:
            if getattr(graph, phase).backend != Backend.DISABLED:
                if (phase, "backend") in server_args._cuda_graph_config_locked:
                    raise ValueError(f"PP NextN requires eager {phase}.")
                graph = with_phase(graph, phase, backend=Backend.DISABLED)
        if graph is not cfg.cuda_graph_config:
            declare_resolution(server_args, "hcu_pp_nextn", cuda_graph_config=graph)
    return result


def check_pipeline(original, cfg):
    if bundled_pp_nextn(cfg):
        if (cfg.speculative_draft_load_format or cfg.load_format) == "presharded":
            raise ValueError("The presharded draft loader requires all PP stages.")
        if cfg.disaggregation_mode == "null":
            return original(ResolvedView(cfg, {"speculative_algorithm": None}))
    return original(cfg)


def before_running_status(scheduler):
    cfg = resolved_view(scheduler.server_args)
    if cfg.disaggregation_mode != "null" or not bundled_pp_nextn(cfg):
        return
    scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
    scheduler.draft_worker.hcu_pp_nextn_ifb = True
    if scheduler.draft_worker._draft_worker is not None:
        from sglang.srt.utils.common import require_mlp_tp_gather

        backend = cfg.speculative_moe_a2a_backend or cfg.moe_a2a_backend
        scheduler.tp_worker.model_runner.hcu_pp_nextn_draft_gather = (
            require_mlp_tp_gather(
                moe_a2a_backend=backend,
            )
        )


def after_output_streamer(result, scheduler):
    if getattr(scheduler.draft_worker, "hcu_pp_nextn_ifb", False):
        scheduler.output_streamer.spec_algorithm = SpeculativeAlgorithm.EAGLE
    return result


def size_target_pool(original, configurator, kvc):
    if (
        kvc.pp_size > 1
        and not kvc.is_draft_worker
        and not kvc.pp_group.is_last_rank
        and bundled_pp_nextn(resolved_view(kvc.server_args))
    ):
        kvc = copy(kvc)
        kvc.spec_algorithm = SpeculativeAlgorithm.NONE
    return original(configurator, kvc)


def prepare_cp_inputs(model, batch, input_embeds=None, pp_proxy_tensors=None, **kwargs):
    if pp_proxy_tensors is not None:
        return input_embeds, batch.positions, {"pp_proxy_tensors": pp_proxy_tensors}
    if input_embeds is None:
        input_embeds = model.get_input_embeddings()(batch.input_ids)
    return input_embeds, batch.positions, {}


def after_target_model(result, model, *args, **kwargs):
    from sglang.srt.runtime_context import get_context

    if not model.pp_group.is_first_rank and bundled_pp_nextn(
        resolved_view(get_context().server_args)
    ):
        if not hasattr(model, "prepare_cp_inputs"):
            model.prepare_cp_inputs = MethodType(prepare_cp_inputs, model)
        if model.pp_group.is_last_rank and model.config.tie_word_embeddings:
            model.lm_head = model.model.embed_tokens
    return result


def can_skip_output(original, batch):
    if not original(batch):
        return False
    from sglang.srt.runtime_context import get_context

    return not bundled_pp_nextn(resolved_view(get_context().server_args))


def draft_extend_batch(batch):
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    draft_batch = replace(
        batch,
        spec_algorithm=SpeculativeAlgorithm.EAGLE,
        global_forward_mode=ForwardMode.EXTEND
        if batch.global_forward_mode is not None
        else None,
        is_extend_in_batch=True,
    )
    if not batch.forward_mode.is_decode():
        return draft_batch

    # IFB samples one target token per step. Fill the matching draft KV row
    # with (target hidden at i, token at i+1) before this bigram can be cached.
    size = len(batch.reqs)
    draft_batch.forward_mode = ForwardMode.EXTEND
    draft_batch.extend_num_tokens = size
    draft_batch.prefix_lens = [length - 1 for length in batch.seq_lens_cpu.tolist()]
    draft_batch.extend_lens = [1] * size
    draft_batch.extend_logprob_start_lens = [0] * size
    draft_batch.extend_input_logprob_token_ids = None
    draft_batch.return_logprob = False
    draft_batch.chunked_req = None
    draft_batch.chunked_req_next_prompt_token = None
    return draft_batch


def forward_batch(
    original,
    worker,
    batch,
    on_publish=None,
    grammar_barrier=None,
    pp_proxy_tensors=None,
):
    if not getattr(worker, "hcu_pp_nextn_ifb", False):
        return original(worker, batch, on_publish, grammar_barrier, pp_proxy_tensors)

    from sglang.srt.layers.moe.utils import (
        speculative_moe_a2a_backend_context,
        speculative_moe_backend_context,
    )
    from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
    from sglang.srt.speculative.spec_utils import draft_tp_context, spec_stage_span

    draft = worker._draft_worker
    result = worker.target_worker.forward_batch_generation(
        batch,
        pp_proxy_tensors=pp_proxy_tensors,
        capture_hidden_mode=CaptureHiddenMode.FULL if draft is not None else None,
        return_kv_loc_plan=draft is not None,
    )
    if draft is not None:
        plan, result.kv_loc_plan = result.kv_loc_plan, None
        with (
            draft_tp_context(draft.draft_owns_attention),
            speculative_moe_backend_context(),
            speculative_moe_a2a_backend_context(),
            spec_stage_span("draft_extend"),
        ):
            draft._draft_extend_for_prefill(
                draft_extend_batch(batch),
                result.logits_output.hidden_states,
                result.next_token_ids,
                result.logits_output.mm_input_embeds,
                kv_loc_plan=plan,
            )
    return result


def register_hooks():
    if not is_hcu():
        return
    from sglang.srt.arg_groups.resolution_hooks import register_resolution_hook
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    register_resolution_hook("handle_speculative_decoding")(resolve_speculative)
    for target, hook, kind in (
        (
            "sglang.srt.arg_groups.validation_hook.check_pipeline_parallel_compat",
            check_pipeline,
            HookType.AROUND,
        ),
        (
            "sglang.srt.model_executor.pool_configurator.DefaultPoolConfigurator.__init__",
            size_target_pool,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v2.DeepseekV2ForCausalLM.__init__",
            after_target_model,
            HookType.AFTER,
        ),
        (
            "sglang.srt.managers.scheduler_pp_mixin._pp_can_skip_output_comm",
            can_skip_output,
            HookType.AROUND,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.init_running_status",
            before_running_status,
            HookType.BEFORE,
        ),
        (
            "sglang.srt.managers.scheduler.Scheduler.init_output_streamer",
            after_output_streamer,
            HookType.AFTER,
        ),
        (
            "sglang.srt.speculative.eagle_worker_v2.EAGLEWorkerV2.forward_batch_generation",
            forward_batch,
            HookType.AROUND,
        ),
    ):
        HookRegistry.register(target, hook, kind)
