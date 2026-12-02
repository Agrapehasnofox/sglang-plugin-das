import logging

STRATEGY = "gdn_ssm_replay"
CLI_FLAG = "--enable-gdn-ssm-replay"
_ENABLED_ATTR = "_hcu_enable_gdn_ssm_replay"
VERIFY_TOKENS = 4
SSM_BYTES_PER_LAYER = 24 * 128 * 128 * 4
CONV_BYTES_PER_LAYER = 5120 * 3 * 2
SCRATCH_BYTES_PER_LAYER = VERIFY_TOKENS * (8 * 128 + 24 * 128 + 24) * 4 + 5120 * 6 * 2
_GIB = 1 << 30
logger = logging.getLogger(__name__)


def selected(server_args):
    return getattr(server_args, _ENABLED_ATTR, False)


def enabled():
    from sglang.srt.runtime_context import get_context

    try:
        args = get_context().server_args
    except ValueError:
        return False
    return selected(args)


def add_cli_flag(parser):
    if CLI_FLAG not in parser._option_string_actions:
        parser.add_argument(
            CLI_FLAG, dest=_ENABLED_ATTR, action="store_true",
            help="Enable the HCU GDN SSM replay path for fixed-width speculative verify.",
        )


def configure_from_cli(server_args, args):
    if not selected(args):
        return
    _validate_replay_mode(args)
    setattr(server_args, _ENABLED_ATTR, True)


def _validate_replay_mode(cfg):
    if cfg.speculative_algorithm not in ("EAGLE", "NEXTN"):
        raise ValueError(f"{CLI_FLAG} requires EAGLE/NEXTN speculative decoding")
    if (
        cfg.speculative_num_steps,
        cfg.speculative_eagle_topk,
        cfg.speculative_num_draft_tokens,
    ) != (3, 1, VERIFY_TOKENS):
        raise ValueError(
            f"{CLI_FLAG} requires --speculative-num-steps 3, --speculative-eagle-topk 1 "
            f"and --speculative-num-draft-tokens {VERIFY_TOKENS}"
        )
    if cfg.speculative_adaptive:
        raise ValueError(f"{CLI_FLAG} requires a fixed VERIFY width")
    if cfg.disable_radix_cache:
        if cfg.mamba_radix_cache_strategy not in ("auto", "no_buffer"):
            raise ValueError(
                f"{CLI_FLAG} with --disable-radix-cache requires the default cache strategy or no_buffer"
            )
    elif cfg.mamba_radix_cache_strategy != "extra_buffer_lazy" or cfg.disable_overlap_schedule:
        raise ValueError(
            f"{CLI_FLAG} with Radix requires --mamba-radix-cache-strategy extra_buffer_lazy and overlap scheduling"
        )


def validate_config(cfg):
    _validate_replay_mode(cfg)
    if cfg.tp_size != 2 or cfg.pp_size != 1 or cfg.attn_cp_size != 1 or cfg.enable_dp_attention:
        raise ValueError(f"{STRATEGY} requires TP2, PP1, attention CP1 and no DP attention")
    if cfg.page_size != 64:
        raise ValueError(f"{STRATEGY} requires --page-size 64")
    if cfg.enable_linear_replayssm or cfg.enable_linear_replayssm_spec:
        raise ValueError(f"{STRATEGY} owns the VERIFY work area and requires other ReplaySSM flags off")
    if (
        cfg.disaggregation_mode != "null"
        or cfg.enable_hierarchical_cache
        or cfg.enable_int8_mamba_checkpoint
        or cfg.enable_unified_memory
        or cfg.enable_mixed_chunk
        or cfg.enable_mis
    ):
        raise ValueError(f"{STRATEGY} requires local FP32 state pools and unmixed VERIFY batches")
    if cfg.mamba_ssm_dtype not in (None, "float32"):
        raise ValueError(f"{STRATEGY} requires FP32 SSM")


def validate_resolution(server_args, previous):
    previous(server_args)
    if not selected(server_args):
        return
    import torch

    from sglang.srt.arg_groups.model_override_base import model_config_of
    from sglang.srt.arg_groups.overrides import resolving_view
    from sglang.srt.utils import get_bool_env_var

    cfg = resolving_view(server_args)
    validate_config(cfg)
    hf_config = model_config_of(cfg).hf_config
    architectures = getattr(hf_config, "architectures", None)
    if not architectures or architectures[0] not in (
        "Qwen3_5ForCausalLM", "Qwen3_5ForConditionalGeneration",
    ):
        raise ValueError(f"{STRATEGY} currently supports Qwen GDN only")
    text = getattr(hf_config, "text_config", hf_config)
    shape = (
        text.linear_num_key_heads, text.linear_num_value_heads,
        text.linear_key_head_dim, text.linear_value_head_dim,
        text.linear_conv_kernel_dim,
    )
    if shape != (16, 48, 128, 128, 4):
        raise ValueError(f"{STRATEGY} has unsupported GDN layout: {shape}")
    if (
        get_bool_env_var("SGLANG_HCU_QWEN_GDN_RMS_INT8_FUSION")
        or get_bool_env_var("SGLANG_HCU_QWEN_GDN_RMS_FP8_FUSION")
    ):
        raise ValueError(f"{STRATEGY} requires the other GDN forward overlays off")
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError(f"{STRATEGY} requires HIP")
    device_arches = {
        torch.cuda.get_device_properties(i).gcnArchName.split(":", 1)[0]
        for i in range(torch.cuda.device_count())
    }
    if device_arches not in ({"gfx936"}, {"gfx938"}):
        raise RuntimeError(f"{STRATEGY} requires all visible HIP devices to be gfx936 or all gfx938")


def check_geometry(params):
    import torch

    shape = params.shape
    if (
        params.is_kda
        or tuple(shape.temporal) != (24, 128, 128)
        or tuple(shape.conv) != ((5120, 3),)
        or getattr(shape, "num_k_heads_per_tp", None) != 8
        or params.dtype.temporal != torch.float32
        or params.dtype.conv != torch.bfloat16
    ):
        raise ValueError(f"{STRATEGY} requires 8 Q/K heads, 24 V heads, D128, FP32 SSM and BF16 Conv")


def state_bytes(slots, requests, layers, extra_per_slot=0):
    persistent = layers * (SSM_BYTES_PER_LAYER + CONV_BYTES_PER_LAYER) + extra_per_slot
    return (slots + 1) * persistent + (requests + 1) * layers * SCRATCH_BYTES_PER_LAYER


def plan_budget(available, fraction, slots, requested, ratio, layers, extra_per_slot=0):
    limit = requested if requested is not None else 4096

    def cost(count):
        return state_bytes(count, min(count // ratio, limit), layers, extra_per_slot)

    if slots is None:
        budget = int(available * fraction / (1 + fraction))
        lo, hi = 0, budget // (layers * (SSM_BYTES_PER_LAYER + CONV_BYTES_PER_LAYER))
        if ratio == 1 and requested is not None:
            hi = min(hi, requested)
        while lo < hi:
            middle = (lo + hi + 1) // 2
            if cost(middle) <= budget:
                lo = middle
            else:
                hi = middle - 1
        slots = lo

    running = min(slots // ratio, limit)
    charged = cost(slots)
    if running <= 0 or charged >= available:
        raise RuntimeError(
            f"{STRATEGY} has insufficient Mamba/KV memory: {slots=} {running=} "
            f"{charged=} {available=}"
        )
    return slots, running, charged


def around_memory_budget(original, config, total_rest_memory):
    if not enabled() or config.is_draft_worker:
        return original(config, total_rest_memory)
    from sglang.srt.runtime_context import get_context, get_schedule

    if config.hybrid_gdn_config is None or config.pp_size != 1 or config.attn_dp_size != 1:
        raise ValueError(f"{STRATEGY} requires a GDN cache, PP1 and attention DP1")
    check_geometry(config.mambaish_config.mamba2_cache_params)
    schedule = get_schedule()
    slots, running, charged = plan_budget(
        int(total_rest_memory * _GIB), schedule.mamba_full_memory_ratio,
        schedule.max_mamba_cache_size, schedule.max_running_requests,
        config._calculate_mamba_ratio(), len(config._get_mamba_layer_ids_for_req_pool()),
        config.extra_mamba_cache_bytes_per_req,
    )
    get_context().override(STRATEGY, max_mamba_cache_size=slots)
    logger.info("%s: Mamba slots=%d, max requests before KV cap=%d, reserved bytes=%d",
                STRATEGY, slots, running, charged)
    return total_rest_memory - charged / _GIB


def allocate(pool, layers, requests, device):
    import torch

    steps = (layers, requests + 1, VERIFY_TOKENS)
    pool.log4_k = torch.empty((*steps, 8, 128), dtype=torch.float32, device=device)
    pool.log4_delta = torch.empty((*steps, 24, 128), dtype=torch.float32, device=device)
    pool.log4_decay = torch.empty((*steps, 24), dtype=torch.float32, device=device)
    pool.log4_conv = torch.empty((layers, requests + 1, 5120, 6), dtype=torch.bfloat16, device=device)
    strides = pool.log4_conv.stride()
    return pool.log4_conv.as_strided((*steps, 5120, 3), (*strides[:2], 1, strides[2], 1))
