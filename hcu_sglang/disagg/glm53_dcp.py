# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from hcu_sglang.utils.detection import is_hcu


def matches_glm53_channel_dcp(config):
    from hcu_sglang.layers.attention.hisparse import (
        _matches_channel_fp8,
        _matches_channel_w4a8,
        _matches_glm53_shape,
    )
    from hcu_sglang.layers.glm53_decode import model_matches

    return model_matches(config) and (
        _matches_channel_fp8(config)
        or (_matches_glm53_shape(config) and _matches_channel_w4a8(config))
    )


def around_dsa_dcp_overrides(original, cfg):
    if (
        cfg.dcp_size not in (2, 4, 8)
        or cfg.disaggregation_mode not in ("prefill", "decode")
        or cfg.disaggregation_transfer_backend != "mooncake"
        or cfg.quantization not in (None, "compressed-tensors")
        or cfg.enable_hisparse
        or cfg.enable_hierarchical_cache
        or not is_hcu()
    ):
        return original(cfg)

    from sglang.srt.arg_groups.model_override_base import model_config_of

    if not matches_glm53_channel_dcp(model_config_of(cfg).hf_config):
        return original(cfg)
    if cfg.speculative_eagle_topk not in (None, 1):
        raise ValueError("DSA DCP requires --speculative-eagle-topk 1.")

    overrides = {
        name: "flashmla_kv"
        for name in ("dsa_prefill_backend", "dsa_decode_backend")
        if getattr(cfg, name) is None
    }
    if cfg.dcp_replicate_q_proj is None and cfg.dcp_comm_backend == "a2a":
        overrides["dcp_replicate_q_proj"] = True
    return overrides
