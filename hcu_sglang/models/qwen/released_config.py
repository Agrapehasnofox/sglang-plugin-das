# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy


MODEL_TYPE = "qwen4_moe"
ARCHITECTURE = "Qwen4MoeForConditionalGeneration"


def normalize_released_config(raw):
    if raw.get("model_type") != MODEL_TYPE:
        return None

    normalized = deepcopy(raw)
    normalized["model_type"] = "qwen4_exp"
    normalized["architectures"] = [
        "Qwen4ExpForConditionalGeneration" if name == ARCHITECTURE else name
        for name in normalized.get("architectures") or ()
    ]
    text = normalized["text_config"]
    text["model_type"] = "qwen4_exp_text"
    text["source_model_type"] = MODEL_TYPE
    vision = normalized.get("vision_config")
    if isinstance(vision, dict):
        vision["model_type"] = "qwen4_exp"
    return normalized


def around_parse(original, self, model, trust_remote_code, revision=None, **kwargs):
    from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig
    from transformers import PretrainedConfig

    try:
        raw, unused_kwargs = PretrainedConfig.get_config_dict(
            model, revision=revision, **kwargs
        )
    except OSError:
        return original(
            self, model, trust_remote_code, revision=revision, **kwargs
        )
    normalized = normalize_released_config(raw)
    if normalized is None:
        return original(
            self, model, trust_remote_code, revision=revision, **kwargs
        )

    config = Qwen4ExpConfig.from_dict(normalized, **unused_kwargs)
    config._name_or_path = str(model)
    return config


def register_hooks():
    from sglang.srt.configs import qwen4_exp
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from transformers import AutoConfig
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    if hasattr(qwen4_exp, "normalize_qwen4_config_dict"):
        return

    class Qwen4MoeConfig(qwen4_exp.Qwen4ExpConfig):
        model_type = MODEL_TYPE

        @classmethod
        def from_dict(cls, config_dict, **kwargs):
            config_dict = {**config_dict, "model_type": cls.model_type}
            return qwen4_exp.Qwen4ExpConfig.from_dict(
                normalize_released_config(config_dict), **kwargs
            )

    if MODEL_TYPE not in CONFIG_MAPPING:
        AutoConfig.register(MODEL_TYPE, Qwen4MoeConfig)

    HookRegistry.register(
        "sglang.srt.utils.hf_transformers.config.HfModelConfigParser.parse",
        around_parse,
        HookType.AROUND,
    )
