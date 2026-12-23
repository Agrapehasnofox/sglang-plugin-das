# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def around_resolve_hf_chat_template(original, self, tokenizer_manager):
    template = original(self, tokenizer_manager)
    if template or tokenizer_manager.tokenizer is None:
        return template

    model_path = tokenizer_manager.model_path
    if not model_path:
        return template
    path = Path(model_path) / "chat_template.json"
    if not path.is_file():
        return template

    with path.open(encoding="utf-8") as stream:
        config = json.load(stream)
    value = config.get("chat_template") if isinstance(config, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must contain a non-empty string chat_template")

    logger.info("Loaded HuggingFace chat template from %s", path)
    return value


def register_hooks() -> None:
    from hcu_sglang.utils.detection import is_hcu

    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(
        "sglang.srt.parser.template_manager.TemplateManager._resolve_hf_chat_template",
        around_resolve_hf_chat_template,
        HookType.AROUND,
    )
