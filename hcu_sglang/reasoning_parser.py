# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

_TARGET = (
    "sglang.srt.parser.reasoning_parser."
    "BaseReasoningFormatDetector._detect_and_parse_impl"
)


def _is_hcu() -> bool:
    from hcu_sglang.utils.detection import is_hcu

    return is_hcu()


def around_detect_and_parse_impl(original, self, text: str):
    if not _is_hcu():
        return original(self, text)

    from sglang.srt.parser.reasoning_parser import (
        HunyuanDetector,
        StreamingParseResult,
    )

    if not isinstance(self, HunyuanDetector):
        return original(self, text)

    in_reasoning = self._in_reasoning or self.think_start_token in text
    if not in_reasoning:
        return original(self, text)

    think_start_text = self.think_start_token + self.think_start_self_label
    processed_text = text
    while processed_text.startswith(think_start_text):
        processed_text = processed_text[len(think_start_text) :]

    if self.think_end_token and self.think_end_token in processed_text:
        reasoning_text, normal_text = processed_text.split(
            self.think_end_token, maxsplit=1
        )
        return StreamingParseResult(
            normal_text=normal_text,
            reasoning_text=reasoning_text,
        )

    return original(self, text)


def register_hooks() -> None:
    if not _is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    HookRegistry.register(_TARGET, around_detect_and_parse_impl, HookType.AROUND)
