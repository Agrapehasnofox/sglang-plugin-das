# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hcu_sglang import reasoning_parser


@dataclass
class _FakeStreamingParseResult:
    normal_text: str = ""
    reasoning_text: str = ""


class _FakeBaseDetector:
    def __init__(
        self,
        think_start_token: str = "<think>",
        think_end_token: str = "</think>",
        tool_start_token: str | None = "<tool_calls>",
        in_reasoning: bool = False,
    ):
        self.think_start_token = think_start_token
        self.think_end_token = think_end_token
        self.think_start_self_label = ""
        self.tool_start_token = tool_start_token
        self._in_reasoning = in_reasoning
        self.previous_content = ""


class _FakeHunyuanDetector(_FakeBaseDetector):
    pass


class _FakeOtherDetector(_FakeBaseDetector):
    pass


class HunyuanReasoningParserTests(unittest.TestCase):
    def _fake_module(self):
        return SimpleNamespace(
            HunyuanDetector=_FakeHunyuanDetector,
            StreamingParseResult=_FakeStreamingParseResult,
        )

    def test_splits_at_think_end_when_tool_calls_draft_appears_inside_think(self):
        detector = _FakeHunyuanDetector()
        original = Mock()
        text = (
            "<think>\n"
            "Draft: <tool_calls>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Beijing\"}}]</tool_calls>\n"
            "</think>\n"
            "<tool_calls>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Beijing\"}}]</tool_calls>"
        )
        with (
            patch.object(reasoning_parser, "_is_hcu", return_value=True),
            patch.dict(sys.modules, {"sglang.srt.parser.reasoning_parser": self._fake_module()}),
        ):
            result = reasoning_parser.around_detect_and_parse_impl(original, detector, text)

        original.assert_not_called()
        self.assertIn("Draft: <tool_calls>", result.reasoning_text)
        self.assertEqual(
            result.normal_text.strip(),
            '<tool_calls>[{"name": "get_weather", "arguments": {"city": "Beijing"}}]</tool_calls>',
        )

    def test_supports_suffixed_hunyuan_think_tokens(self):
        detector = _FakeHunyuanDetector(
            think_start_token="<think:opensource>",
            think_end_token="</think:opensource>",
        )
        original = Mock()
        text = (
            "<think:opensource>draft <tool_calls>x</tool_calls></think:opensource>"
            "<tool_calls>real</tool_calls>"
        )
        with (
            patch.object(reasoning_parser, "_is_hcu", return_value=True),
            patch.dict(sys.modules, {"sglang.srt.parser.reasoning_parser": self._fake_module()}),
        ):
            result = reasoning_parser.around_detect_and_parse_impl(original, detector, text)

        original.assert_not_called()
        self.assertEqual(result.reasoning_text, "draft <tool_calls>x</tool_calls>")
        self.assertEqual(result.normal_text, "<tool_calls>real</tool_calls>")

    def test_delegates_when_think_end_is_missing(self):
        detector = _FakeHunyuanDetector()
        sentinel = _FakeStreamingParseResult(normal_text="<tool_calls>real</tool_calls>", reasoning_text="thought")
        original = Mock(return_value=sentinel)
        text = "<think>thought<tool_calls>real</tool_calls>"
        with (
            patch.object(reasoning_parser, "_is_hcu", return_value=True),
            patch.dict(sys.modules, {"sglang.srt.parser.reasoning_parser": self._fake_module()}),
        ):
            result = reasoning_parser.around_detect_and_parse_impl(original, detector, text)

        original.assert_called_once_with(detector, text)
        self.assertIs(result, sentinel)

    def test_delegates_for_non_hunyuan_detector(self):
        detector = _FakeOtherDetector()
        sentinel = _FakeStreamingParseResult(normal_text="other")
        original = Mock(return_value=sentinel)
        text = "<think>draft <tool_calls>x</tool_calls></think><tool_calls>real</tool_calls>"
        with (
            patch.object(reasoning_parser, "_is_hcu", return_value=True),
            patch.dict(sys.modules, {"sglang.srt.parser.reasoning_parser": self._fake_module()}),
        ):
            result = reasoning_parser.around_detect_and_parse_impl(original, detector, text)

        original.assert_called_once_with(detector, text)
        self.assertIs(result, sentinel)

    def test_delegates_off_hcu_and_skips_registration(self):
        detector = _FakeHunyuanDetector()
        sentinel = _FakeStreamingParseResult(normal_text="off")
        original = Mock(return_value=sentinel)
        hooks = Mock()
        with (
            patch.object(reasoning_parser, "_is_hcu", return_value=False),
            patch.dict(sys.modules, {"sglang.srt.plugins.hook_registry": hooks}),
        ):
            result = reasoning_parser.around_detect_and_parse_impl(original, detector, "<think>a</think>b")
            reasoning_parser.register_hooks()

        original.assert_called_once_with(detector, "<think>a</think>b")
        self.assertIs(result, sentinel)
        hooks.HookRegistry.register.assert_not_called()

    def test_registers_around_hook_on_hcu(self):
        hooks = Mock()
        with (
            patch.object(reasoning_parser, "_is_hcu", return_value=True),
            patch.dict(sys.modules, {"sglang.srt.plugins.hook_registry": hooks}),
        ):
            reasoning_parser.register_hooks()

        hooks.HookRegistry.register.assert_called_once_with(
            reasoning_parser._TARGET,
            reasoning_parser.around_detect_and_parse_impl,
            hooks.HookType.AROUND,
        )


if __name__ == "__main__":
    unittest.main()
