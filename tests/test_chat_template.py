# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from hcu_sglang import chat_template


class ChatTemplateTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "chat_template.json"
        self.manager = SimpleNamespace(model_path=directory.name, tokenizer=object())
        self.receiver = object()
        self.original = Mock(return_value=None)

    def resolve(self):
        return chat_template.around_resolve_hf_chat_template(
            self.original, self.receiver, self.manager
        )

    def test_registration_and_local_fallback(self):
        registry = Mock()
        detection = SimpleNamespace(is_hcu=lambda: True)
        modules = {
            "sglang.srt.plugins.hook_registry": registry,
            "hcu_sglang.utils.detection": detection,
        }
        with patch.dict(sys.modules, modules):
            chat_template.register_hooks()
        target = "sglang.srt.parser.template_manager.TemplateManager._resolve_hf_chat_template"
        registry.HookRegistry.register.assert_called_once_with(
            target, chat_template.around_resolve_hf_chat_template, registry.HookType.AROUND
        )
        value = " 语音 {{ messages[0].content }}\n"
        self.path.write_text(
            json.dumps({"chat_template": value}, ensure_ascii=False), encoding="utf-8"
        )
        callback = registry.HookRegistry.register.call_args.args[1]
        result = callback(self.original, self.receiver, tokenizer_manager=self.manager)
        self.assertEqual(result, value)
        self.original.assert_called_once_with(self.receiver, self.manager)

    def test_no_registration_off_hcu(self):
        registry = Mock()
        with patch.dict(sys.modules, {
            "sglang.srt.plugins.hook_registry": registry,
            "hcu_sglang.utils.detection": SimpleNamespace(is_hcu=lambda: False),
        }):
            chat_template.register_hooks()
        registry.HookRegistry.register.assert_not_called()

    def test_existing_template_precedes_invalid_json(self):
        self.path.write_text("{", encoding="utf-8")
        self.original.return_value = "existing"
        self.assertEqual(self.resolve(), "existing")
        self.original.assert_called_once_with(self.receiver, self.manager)

    def test_missing_file_preserves_original_result(self):
        for value in (None, ""):
            with self.subTest(value=value):
                self.original.return_value = value
                self.assertIs(self.resolve(), value)

    def test_skip_tokenizer_init_does_not_parse_json(self):
        self.manager.tokenizer = None
        self.path.write_text("{", encoding="utf-8")
        self.assertIsNone(self.resolve())

    def test_invalid_json_is_reported(self):
        self.path.write_text("{", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            self.resolve()

    def test_invalid_wrappers_are_reported(self):
        for data in ([], {}, {"chat_template": 42}, {"chat_template": " \n"}):
            with self.subTest(data=data):
                self.path.write_text(json.dumps(data), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "chat_template.json.*non-empty"):
                    self.resolve()
