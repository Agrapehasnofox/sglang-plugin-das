# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from hcu_sglang import http_worker

KEY = "SGLANG_HTTP_SERVER_APP_PATH"
DEFAULT = "sglang.srt.entrypoints.http_server:app"
WORKER = "hcu_sglang.http_worker:app"


class HttpWorkerTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop(KEY, None)

    def register(self, *, hcu=True):
        hooks = Mock()
        detection = SimpleNamespace(is_hcu=lambda: hcu)
        with patch.dict(
            sys.modules,
            {
                "sglang.srt.plugins.hook_registry": hooks,
                "hcu_sglang.utils.detection": detection,
            },
        ):
            http_worker.register_hooks()
        hooks.HookRegistry.register.assert_called_once_with(
            "uvicorn.run", http_worker.around_uvicorn_run, hooks.HookType.AROUND
        )

    def test_non_hcu_does_not_set_app_path(self):
        self.register(hcu=False)
        self.assertIsNone(os.environ.get(KEY))

    def test_app_path_and_legacy_uvicorn(self):
        self.register()
        self.assertEqual(os.environ.get(KEY), WORKER)
        run = Mock()
        for app, workers, expected in (
            (DEFAULT, 8, WORKER),
            (DEFAULT, 1, DEFAULT),
            ("custom:app", 8, "custom:app"),
        ):
            result = http_worker.around_uvicorn_run(run, app, workers=workers)
            run.assert_called_with(expected, workers=workers)
            self.assertIs(result, run.return_value)

    def test_explicit_app_path_wins(self):
        for path in ("custom:app", DEFAULT):
            with self.subTest(path=path):
                os.environ[KEY] = path
                self.register()
                self.assertEqual(os.environ[KEY], path)
                run = Mock()
                http_worker.around_uvicorn_run(run, DEFAULT, workers=8)
                run.assert_called_once_with(path, workers=8)

    def test_visible_worker_uses_normal_plugin_registration(self):
        plugins = Mock()
        server = SimpleNamespace(app=object())
        modules = {
            "sglang.srt.plugins": plugins,
            "sglang.srt.entrypoints.http_server": server,
            "hcu_sglang.compat.aiter": Mock(),
            "hcu_sglang.utils.detection": SimpleNamespace(
                has_visible_device=lambda: True
            ),
        }
        with (
            patch.dict(sys.modules, modules),
            patch("hcu_sglang.hook_guard.register_around_once") as register,
        ):
            self.assertIs(http_worker.app, server.app)
            plugins.load_plugins.assert_called_once_with()
            register.assert_not_called()

    def test_multi_worker_quantization(self):
        root = os.getenv("SGLANG_SOURCE_ROOT")
        if not root and importlib.util.find_spec("sglang") is None:
            self.skipTest("Set SGLANG_SOURCE_ROOT to the SGLang 1.0.0 package root")
        self.register()
        paths = [Path(__file__).resolve().parents[1], root, os.getenv("PYTHONPATH")]
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(p) for p in paths if p))
        result = subprocess.run(
            [sys.executable, __file__, "WorkerTests"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":

    class WorkerTests(unittest.TestCase):
        def test_import_and_verify(self):
            import torch
            from sglang.srt import layers, plugins
            from sglang.srt.environ import envs
            from uvicorn.importer import import_from_string

            import hcu_sglang
            from hcu_sglang.layers.quantization import registry

            field = envs.SGLANG_HTTP_SERVER_APP_PATH
            path = os.environ.pop(KEY, DEFAULT)
            self.assertEqual(field.get(), DEFAULT)
            os.environ[KEY] = path
            self.assertEqual(field.get(), path)

            deps = (
                "arg_groups.model_override_base",
                "beam_search.trie_config",
                "configs.bailing_hybrid",
                "configs.embedding_model_spec",
                "configs.ernie55",
                "configs.linear_attn_model_registry",
                "configs.unlimited_ocr_v2",
                "hf_transformers",
                "hf_transformers.config",
                "runtime_context",
                "server_args",
                "utils",
                "utils.runai_utils",
            )
            sys.modules.update({"sglang.srt." + name: MagicMock() for name in deps})
            from sglang.srt.configs import model_config

            model_config.is_gfx95_supported = lambda: False
            model_config.is_hip = lambda: True
            directory = tempfile.TemporaryDirectory()
            self.addCleanup(directory.cleanup)
            layers.__path__ = [directory.name]
            Path(directory.name, "quantization.py").write_text(
                "BASE_QUANTIZATION_METHODS = {}\nQUANTIZATION_METHODS = {}\n"
            )
            server = SimpleNamespace(app=object())
            sys.modules["sglang.srt.entrypoints.http_server"] = server

            def verify():
                config = model_config.ModelConfig.__new__(model_config.ModelConfig)
                config.quantization = None
                config.is_draft_model = False
                config.model_path = str(Path(__file__).parent)
                config.hf_config = SimpleNamespace(
                    compression_config={"quant_method": "slimquant_w4a8"}
                )
                config._verify_quantization()
                return config.quantization

            with self.assertRaisesRegex(
                ValueError, "Unknown quantization method: slimquant_w4a8"
            ):
                verify()
            del sys.modules["sglang.srt.layers.quantization"]
            del layers.quantization
            register = Mock(wraps=hcu_sglang.register)
            with (
                patch.object(torch.cuda, "device_count", return_value=0),
                patch("hcu_sglang.compat.aiter.install_aiter_compat"),
                patch.object(
                    plugins,
                    "load_plugins_by_group",
                    return_value={"hcu": (register, None)},
                ),
            ):
                self.assertIs(import_from_string(field.get()), server.app)
                self.assertIs(import_from_string(field.get()), server.app)
                self.assertNotIn("sglang.srt.layers.quantization", sys.modules)
                self.assertEqual(verify(), "slimquant_w4a8")
            register.assert_called_once_with()
            self.assertEqual(plugins.HookRegistry._hcu_registration, "complete")
            target = "sglang.srt.configs.model_config.ModelConfig._verify_quantization"
            self.assertEqual(list(plugins.HookRegistry._hooks), [target])
            self.assertEqual(len(plugins.HookRegistry._hooks[target]), 1)
            self.assertTrue(model_config.is_hip())
            quant = layers.quantization
            for methods in (
                quant.BASE_QUANTIZATION_METHODS,
                quant.QUANTIZATION_METHODS,
            ):
                self.assertIs(
                    methods["slimquant_w4a8"], registry.LazySlimQuantW4A8Int8Config
                )

    unittest.main(defaultTest="HttpWorkerTests")
