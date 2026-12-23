# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os
from importlib import import_module

_APP_PATH = "hcu_sglang.http_worker:app"


def around_uvicorn_run(original, app, *args, **kwargs):
    if (
        app == "sglang.srt.entrypoints.http_server:app"
        and (kwargs.get("workers") or 1) > 1
    ):
        app = os.environ.get("SGLANG_HTTP_SERVER_APP_PATH", _APP_PATH)
    return original(app, *args, **kwargs)


def _verify_worker_quantization(original, model_config):
    from hcu_sglang.layers.quantization.registry import around_verify_quantization

    import_module("sglang.srt.layers.quantization")
    return around_verify_quantization(original, model_config)


def __getattr__(name):
    if name != "app":
        raise AttributeError(name)

    from hcu_sglang.compat.aiter import bootstrap_aiter_compat

    bootstrap_aiter_compat()

    from sglang.srt.plugins import load_plugins

    from hcu_sglang.utils.detection import has_visible_device

    if not has_visible_device():
        from hcu_sglang.hook_guard import register_around_once

        register_around_once(
            "sglang.srt.configs.model_config.ModelConfig._verify_quantization",
            _verify_worker_quantization,
        )

    load_plugins()

    from sglang.srt.entrypoints.http_server import app

    return app


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from hcu_sglang.utils.detection import is_hcu

    if is_hcu():
        os.environ.setdefault("SGLANG_HTTP_SERVER_APP_PATH", _APP_PATH)
    HookRegistry.register("uvicorn.run", around_uvicorn_run, HookType.AROUND)
