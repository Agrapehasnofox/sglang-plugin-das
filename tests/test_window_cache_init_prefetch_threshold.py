# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The plugin's init_hicache takes the window minimum of the prefetch threshold itself.

SGLang's StorageAttachment answered resolve_prefetch_threshold until upstream #46934 (2026-11-09)
moved that minimum elsewhere and dropped the method. The copy of init_hicache the plugin runs on
HCU still called it, and on 1.0.0 every scheduler died at "Init Unified Radix Cache" with
"'StorageAttachment' object has no attribute 'resolve_prefetch_threshold'" -- seen with the CI's
own command for GLM-5.3-Flash-Channel-FP8 TP8 on 2026-12-19, once graph capture passed. The copy
now takes the minimum the way the method did, from its own components, so that it asks the host
for nothing beyond what its own init asks.

The copy is run here from its source on stand-ins; the storage attachment stand-in has exactly
the 1.0.0 method called after a successful attach, and nothing else.
"""

import ast
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

SOURCE = Path(__file__).resolve().parents[1] / "hcu_sglang/mem_cache/window_cache_init.py"
FULL, SWA, AUXILIARY, MAMBA = "FULL", "SWA", "AUXILIARY_SWA", "MAMBA"


class StorageAttachment:
    """What SGLang 1.0.0's attachment is to this copy: no resolve_prefetch_threshold."""

    def __init__(self, cache):
        self.cache = cache
        self.attached = None

    def apply_runtime_config(self, **config):
        self.attached = config


class Component:
    def __init__(self, full_window_pages=0):
        self.full_window_pages = full_window_pages
        self._swa_kv_pool_host = object()

    def buffer_mode_host_pool_entries(self, host_pool_group):
        return ()

    def create_buffer_pipeline(self, **kwargs):
        self.pipeline = SimpleNamespace(write_staged_tokens_=0, asked=kwargs)
        return self.pipeline


class Cache:
    page_size = 64

    def __init__(self, components):
        self.tree_components = tuple(components)
        self.components = components
        self.sidecar_pool_specs = []
        self.buffer_pipeline = None
        self.tree_core = SimpleNamespace(
            set_hicache_enabled=mock.Mock(), set_host_memory_buffer_only=mock.Mock()
        )
        self.cache_controller = SimpleNamespace(
            write_policy="write_through",
            register_host_pool_entry=mock.Mock(),
            enable_storage=True,
        )
        self.token_to_kv_pool_allocator = SimpleNamespace(size_full=1000)
        self.host_pool_group = object()
        self.metrics_collector = None
        self.shutdown = mock.Mock()
        self._enable_metrics_flag = False

    def supports_swa(self):
        return SWA in self.components


def run(cache, *, host_memory_mode, storage=None, configured=256):
    """Run the copy once; what the assembler and the attachment were given."""
    memory = SimpleNamespace(
        hicache_host_memory_mode=host_memory_mode,
        hicache_storage_backend=storage,
        hicache_storage_backend_extra_config=None,
        hicache_write_policy="write_through",
        hicache_storage_prefetch_policy="best_effort",
    )
    asked = {}
    host = SimpleNamespace(
        get_memory=lambda: memory,
        get_observability=lambda: SimpleNamespace(extra_metric_labels=None),
        get_model=lambda: SimpleNamespace(context_length=262144),
        threading=SimpleNamespace(Event=object),
        ComponentType=SimpleNamespace(FULL=FULL, SWA=SWA, AUXILIARY_SWA=AUXILIARY, MAMBA=MAMBA),
        StorageAttachment=StorageAttachment,
        HybridCacheController=SimpleNamespace(
            parse_storage_backend_extra_config=lambda config: ({}, configured, 2.0, 0.5, True)
        ),
        PoolName=SimpleNamespace(KV=SimpleNamespace(value="kv")),
        atexit=SimpleNamespace(register=lambda function: None),
    )
    validated = []

    def attach(cache_, params, server_args, **kwargs):
        asked["attach"] = kwargs

    assembler = ModuleType("sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler")
    assembler.attach_hybrid_pool_to_unified_cache = attach
    function = next(
        node
        for node in ast.parse(SOURCE.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef) and node.name == "init_hicache"
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            function,
        ],
        type_ignores=[],
    )
    namespace = {
        "N": host,
        "validate_buffer_only_stack": lambda **kwargs: validated.append(kwargs),
    }
    exec(compile(ast.fix_missing_locations(module), str(SOURCE), "exec"), namespace)
    with mock.patch.dict(sys.modules, {assembler.__name__: assembler}):
        namespace["init_hicache"](cache, SimpleNamespace(file_storage_path=None), object())
    return (
        asked["attach"]["storage_prefetch_threshold"],
        cache._storage_attachment.attached,
        validated,
    )


class WindowCacheInitTests(unittest.TestCase):
    def test_a_window_component_raises_the_prefetch_threshold_to_a_whole_window(self):
        cache = Cache({FULL: Component(), SWA: Component(full_window_pages=8)})
        threshold, _, _ = run(cache, host_memory_mode="buffer_only")
        self.assertEqual(threshold, 8 * Cache.page_size)
        self.assertFalse(hasattr(cache._storage_attachment, "resolve_prefetch_threshold"))

    def test_without_a_window_component_the_configured_threshold_stands(self):
        cache = Cache({FULL: Component(), MAMBA: Component()})
        threshold, _, _ = run(cache, host_memory_mode="buffer_only")
        self.assertEqual(threshold, 256)

    def test_the_minimum_is_a_buffer_mode_rule_only(self):
        cache = Cache({FULL: Component(), SWA: Component(full_window_pages=8)})
        threshold, _, _ = run(cache, host_memory_mode="host")
        self.assertEqual(threshold, 256)

    def test_a_storage_backend_sees_the_raised_threshold(self):
        cache = Cache({FULL: Component(), AUXILIARY: Component(full_window_pages=4)})
        threshold, attached, _ = run(
            cache, host_memory_mode="buffer_only", storage="file", configured=100
        )
        self.assertEqual(threshold, 4 * Cache.page_size)
        self.assertEqual(attached["prefetch_threshold"], 4 * Cache.page_size)
        self.assertEqual(attached["prefetch_timeout_base"], 2.0)

    def test_the_validator_and_the_pipeline_get_the_same_threshold(self):
        cache = Cache({FULL: Component(), SWA: Component(full_window_pages=8)})
        threshold, _, validated = run(cache, host_memory_mode="buffer_only")
        self.assertEqual(len(validated), 1)
        self.assertEqual(validated[0]["storage_prefetch_threshold"], threshold)
        self.assertEqual(cache.buffer_pipeline.asked["max_context_len"], 262144)
        self.assertEqual(cache.buffer_pipeline.asked["write_backlog_cap"], 2 * 1000)


if __name__ == "__main__":
    unittest.main()
