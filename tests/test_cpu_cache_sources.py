from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import sys
import textwrap
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.mem_cache import cpu_cache_methods, mooncake_dfs_integration

ROOT = Path(__file__).resolve().parents[1]


class CpuCacheSourcesTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads(
            (ROOT / "tests/contracts/cpu_cache_sources.json").read_text(encoding="utf-8")
        )
        self.source = (ROOT / "hcu_sglang/mem_cache/cpu_cache_methods.py").read_text(
            encoding="utf-8"
        )
        self.tree = ast.parse(self.source)

    def test_extracted_definitions_retain_source_bytes(self):
        self.assertEqual(len(self.manifest["definitions"]), 28)
        for row in self.manifest["definitions"]:
            with self.subTest(symbol=row["owned_symbol"]):
                cls, name = row["owned_symbol"].split(".")
                owner = next(n for n in self.tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
                node = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == name)
                start = min([node.lineno] + [d.lineno for d in node.decorator_list])
                body = textwrap.dedent("".join(self.source.splitlines(True)[start - 1:node.end_lineno]))
                self.assertEqual(hashlib.sha256(body.encode()).hexdigest(),
                                 row.get("adapted_definition_sha256", row["source_definition_sha256"]))
                self.assertFalse(any(isinstance(n, ast.Name) and n.id == "super" for n in ast.walk(node)))

    def test_dfs_registration_binds_only_the_mooncake_store_constructor(self):
        store_module = "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store"
        store_init = store_module + ".MooncakeStore.__init__"
        make_hook = Mock(return_value=object())
        register = Mock()
        kinds = SimpleNamespace(AROUND="around", AFTER="after", BEFORE="before")
        with patch.dict(sys.modules, {
            "hcu_sglang.utils.detection": SimpleNamespace(is_hcu=lambda: True),
            "hcu_sglang.mem_cache.cpu_cache": SimpleNamespace(_make_hook=make_hook),
            "sglang.srt.plugins.hook_registry": SimpleNamespace(
                HookRegistry=SimpleNamespace(register=register), HookType=kinds,
            ),
        }):
            mooncake_dfs_integration.register_hooks()
        make_hook.assert_called_once_with(
            store_module, "MooncakeStore", cpu_cache_methods.MooncakeStore, "__init__", ()
        )
        register.assert_any_call(store_init, make_hook.return_value, kinds.AROUND)
        declared = json.loads(
            (ROOT / "tests/contracts/hcu_source_alignment_targets.json").read_text(encoding="utf-8")
        )
        self.assertIn(store_init, declared["expected_hook_targets"])

    def test_mooncake_constructor_uses_the_host_buffer_size_for_both_setup_paths(self):
        buffer_size = 9 << 20
        store_module = "sglang.srt.mem_cache.storage.mooncake_store.mooncake_store"
        allocator_type = type("Allocator", (), {})
        signature = cpu_cache_methods.MooncakeStore.__init__
        setup = Mock(return_value=0)
        constructor = FunctionType(signature.__code__, {
            "MooncakeBaseStore": cpu_cache_methods.MooncakeBaseStore,
            "MooncakeHostTensorAllocator": allocator_type,
            "DEFAULT_TENANT_ID": "default",
            "_get_mooncake_client_http_setup_kwargs": lambda *args: {},
            "logger": Mock(),
        })
        storage = SimpleNamespace(
            extra_config=None, model_name="", tp_rank=0, tp_size=1, pp_rank=0,
            pp_size=1, attn_cp_rank=0, attn_cp_size=1, is_mla_model=False,
            enable_storage_metrics=False, should_split_heads=False,
        )
        native = SimpleNamespace(setup_dummy=Mock(return_value=0))
        config = SimpleNamespace(
            global_segment_size=32 << 20, check_server=False, device_name="",
            local_hostname="localhost", metadata_server="P2PHANDSHAKE",
            protocol="tcp", master_server_address="localhost:1234",
            client_server_address="localhost:5678", enable_ssd_offload=False,
            ssd_offload_path=None, tenant_id="default",
        )
        receiver = SimpleNamespace(
            _import_mooncake_store=lambda: lambda: native,
            _import_mooncake_group_semantics=lambda: (None, False),
            _load_config=lambda _: config, _standalone_required_bytes=lambda _: 128,
            warmup=Mock(),
        )
        with patch.dict(sys.modules, {
            store_module: SimpleNamespace(DEFAULT_LOCAL_BUFFER_SIZE=buffer_size),
            "sglang.srt.runtime_context": SimpleNamespace(get_server_args=lambda: None),
        }), patch("hcu_sglang.mem_cache.mooncake_compat.setup_store", setup):
            config.standalone_storage = False
            constructor(receiver, storage, None, False)
            self.assertEqual(setup.call_args.args[1][3], buffer_size)
            config.standalone_storage = True
            constructor(receiver, storage, SimpleNamespace(allocator=allocator_type()), False)
            native.setup_dummy.assert_called_once_with(128, buffer_size, "localhost:5678")

    def test_dfs_registration_is_reachable_from_the_plugin_entry(self):
        path = ROOT / "hcu_sglang/__init__.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        register = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "register")
        self.assertTrue(any(
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name)
            and n.func.value.id == "mooncake_dfs_integration"
            and n.func.attr == "register_hooks"
            for n in ast.walk(register)
        ))


if __name__ == "__main__":
    unittest.main()
