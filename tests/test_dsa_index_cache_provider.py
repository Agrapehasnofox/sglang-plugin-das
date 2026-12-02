# SPDX-License-Identifier: Apache-2.0
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
CURRENT = "sglang.kernels.ops.kvcache.dsa_index_k_cache"
LEGACY = "sglang.kernels.ops.attention.dsa.index_buf_accessor"


def load_module(name):
    path = ROOT.joinpath(*name.split(".")).with_suffix(".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestDSAIndexCacheProvider(unittest.TestCase):
    def test_cache_calls_and_write_hook_use_the_same_provider(self):
        for path in (CURRENT, LEGACY):
            with self.subTest(path=path):
                provider = ModuleType(path)
                provider.GetKAndS = SimpleNamespace(execute=Mock(), triton=Mock())
                provider.SetKAndS = SimpleNamespace(execute=Mock())

                def import_provider(name):
                    if name == path:
                        return provider
                    raise ModuleNotFoundError(name=name)

                with patch("importlib.import_module", side_effect=import_provider):
                    compat = load_module("hcu_sglang.compat.cache_kernels")

                registry = Mock()
                modules = {
                    "torch": ModuleType("torch"),
                    "hcu_sglang.compat.cache_kernels": compat,
                    "hcu_sglang.mem_cache.dsa_index_cache_mode": SimpleNamespace(
                        IndexKCacheMode=object()
                    ),
                    "hcu_sglang.utils.detection": SimpleNamespace(
                        is_hcu=Mock(return_value=True),
                        is_hcu_native_fp8_supported=Mock(return_value=False),
                    ),
                    "sglang.srt.constants": SimpleNamespace(GPU_MEMORY_TYPE_KV_CACHE="kv"),
                    "sglang.srt.plugins.hook_registry": SimpleNamespace(
                        HookRegistry=registry, HookType=SimpleNamespace(AROUND="around", BEFORE="before")
                    ),
                }
                with patch.dict(sys.modules, modules):
                    cache = load_module("hcu_sglang.mem_cache.dsa_index_key_cache")
                    hooks = load_module("hcu_sglang.layers.attention.dsa_kernels")
                    hooks.register_hooks()

                target, hook, when = registry.register.call_args.args
                self.assertEqual(target, f"{path}._set_k_and_s_triton")
                self.assertIs(hook, hooks.before_set_k_and_s_triton)
                self.assertEqual(when, "before")

                layer_id = 7
                pool = SimpleNamespace(_get_indexer_cache_index=Mock(return_value=0))
                cache_obj = cache.IndexKeyCache.__new__(cache.IndexKeyCache)
                cache_obj.pool = pool
                cache_obj._hcu_linear_fp8_index_cache = False
                buf = object()
                cache_obj.buffer = [buf]
                cache_obj.get_buffer = Mock(return_value=buf)
                cache_obj._kernel_view = Mock(return_value=buf)
                pages, lengths = object(), object()
                result = cache_obj.get_k_and_scale(layer_id, lengths, pages, 9, 5)
                self.assertIs(result, provider.GetKAndS.execute.return_value)
                provider.GetKAndS.execute.assert_called_once_with(
                    pool, buf, page_indices=pages, seq_len_tensor=lengths,
                    seq_len_sum=9, max_seq_len=5
                )

                cache_obj._hcu_linear_fp8_index_cache = True
                triton_result = cache_obj.get_k_and_scale(layer_id, lengths, pages, 9, 5)
                self.assertIs(triton_result, provider.GetKAndS.triton.return_value)
                provider.GetKAndS.triton.assert_called_once_with(
                    pool, buf, page_indices=pages, seq_len_tensor=lengths,
                    seq_len_sum=9, max_seq_len=5
                )
                cache_obj._hcu_linear_fp8_index_cache = False

                loc, index, scale = object(), object(), object()
                cache_obj.store_quantized(layer_id, loc, index, scale)
                pool._get_indexer_cache_index.assert_called_once_with(layer_id)
                provider.SetKAndS.execute.assert_called_once_with(
                    pool=pool, buf=buf, loc=loc, index_k=index, index_k_scale=scale
                )

    def test_missing_dependency_is_reported_without_falling_back(self):
        failure = ModuleNotFoundError(name="triton")
        with patch("importlib.import_module", side_effect=failure) as import_provider:
            with self.assertRaises(ModuleNotFoundError) as error:
                load_module("hcu_sglang.compat.cache_kernels")

        self.assertIs(error.exception, failure)
        import_provider.assert_called_once_with(CURRENT)
