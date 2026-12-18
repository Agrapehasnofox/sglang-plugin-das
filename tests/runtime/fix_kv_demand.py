import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from hcu_sglang.compat.aiter import bootstrap_aiter_compat

bootstrap_aiter_compat()
from hcu_sglang.environ import register_envs

register_envs()
from hcu_sglang.mem_cache import prefix_protocol as P

U = P.U
Cache = U.UnifiedRadixCache
native = {name: getattr(Cache, name) for name in ("_evict", "_evict_components")}
P.register_hooks()


@unittest.skipUnless(hasattr(Cache, "evict_pool_shortfalls"), "legacy EvictParams")
class KVDemandTests(unittest.TestCase):
    def test_preserves_native_walk(self):
        self.assertTrue(P._REGISTERED)
        for name, method in native.items():
            self.assertIs(getattr(Cache, name), method)

    def test_full_pool_evicts_only_shortfall(self):
        cache = object.__new__(Cache)
        cache.disable = False
        cache.token_to_kv_pool_allocator = SimpleNamespace(
            pools_share_memory=False, owner_available_size=lambda: 64
        )
        cache.tree_components = (U.BASE_COMPONENT_TYPE,)
        cache.slot_id = lambda family: U.BASE_COMPONENT_TYPE if family == U.TREE_TOKEN else None
        cache._window_sub_pools_by_slot = lambda: {}
        cache._evict = Mock()
        cache.evict_for_alloc(U.KVDemand(full_tokens=64))
        cache._evict.assert_not_called()
        cache.evict_for_alloc(U.KVDemand(full_tokens=192))
        cache._evict.assert_called_once()
        self.assertEqual(cache._evict.call_args.args[0].num_tokens, 128)
        self.assertEqual(cache._evict.call_args.kwargs['demand'], {U.BASE_COMPONENT_TYPE: 192})


if __name__ == '__main__':
    unittest.main()
