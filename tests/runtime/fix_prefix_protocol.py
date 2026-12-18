from __future__ import annotations
from array import array
from dataclasses import replace, fields
from types import SimpleNamespace as NS
import pickle
import unittest
import torch
from hcu_sglang.compat.aiter import bootstrap_aiter_compat
bootstrap_aiter_compat()
from hcu_sglang.environ import register_envs
register_envs()
from unittest.mock import patch
from sglang.srt.mem_cache import base_prefix_cache as B
BASE_MATCH=B.MatchPrefixParams
BASE_INSERT=B.InsertParams
from hcu_sglang.mem_cache import prefix_protocol as P, tree_protocol
from sglang.srt.mem_cache.unified_cache import unified_tree_core as T
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.session import streaming_session as S
# what the host serves before the plugin binds anything (read before register_hooks: a name the plugin binds
# would otherwise be compared with itself)
HOST_EVICT={name:getattr(UnifiedRadixCache,name) for name in ('evict_for_alloc','_evict','_evict_components')}
HOST_BASE_EVICT=B.BasePrefixCache.evict_for_alloc
HOST_LEND=S.StreamingSession.will_lend_record
# The copies bind exactly as on a card; the HCU check of the registration is answered yes for it, so the test
# also runs where is_hcu() is false (a CPU-only container).
with patch.object(P,'is_hcu',return_value=True),patch.object(tree_protocol,'is_hcu',return_value=True):
    P.register_hooks()
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.kv.plan import TreeSlot, TREE_TOKEN, TREE_WINDOW
from sglang.srt.mem_cache.unified_cache.components.full import FullComponent
from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
CT=T.ComponentType
USE_DEMAND = hasattr(UnifiedRadixCache, "evict_pool_shortfalls")


def fixture(with_swa=True):
    freed=[]
    allocator=object.__new__(SWATokenToKVPoolAllocator)
    allocator.device=torch.device('cpu');allocator._swa_req_ring=False
    allocator.free=lambda indices:freed.extend(indices.tolist())
    allocator.free_segment=lambda indices,**kw:freed.extend(indices.tolist())
    allocator.free_full_segment=lambda indices,**kw:freed.extend(indices.tolist())
    # SGLang v1.0.0: tree values are freed through the allocator's KV storage (a component asks the storage
    # for the units of its action); the cache builds one component per tree slot the storage names, and a
    # window slot carries its window (the SWA allocator answers has_window_pool by itself)
    allocator.storage=NS(tree_sub_pool=lambda slot,family=None:'KV',free_units=lambda sub_pool,indices:freed.extend(indices.tolist()))
    slots=[TreeSlot(component='FULL',family=TREE_TOKEN)]
    if with_swa:slots.append(TreeSlot(component='SWA',family=TREE_WINDOW,window=8))
    params=CacheInitParams(disable=False,req_to_token_pool=None,token_to_kv_pool_allocator=allocator,page_size=2,sliding_window_size=8 if with_swa else None,tree_slots=tuple(slots))
    # the pieces of UnifiedRadixCache's constructor that the tree, its components and eviction read
    cache=object.__new__(UnifiedRadixCache)
    cache.req_to_token_pool=None;cache.token_to_kv_pool_allocator=allocator;cache.logical_page_size=2
    cache.enable_session_radix_cache=False;cache.is_swa_enabled=with_swa;cache.is_mamba_enabled=False
    cache.request_mamba_only=False;cache.enable_mamba_extra_buffer=False
    cache.disable=False;cache.enable_hicache=False;cache.host_memory_mode='buffer_only'
    cache.cache_controller=None;cache.linker=None;cache.buffer_pipeline=None
    cache.update_eviction_metrics=lambda *args:None
    cache._index_slots(params.tree_slots)
    components={CT.FULL:FullComponent(cache,params,slots[0])}
    if with_swa:components[CT.SWA]=SWAComponent(cache,params,slots[1])
    tree=T.UnifiedTreeCore(params,components)
    cache.tree_core=tree;cache.components=components;cache.tree_components=tuple(components)
    return cache,tree,freed


class PrefixProtocolTests(unittest.TestCase):
    def test_parameter_schema_additions_preserve_identity_copy_and_pickle(self):
        self.assertIs(B.MatchPrefixParams,BASE_MATCH);self.assertIs(B.InsertParams,BASE_INSERT)
        match=B.MatchPrefixParams(None,return_full_match=True)
        self.assertTrue(replace(match).return_full_match)
        insert=B.InsertParams(force_leaf_creation=True,mamba_keep_idx=3)
        self.assertTrue(replace(insert,prev_prefix_len=2).force_leaf_creation)
        self.assertEqual(pickle.loads(pickle.dumps(insert)).mamba_keep_idx,3)
        self.assertIn('return_full_match',{f.name for f in fields(match)})

    def test_real_tree_full_only_match_can_reuse_tombstoned_swa_prefix(self):
        cache,tree,freed=fixture()
        key=T.RadixKey(array('q',range(8)),None)
        node=tree._new_node();node.key=key;node.parent=tree.root_node
        tree.root_node.children[key.child_key(2)]=node
        node.component_data[CT.FULL].value=torch.arange(8)
        node.component_data[CT.SWA].value=None
        before=node.component_data[CT.FULL].value.clone()
        ordinary=tree.match_prefix(B.MatchPrefixParams(key))
        full=tree.match_prefix(B.MatchPrefixParams(key,return_full_match=True))
        self.assertEqual(ordinary.device_prefix_len,0)
        self.assertEqual(full.device_prefix_len,8)
        self.assertEqual(full.last_device_node,node.id)
        self.assertEqual(tree.match_prefix(B.MatchPrefixParams(key)).device_prefix_len, 0)
        self.assertTrue(torch.equal(node.component_data[CT.FULL].value,before))
        self.assertIsNone(node.component_data[CT.SWA].value)
        self.assertEqual(freed,[])

    def test_source_force_leaf_metadata_and_real_insert_preserve_source_inert_semantics(self):
        cache,tree,freed=fixture()
        req=NS(kv=NS(get_evicted_seqlen=lambda ct:0,cache_protected_len=0),force_radix_leaf_creation=True,swa_branching_seqlen=None)
        params=B.InsertParams()
        tree.components[1].prepare_for_caching_req(req,params,8,False)
        self.assertTrue(params.force_leaf_creation)
        results=[]
        for force in (False,True):
            actual_cache,actual,_=fixture(with_swa=False)
            key=T.RadixKey(array('q',range(8)),None)
            result=actual_cache.insert(B.InsertParams(key=key,value=torch.arange(8),force_leaf_creation=force))
            node=next(iter(actual.root_node.children.values()))
            results.append((result.total_len,node.component_data[CT.FULL].value.clone()))
        self.assertEqual(results[0][0],results[1][0])
        self.assertTrue(torch.equal(results[0][1],results[1][1]))

    def test_host_eviction_walk_stops_at_the_first_sufficient_leaf(self):
        cache,tree,freed=fixture(with_swa=False)
        for start in (0,4):
            cache.insert(B.InsertParams(key=T.RadixKey(array('q',range(start,start+4)),None),value=torch.arange(start,start+4)))
        self.assertEqual(tree.full_evictable_size(),8)
        # SGLang v1.0.0 carries the walk that stops at the first sufficient victim itself
        params = B.EvictParams(num_tokens=8)

        def satisfied():
            return len(freed) >= 4

        if USE_DEMAND:
            result = cache.evict_until(params, satisfied=satisfied)
        else:
            result = cache.evict_for_alloc(params, allocation_reclaim_satisfied=satisfied)
        self.assertEqual(result.num_tokens_evicted,4)
        self.assertEqual(len(freed),4);self.assertEqual(tree.full_evictable_size(),4)
        survivor=next(iter(tree.root_node.children.values()))
        self.assertEqual(len(survivor.component_data[CT.FULL].value),4)
        self.assertTrue(set(survivor.component_data[CT.FULL].value.tolist()).isdisjoint(freed))

    def test_eviction_entry_points_and_the_session_record_stay_the_host_s(self):
        # the plugin used to bind its own evict_for_alloc / _evict / _evict_components for the joint reclaim
        # predicate and its own StreamingSession.will_lend_record; SGLang v1.0.0 carries both, so none of them
        # is overridden any more
        for name in ('evict_for_alloc','_evict','_evict_components'):
            self.assertIs(getattr(UnifiedRadixCache,name),HOST_EVICT[name])
        self.assertIs(B.BasePrefixCache.evict_for_alloc,HOST_BASE_EVICT)
        self.assertIs(S.StreamingSession.will_lend_record,HOST_LEND)

    def test_base_cache_joint_reclaim_contract(self):
        if USE_DEMAND:
            from unittest.mock import Mock, patch
            from sglang.srt.mem_cache import capacity

            allocator = NS(
                pools_share_memory=True, page_size=2, window_pool_names=lambda: (),
                page_demands=lambda demand: {"full": demand.full_tokens // 2},
            )
            cache = NS(token_to_kv_pool_allocator=allocator)
            cache.reclaim_jointly = B.BasePrefixCache.reclaim_jointly.__get__(cache)
            cache.evict = Mock(return_value=B.EvictResult(num_tokens_evicted=2))
            allocator.fits_after_frees = lambda pages: 1 + cache.evict.call_count >= pages["full"]
            with patch.object(capacity, "windows_reclaimed_first", return_value=False):
                result = B.BasePrefixCache.evict_for_alloc(cache, P.U.KVDemand(full_tokens=4))
            cache.evict.assert_called_once_with(B.EvictParams(num_tokens=2))
            self.assertEqual(result.num_tokens_evicted, 2)
            return
        self.assertEqual(B.BasePrefixCache.evict_for_alloc(NS(evict=lambda params:'native'),B.EvictParams()),'native')
        with self.assertRaisesRegex(NotImplementedError,'joint reclaim'):
            B.BasePrefixCache.evict_for_alloc(NS(),B.EvictParams(),allocation_reclaim_satisfied=lambda:True)

    def test_streaming_session_reuses_own_live_record_without_changing_abort_state(self):
        from sglang.srt.session.streaming_session import StreamingSession
        session=object.__new__(StreamingSession)
        session.slots={'session':NS(kv=NS(holds_kv=True))}
        req=NS(session=NS(session_id='session'),to_finish=None)
        from unittest.mock import patch
        from sglang.srt.session import streaming_session as S
        with patch.object(S,'_is_streaming',return_value=True):
            self.assertTrue(session.will_lend_record(req))
            req.to_finish=object();self.assertFalse(session.will_lend_record(req))
            self.assertIsNotNone(req.session)

if __name__=='__main__':unittest.main()
