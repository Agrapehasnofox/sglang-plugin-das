from collections import defaultdict
from concurrent.futures import Future
import os
from types import SimpleNamespace as S
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.compat.aiter import bootstrap_aiter_compat

bootstrap_aiter_compat()
from hcu_sglang.environ import register_envs

register_envs()
from hcu_sglang.disagg import decode as D, decode_routing as R, transport_common as T
from sglang.srt.disaggregation.common import conn as N
from sglang.srt.disaggregation.base import KVPoll
from sglang.srt.plugins.hook_registry import HookRegistry


class Manager:
    def __init__(self):
        self.defer_decode_allocation = False
        self.sender_trace_module = None
        self.deferred_bootstrap = None
        self.is_dummy_cp_rank = False
        self.attn_dp_rank = 1
        self.waiting_timeout = 300
        self.addr_to_rooms_tracker = defaultdict(set)
        self.request_status = {}
        self.failures = {}
        self.required_prefill_response_num_table = {}
        self.prefill_response_tracker = {}
        self.prefill_info_table = {
            '127.0.0.1:8990': S(dp_size=2, follow_bootstrap_room=True)
        }

    def update_status(self, room, status):
        self.request_status[room] = status

    def check_status(self, room):
        return self.request_status[room]

    def record_failure(self, room, reason):
        self.failures[room] = reason


class Receiver(N.CommonKVReceiver):
    def failure_exception(self):
        raise RuntimeError(self.kv_mgr.failures[self.bootstrap_room])


class Sender(N.CommonKVSender):
    def poll(self):
        return self.conclude_state or self.kv_mgr.check_status(self.bootstrap_room)

    def failure_exception(self):
        raise RuntimeError(self.kv_mgr.failures[self.bootstrap_room])


class RankDeadlineTests(unittest.TestCase):
    def setUp(self):
        self.scope = patch.dict(os.environ, {
            'SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT': '600',
            'SGLANG_HCU_PD_BOOTSTRAP_TIMEOUT': '0',
            'SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK': '1',
        })
        self.scope.start()
        self.addCleanup(self.scope.stop)
        self.manager = Manager()
        self.queue = object.__new__(D.DecodePreallocQueue)
        self.queue.kv_manager = self.manager
        self.queue.pending_reqs = []
        self.queue._prefill_dp_rank_queries = {}
        self.queue._prefill_rank_query_retry_after = {}
        executor = Mock()
        executor.submit.side_effect = lambda *args, **kwargs: Future()
        self.manager._ensure_prefill_recompute_executor = Mock(return_value=executor)
        self.queue._ensure_prefill_info = lambda groups: (groups, [])
        self.queue._init_receiver = Mock()

    def add(self, room, start=0.0):
        req = S(rid=f'rid-{room}', bootstrap_room=room,
                bootstrap_host='127.0.0.1', bootstrap_port=8990,
                disagg_prefill_dp_rank=None)
        receiver = Receiver(self.manager, '127.0.0.1:8990', room)
        item = D._REPLACEMENTS['DecodeRequest'](
            req, receiver, rank_query_start_time=start
        )
        self.queue.pending_reqs.append(item)
        return item

    def resolve(self, now, mapping):
        with patch.object(D.time, 'monotonic', return_value=now), patch.object(
            D.CommonKVReceiver, 'query_prefill_dp_ranks', return_value=mapping
        ) as query:
            D._METHODS['DecodePreallocQueue._resolve_pending_reqs'](self.queue)
        return query

    def test_resolved_rank_is_pinned_before_default_allocation(self):
        item = self.add(101)
        original = Mock()
        D.around_init_receiver(original, self.queue, item, 1)
        self.assertEqual(item.req.disagg_prefill_dp_rank, 1)
        original.assert_called_once_with(self.queue, item, 1)

    def test_missing_mapping_expires_before_receiver_initialization(self):
        item = self.add(101)
        self.resolve(599.9, {})
        self.assertEqual(item.kv_receiver.poll(), KVPoll.Bootstrapping)
        self.assertIsNone(item.kv_receiver.init_time)
        self.assertEqual(self.queue.pending_reqs, [item])
        query = self.resolve(600.0, {})
        query.assert_not_called()
        self.assertEqual(item.kv_receiver.poll(), KVPoll.Failed)
        self.assertIn('Timed out resolving prefill DP rank', self.manager.failures[101])
        self.assertIn('rid-101', self.manager.failures[101])
        self.assertEqual(self.queue.pending_reqs, [])
        self.queue._init_receiver.assert_not_called()
        item.kv_receiver.clear()
        self.assertNotIn(101, self.manager.request_status)
        self.assertNotIn(101, self.manager.addr_to_rooms_tracker['127.0.0.1:8990'])

    def test_recipe_caps_rank_wait_within_client_drain_budget(self):
        item = self.add(101)
        with patch.dict(os.environ, {'SGLANG_HCU_PD_BOOTSTRAP_TIMEOUT': '100'}):
            self.resolve(99.9, {})
            self.assertEqual(item.kv_receiver.poll(), KVPoll.Bootstrapping)
            query = self.resolve(100.0, {})
        query.assert_not_called()
        self.assertEqual(item.kv_receiver.poll(), KVPoll.Failed)
        self.assertEqual(self.queue.pending_reqs, [])

    def test_unfinished_rank_lookup_does_not_block_another_request(self):
        delayed = self.add(101)
        ready = self.add(102)
        ready.req.disagg_prefill_dp_rank = 0
        future = Future()
        self.queue._prefill_dp_rank_queries['127.0.0.1:8990'] = ((101,), future)
        with patch.dict(os.environ, {'SGLANG_HCU_PD_BOOTSTRAP_TIMEOUT': '100'}):
            self.resolve(0.0, {})
            self.queue._init_receiver.assert_called_once_with(ready, 0)
            self.assertEqual(self.queue.pending_reqs, [delayed])
            future.set_result({'101': 1})
            self.resolve(0.01, {})
        self.queue._init_receiver.assert_called_with(delayed, 1)
        self.assertEqual(self.queue.pending_reqs, [])

    def test_registered_deadline_runs_on_the_native_queue(self):
        target = 'sglang.srt.disaggregation.decode.DecodePreallocQueue._resolve_pending_reqs'
        with patch.object(HookRegistry, 'register') as register:
            D.register_hooks()
        matching = [call.args for call in register.call_args_list if call.args[0] == target]
        self.assertEqual(len(matching), 1)
        _, replacement, kind = matching[0]
        item = self.add(101)
        native = D._NATIVE.DecodePreallocQueue
        with patch.object(native, '_resolve_pending_reqs', native._resolve_pending_reqs):
            HookRegistry._apply_target(target, [(kind, replacement, None)])
            with patch.object(D.time, 'monotonic', return_value=600.0):
                self.queue._resolve_pending_reqs()
        self.assertEqual(item.kv_receiver.poll(), KVPoll.Failed)
        self.assertEqual(self.queue.pending_reqs, [])

    def test_expiry_is_per_request_and_new_mapping_still_advances(self):
        old = self.add(101)
        current = self.add(102, start=599.0)
        self.resolve(600.0, {'102': 0})
        self.assertEqual(old.kv_receiver.poll(), KVPoll.Failed)
        self.assertNotIn(102, self.manager.failures)
        self.queue._init_receiver.assert_called_once_with(current, 0)
        self.assertEqual(self.queue.pending_reqs, [])

    def test_expiry_cancels_prefetched_query(self):
        self.add(101)
        future = Future()
        self.queue._prefill_dp_rank_queries['127.0.0.1:8990'] = ((101,), future)
        self.resolve(600.0, {})
        self.assertTrue(future.cancelled())
        self.assertEqual(self.queue._prefill_dp_rank_queries, {})

    def test_existing_failure_reason_is_preserved(self):
        item = self.add(101)
        self.manager.record_failure(101, 'peer rejected request')
        self.manager.update_status(101, KVPoll.Failed)
        item.kv_receiver.conclude_state = KVPoll.Failed
        self.resolve(1000.0, {})
        self.assertEqual(self.manager.failures[101], 'peer rejected request')
        self.assertEqual(self.queue.pending_reqs, [])

    def test_registration_failure_reaches_sender_poll_state(self):
        with patch.object(N, 'get_parallel', return_value=S(
            num_dp_ranks=2, load_balance_method='follow_bootstrap_room'
        )), patch.object(
            N.CommonKVSender, '_register_prefill_dp_rank',
            T.CommonKVSenderMethods._register_prefill_dp_rank
        ), patch.object(N.requests, 'post', side_effect=N.requests.Timeout('fixture')) as post:
            sender = Sender(self.manager, '127.0.0.1:8990', 101)
        self.assertEqual(post.call_count, 3)
        self.assertEqual(sender.poll(), KVPoll.Failed)
        self.assertEqual(self.manager.check_status(101), KVPoll.Failed)
        self.assertIn('after 3 attempts', self.manager.failures[101])

    def test_registration_recovers_without_marking_sender_failed(self):
        with patch.object(N, 'get_parallel', return_value=S(
            num_dp_ranks=2, load_balance_method='follow_bootstrap_room'
        )), patch.object(
            N.CommonKVSender, '_register_prefill_dp_rank',
            T.CommonKVSenderMethods._register_prefill_dp_rank
        ), patch.object(N.requests, 'post', side_effect=[
            N.requests.ConnectionError('fixture'), S(status_code=200)
        ]) as post:
            sender = Sender(self.manager, '127.0.0.1:8990', 101)
        self.assertEqual(post.call_count, 2)
        self.assertIsNone(sender.conclude_state)
        self.assertNotIn(101, self.manager.failures)


class DecodeRoutingTests(unittest.TestCase):
    def setUp(self):
        self.manager = S(rid_to_state={})
        self.role = S(disaggregation_mode='decode')
        self.parallel = S(load_balance_method='total_requests', num_dp_ranks=4)
        for name, settings in (
            ('get_parallel', self.parallel),
            ('get_disagg', self.role),
            ('get_serving', S(tokenizer_worker_num=1)),
            ('get_exec', S(moe=S(elastic_ep_backend=None))),
        ):
            scope = patch.object(R, name, return_value=settings)
            scope.start()
            self.addCleanup(scope.stop)
        scope = patch.dict(os.environ, {'SGLANG_HCU_PD_BALANCE': '1'})
        scope.start()
        self.addCleanup(scope.stop)

    def request(self, rid, rank=None):
        self.manager.rid_to_state[rid] = S(dispatched=False, finished=False)
        return R.TokenizedGenerateReqInput(
            rid=rid, input_text=None, input_ids=None, input_embeds=None,
            mm_inputs=None, token_type_ids=None, sampling_params=None,
            return_logprob=False, logprob_start_len=-1, top_logprobs_num=0,
            token_ids_logprob=None, stream=True, routed_dp_rank=rank,
        )

    def test_batch_counts_explicit_routes_and_refills_the_completed_rank(self):
        reqs = [self.request(str(i)) for i in range(31)]
        pinned = self.request('pinned', rank=3)
        R.route_decode_requests(self.manager, R.BatchTokenizedGenerateReqInput(
            batch=[pinned, *reqs],
        ))
        self.assertEqual(pinned.routed_dp_rank, 3)
        for i in range(4):
            self.assertEqual(sum(req.routed_dp_rank == i for req in [pinned, *reqs]), 8)
        for state in self.manager.rid_to_state.values():
            state.dispatched = True
        ended = next(req for req in reqs if req.routed_dp_rank == 2)
        self.manager.rid_to_state[ended.rid].finished = True
        replacement = self.request('replacement')
        R.route_decode_requests(self.manager, replacement)
        self.assertEqual(replacement.routed_dp_rank, 2)

    def test_only_active_ranks_and_explicit_policy(self):
        R.route_decode_requests(self.manager, R.ActiveRanksOutput(
            status=[False, False, True, False],
        ))
        req = self.request('new')
        R.route_decode_requests(self.manager, req)
        self.assertEqual(req.routed_dp_rank, 2)
        self.parallel.load_balance_method = 'round_robin'
        req = self.request('explicit-round-robin')
        R.route_decode_requests(self.manager, req)
        self.assertIsNone(req.routed_dp_rank)


if __name__ == '__main__':
    unittest.main()
