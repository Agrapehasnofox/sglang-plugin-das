from concurrent.futures import Future
from types import SimpleNamespace as S
from unittest.mock import Mock

import pytest

from hcu_sglang import recipes
from hcu_sglang.disagg import qwen4 as pd
from hcu_sglang.environ import register_envs
from hcu_sglang.models.qwen import qsa_tp_rows
from sglang.srt.disaggregation import decode
from sglang.srt.disaggregation.base import KVPoll

register_envs()


@pytest.mark.parametrize("mode", ["prefill", "decode", "null"])
def test_v1_launch(mode):
    args = recipes.parse_launch_args([
        "--attn-dp-size", "4", "--disaggregation-mode", mode,
        "--enable-prefill-delayer", "--prefill-delayer-queue-min-ratio", "0",
    ])
    assert args["attn_dp_size"] == "4"
    recipe = recipes.load_recipe("qwen38-flash-next-mixed-w4a8.yaml")
    env, sources = recipes.resolve(recipe, args, inherited={"GPU_MAX_HW_QUEUES": "3"})
    assert sources["GPU_MAX_HW_QUEUES"] == "explicit"
    assert env["GPU_MAX_HW_QUEUES"] == "3"
    assert env["HCU_SLIMQUANT"] == "0"
    assert env["SGLANG_QWEN4_PREFILL_QSA_IMPL"] == "native-paged"
    assert ("SGLANG_HCU_PD_BALANCE" in env) == (mode != "null")
    assert ("SGLANG_HCU_QWEN4_PD" in env) == (mode != "null")
    assert ("SGLANG_HCU_PREFILL_MIXED_TIMEOUT" in env) == (mode == "prefill")
    assert ("SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING" in env) == (mode == "prefill")
    assert env.get("SGLANG_MOONCAKE_FINAL_POLL_TIMEOUT_MS") == ("500" if mode == "prefill" else None)
    assert ("SGLANG_DISAGGREGATION_WAITING_TIMEOUT" in env) == (mode == "decode")


@pytest.mark.parametrize("width", [0, 16])
def test_v1_max_row_keys(monkeypatch, width):
    monkeypatch.setenv("SGLANG_HCU_QSA_PREFILL_TP_ROWS", "0")
    original = Mock()
    args = [object() for _ in range(7)]
    qsa_tp_rows.around_select_prefill_tokens(original, *args, max_row_keys=width)
    original.assert_called_once_with(*args, max_row_keys=width)


def test_v1_rank_deadline(monkeypatch):
    monkeypatch.setenv("SGLANG_HCU_PD_BOOTSTRAP_TIMEOUT", "100")
    monkeypatch.setattr(pd.time, "monotonic", lambda: 130)
    queue = object.__new__(decode.DecodePreallocQueue)
    entries = []
    for room, start in enumerate([0, 60, 70]):
        req = S(bootstrap_room=room, bootstrap_host="127.0.0.1", bootstrap_port=8100, rid=str(room))
        receiver = Mock(conclude_state=None)
        entry = decode.DecodeRequest(req, receiver, awaiting_prefill_dp_rank=True)
        entry.rank_query_start_time = start
        entries.append(entry)
    queue.queue = S(items=lambda: entries)
    queue._ensure_prefill_info = lambda groups: groups
    queue._resolve_prefill_dp_rank = lambda req: None
    queue._init_receiver = Mock()
    future = Future()
    queue._prefill_dp_rank_queries = {"127.0.0.1:8100": ((1, 2), future)}
    pd.resolve_pending(None, queue)
    assert entries[0].kv_receiver.conclude_state == KVPoll.Failed
    assert not entries[0].awaiting_prefill_dp_rank
    entries[0].kv_receiver.ensure_abort_notified.assert_called_once()
    queue._init_receiver.assert_not_called()
    future.set_result({"2": 3})
    pd.resolve_pending(None, queue)
    queue._init_receiver.assert_called_once_with(entries[2], 3)
    assert entries[1].awaiting_prefill_dp_rank


def test_prefill_drain_once(monkeypatch):
    from collections import deque
    monkeypatch.setattr(pd, "get_disagg", lambda: S(disaggregation_mode="prefill"))
    monkeypatch.setenv("SGLANG_HCU_PD_PREFILL_DRAIN_MODE", "wait")
    scheduler = Mock(enable_overlap=True, last_batch=True, result_queue=deque([(1, 2)]))
    pd.before_prefill_admission(scheduler, running_batch=None)
    pd.before_prefill_admission(scheduler, running_batch=None)
    scheduler.process_batch_result.assert_called_once_with(1, 2)
    scheduler.process_disagg_prefill_transfer_queue.assert_called_once()
    assert scheduler.last_batch is None and not scheduler.result_queue


def test_v1_staging_snapshot(monkeypatch):
    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
    from hcu_sglang.disagg.prefill import SchedulerDisaggregationPrefillMixin as HCU

    monkeypatch.setenv("SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX", "1")
    for cls in (SchedulerDisaggregationPrefillMixin, HCU):
        req = S(early_send_prefix_end=None, pending_bootstrap=False, prefix_len=96, host_hit_length=32)
        cls.maybe_send_cached_prefix_chunk(S(enable_staging=True), req, allow_send=False)
        assert req.early_send_prefix_end == 64


def test_v1_handoff_replay_preserves_native_slots(monkeypatch):
    import torch
    from hcu_sglang.layers.attention.linear import kda_backend as backend

    class Base:
        device = "cpu"
        _graph_seq_len_fill_value = 1

        def _forward_metadata(self, forward_batch):
            return forward_batch

        def _capture_metadata(self, bs, req_pool_indices, *args):
            return bs

        def _replay_metadata(self, bs, indices, mode, spec, lengths, padding, **kwargs):
            return padding, kwargs["ragged_verify_layout"]

    class Hybrid:
        def update_mamba_state_after_mtp_verify(self, *, state_slots):
            return state_slots

    monkeypatch.setattr(backend.gdn_commit, "enabled", lambda: True)
    backend._install_state_slot_hooks(Base, Hybrid)
    linear = Base()
    linear._capture_metadata(2, torch.tensor([4, 9]))
    rows = linear.handoff_rows_list[1]
    sentinel = object()
    assert linear._replay_metadata(2, torch.tensor([8, 0]), None, None, torch.tensor([7, 1]),
                                   ragged_verify_layout=sentinel) == (1, sentinel)
    assert rows is linear.handoff_rows_list[1]
    assert rows.tolist() == [8, -1]
    monkeypatch.setattr(backend.gdn_commit, "enabled", lambda: False)
    hybrid = Hybrid()
    hybrid.linear_attn_backend = S(state_pool=S())
    assert hybrid.update_mamba_state_after_mtp_verify(state_slots=sentinel) is sentinel


def test_use_native_v1_request_and_dp_interfaces(monkeypatch):
    from hcu_sglang import prefill_admission, prefill_graph_sync, prefill_memory_budget, prefill_request
    from hcu_sglang.mem_cache import window_cache_init
    from sglang.srt.plugins.hook_registry import HookRegistry
    from hcu_sglang.utils.detection import use_qwen4_kv_storage

    monkeypatch.setenv("SGLANG_HCU_QWEN4_W4A8", "1")
    assert use_qwen4_kv_storage()
    register = Mock()
    monkeypatch.setattr(HookRegistry, "register", register)
    for module in (prefill_admission, prefill_graph_sync, prefill_memory_budget,
                   prefill_request, window_cache_init):
        monkeypatch.setattr(module, "is_hcu", lambda: True)
        module.register_hooks()
    register.assert_not_called()


def test_v1_decode_routing(monkeypatch):
    from hcu_sglang.disagg import decode_routing as routing

    monkeypatch.setenv("SGLANG_HCU_PD_BALANCE", "1")
    monkeypatch.setattr(routing, "get_disagg", lambda: S(disaggregation_mode="decode"))
    monkeypatch.setattr(routing, "get_parallel", lambda: S(
        load_balance_method="total_requests", num_dp_ranks=4))
    monkeypatch.setattr(routing, "get_serving", lambda: S(tokenizer_worker_num=1))
    monkeypatch.setattr(routing, "get_exec", lambda: S(moe=S(elastic_ep_backend=None)))
    states = {rid: S(dispatched=False, finished=False) for rid in ("one", "two", "three")}
    states["active"] = S(dispatched=True, finished=False, hcu_dispatched_rank=0)
    states["done"] = S(dispatched=True, finished=True, hcu_dispatched_rank=2)
    manager = S(rid_to_state=states)
    routing.route_decode_requests(manager, routing.ActiveRanksOutput(status=[True, False, True, True]))
    batch = routing.BatchTokenizedGenerateReqInput(batch=[
        S(rid="one", routed_dp_rank=None),
        S(rid="two", routed_dp_rank=0),
        S(rid="three", routed_dp_rank=None),
    ])
    routing.route_decode_requests(manager, batch)
    assert [req.routed_dp_rank for req in batch] == [2, 0, 3]
    assert [states[req.rid].hcu_dispatched_rank for req in batch] == [2, 0, 3]


def test_v1_mamba_checkpoint_uses_native_slots(monkeypatch):
    from hcu_sglang.mem_cache import cpu_cache
    from sglang.srt.plugins.hook_registry import HookRegistry

    register = Mock()
    monkeypatch.setattr(HookRegistry, "register", register)
    monkeypatch.setattr(cpu_cache, "is_hcu", lambda: True)
    # Where the host's MambaComponent carries the checkpoint state itself (SGLang 1.0.0 does), the plugin's
    # copies of it stay off in every mode: against 1.0.0 they read int8_ckpt_pool, which the host removed.
    copies_serve = not cpu_cache.host_carries_mamba_checkpoint_state()
    for flag in ("1", "0"):
        monkeypatch.setenv("SGLANG_HCU_QWEN4_W4A8", flag)
        register.reset_mock()
        cpu_cache.register_hooks()
        names = [call.args[0] for call in register.call_args_list]
        assert any(name.endswith("MambaComponent.prepare_for_caching_req")
                   for name in names) == (copies_serve and flag == "0")
        assert any(name.endswith("MultiModalStaticCache.set") for name in names)


def test_v1_replayssm_commit_uses_verify_slots(monkeypatch):
    import inspect
    from hcu_sglang import speculative_compat, speculative_kda
    from sglang.srt.plugins.hook_registry import HookRegistry

    monkeypatch.setenv("SGLANG_HCU_QWEN4_W4A8", "1")
    monkeypatch.setattr(speculative_kda, "is_hcu", lambda: True)
    register = Mock()
    monkeypatch.setattr(HookRegistry, "register", register)
    speculative_kda.register_hooks()
    register.assert_not_called()
    assert "state_slots" in inspect.signature(
        speculative_kda.N.commit_mamba_states_after_verify
    ).parameters
    commit = Mock()
    worker = S(model_runner=S(attn_backend=S()))
    slots = object()
    speculative_compat.commit_mamba_states_after_verify(
        commit, worker, None, None, None, 4, state_slots=slots
    )
    commit.assert_called_once_with(worker, None, None, None, 4, state_slots=slots)


def test_drain_before_chunked_slot_is_reassigned(monkeypatch):
    from collections import deque
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType
    from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin

    monkeypatch.setattr(pd, "get_disagg", lambda: S(disaggregation_mode="prefill"))
    monkeypatch.setenv("SGLANG_HCU_PD_PREFILL_DRAIN_MODE", "wait")
    hooks = {}
    monkeypatch.setattr(HookRegistry, "register", lambda target, fn, kind: hooks.update(
        {target: (fn, kind)}))
    pd.register_hooks()
    drain, kind = hooks["sglang.srt.managers.scheduler.Scheduler.get_new_batch_prefill"]
    assert kind == HookType.BEFORE
    req = S(inflight_steps=1, extend_end=4096)
    scheduler = Mock(enable_overlap=True, last_batch=S(prefill_chunk_processed=False),
                     chunked_req=req, result_queue=deque([(S(chunked_req=req), None)]))
    def consume(batch, result):
        assert scheduler.last_batch.prefill_chunk_processed
        assert scheduler.chunked_req is batch.chunked_req
        req.inflight_steps -= 1

    def admit(running_batch):
        drain(scheduler, running_batch)
        assert req.inflight_steps == 0
        scheduler.chunked_req = None
        return S(batch_to_run=None, running_batch=running_batch)

    scheduler.process_batch_result.side_effect = consume
    scheduler.get_new_batch_prefill.side_effect = admit
    scheduler.dp_attn_adapter.maybe_prepare_mlp_sync_batch.return_value = None
    SchedulerDisaggregationPrefillMixin.get_next_disagg_prefill_batch_to_run(
        scheduler, S(), scheduler.last_batch)
    scheduler.process_batch_result.assert_called_once()
    assert scheduler.last_batch is None and not scheduler.result_queue


def test_sigterm_joins_bootstrap_on_its_own_loop():
    import asyncio
    import uvloop
    from sglang.srt.disaggregation.mooncake.conn import MooncakeKVBootstrapServer

    async def run():
        server = MooncakeKVBootstrapServer("127.0.0.1", 0)
        manager = S(bootstrap_server=server, gracefully_exit=False)

        async def drain(owner):
            assert owner.bootstrap_server.thread.is_alive()
            owner.gracefully_exit = True
            return 42

        try:
            for _ in range(200):
                if server._runner and server._runner.addresses:
                    break
                await asyncio.sleep(0.01)
            assert server._runner.addresses
            assert server._background_tasks
            assert await pd.around_sigterm_watchdog(drain, manager) == 42
            assert not server.thread.is_alive()
            assert server._loop.is_closed()
            assert not server._background_tasks
        finally:
            if server.thread.is_alive():
                server.close()

    policy = asyncio.get_event_loop_policy()
    try:
        asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
        asyncio.run(run())
    finally:
        asyncio.set_event_loop_policy(policy)


def test_watchdog_skips_decode_and_propagates_exit():
    import asyncio

    async def done(manager):
        raise SystemExit(0)

    with pytest.raises(SystemExit) as exc:
        asyncio.run(pd.around_sigterm_watchdog(done, S(bootstrap_server=None)))
    assert exc.value.code == 0


@pytest.mark.parametrize("poll,shutdown", [(True, False), (False, False), (True, True)])
def test_transfer_progress_before_prefill_copy(monkeypatch, poll, shutdown):
    from collections import deque
    monkeypatch.setattr(pd, "get_disagg", lambda: S(disaggregation_mode="prefill"))
    monkeypatch.setenv("SGLANG_HCU_PD_PREFILL_DRAIN_MODE", "wait")
    events = []
    scheduler = Mock(enable_overlap=True, last_batch=True, gracefully_exit=shutdown,
                     result_queue=deque([(1, 2)]), disagg_prefill_transfer_queue=[1])
    scheduler._is_transfer_wait_polling_enabled.return_value = poll
    scheduler.is_disagg_prefill_batch_result_ready.side_effect = [False, True]
    scheduler.process_batch_result.side_effect = lambda *a: events.append("copy")
    scheduler.process_disagg_prefill_transfer_queue.side_effect = lambda: events.append("transfer")
    pd.before_prefill_admission(scheduler)
    assert events == (["transfer"] if poll and not shutdown else []) + ["copy", "transfer"]
    assert not scheduler.result_queue and scheduler.last_batch is None


@pytest.mark.parametrize("tp,timeout,keep,polls", [
    (1, "500", False, 1), (1, "0", True, 0), (1, "500", True, 2), (2, "500", True, 0),
])
def test_bounded_transfer_poll_before_forward(monkeypatch, tp, timeout, keep, polls):
    monkeypatch.setattr(pd, "get_disagg", lambda: S(disaggregation_mode="prefill"))
    monkeypatch.setattr(pd, "get_parallel", lambda: S(attn_cp_size=1, pp_size=1))
    monkeypatch.setenv("SGLANG_HCU_PD_PREFILL_DRAIN_MODE", "wait")
    monkeypatch.setenv("SGLANG_MOONCAKE_FINAL_POLL_TIMEOUT_MS", timeout)
    monkeypatch.setattr(pd, "time", S(monotonic=Mock(side_effect=[0, 0, .1, .51, .52])))
    pending = [S(bootstrap_room=42, pending_bootstrap=False)]
    scheduler = Mock(disagg_prefill_transfer_queue=pending, _hcu_polled_rooms=set(),
                     gracefully_exit=False, dp_tp_group=S(world_size=tp))
    if not keep:
        scheduler.process_disagg_prefill_transfer_queue.side_effect = pending.clear
    pd.before_prefill_forward(scheduler, object())
    pd.before_prefill_forward(scheduler, object())
    assert scheduler.process_disagg_prefill_transfer_queue.call_count == polls
    assert bool(pending) == keep


@pytest.mark.parametrize("timeout,enabled", [("0", False), ("500", True)])
def test_final_poll_hook_is_opt_in(monkeypatch, timeout, enabled):
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    monkeypatch.setenv("SGLANG_MOONCAKE_FINAL_POLL_TIMEOUT_MS", timeout)
    register = Mock()
    monkeypatch.setattr(HookRegistry, "register", register)
    pd.register_hooks()
    target = "sglang.srt.managers.scheduler.Scheduler.run_batch"
    hooks = [call.args[1:] for call in register.call_args_list if call.args[0] == target]
    assert hooks == ([(pd.before_prefill_forward, HookType.BEFORE)] if enabled else [])


@pytest.mark.parametrize("qwen,enabled", [(True, True), (True, False), (False, True), (False, False)])
def test_v1_pd_registration(monkeypatch, qwen, enabled):
    from hcu_sglang import disaggregation
    from hcu_sglang.disagg import integration, kv_storage, storage_queues
    from sglang.srt.plugins.hook_registry import HookRegistry

    monkeypatch.setenv("SGLANG_HCU_QWEN4_W4A8", str(int(qwen)))
    monkeypatch.setenv("SGLANG_HCU_QWEN4_KV_STORAGE", "0")
    monkeypatch.setenv("SGLANG_HCU_QWEN4_PD", str(int(enabled)))
    monkeypatch.setenv("SGLANG_MOONCAKE_FINAL_POLL_TIMEOUT_MS", "500")
    monkeypatch.setattr(disaggregation, "is_hcu", lambda: True)
    monkeypatch.setattr(integration, "is_hcu", lambda: True)
    register = Mock()
    monkeypatch.setattr(HookRegistry, "register", register)
    disaggregation.register_hooks()
    hooks = [call.args[1] for call in register.call_args_list]
    for hook in (pd.before_prefill_admission, pd.before_prefill_forward,
                 pd.resolve_pending, pd.around_sigterm_watchdog):
        assert hooks.count(hook) == int(qwen and enabled)
    for hook in (kv_storage.setup_state_kv_args, storage_queues.pre_alloc,
                 kv_storage.validate_peer, disaggregation.after_storage_setup):
        assert hooks.count(hook) == int(not qwen)


@pytest.mark.parametrize("mode", ["prefill", "decode"])
def test_v1_qwen4_pd_resolution(monkeypatch, mode):
    from hcu_sglang.disagg import glm53_decode_radix as resolver
    from sglang.srt.arg_groups import model_override_base, overrides

    monkeypatch.setenv("SGLANG_HCU_QWEN4_W4A8", "1")
    monkeypatch.setattr(resolver, "is_hcu", lambda: True)
    view = S(disaggregation_mode=mode, disaggregation_transfer_backend="mooncake",
             quantization="slimquant_w4a8_marlin")
    model = S(hf_config=S(model_type="qwen4_exp"))
    monkeypatch.setattr(overrides, "resolving_view", lambda _: view)
    monkeypatch.setattr(model_override_base, "model_config_of", lambda _: model)
    previous = Mock()
    assert resolver.resolve_pd_disaggregation(view, previous) is previous.return_value
    previous.assert_called_once_with(view)
    view.quantization = "other"
    previous.side_effect = ValueError("native PD validation")
    with pytest.raises(ValueError, match="native PD validation"):
        resolver.resolve_pd_disaggregation(view, previous)
