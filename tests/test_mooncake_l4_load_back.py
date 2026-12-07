import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hcu_sglang.mem_cache import mooncake_load_back


class TestMooncakeLoadBack(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.req = SimpleNamespace(rid="r", last_node=7, swa_branching_seqlen=None)
        transfer = SimpleNamespace(device_indices=[1, 2])
        component = SimpleNamespace(build_external_linker_transfer=lambda *args: transfer)
        component2 = SimpleNamespace(build_external_linker_transfer=lambda *args: transfer)
        linker = type("FakeMooncake", (), {})()
        linker.load = lambda *args: self.events.append("queue") or True
        linker.cancel_queued_load = lambda *args: self.events.append("cancel")
        self.wrapper = SimpleNamespace(
            cache=SimpleNamespace(page_size=2),
            cache_linker=linker,
            hit_markers={"r": SimpleNamespace(device_hit_len=0, tail_hashes=["p"])},
            _components=(component, component2),
            _update_load=lambda phase, *_: self.events.append(phase),
            _skip_swa=False,
            private_load_indices={},
            inflight_load_rids=[],
        )
        self.modules = {
            "sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker":
                SimpleNamespace(MooncakeDirectLinker=type(linker)),
            "sglang.srt.mem_cache.unified_cache.components": SimpleNamespace(
                ComponentType=object(),
                ExternalLinkerLoadPhase=SimpleNamespace(ABORT="abort", PREPARE="prepare"),
                LinkerTransferPhase=SimpleNamespace(LOAD="load"),
            ),
        }

    def load(self, verdicts):
        with (
            patch.dict(sys.modules, self.modules),
            patch.object(mooncake_load_back, "_all_ranks", side_effect=verdicts) as reduce,
            patch.object(mooncake_load_back, "_still_restorable", return_value=True),
        ):
            result = mooncake_load_back.around_load_back(None, self.wrapper, self.req)
            return result, [call.args[1] for call in reduce.call_args_list]

    def test_peer_allocation_failure_rolls_back_before_queue(self):
        self.assertEqual(self.load([True, False]), ((0, 7), [True, True]))
        self.assertEqual(self.events, ["abort"])
        self.assertEqual(self.wrapper.private_load_indices, {})

    def test_peer_enqueue_failure_cancels_local_queue_before_rollback(self):
        self.assertEqual(self.load([True, True, False]), ((0, 7), [True, True, True]))
        self.assertEqual(self.events, ["queue", "cancel", "abort"])

    def test_success_keeps_official_count_and_request_private_indices(self):
        self.assertEqual(self.load([True, True, True]), ((2, 7), [True, True, True]))
        self.assertEqual(self.events, ["queue", "prepare"])
        self.assertEqual(self.wrapper.private_load_indices, {"r": [1, 2]})
        self.assertEqual(self.wrapper.inflight_load_rids, ["r"])


class TestMooncakeEarlySend(unittest.TestCase):
    def test_prefill_waits_for_private_load_with_staging_boundary_frozen(self):
        source = Path(__file__).resolve().parents[1] / "hcu_sglang" / "disagg" / "prefill.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                      and node.name == "maybe_send_cached_prefix_chunk")
        sent = []
        state = SimpleNamespace(
            Scheduler=object,
            Req=object,
            envs=SimpleNamespace(SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=
                                 SimpleNamespace(get=lambda: True)),
        )
        namespace = vars(state)
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        send = namespace[method.name]
        req = SimpleNamespace(rid="r", prefix_len=16, host_hit_length=8, early_send_prefix_end=None,
                              pending_bootstrap=False, start_send_idx=0)
        linker = SimpleNamespace(private_load_indices={"r": [8]})
        scheduler = SimpleNamespace(
            enable_staging=True, enable_overlap=False, tree_cache=SimpleNamespace(linker=linker),
            token_to_kv_pool_allocator=SimpleNamespace(page_size=8),
            send_kv_chunk=lambda *args, **kwargs: sent.append(kwargs),
        )
        send(scheduler, req)
        self.assertEqual(sent, [])
        self.assertEqual(req.early_send_prefix_end, 8)
        linker.private_load_indices.clear()
        req.prefix_len = 24
        send(scheduler, req)
        self.assertEqual(sent, [{"last_chunk": False, "end_idx": 8}])


if __name__ == "__main__":
    unittest.main()
