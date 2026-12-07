import threading
import unittest
from types import SimpleNamespace

from hcu_sglang.mem_cache.mooncake_prefetch import WaitingQueuePrefetch
from hcu_sglang.mem_cache.mooncake_reads import around_load_layer_wise


class Store:
    def __init__(self):
        self.events = []

    def batch_get_session_start(self, keys):
        self.events.append(("start", tuple(keys)))
        return [0] * len(keys)

    def batch_get_session_start_with_sources(self, keys):
        return self.batch_get_session_start(keys), ["dfs"] * len(keys)

    def batch_get_session_prefetch(self, keys):
        self.events.append(("prefetch", tuple(keys)))
        return [0] * len(keys)

    def batch_get_session_refresh(self, keys):
        self.events.append(("refresh", tuple(keys)))
        return [0] * len(keys)

    def batch_get_session_end(self, keys):
        self.events.append(("end", tuple(keys)))

    def batch_get_into_multi_buffer_ranges(self, keys, pointers, sizes, offsets):
        self.events.append(("read", tuple(keys), pointers, offsets))
        return [sum(parts) for parts in sizes]


class MooncakeNativeReadsTest(unittest.TestCase):
    def setUp(self):
        self.store = Store()
        self.storage = SimpleNamespace(
            store=self.store,
            _get_hybrid_page_component_keys=lambda keys, transfer: (keys, 1),
            _tag_keys=list,
        )
        pool = SimpleNamespace(
            prepare_locations=list,
            get_prepared_layer_range_meta=lambda locations, layer: (
                [[100 + layer * 4] for _ in locations],
                [[4] for _ in locations],
                [[layer * 4] for _ in locations],
            ),
        )
        self.linker = SimpleNamespace(
            storage=self.storage,
            pools={"kv": pool},
            num_layers=2,
            layer_done_counter=SimpleNamespace(
                complete=lambda batch, layer: self.store.events.append(("ready", batch, layer))
            ),
        )
        self.transfers = [[SimpleNamespace(name="kv", keys=["p"], host_indices=[0])]]

    def test_aggregate_reads_both_layers_then_ends_session_before_ready(self):
        self.linker._hcu_mooncake_read_options = (True, 1, False, False, False)
        around_load_layer_wise(None, self.linker, 8, self.transfers)
        self.assertEqual(self.store.events, [
            ("start", ("p",)), ("read", ("p",), [[100, 104]], [[0, 4]]),
            ("end", ("p",)), ("ready", 8, 0), ("ready", 8, 1),
        ])

    def test_partial_start_is_ended_and_publishes_no_layer(self):
        self.linker._hcu_mooncake_read_options = (False, 10, False, False, False)
        self.store.batch_get_session_start = lambda keys: [-1]
        with self.assertRaisesRegex(RuntimeError, "session start failed"):
            around_load_layer_wise(None, self.linker, 0, self.transfers)
        self.assertEqual(self.store.events, [("end", ("p",))])

    def test_read_plan_publishes_first_layer_before_run_returns(self):
        self.linker._hcu_mooncake_read_options = (False, 10, True, False, False)
        pool = self.linker.pools["kv"]
        pool.packed = True
        pool.layer_mapping = {0: 0, 1: 1}
        pool.buffer_meta = [[(100, 8, 4), (104, 8, 4)]]
        pool._component_offsets = [[0, 4]]
        first_ready = threading.Event()
        started = threading.Event()

        def complete(batch, layer):
            self.store.events.append(("ready", batch, layer))
            if layer == 0:
                first_ready.set()

        def run():
            started.set()
            self.assertTrue(first_ready.wait(2))
            self.store.events.append(("run_done",))

        def wait(layer):
            self.assertEqual(layer, 0)
            self.assertTrue(started.wait(2))

        self.linker.layer_done_counter.complete = complete
        self.store.create_read_plan = lambda *args, **kwargs: SimpleNamespace(run=run, wait=wait)
        around_load_layer_wise(None, self.linker, 8, self.transfers)
        self.assertEqual(self.store.events, [("ready", 8, 0), ("run_done",), ("ready", 8, 1)])

    def test_prefetch_session_shared_with_formal_load_until_both_release(self):
        queue = WaitingQueuePrefetch(self.storage, 8, 2)
        self.addCleanup(queue.close)
        self.assertTrue(queue.submit("r", ["p"]))
        self.assertEqual(queue.jobs["r"].result(timeout=2).keys, ("p",))
        self.linker._hcu_mooncake_read_options = (False, 10, False, False, False)
        self.linker._hcu_waiting_queue = queue
        around_load_layer_wise(None, self.linker, 0, self.transfers)
        self.assertEqual([e[0] for e in self.store.events], [
            "start", "prefetch", "refresh", "read", "ready", "read", "ready",
        ])
        queue.release_request("r")
        self.assertEqual(self.store.events[-1], ("end", ("p",)))

    def test_running_prefetch_cancellation_does_not_end_session_before_io(self):
        queue = WaitingQueuePrefetch(self.storage, 8, 1)
        self.addCleanup(queue.close)
        begun, proceed = threading.Event(), threading.Event()

        def prefetch(keys):
            begun.set()
            if not proceed.wait(2):
                raise RuntimeError("Test did not release the I/O")
            return [0]

        self.store.batch_get_session_prefetch = prefetch
        self.assertTrue(queue.submit("r", ["p"]))
        try:
            self.assertTrue(begun.wait(2))
            queue.release_request("r")
            self.assertEqual(self.store.events, [("start", ("p",))])
        finally:
            proceed.set()
        queue.close()
        self.assertEqual(self.store.events, [("start", ("p",)), ("end", ("p",))])


if __name__ == "__main__":
    unittest.main()
