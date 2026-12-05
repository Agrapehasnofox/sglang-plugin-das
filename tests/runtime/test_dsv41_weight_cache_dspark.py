from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hcu_sglang import server_args_hooks, weight_cache


class TestDsv41WeightCacheDspark(unittest.TestCase):
    def test_load_format_resolution_allows_supported_speculative_algorithms(self):
        err = ValueError(
            "--weight-cache-mode is not supported together with speculative "
            "decoding (--speculative-algorithm): the weight cache daemon does "
            "not export the draft model's weights."
        )

        def fail_previous(_server_args):
            raise err

        with patch.object(server_args_hooks, "is_hcu", return_value=True):
            for alg in ("EAGLE", "EAGLE3", "DSPARK"):
                view = SimpleNamespace(weight_cache_mode="client", speculative_algorithm=alg)
                with patch.object(server_args_hooks, "_resolving_view", return_value=view):
                    self.assertIsNone(server_args_hooks._load_format_resolution(object(), fail_previous))

            bad_view = SimpleNamespace(weight_cache_mode="client", speculative_algorithm="NEXTN")
            with patch.object(server_args_hooks, "_resolving_view", return_value=bad_view):
                with self.assertRaises(ValueError):
                    server_args_hooks._load_format_resolution(object(), fail_previous)

    def test_draft_worker_disables_ipc_weight_cache_while_target_keeps_it(self):
        calls = []

        def fake_maybe(*, load_config):
            calls.append(load_config.weight_cache_mode)
            load_config.load_format = "ipc_cache"

        def fake_load(self):
            weight_cache.around_maybe_enable_ipc_weight_cache(fake_maybe, load_config=self.load_config)

        draft_runner = SimpleNamespace(
            is_draft_worker=True,
            load_config=SimpleNamespace(weight_cache_mode="client", weight_cache_socket="/tmp/wc.sock", load_format="auto"),
        )
        target_runner = SimpleNamespace(
            is_draft_worker=False,
            load_config=SimpleNamespace(weight_cache_mode="client", weight_cache_socket="/tmp/wc.sock", load_format="auto"),
        )

        weight_cache.around_model_runner_load_model(fake_load, draft_runner)
        self.assertEqual(draft_runner.load_config.weight_cache_mode, "off")
        self.assertIsNone(draft_runner.load_config.weight_cache_socket)
        self.assertEqual(draft_runner.load_config.load_format, "auto")
        self.assertEqual(calls, [])

        weight_cache.around_model_runner_load_model(fake_load, target_runner)
        self.assertEqual(target_runner.load_config.load_format, "ipc_cache")
        self.assertEqual(calls, ["client"])
