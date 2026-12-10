# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from collections import namedtuple
from contextlib import ExitStack
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.layers import moe
from hcu_sglang.layers.moe import qwen4_verify as routing


def batch(bs=4, *, verify=True, width=4):
    return SimpleNamespace(
        batch_size=bs,
        forward_mode=SimpleNamespace(is_target_verify=lambda: verify),
        spec_info=SimpleNamespace(num_tokens_per_req=width),
    )


class RoutingEligibilityTests(unittest.TestCase):
    def test_opt_in_and_verify_geometry(self):
        with patch.object(routing, "enabled", return_value=False):
            self.assertFalse(routing.use_for_batch(batch()))
        with patch.object(routing, "enabled", return_value=True):
            for bs in (1, 8, 32, 64):
                with self.subTest(bs=bs):
                    self.assertTrue(routing.use_for_batch(batch(bs)))
            for name, case in (
                ("empty", batch(0)),
                ("oversized", batch(65)),
                ("decode", batch(verify=False)),
                ("different verify width", batch(width=5)),
                ("missing spec", SimpleNamespace(**{**vars(batch()), "spec_info": None})),
            ):
                with self.subTest(name=name):
                    self.assertFalse(routing.use_for_batch(case))

    def test_compile_and_incompatible_hidden_fall_back_before_routing(self):
        x = torch.empty((4, 2048), dtype=torch.bfloat16)
        with (
            patch.object(routing, "enabled", return_value=True),
            patch.object(torch.compiler, "is_compiling", return_value=True),
        ):
            self.assertFalse(routing.use_for_batch(batch(1)))
        with (
            patch.dict(sys.modules, {"sglang.srt.layers.moe.topk": SimpleNamespace(StandardTopKOutput=tuple)}),
            patch.object(routing, "_select_solution") as select,
        ):
            for hidden in (x, x[:, :1024], x.float()):
                self.assertIsNone(routing.try_route(None, hidden, batch(1)))
            select.assert_not_called()


class RoutingHandoffTests(unittest.TestCase):
    def test_only_matching_standard_dispatch_consumes_route(self):
        standard = namedtuple("StandardTopKOutput", "topk_weights topk_ids router_logits")
        hidden = torch.empty(4, 2048, dtype=torch.bfloat16)
        logits = torch.empty(4, 256, dtype=torch.bfloat16)
        observer = SimpleNamespace(capture_routed_experts_if_allowed=Mock(),
                                   get_global_expert_distribution_recorder=Mock())
        launch = Mock()
        gate = Mock(return_value=(logits, None))
        result = object()
        layer = Mock()
        mlp = SimpleNamespace(gate=gate, experts=layer,
                              topk=SimpleNamespace(layer_id=26, topk_config=object()))
        dispatched = []
        def consume(h, selected):
            self.assertIs(h, hidden)
            self.assertIsInstance(selected, standard)
            dispatch = SimpleNamespace(hidden_states=h, topk_output=selected)
            route = routing._consume_route(layer, dispatch)
            self.assertIsNotNone(route)
            self.assertIs(route.output, launch.call_args.args[8])
            self.assertIs(selected.topk_ids, launch.call_args.args[1])
            self.assertIs(selected.topk_weights, launch.call_args.args[2])
            self.assertIsNone(routing._consume_route(object(), dispatch))
            self.assertIsNone(routing._consume_route(layer, SimpleNamespace(hidden_states=h.clone(), topk_output=selected)))
            changed = standard(selected.topk_weights, selected.topk_ids.clone(), selected.router_logits)
            self.assertIsNone(routing._consume_route(layer, SimpleNamespace(hidden_states=h, topk_output=changed)))
            dispatched.append(dispatch)
            return result
        layer.side_effect = consume
        kernels = SimpleNamespace(launch=launch, workspace_words=lambda _: 0)
        with ExitStack() as stack:
            stack.enter_context(patch.dict(sys.modules, {
                "sglang.srt.layers.moe.topk": SimpleNamespace(StandardTopKOutput=standard),
                "hcu_sglang.kernels.moe.qwen4_verify_routing": kernels,
            }))
            stack.enter_context(patch.object(moe, "topk_source", observer, create=True))
            stack.enter_context(patch.object(torch.Tensor, "is_cuda", property(lambda _: True)))
            stack.enter_context(patch.object(routing, "get_gcn_arch", return_value="gfx936"))
            stack.enter_context(patch.object(routing, "_vendor_supported", return_value=True))
            stack.enter_context(patch.object(routing, "_select_solution", return_value=(10001, 20000)))
            stack.enter_context(patch.object(routing, "_scratch_for", return_value=(None, None)))
            self.assertIs(routing.try_route(mlp, hidden, batch(1)), result)
            gate.assert_called_once_with(hidden)
            observer.capture_routed_experts_if_allowed.assert_called_once_with(
                mlp.topk.topk_config, 26, dispatched[0].topk_output.topk_ids)
            self.assertIsNone(routing._consume_route(layer, dispatched[0]))
            def fail(h, selected):
                consume(h, selected)
                raise RuntimeError("downstream failure")
            layer.side_effect = fail
            with self.assertRaisesRegex(RuntimeError, "downstream failure"):
                routing.try_route(mlp, hidden, batch(1))
            self.assertIsNone(routing._consume_route(layer, dispatched[-1]))


class CaptureOwnershipTests(unittest.TestCase):
    def test_capture_reuses_warmup_state_and_recapture_has_its_own_storage(self):
        owner = SimpleNamespace()
        device = torch.device("cpu")
        runner = SimpleNamespace(capture_forward_mode=batch().forward_mode, captured_req_width=4)
        backend = SimpleNamespace(_cuda_graph_runner=runner, _graphs={},
                                  _capture_stream=SimpleNamespace(cuda_stream=22))
        used = []
        def forward():
            scratch = routing._scratch_for(owner, device, 16, 256)
            self.assertIsNotNone(scratch)
            used.append(scratch)
        def capture(b, key, run):
            run()
            with (
                patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
                patch.object(torch.cuda, "current_stream", return_value=b._capture_stream),
            ):
                run()
            b._graphs[key] = SimpleNamespace()
            return b._graphs[key]
        with (
            patch.object(routing, "enabled", return_value=True),
            patch.object(torch.cuda, "current_stream", return_value=SimpleNamespace(cuda_stream=11)),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            first = routing.around_capture_one(capture, backend, 4, forward)
            second = routing.around_capture_one(capture, backend, 4, forward)
            with patch.object(torch.cuda, "is_current_stream_capturing", return_value=True):
                self.assertIsNone(routing._scratch_for(owner, device, 16, 256))
        self.assertIsNot(first, second)
        for offset in (0, 1):
            self.assertIs(used[0][offset], used[1][offset])
            self.assertIs(used[2][offset], used[3][offset])
            self.assertNotEqual(used[0][offset].data_ptr(), used[2][offset].data_ptr())

    def test_capture_exception_releases_context(self):
        runner = SimpleNamespace(capture_forward_mode=batch().forward_mode, captured_req_width=4)
        backend = SimpleNamespace(_cuda_graph_runner=runner, _graphs={})
        def fail():
            raise ValueError("capture stopped")
        with patch.object(routing, "enabled", return_value=True):
            with self.assertRaisesRegex(ValueError, "capture stopped"):
                routing.around_capture_one(lambda _b, _k, run: run(), backend, 4, fail)
        self.assertIsNone(routing._capture_scratch.get())
        self.assertEqual(backend._graphs, {})


if __name__ == "__main__":
    unittest.main()
