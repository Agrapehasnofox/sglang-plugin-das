from types import SimpleNamespace
import unittest

import torch

from hcu_sglang.mem_cache import dsv41_request_window as hook_mod


class TestDsv41RequestWindowCache(unittest.TestCase):
    def test_40_layer_history_src_reused_once_per_step_and_bit_exact(self):
        if not torch.cuda.is_available():
            self.skipTest("requires HCU/CUDA device")
        from sglang.srt.mem_cache import dsv41_request_window as R

        class DummyPool:
            def __init__(self, rows, layers):
                self.size = rows
                self.kv_layout = "NHD"
                self.kv_buffer = [
                    torch.arange(rows * 4, device="cuda", dtype=torch.float32)
                    .view(rows, 4)
                    .clone()
                    for _ in range(layers)
                ]

        saved_copy = R.copy_packed_tokens
        saved_capturing = R._capturing
        saved_cap_mode = R.get_is_capture_mode
        calls = {"history_src": 0}
        copied_srcs = []

        def fake_copy(src_buf, dst_buf, src, loc, page_size, layout):
            copied_srcs.append(src.clone())

        cap_state = {"capturing": False, "mode": False}
        R.copy_packed_tokens = fake_copy
        R._capturing = lambda: cap_state["capturing"]
        R.get_is_capture_mode = lambda: cap_state["mode"]
        try:
            win = R.RequestWindow(DummyPool, num_slots=4, layers=40, page_size=1, capacity=16, workspace_rows=8)
            orig_history_src = win._history_src

            def counted_history_src(layout):
                calls["history_src"] += 1
                return orig_history_src(layout)

            win._history_src = counted_history_src
            layout = SimpleNamespace(
                size=8,
                history_valid=torch.ones(8, device="cuda", dtype=torch.bool),
                history_req=torch.zeros(8, device="cuda", dtype=torch.int64),
                history_pos=torch.arange(8, device="cuda", dtype=torch.int64),
                history_loc=torch.arange(8, device="cuda", dtype=torch.int64),
            )
            hook_mod.around_activate(
                R.RequestWindow.activate.__wrapped__
                if hasattr(R.RequestWindow.activate, "__wrapped__")
                else R.RequestWindow.activate,
                win,
                layout,
            )
            win.tags[:, :8] = layout.history_pos

            orig_buffer = (
                R.RequestWindow.buffer.__wrapped__
                if hasattr(R.RequestWindow.buffer, "__wrapped__")
                else R.RequestWindow.buffer
            )
            for layer in range(40):
                hook_mod.around_buffer(orig_buffer, win, layer)
            self.assertEqual(calls["history_src"], 1)
            for src in copied_srcs[1:]:
                self.assertTrue(torch.equal(src, copied_srcs[0]))

            cap_state["capturing"] = True
            hook_mod.around_buffer(orig_buffer, win, 0)
            self.assertEqual(calls["history_src"], 2)
        finally:
            R.copy_packed_tokens = saved_copy
            R._capturing = saved_capturing
            R.get_is_capture_mode = saved_cap_mode

    def test_window_layout_padded_rows_and_leading_rows(self):
        if not torch.cuda.is_available():
            self.skipTest("requires HCU/CUDA device")
        from sglang.srt.mem_cache import dsv41_request_window as R

        if not hasattr(R.WindowLayout, "leading_rows"):
            R.WindowLayout.leading_rows = hook_mod._leading_rows
        device = torch.device("cuda")
        req = torch.tensor([0, 0, 1], device=device, dtype=torch.int64)
        pos = torch.tensor([10, 11, 20], device=device, dtype=torch.int64)
        orig_fn = (
            R.window_layout.__wrapped__
            if hasattr(R.window_layout, "__wrapped__")
            else R.window_layout
        )
        padded = hook_mod.around_window_layout(
            orig_fn, req, pos, window=128, capacity=256, num_groups=4, padded_rows=6
        )
        self.assertEqual(padded.req.numel(), 6)
        self.assertEqual(padded.size, padded.history_loc.numel() + 6)
        self.assertFalse(bool(padded.commit_mask[3:].any()))
        lead = padded.leading_rows(3)
        self.assertEqual(lead.req.numel(), 3)
        self.assertEqual(lead.write_loc.numel(), 3)
