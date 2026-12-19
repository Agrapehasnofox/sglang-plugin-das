# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The prefill of the kpool indexer is an eager break under the breakable prefill graph.

With the CI's own command for GLM-5.3-Flash-Channel-FP8 TP8 on SGLang 1.0.0 (image 1.0.0-...-20261218-2204,
2026-12-19) the server came up, and its own warmup, the first replay of the 80-token prefill graph, died on
a VMFault in the index_select of _full_topk_for_short_sequence: the captured segment held the one-row page
table of the batch it was captured with (one request), and the shape of the faulting gather is that table
gathered by the 80 entries of the capture batch's token-to-request map. The plan and the page tables of a
prefill batch change with every request, and a captured segment keeps the tensors it was captured with; the
host's own indexer therefore runs its prefill eagerly between the segments and bridges the result into a
stable buffer. The plugin's copy does the same now.

The entry, the break and the body are run here from their source on stand-ins. Where SGLang is installed,
the break is run through the host's own decorator and recorder scope as well.
"""

import ast
import functools
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

INDEXER = Path(__file__).resolve().parents[1] / "hcu_sglang/layers/attention/glm5_next/kpool/indexer.py"
BREAK, ENTRY, BODY = "_bcg_indexer_prefill", "forward_cuda", "_forward_cuda_impl"
TOPK, KPOOL = 128, 4
WIDTH = TOPK + KPOOL - 1
LIVE_BATCH_MODULE = "sglang.srt.model_executor.runner_utils.forward_batch"
TRITON_KERNEL_MODULE = "hcu_sglang.layers.attention.glm5_next.triton_kernel"


class Buffer:
    """Leading rows of int32 values: what the break, its caller and this test ask of a tensor."""

    def __init__(self, shape, dtype="int32", device=None, values=None):
        self.shape, self.dtype, self.device = tuple(shape), dtype, "stand-in"
        self.backing = list(values) if values is not None else [None] * shape[0]
        self.start, self.length = 0, shape[0]

    @property
    def ndim(self):
        return len(self.shape)

    def rows(self):
        return self.backing[self.start : self.start + self.length]

    def __getitem__(self, item):  # a slice on the leading axis: a view that shares the rows
        assert isinstance(item, slice) and item.step is None, item
        start = max(item.start or 0, 0)
        stop = min(self.length if item.stop is None else item.stop, self.length)
        view = Buffer.__new__(Buffer)
        view.__dict__.update(self.__dict__)
        view.shape = (max(stop - start, 0),) + self.shape[1:]
        view.start, view.length = self.start + start, max(stop - start, 0)
        view.of = self
        return view

    def copy_(self, source):
        assert source.shape[0] == self.length, (source.shape, self.shape)
        self.backing[self.start : self.start + self.length] = source.rows()

    def fill_(self, value):
        self.backing[self.start : self.start + self.length] = [value] * self.length


class SeqLens(list):
    """A sequence-length column on the host: len() and a largest entry."""

    def max(self):
        return SimpleNamespace(item=lambda: max(self) if self else 0)


class Recorder:
    """The host's capture as the decorator sees it: where the segments end and begin, and what runs between."""

    def __init__(self):
        self.events, self.calls = [], []

    def end_current_segment(self):
        self.events.append("end")

    def begin_next_segment(self):
        self.events.append("begin")

    def register_eager_call(self, callback):
        self.calls.append(callback)

    def retain_for_replay(self, value):
        return value


RECORDER = [None]


def stand_in_decorator(enable):
    """The contract the host's eager_on_graph documents: recorded, not run, while capturing."""

    def decorator(inner):
        @functools.wraps(inner)
        def wrapper(*args, **kwargs):
            recorder = RECORDER[0]
            if recorder is None:
                return inner(*args, **kwargs)
            recorder.end_current_segment()
            captured = tuple(recorder.retain_for_replay(arg) for arg in args)
            recorder.register_eager_call(functools.partial(inner, *captured))
            recorder.begin_next_segment()
            return None

        return wrapper

    return decorator


def batch(mode, tokens, extend_lens):
    return SimpleNamespace(
        mode=mode,
        extend_num_tokens=tokens,
        extend_seq_lens_cpu=list(extend_lens),
        seq_lens_cpu=SeqLens(extend_lens),
    )


def forward_mode(mode):
    return SimpleNamespace(
        is_extend_without_speculative=lambda: mode == "extend",
        is_decode_or_idle=lambda: mode == "decode",
        is_target_verify=lambda: mode == "target_verify",
        is_draft_extend_v2=lambda: mode == "draft_extend_v2",
    )


class Scene:
    """A capture with one 80-token request and, at replay, a live batch of two 34-token requests."""

    live_tokens, live_lens, layer = 68, [34, 34], 3
    captured = batch("extend", 80, [80])

    def __init__(self, live=None, decorator=stand_in_decorator, scope=None):
        self.recorder, self.in_breakable, self.scope = Recorder(), True, scope
        self.live = live or batch("extend", self.live_tokens, self.live_lens)
        live_module = ModuleType(LIVE_BATCH_MODULE)
        live_module.get_forward_batch = lambda: self.live
        triton_kernel = ModuleType(TRITON_KERNEL_MODULE)
        triton_kernel.act_quant = lambda *args: None
        self.modules = {LIVE_BATCH_MODULE: live_module, TRITON_KERNEL_MODULE: triton_kernel}
        self.log = []
        self.x, self.q_lora, self.positions = (Buffer((80, 4096), "bfloat16"), Buffer((80, 7168), "bfloat16"), Buffer((80,), "int64"))
        self.indexer = SimpleNamespace(index_topk=TOPK, index_kpool=KPOOL, alt_stream=None)
        self.indexer._forward_cuda_impl = self.body
        tree = ast.parse(INDEXER.read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == BREAK)
        owner = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "IndexerKPool")
        methods = {node.name: node for node in owner.body if isinstance(node, ast.FunctionDef)}
        future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
        code = compile(
            ast.fix_missing_locations(ast.Module(body=[future, function, methods[ENTRY], methods[BODY]], type_ignores=[])),
            str(INDEXER),
            "exec",
        )
        self.answered = "metadata of %d tokens" % self.live.extend_num_tokens
        self.namespace = dict(
            torch=SimpleNamespace(empty=Buffer, int32="int32", Tensor=Buffer),
            eager_on_graph=decorator,
            is_in_breakable_cuda_graph=lambda: self.in_breakable,
            effective_forward_mode=lambda forward_batch: forward_mode(forward_batch.mode),
            is_hip=lambda: False,
            is_npu=lambda: False,
            get_is_capture_mode=lambda: True,
            DUAL_STREAM_TOKEN_THRESHOLD=1024,
            get_attn_backend=lambda: SimpleNamespace(get_indexer_metadata=self.metadata_of),
        )
        exec(code, self.namespace)
        self.indexer.forward_cuda = functools.partial(self.namespace[ENTRY], self.indexer)

    def anew(self):
        """Forget the capture pass that ran: an empty recorder, an empty log."""
        self.recorder, self.log = Recorder(), []

    def body(self, **kwargs):
        """Stands where the real body's work is: answers the batch's rows, at the break's width."""
        self.log.append(("body", kwargs))
        rows = kwargs["forward_batch"].extend_num_tokens
        return Buffer((rows, WIDTH), values=range(rows))

    def metadata_of(self, layer_id, forward_batch):
        self.log.append(("metadata", forward_batch))
        return self.answered

    def forward(self, forward_batch, activations, **kwargs):
        return self.indexer.forward_cuda(*activations, forward_batch, self.layer, **kwargs)

    def capture_pass(self):
        """The capture pass of the entry, under a recorder."""
        if self.scope is None:
            RECORDER[0] = self.recorder
            try:
                return self.forward(self.captured, (self.x, self.q_lora, self.positions))
            finally:
                RECORDER[0] = None
        with self.scope.use_breakable_capture_recorder(self.recorder):
            return self.forward(self.captured, (self.x, self.q_lora, self.positions))


class KPoolPrefillBreakTests(unittest.TestCase):
    def capture_pass(self, decorator=stand_in_decorator, scope=None):
        scene = Scene(decorator=decorator, scope=scope)
        with mock.patch.dict(sys.modules, scene.modules):
            output = scene.capture_pass()
        return scene, output

    def check_capture_pass(self, decorator, scope=None):
        scene, output = self.capture_pass(decorator, scope)
        # The capture pass records the break and does no indexer work.
        self.assertEqual(scene.recorder.events, ["end", "begin"])
        self.assertEqual(len(scene.recorder.calls), 1)
        self.assertEqual(scene.log, [])
        # What the following captured segment reads: the bucket's rows, the top-k's width.
        self.assertEqual((output.shape, output.dtype), ((80, WIDTH), "int32"))
        return scene, output

    def check_replay(self, scene, output):
        with mock.patch.dict(sys.modules, scene.modules):
            scene.recorder.calls[0]()
        ((kind, given),) = scene.log
        self.assertEqual(kind, "body")
        # The activations come from the capture arguments, cut to the live batch; the batch itself is live.
        self.assertIs(given["x"].of, scene.x)
        self.assertIs(given["q_lora"].of, scene.q_lora)
        self.assertIs(given["positions"].of, scene.positions)
        self.assertEqual((given["x"].length, given["q_lora"].length, given["positions"].length), (68, 68, 68))
        self.assertIs(given["forward_batch"], scene.live)
        self.assertEqual((given["layer_id"], given["return_indices"]), (scene.layer, True))
        self.assertEqual(output.rows(), list(range(68)) + [-1] * 12)

    def test_the_capture_pass_records_the_break_and_a_stable_buffer(self):
        self.check_capture_pass(stand_in_decorator)

    def test_the_replay_runs_the_indexer_on_the_live_batch_into_the_buffer(self):
        scene, output = self.check_capture_pass(stand_in_decorator)
        self.check_replay(scene, output)

    def test_the_warmup_passes_run_the_indexer_at_once(self):
        scene, _ = self.capture_pass()
        scene.anew()
        activations = tuple(Buffer((68,) + item.shape[1:], item.dtype) for item in (scene.x, scene.q_lora, scene.positions))
        with mock.patch.dict(sys.modules, scene.modules):
            returned = scene.forward(scene.live, activations)
        ((kind, given),) = scene.log
        self.assertEqual(kind, "body")
        self.assertIs(given["forward_batch"], scene.live)
        self.assertEqual(given["x"].of, activations[0])
        self.assertEqual((returned.shape, returned.rows()), ((68, WIDTH), list(range(68))))

    def test_outside_the_breakable_graph_the_entry_is_the_body(self):
        scene, _ = self.capture_pass()
        scene.anew()
        scene.in_breakable = False
        answer = Buffer((4, WIDTH))
        scene.indexer._forward_cuda_impl = lambda *args: answer
        for mode in ("extend", "decode", "target_verify"):
            with self.subTest(mode=mode):
                returned = scene.forward(batch(mode, 4, [4]), (scene.x, scene.q_lora, scene.positions))
                self.assertIs(returned, answer)

    def test_decode_and_verify_stay_out_of_the_prefill_break_inside_the_breakable_graph(self):
        scene, _ = self.capture_pass()
        scene.anew()
        answer = Buffer((4, WIDTH))
        scene.indexer._forward_cuda_impl = lambda *args: answer
        RECORDER[0] = scene.recorder
        try:
            for mode in ("decode", "target_verify", "draft_extend_v2"):
                with self.subTest(mode=mode):
                    returned = scene.forward(batch(mode, 4, [4]), (scene.x, scene.q_lora, scene.positions))
                    self.assertIs(returned, answer)
        finally:
            RECORDER[0] = None
        self.assertEqual((scene.recorder.events, scene.recorder.calls), ([], []))

    def test_the_real_body_resolves_its_metadata_for_the_live_batch(self):
        # The real body's first steps, on stand-ins: it is asked for the metadata of the batch of the moment.
        scene, output = self.check_capture_pass(stand_in_decorator)
        scene.log = []
        scene.indexer._forward_cuda_impl = functools.partial(scene.namespace[BODY], scene.indexer)
        scene.indexer._forward_cuda_skip_logits = lambda *args: scene.log.append(("skip", args)) or Buffer(
            (68, WIDTH), values=range(68)
        )
        with mock.patch.dict(sys.modules, scene.modules):
            scene.recorder.calls[0]()
        self.assertEqual(scene.log[0], ("metadata", scene.live))
        (kind, args) = scene.log[1]
        self.assertEqual(kind, "skip")
        self.assertIs(args[2], scene.live)
        self.assertEqual((args[0].length, args[1].length, args[3], args[4], args[5]), (68, 68, scene.layer, scene.answered, True))
        self.assertEqual(output.rows(), list(range(68)) + [-1] * 12)

    def test_a_result_of_another_layout_is_refused(self):
        for rows, width in ((68, WIDTH - 1), (34, WIDTH), (80, WIDTH)):
            with self.subTest(rows=rows, width=width):
                scene, output = self.capture_pass()
                scene.indexer._forward_cuda_impl = lambda **kwargs: Buffer((rows, width), values=range(rows))
                with mock.patch.dict(sys.modules, scene.modules):
                    with self.assertRaisesRegex(ValueError, "between 68 and 68 rows of width %d" % WIDTH):
                        scene.recorder.calls[0]()
                self.assertEqual(output.rows(), [None] * 80)

    def test_without_indices_the_buffer_is_empty_and_nothing_is_answered(self):
        scene = Scene()
        with mock.patch.dict(sys.modules, scene.modules):
            RECORDER[0] = scene.recorder
            try:
                returned = scene.forward(scene.captured, (scene.x, scene.q_lora, scene.positions), return_indices=False)
            finally:
                RECORDER[0] = None
            self.assertIsNone(returned)
            buffer = scene.recorder.calls[0].args[4]
            self.assertEqual((buffer.shape, buffer.dtype), ((0, WIDTH), "int32"))
            scene.recorder.calls[0]()
        ((kind, given),) = scene.log
        self.assertEqual((kind, given["return_indices"]), ("body", False))

    def test_the_break_is_declared_with_the_hosts_decorator(self):
        tree = ast.parse(INDEXER.read_text(encoding="utf-8"))
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == BREAK)
        self.assertEqual([ast.unparse(decorator) for decorator in function.decorator_list], ["eager_on_graph(True)"])

    def test_the_same_through_the_hosts_own_decorator_and_recorder_scope(self):
        try:
            from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
                breakable_cuda_graph as host,
            )
        except ImportError:
            self.skipTest("SGLang is not installed")
        scene, output = self.check_capture_pass(host.eager_on_graph, scope=host)
        self.check_replay(scene, output)


if __name__ == "__main__":
    unittest.main()
