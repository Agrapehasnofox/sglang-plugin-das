# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The plugin's copy of the worker entry stays callable by the upstream callers.

``hcu_sglang/encoder_swa_worker.py`` replaces
``TpModelWorker.forward_batch_generation`` with a module-level copy. The copy
was upstream v0.5.22's method; upstream v1.0.0 replaced ``return_kv_loc_plan``
with ``pp_loras`` / ``return_iteration_ids`` / ``input_ids_from_graph``, so the
scheduler's first forward died on ``TypeError: forward_batch_generation() got
an unexpected keyword argument 'pp_loras'``. The copy is resynced from the
v1.0.0 method; these tests read the installed upstream without importing it.
"""

import ast
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
COPY = ROOT / "hcu_sglang" / "encoder_swa_worker.py"


def body_function(path, name):
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError("%s has no function %s" % (path, name))


def method(path, cls, name):
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise AssertionError("%s has no %s.%s" % (path, cls, name))


def parameters(node, skip_self):
    """(name, default) of every named parameter in order, plus whether **kwargs is taken."""
    args = node.args
    assert not args.posonlyargs and args.vararg is None, node.name
    pairs = [(arg.arg, ast.dump(default) if default is not None else None)
             for arg, default in zip(args.args, args.defaults)]
    if skip_self:
        pairs = pairs[1:]
    pairs += [(arg.arg, ast.dump(default) if default is not None else None)
              for arg, default in zip(args.kwonlyargs, args.kw_defaults)]
    return pairs, args.kwarg is not None


def init_new_keywords(node):
    """Names of the keywords the function passes to ``ForwardBatch.init_new``."""
    found = set()
    for call in ast.walk(node):
        if (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
                and call.func.attr == "init_new"
                and isinstance(call.func.value, ast.Name) and call.func.value.id == "ForwardBatch"):
            found.update(kw.arg for kw in call.keywords)
    assert found, "no ForwardBatch.init_new call in %s" % node.name
    return found


class WorkerGenerationCopyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.find_spec("sglang")
        if spec is None:
            raise unittest.SkipTest("sglang is not installed: the upstream signature is unknown")
        cls.upstream = Path(next(iter(spec.submodule_search_locations))) / "srt" / "managers" / "tp_worker.py"

    def test_copy_takes_every_parameter_the_upstream_method_takes(self):
        expected, _ = parameters(method(self.upstream, "TpModelWorker", "forward_batch_generation"), skip_self=True)
        ours, takes_kwargs = parameters(body_function(COPY, "forward_batch_generation"), skip_self=True)
        self.assertFalse(takes_kwargs, "the copy names its parameters: a new upstream keyword must be seen here")
        # the upstream parameters come first, same names, same order, same defaults; then the HCU additions
        self.assertEqual(ours[: len(expected)], expected,
                         "hcu_sglang/encoder_swa_worker.py is behind %s: resync it from the upstream method"
                         % self.upstream)
        for name, default in ours[len(expected):]:
            self.assertIsNotNone(default, "HCU addition %r must keep its default" % name)
        self.assertEqual([name for name, _ in ours[len(expected):]], ["return_hidden_states_before_norm"])

    def test_copy_passes_every_keyword_to_init_new(self):
        expected = init_new_keywords(method(self.upstream, "TpModelWorker", "forward_batch_generation"))
        ours = init_new_keywords(body_function(COPY, "forward_batch_generation"))
        self.assertLessEqual(expected, ours,
                             "ForwardBatch.init_new takes a keyword the copy no longer passes")
        self.assertIn("return_hidden_states_before_norm", ours)

    def test_hook_forwards_every_argument(self):
        node = body_function(COPY, "around_generation")
        self.assertEqual([arg.arg for arg in node.args.args], ["original", "self"])
        self.assertIsNotNone(node.args.vararg, "the hook must forward positional arguments it does not name")
        self.assertIsNotNone(node.args.kwarg, "the hook must forward keywords it does not name")


if __name__ == "__main__":
    unittest.main()
