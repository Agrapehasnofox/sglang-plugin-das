# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The plugin's Req replacement stays callable by the upstream scheduler.

``hcu_sglang/prefill_request.py`` replaces ``sglang.srt.managers.schedule_batch.Req``
with a subclass whose ``__init__`` and ``init_next_round_input`` are copies. The
copies were upstream v0.5.22's; upstream v1.0.0 passes ``defer_cow_slot=`` to
``init_next_round_input`` (``Scheduler._get_new_batch_prefill_raw``), so the first
request of the release 1.0.0 image died on ``TypeError: Req.init_next_round_input()
got an unexpected keyword argument 'defer_cow_slot'``, and its constructor sets
attributes the v1.0.0 scheduler, detokenizer and cache read. The copies are
resynced from the v1.0.0 methods; these tests read the installed upstream without
importing it.
"""

import ast
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
COPY = ROOT / "hcu_sglang" / "prefill_request.py"


def parse(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def method(tree, cls, name):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == cls:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
    raise AssertionError("no %s.%s" % (cls, name))


def parameters(node):
    """(name, default) of every named parameter but ``self``, in order, plus whether **kwargs is taken."""
    args = node.args
    assert not args.posonlyargs and args.vararg is None, node.name
    pairs = [(arg.arg, ast.dump(default) if default is not None else None)
             for arg, default in zip(args.args, args.defaults)][1:]
    pairs += [(arg.arg, ast.dump(default) if default is not None else None)
              for arg, default in zip(args.kwonlyargs, args.kw_defaults)]
    return pairs, args.kwarg is not None


def assigned_attributes(node):
    """``self.X`` the function assigns."""
    names = set()
    for item in ast.walk(node):
        targets = item.targets if isinstance(item, ast.Assign) else [item.target] if isinstance(item, ast.AnnAssign) else []
        for target in targets:
            if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name)
                    and target.value.id == "self"):
                names.add(target.attr)
    return names


def call_keywords(node, function):
    """Names of the keywords the function passes to ``function`` (read directly or through ``N``)."""
    found = set()
    for item in ast.walk(node):
        if (isinstance(item, ast.Call) and isinstance(item.func, (ast.Name, ast.Attribute))
                and getattr(item.func, "id", getattr(item.func, "attr", None)) == function):
            found.update(kw.arg for kw in item.keywords)
    assert found, "no %s() call" % function
    return found


def module_names(tree):
    """Names the module binds at top level (imports, defs, classes, assignments)."""
    bound = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((a.asname or a.name).split(".")[0] for a in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                bound.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
    return bound


def aliased_names(tree, cls):
    """Host names the class reads through the module alias ``N``."""
    return {
        item.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef) and node.name == cls
        for item in ast.walk(node)
        if isinstance(item, ast.Attribute) and isinstance(item.value, ast.Name) and item.value.id == "N"
    }


class ReqReplacementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.find_spec("sglang")
        if spec is None:
            raise unittest.SkipTest("sglang is not installed: the upstream signatures are unknown")
        cls.upstream = Path(next(iter(spec.submodule_search_locations))) / "srt" / "managers" / "schedule_batch.py"
        cls.host = parse(cls.upstream)
        cls.copy = parse(COPY)

    def test_init_next_round_input_takes_the_upstream_parameters(self):
        expected, _ = parameters(method(self.host, "Req", "init_next_round_input"))
        ours, takes_kwargs = parameters(method(self.copy, "Req", "init_next_round_input"))
        self.assertFalse(takes_kwargs, "the copy names its parameters: a new upstream keyword must be seen here")
        self.assertEqual(ours, expected,
                         "Req.init_next_round_input is behind %s: resync it from the upstream method" % self.upstream)

    def test_copy_matches_the_cache_with_the_upstream_keywords(self):
        expected = call_keywords(method(self.host, "Req", "init_next_round_input"), "match_kv_cache")
        ours = call_keywords(method(self.copy, "Req", "init_next_round_input"), "match_kv_cache")
        self.assertLessEqual(expected, ours)

    def test_constructor_takes_every_parameter_the_upstream_takes(self):
        expected, _ = parameters(method(self.host, "Req", "__init__"))
        ours, takes_kwargs = parameters(method(self.copy, "Req", "__init__"))
        self.assertFalse(takes_kwargs, "the copy names its parameters: a new upstream keyword must be seen here")
        # callers pass the leading parameters positionally: same names, same order
        leading = [name for name, default in expected if default is None]
        self.assertEqual([name for name, _ in ours[: len(leading)]], leading)
        # every upstream parameter is taken with the upstream default; the HCU additions keep theirs
        taken = dict(ours)
        self.assertEqual({name: taken.get(name) for name, _ in expected if name in taken},
                         {name: default for name, default in expected if name in taken},
                         "a parameter's default moved away from the upstream one")
        self.assertEqual([name for name, _ in expected if name not in taken], [],
                         "Req.__init__ is behind %s: resync it from the upstream method" % self.upstream)
        for name, default in ours:
            if name not in dict(expected):
                self.assertIsNotNone(default, "HCU addition %r must keep its default" % name)

    def test_constructor_sets_every_attribute_the_upstream_sets(self):
        """The scheduler, detokenizer and caches read these on every request."""
        expected = assigned_attributes(method(self.host, "Req", "__init__"))
        ours = assigned_attributes(method(self.copy, "Req", "__init__"))
        self.assertLessEqual(expected, ours,
                             "attributes the upstream constructor sets and the copy does not: %s"
                             % sorted(expected - ours))

    def test_every_aliased_name_is_defined_by_the_host_module(self):
        self.assertLessEqual(aliased_names(self.copy, "Req"), module_names(self.host),
                             "the copy reads a name through N that the host module no longer defines")


if __name__ == "__main__":
    unittest.main()
