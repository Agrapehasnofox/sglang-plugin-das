# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Every TopK the plugin builds is told its owning experts' runner backend.

SGLang 1.0.0's TopK no longer looks the MoE runner up for itself: the owning experts bind it
(bind_runner_backend) once they are built, and one that was never bound raises "TopK requires
the owning experts' runner backend or an explicit output format." (hcu_sglang/layers/moe/
topk_source.py). The plugin's Hunyuan-3 copy dropped the call the upstream model makes
(models/hunyuan_v3.py), so every Hunyuan-3 row of the 2026-12-18 model CI (run 50323516945)
failed on it; the Bailing fused-shared-experts replacement rebuilds both the TopK
and the experts after the host's own init bound the first pair, and dropped it the same way.
This one needs no card; the served models are covered on a card.
"""

import ast
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "hcu_sglang"
HUNYUAN_V3 = RUNTIME / "models/hunyuan_v3.py"
BAILING_MOE = RUNTIME / "models/bailing_moe.py"


def dotted(node):
    """``self.topk`` -> "self.topk"; a plain name -> itself; anything else -> its source text."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{dotted(node.value)}.{node.attr}"
    return ast.unparse(node)


def scope_of(tree):
    """The innermost function a node sits in (None at module or class level), by a parent map."""
    parents = {}
    for node in ast.walk(tree):
        parents.update(dict.fromkeys(ast.iter_child_nodes(node), node))

    def innermost(node):
        while node in parents and not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            node = parents[node]
        return node

    return innermost


def unbound_topk(runtime=RUNTIME):
    """(file:line) for every TopK a source under ``runtime`` builds and stores without binding a
    runner backend to what it stored it in, in the function that built it. The copy of the class
    itself is a definition, not a use."""
    found = []
    for path in sorted(runtime.rglob("*.py")):
        if path.name == "topk_source.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        innermost = scope_of(tree)
        bound, built = {}, []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = dotted(node.func)
                if name.endswith(".bind_runner_backend"):
                    bound.setdefault(innermost(node), set()).add(
                        name[: -len(".bind_runner_backend")]
                    )
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(node.value, ast.Call):
                if dotted(node.value.func).split(".")[-1] == "TopK":
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    built += [(innermost(node), dotted(target), node.lineno) for target in targets]
        found += [
            f"{runtime.name}/{path.relative_to(runtime).as_posix()}:{line}"
            for scope, target, line in built
            if target not in bound.get(scope, ())
        ]
    return found


def bind_statement(source, owner):
    """The one ``<topk>.bind_runner_backend(...)`` statement of function ``owner`` in ``source``
    (a top-level function by its name, a method by ``(class, method)``), compiled on its own;
    its globals come from the caller."""
    tree = ast.parse(source.read_text(encoding="utf-8"))
    scope, name = owner if isinstance(owner, tuple) else (None, owner)
    body = tree.body
    if scope is not None:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == scope).body
    function = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    statements = [
        node
        for node in function.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "bind_runner_backend"
    ]
    assert len(statements) == 1, f"{source.name}: {len(statements)} bind statements in {owner}"
    module = ast.fix_missing_locations(ast.Module(body=statements, type_ignores=[]))
    return compile(module, str(source), "exec")


class Recorder:
    """Stands where the host's TopK does: records what it was asked to bind."""

    def __init__(self):
        self.calls = []

    def bind_runner_backend(self, *args, **kwargs):
        self.calls.append((args, kwargs))


BACKEND, ROUTING = object(), object()


def binding(source, owner):
    """Run ``owner``'s bind statement with a recorded TopK and an experts stand-in."""
    topk = Recorder()
    module = NS(topk=topk, experts=NS(runner_backend=BACKEND, routing_method_type=ROUTING))
    exec(bind_statement(source, owner), {"self": module})
    return topk.calls


class TopkRunnerBackendBindingTests(unittest.TestCase):
    def test_no_topk_is_built_without_its_runner_backend(self):
        self.assertEqual(unbound_topk(), [])

    def test_the_scan_reports_an_unbound_topk_with_its_place(self):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp) / "pkg"
            package.mkdir()
            (package / "copy.py").write_text(
                "class TopK:\n"
                "    pass\n"
                "def good(self, pkg, kw, be):\n"
                "    self.topk = TopK(top_k=2)\n"
                "    self.topk.bind_runner_backend(self.experts.runner_backend)\n"
                "    local = pkg.TopK(**kw)\n"
                "    if hasattr(local, 'bind_runner_backend'):\n"
                "        local.bind_runner_backend(be)\n"
                "    return isinstance(local, TopK)\n"
                "def bad(self):\n"
                "    self.topk = TopK(top_k=2)\n"
                "    self.other.topk: object = pkg.TopK(top_k=2)\n",
                encoding="utf-8",
            )
            found = unbound_topk(Path(temp))
            self.assertEqual(
                [(site.rsplit("/", 1)[-1]) for site in found], ["copy.py:11", "copy.py:12"]
            )

    def test_the_hunyuan3_moe_binds_its_topk_to_the_experts_backend(self):
        self.assertEqual(binding(HUNYUAN_V3, ("HYV3MoEFused", "__init__")), [((BACKEND,), {})])

    def test_the_bailing_fused_shared_experts_rebind_the_rebuilt_topk(self):
        self.assertEqual(
            binding(BAILING_MOE, "replacement_sparse_moe_init"),
            [((BACKEND,), {"routing_method_type": ROUTING})],
        )


if __name__ == "__main__":
    unittest.main()
