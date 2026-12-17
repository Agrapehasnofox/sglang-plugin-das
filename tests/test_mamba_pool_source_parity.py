# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The plugin's copy of the Mamba pool constructor stays in step with the upstream class it is installed over.

``hcu_sglang/mem_cache/mamba_pool.py`` carries upstream's ``MambaPool.__init__`` plus the HCU additions, and
``register_hooks`` installs it over the upstream constructor on HCU. Every other method of ``MambaPool`` stays
upstream's and reads what the constructor set. The copy was upstream v0.5.22's constructor. Upstream v1.0.0
added the ``replayssm_request_ring`` and ``allocate_intermediate_ssm`` parameters, so every model with linear
attention and speculative decoding stopped while building the KV cache on the release 1.0.0 image (``TypeError:
__init__() got an unexpected keyword argument 'replayssm_request_ring'``). The copy is rebuilt from the v1.0.0
file; these tests read the installed upstream without importing it.
"""

import ast
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
COPY = ROOT / "hcu_sglang" / "mem_cache" / "mamba_pool.py"
UPSTREAM_MODULE = "sglang.srt.mem_cache.memory_pool."


def parse(path):
    return ast.parse(path.read_text(encoding="utf-8"))


def dotted(tree, name):
    """the def/class node a dotted path in a module points at, or None"""
    node = ast.Module(body=tree.body, type_ignores=[])
    for part in name.split("."):
        node = next((n for n in node.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == part), None)
        if node is None:
            return None
    return node


def parameters(node):
    """(name, default) of every named parameter in call order, plus whether *args / **kwargs are taken"""
    args = node.args
    positional = [(arg.arg, None if default is None else ast.dump(default))
                  for arg, default in zip(args.posonlyargs + args.args, [None] * (len(args.posonlyargs + args.args) - len(args.defaults)) + args.defaults)]
    keyword = [(arg.arg, None if default is None else ast.dump(default)) for arg, default in zip(args.kwonlyargs, args.kw_defaults)]
    return positional + keyword, args.vararg is not None, args.kwarg is not None


def attributes_set(node):
    """every attribute of ``self`` the function assigns to"""
    return sorted({inner.attr for inner in ast.walk(node)
                   if isinstance(inner, ast.Attribute) and isinstance(inner.ctx, ast.Store)
                   and isinstance(inner.value, ast.Name) and inner.value.id == "self"})


def hook_targets():
    """(upstream target, copy function) of every memory-pool hook register_hooks installs a copy through"""
    tree = parse(COPY)
    targets = [node.value for node in ast.walk(dotted(tree, "register_hooks"))
               if isinstance(node, ast.Constant) and isinstance(node.value, str)
               and node.value.startswith(UPSTREAM_MODULE)]
    return [(target, target[len(UPSTREAM_MODULE):].split(".")[-1]) for target in targets]


class MambaPoolCopyParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.find_spec("sglang")
        if spec is None:
            raise unittest.SkipTest("sglang is not installed: the upstream memory pool is unknown")
        cls.upstream_file = Path(next(iter(spec.submodule_search_locations))) / "srt" / "mem_cache" / "memory_pool.py"
        cls.upstream = parse(cls.upstream_file)
        cls.copy = parse(COPY)

    def test_the_copies_take_what_upstream_takes(self):
        """upstream code calls the copy with what it passes upstream's own function"""
        rows = hook_targets()
        self.assertEqual(len(rows), 3)
        for target, attribute in rows:
            upstream = dotted(self.upstream, target[len(UPSTREAM_MODULE):])
            self.assertIsNotNone(upstream, "%s: upstream %s has no such function any more" % (target, self.upstream_file))
            self.assertEqual(parameters(dotted(self.copy, attribute)), parameters(upstream),
                             "%s in hcu_sglang/mem_cache/mamba_pool.py is behind %s: rebuild it from the upstream file"
                             % (attribute, self.upstream_file))

    def test_the_constructor_sets_every_attribute_upstream_sets(self):
        """the rest of MambaPool is upstream's and reads what the constructor set -- the attention backend of
        v1.0.0 reads ``replayssm_request_ring``"""
        upstream = attributes_set(dotted(self.upstream, "MambaPool.__init__"))
        ours = set(attributes_set(dotted(self.copy, "__init__")))
        self.assertEqual([name for name in upstream if name not in ours], [],
                         "__init__ in hcu_sglang/mem_cache/mamba_pool.py no longer sets what %s sets"
                         % self.upstream_file)

    def test_the_hook_targets_are_declared(self):
        declared = json.loads((ROOT / "tests/contracts/hcu_source_alignment_targets.json").read_text(encoding="utf-8"))
        for target, _ in hook_targets():
            self.assertIn(target, declared["expected_hook_targets"], target)


if __name__ == "__main__":
    unittest.main()
