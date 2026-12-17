# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The plugin's copy of the KV cache builder stays callable by the upstream caller.

``hcu_sglang/mem_cache/cache_builder.py`` replaces
``sglang.srt.mem_cache.kv_cache_builder.build_kv_cache`` and receives every keyword
the upstream scheduler passes (``around_build_kv_cache``). The copy was upstream
v0.5.22's file; upstream v1.0.0 added ``draft_window_reaches``, which the scheduler
always passes, so every launch of the release 1.0.0 image died on ``TypeError:
build_kv_cache() got an unexpected keyword argument 'draft_window_reaches'``. The
copy is resynced from the v1.0.0 file; these tests read the installed upstream
without importing it.
"""

import ast
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
COPY = ROOT / "hcu_sglang" / "mem_cache" / "cache_builder.py"
RETENTION = ROOT / "hcu_sglang" / "mem_cache" / "cache_retention.py"


def function(path, name):
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError("%s has no function %s" % (path, name))


def keyword_parameters(path, name):
    """(name, default) of the regular parameters, plus whether **kwargs is taken."""
    args = function(path, name).args
    assert not args.posonlyargs and args.vararg is None, name
    defaults = [None] * (len(args.kwonlyargs + args.args) - len(args.kw_defaults + args.defaults))
    pairs = [(arg.arg, ast.dump(default) if default is not None else None)
             for arg, default in zip(args.kwonlyargs + args.args, args.kw_defaults + args.defaults)]
    return pairs, args.kwarg is not None


class KVCacheBuilderCopyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.find_spec("sglang")
        if spec is None:
            raise unittest.SkipTest("sglang is not installed: the upstream signature is unknown")
        cls.upstream = Path(next(iter(spec.submodule_search_locations))) / "srt" / "mem_cache" / "kv_cache_builder.py"

    def test_copy_accepts_every_keyword_the_upstream_builder_takes(self):
        upstream, _ = keyword_parameters(self.upstream, "build_kv_cache")
        ours, takes_kwargs = keyword_parameters(COPY, "build_kv_cache")
        self.assertFalse(takes_kwargs, "the copy names its parameters: a new upstream keyword must be seen here")
        # the upstream parameters come first, same names, same order, same defaults; then the HCU additions
        self.assertEqual(ours[: len(upstream)], upstream,
                         "hcu_sglang/mem_cache/cache_builder.py is behind %s: resync it from the upstream file"
                         % self.upstream)
        for name, default in ours[len(upstream):]:
            self.assertIsNotNone(default, "HCU addition %r must keep its default" % name)
        self.assertIn("draft_swa_window", [name for name, _ in ours])

    def test_hook_passes_every_keyword_through(self):
        node = function(RETENTION, "around_build_kv_cache")
        self.assertEqual([arg.arg for arg in node.args.args], ["original"])
        self.assertIsNotNone(node.args.kwarg, "the hook must forward keywords the copy does not name")


if __name__ == "__main__":
    unittest.main()
