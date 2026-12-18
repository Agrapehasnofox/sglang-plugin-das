# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The ScheduleBatch copy must be the host's ScheduleBatch plus the HCU lines, nothing else.

hcu_sglang.prefill_graph_sync.py replaces ScheduleBatch with a subclass that overrides six methods with copies.
The copies were cut from SGLang v0.5.22; on a v1.0.0 host every upstream change to those methods was lost behind
them (beam tails, mamba ping-pong track positions, the removed fpm_start_time field). They are now rebuilt on the
host's text, so this test pins what the copy may add: the four HCU fields the forward path reads (orig_seq_lens_cpu,
loc_tensor, dp_pure_prefill, global_cp_num_tokens) and the lines that keep them current. A method that adds nothing
is not overridden; a copy that drifts from its host by any other line turns this red.
"""

import ast
import collections
import re
import textwrap
import unittest
from pathlib import Path

HCU_LINES = {
    "prepare_for_extend": [
        "self.loc_tensor = torch.full((1,), -1, dtype=torch.int64, device=self.device)",
        "self.orig_seq_lens_cpu = orig_seq_lens",
    ],
    "prepare_for_decode": ["self.orig_seq_lens_cpu = None"],
    "filter_batch": ["self.orig_seq_lens_cpu = None"],
    "merge_batch": ["self.orig_seq_lens_cpu = None"],
    "prepare_for_idle": ["self.orig_seq_lens_cpu = None"],
    "copy": [
        "dp_pure_prefill=self.dp_pure_prefill,",
        "global_cp_num_tokens=self.global_cp_num_tokens,",
    ],
}
HCU_FIELDS = {"orig_seq_lens_cpu", "loc_tensor", "dp_pure_prefill", "global_cp_num_tokens"}
ALIAS = re.compile(r"(?<![A-Za-z0-9_.])(?:SB|N)\.")


def lines_of(text):
    """Non-blank lines of a function body, without the alias the copy reads the host module through."""
    return collections.Counter(
        line for line in (ALIAS.sub("", l).strip() for l in text.splitlines()) if line
    )


def methods_of(path, class_name):
    """Dedented source of the methods a class declares in a file (inherited ones do not count)."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    out = {}
    for node in cls.body:
        if isinstance(node, ast.FunctionDef):
            start = min([d.lineno for d in node.decorator_list] + [node.lineno])
            out[node.name] = textwrap.dedent("\n".join(lines[start - 1 : node.end_lineno]))
    return out


class ScheduleBatchCopyParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from hcu_sglang import prefill_graph_sync
        except ImportError as exc:  # the host sglang or another dependency is not installed here
            raise unittest.SkipTest("hcu_sglang.prefill_graph_sync cannot be imported: %s" % exc)
        from sglang.srt.managers import schedule_batch

        cls.module = prefill_graph_sync
        cls.copy = prefill_graph_sync.ScheduleBatch
        cls.copy_file = Path(prefill_graph_sync.__file__)
        # read from the host's file: hooks already applied in this process would hand back the copy itself
        cls.host_methods = methods_of(schedule_batch.__file__, "ScheduleBatch")

    def overridden(self):
        """Name and source of every method the copy declares itself."""
        return methods_of(self.copy_file, "ScheduleBatch")

    def test_the_copy_overrides_exactly_the_methods_with_an_hcu_line(self):
        self.assertEqual(set(self.overridden()), set(HCU_LINES))

    def test_every_copy_is_the_host_method_plus_its_hcu_lines(self):
        for name, hcu_lines in HCU_LINES.items():
            with self.subTest(method=name):
                host = self.host_methods[name]
                delta = lines_of(self.overridden()[name]) - lines_of(host)
                self.assertEqual(delta, collections.Counter(l.strip() for l in hcu_lines))
                # and nothing of the host method is dropped
                self.assertEqual(lines_of(host) - lines_of(self.overridden()[name]), collections.Counter())

    def test_the_hcu_fields_are_fields_of_the_copy(self):
        import dataclasses

        self.assertTrue(HCU_FIELDS <= {f.name for f in dataclasses.fields(self.copy)})

    def test_every_name_the_copy_reads_through_the_alias_is_bound_by_the_host_module(self):
        from sglang.srt.managers import schedule_batch

        names = set(re.findall(r"(?<![A-Za-z0-9_.])SB\.([A-Za-z_][A-Za-z0-9_]*)", self.copy_file.read_text(encoding="utf-8")))
        self.assertTrue(names)
        self.assertEqual(sorted(n for n in names if not hasattr(schedule_batch, n)), [])


if __name__ == "__main__":
    unittest.main()
