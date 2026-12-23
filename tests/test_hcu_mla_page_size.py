# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""hcu_mla takes the page size from the runner, where SGLang 1.0 resolves it.

The 1.0.0 host leaves server_args.page_size as given (None unless the launch names --page-size) and
resolves the effective page size on the runner (model_runner.page_size). The backend read the launch value
and refused every MLA model whose launch did not name the flag: "hcu_mla backend requires page_size=64,
but got the None" (model CI run 50323516945, DeepSeek-R1-Channel-FP8 and R1-0528-W4A8-V2, 2026-12-18).
The module imports triton, sgl_kernel and flash_mla at import time, so the constructor is loaded from the
source into a base-less copy of its class: this one needs no card. The served model is covered on a card.
"""

import ast
import inspect
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

SOURCE = Path(__file__).resolve().parents[1] / "hcu_sglang/layers/attention/hcu_mla_backend.py"
PAGE_SIZE = 64  # the module's own constant


class PastTheGate(Exception):
    """The runner stub raises this at the first attribute the constructor reads past its page-size gate."""


def load_backend(**namespace):
    """A base-less copy of HCUMLABackend that holds only its __init__ from the source: its first
    statement is super().__init__()."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "HCUMLABackend")
    cls.bases, cls.keywords, cls.decorator_list = [], [], []
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__"]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, cls], type_ignores=[])), str(SOURCE), "exec"), namespace)
    return namespace["HCUMLABackend"]


class Runner:
    """What the constructor sees of a model runner: the page size the 1.0.0 host hands it, then PastTheGate."""

    def __init__(self, resolved, named=None):
        self.page_size = resolved
        self.server_args = NS(page_size=named)

    @property
    def model_config(self):
        raise PastTheGate


class HcuMlaPageSizeTests(unittest.TestCase):
    def setUp(self):
        self.backend_class = load_backend(PAGE_SIZE=PAGE_SIZE)

    def test_verify_width_uses_resolved_spec_not_launch_value(self):
        runner = MagicMock(page_size=PAGE_SIZE)
        runner.server_args.speculative_num_draft_tokens = None
        spec = NS(speculative_num_draft_tokens=None)
        backend = load_backend(
            PAGE_SIZE=PAGE_SIZE,
            get_parallel=lambda: NS(attn_tp_size=4),
            get_spec=lambda: spec,
            get_hcu_mla_fp8_kv_cache_dim=MagicMock(),
            torch=MagicMock(),
            inspect=inspect,
            get_mla_metadata=lambda: None,
        )
        for width in (8, None):
            with self.subTest(width=width):
                spec.speculative_num_draft_tokens = width
                self.assertEqual(backend(runner, skip_prefill=True).num_draft_tokens, width)

    def test_a_runner_on_another_page_size_is_refused_with_the_resolved_value(self):
        with self.assertRaises(ValueError) as refused:
            self.backend_class(Runner(resolved=32))
        self.assertEqual(
            str(refused.exception), "hcu_mla backend requires page_size=64, but got the 32"
        )

    def test_the_resolved_page_size_passes_a_launch_that_named_none(self):
        # The launch names no --page-size; the host still resolves 64 for the model.
        self.assertIsNone(Runner(resolved=PAGE_SIZE).server_args.page_size)
        with self.assertRaises(PastTheGate):
            self.backend_class(Runner(resolved=PAGE_SIZE))


if __name__ == "__main__":
    unittest.main()
