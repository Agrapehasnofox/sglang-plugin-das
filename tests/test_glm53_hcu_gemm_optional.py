# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The HCU GEMM extra is optional: a missing hcu_ops keeps the plugin registering.

glm53_decode.hcu_gemm() imports hcu_ops when SGLANG_GLM_HCU_GEMM is on, and register_hooks()
calls it while the plugin registers (hcu_sglang/__init__.py). The 1.0.0 image of 2026-12-18
carried no hcu_ops, so the import raised out of the plugin's registration, the host logged
"Failed to execute general plugin: hcu", and the server started with half the plugin's hooks
missing: the five GLM-5.x Channel-FP8 rows of model CI run 50323516945 died on what came
after. The accessor now answers None, as it does with the switch off, and says so once; every
caller already takes its other path on None. This one needs no card and no host.
"""

import ast
import sys
import unittest
from functools import lru_cache
from pathlib import Path
from types import ModuleType, SimpleNamespace as NS
from unittest import mock

SOURCE = Path(__file__).resolve().parents[1] / "hcu_sglang/layers/glm53_decode.py"


def hcu_gemm_from_source(on_hcu, switch, logger):
    """hcu_gemm from the source, for one hardware and one switch; its globals come from here."""
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "hcu_gemm")
    namespace = dict(
        is_hcu=lambda: on_hcu,
        envs=NS(SGLANG_GLM_HCU_GEMM=NS(get=lambda: switch)),
        lru_cache=lru_cache,
        logger=logger,
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["hcu_gemm"]


class Log:
    def __init__(self):
        self.records = []

    def warning(self, message, *args):
        self.records.append(message % args)


MISSING = {"hcu_ops": None}  # None in sys.modules: ``import hcu_ops`` raises ImportError.


class HcuGemmOptionalTests(unittest.TestCase):
    def test_a_missing_hcu_ops_answers_none_and_says_so_once(self):
        log = Log()
        with mock.patch.dict(sys.modules, MISSING):
            hcu_gemm = hcu_gemm_from_source(True, True, log)
            self.assertIsNone(hcu_gemm())
            self.assertIsNone(hcu_gemm())
        self.assertEqual(len(log.records), 1)
        self.assertIn("hcu_ops is not importable", log.records[0])

    def test_an_importable_hcu_ops_is_returned(self):
        extra = ModuleType("hcu_ops")
        log = Log()
        with mock.patch.dict(sys.modules, {"hcu_ops": extra}):
            hcu_gemm = hcu_gemm_from_source(True, True, log)
            self.assertIs(hcu_gemm(), extra)
        self.assertEqual(log.records, [])

    def test_the_switch_off_answers_none_without_importing_or_saying_anything(self):
        log = Log()
        with mock.patch.dict(sys.modules, MISSING):
            hcu_gemm = hcu_gemm_from_source(True, False, log)
            self.assertIsNone(hcu_gemm())
        self.assertEqual(log.records, [])

    def test_off_hcu_answers_none_without_importing_or_saying_anything(self):
        log = Log()
        with mock.patch.dict(sys.modules, MISSING):
            hcu_gemm = hcu_gemm_from_source(False, True, log)
            self.assertIsNone(hcu_gemm())
        self.assertEqual(log.records, [])

    def test_every_caller_takes_another_path_on_none(self):
        # The fallback rests on this: whoever keeps the result must ask whether it is None.
        tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
        unchecked = []
        for function in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
            kept = [
                node.targets[0].id
                for node in ast.walk(function)
                if isinstance(node, ast.Assign)
                and isinstance(node.value, ast.Call)
                and isinstance(node.value.func, ast.Name)
                and node.value.func.id == "hcu_gemm"
                and isinstance(node.targets[0], ast.Name)
            ]
            asked = {
                node.left.id
                for node in ast.walk(function)
                if isinstance(node, ast.Compare)
                and isinstance(node.left, ast.Name)
                and any(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops)
                and any(
                    isinstance(operand, ast.Constant) and operand.value is None
                    for operand in node.comparators
                )
            }
            unchecked += [f"{function.name}: {name}" for name in kept if name not in asked]
        self.assertEqual(unchecked, [])


if __name__ == "__main__":
    unittest.main()
