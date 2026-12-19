# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The plugin names only the forward modes the SGLang 1.0.0 host still has.

The 1.0.0 host moved ForwardMode to model_executor/forward_mode.py and dropped SPLIT_PREFILL; the members
left are EXTEND, DECODE, MIXED, IDLE, TARGET_VERIFY, DRAFT_EXTEND_V2, PREBUILT and DLLM_EXTEND. Two
copies still named it plain. The GLM-5.3-Flash DSA backend's get_topk_transform_method raised
"type object 'ForwardMode' has no attribute 'SPLIT_PREFILL'" on the first request of a served model (model
CI run 50323516945, GLM-5.3-Flash-W4A8-INT4, 2026-12-18); the MiniMax-M3.1 prefill overlap gate would
raise the same wherever it is evaluated. This one needs no card; the served models are covered on a card.
"""

import ast
import tempfile
import unittest
from enum import IntEnum
from pathlib import Path

from hcu_sglang.layers.attention.glm5_next.topk_transform import TopkTransformMethod

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "hcu_sglang"
DSA_BACKEND = "layers/attention/glm5_next/dsa_backend.py"


class ForwardMode(IntEnum):
    """The members sglang v1.0.0 keeps, as python/sglang/srt/model_executor/forward_mode.py declares them."""
    EXTEND = 1
    DECODE = 2
    MIXED = 3
    IDLE = 4
    TARGET_VERIFY = 5
    DRAFT_EXTEND_V2 = 6
    PREBUILT = 7
    DLLM_EXTEND = 8


def dropped_members(runtime=RUNTIME):
    """(file, line, member) for every plain ForwardMode.<member> a source under ``runtime`` names and the
    host does not have. A getattr on the member, or a read through another name, is not the crash."""
    found = []
    for path in sorted(runtime.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "ForwardMode"
                and not hasattr(ForwardMode, node.attr)
            ):
                found.append((f"{runtime.name}/{path.relative_to(runtime).as_posix()}", node.lineno, node.attr))
    return found


def topk_transform_method(**namespace):
    """NativeSparseAttnBackend.get_topk_transform_method from the source; its globals come from the caller."""
    source = RUNTIME / DSA_BACKEND
    tree = ast.parse(source.read_text(encoding="utf-8"))
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "NativeSparseAttnBackend")
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "get_topk_transform_method")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, method], type_ignores=[])), str(source), "exec"), namespace)
    return namespace["get_topk_transform_method"]


class ForwardModeMemberTests(unittest.TestCase):
    def test_no_source_names_a_forward_mode_the_host_dropped(self):
        self.assertEqual(dropped_members(), [])

    def test_the_scan_reports_a_dropped_member_with_its_place(self):
        with tempfile.TemporaryDirectory() as temp:
            package = Path(temp) / "pkg"
            package.mkdir()
            (package / "copy.py").write_text(
                "from x import ForwardMode as FM\n"
                "from x import ForwardMode\n"
                "MODES = (ForwardMode.EXTEND, ForwardMode.SPLIT_PREFILL)\n"
                "GUARDED = getattr(ForwardMode, \"SPLIT_PREFILL\", ForwardMode.EXTEND)\n"
                "ALIASED = FM.SPLIT_PREFILL\n",
                encoding="utf-8",
            )
            found = dropped_members(Path(temp))
            self.assertEqual([(site[0].rsplit("/", 2)[-2:], site[1], site[2]) for site in found],
                             [(["pkg", "copy.py"], 3, "SPLIT_PREFILL")])

    def test_a_prefill_batch_on_an_fp8_sparse_pool_takes_the_ragged_topk_transform(self):
        select = topk_transform_method(ForwardMode=ForwardMode, TopkTransformMethod=TopkTransformMethod)
        sparse_fp8 = type("Backend", (), {"dsa_kv_cache_store_fp8": True, "dsa_prefill_impl": "flashmla_sparse"})()
        for mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
            with self.subTest(forward_mode=mode.name):
                self.assertIs(select(sparse_fp8, mode), TopkTransformMethod.RAGGED)
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2, None):
            with self.subTest(forward_mode=mode and mode.name):
                self.assertIs(select(sparse_fp8, mode), TopkTransformMethod.PAGED)
        bf16 = type("Backend", (), {"dsa_kv_cache_store_fp8": False, "dsa_prefill_impl": "flashmla_sparse"})()
        self.assertIs(select(bf16, ForwardMode.EXTEND), TopkTransformMethod.PAGED)


if __name__ == "__main__":
    unittest.main()
