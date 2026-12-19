# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The HCU KDA path answers the host's prefill-graph capability question.

SGLang 1.0.0's HybridLinearAttnBackend asks the linear backend for supports_prefill_graph_extend() while
it is being built (hybrid_linear_attn_backend.py). The host's method reads kernel_dispatcher.extend_kernel;
the HCU KDA path dispatches through its own kernel and keeps no dispatcher, so the question was answered
with "AttributeError: 'NoneType' object has no attribute 'extend_kernel'" and every GLM-5.3-Flash TP8
launch died in its scheduler (model CI run 50323516945, 2026-12-18). The copy now carries the host's
method with the HCU path first; tests/test_linear_attention_source_parity.py pins it to the host's text.
This one needs no card; the served model is covered on a card.
"""

import ast
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parents[1]
KDA = ROOT / "hcu_sglang/layers/attention/linear/kda_backend.py"


class TritonKDAKernel:
    """Stands where the host's class does in the copy's isinstance()."""


class Switch:
    def __init__(self, enabled):
        self.enabled = enabled

    def get(self):
        return self.enabled


def method_bound_into(source, cls):
    """Plugin methods register_hooks() binds into the host class ``cls``: read from the source, the host
    not needed."""
    tree = ast.parse(source.read_text(encoding="utf-8"))
    register = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "register_hooks")
    bound = set()
    for node in ast.walk(register):
        if not (isinstance(node, ast.For) and isinstance(node.iter, (ast.Tuple, ast.List))):
            continue
        for call in ast.walk(node):
            # _bind(vars(_KdaMethods)[name], K, K.KDAAttnBackend, name, decorators)
            args = call.args if isinstance(call, ast.Call) and call.args else []
            into = args[2] if len(args) > 2 else None
            if isinstance(into, ast.Attribute) and isinstance(into.value, ast.Name) and into.value.id == "K" and into.attr == cls:
                bound |= {e.elts[0].value for e in node.iter.elts}
    return bound


def supports_prefill_graph_extend(**namespace):
    """_KdaMethods.supports_prefill_graph_extend from the source; its globals come from the caller."""
    tree = ast.parse(KDA.read_text(encoding="utf-8"))
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "_KdaMethods")
    method = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "supports_prefill_graph_extend")
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future, method], type_ignores=[])), str(KDA), "exec"), namespace)
    return namespace["supports_prefill_graph_extend"]


def backend(extend_kernel, accept_lens_pool=None):
    dispatcher = None if extend_kernel is None else NS(extend_kernel=extend_kernel)
    return NS(kernel_dispatcher=dispatcher, accept_lens_pool=accept_lens_pool)


class KdaPrefillGraphCapabilityTests(unittest.TestCase):
    def answer(self, enabled=True):
        # The host switch is a disable: ``enabled`` says whether the host keeps the extend capturable.
        return supports_prefill_graph_extend(
            envs=NS(SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND=Switch(not enabled)), TritonKDAKernel=TritonKDAKernel
        )

    def test_the_hcu_path_answers_no_instead_of_raising(self):
        # The HCU KDA path keeps no dispatcher: its extend never runs on the prefill graph tables.
        self.assertIs(self.answer()(backend(extend_kernel=None)), False)

    def test_a_dispatched_triton_extend_kernel_is_captured_unless_the_host_disables_it(self):
        self.assertIs(self.answer()(backend(extend_kernel=TritonKDAKernel())), True)
        self.assertIs(self.answer(enabled=False)(backend(extend_kernel=TritonKDAKernel())), False)

    def test_another_extend_kernel_counts_only_with_a_prefill_graph_wrapper(self):
        bare, wrapped = object(), NS(prefill_graph_wrapper_cls=object)
        self.assertIs(self.answer()(backend(extend_kernel=bare)), False)
        self.assertIs(self.answer()(backend(extend_kernel=wrapped)), True)

    def test_fused_accept_staging_keeps_the_extend_off_the_tables(self):
        self.assertIs(self.answer()(backend(extend_kernel=TritonKDAKernel(), accept_lens_pool=object())), False)

    def test_register_hooks_binds_the_copy_into_the_host_backend(self):
        self.assertIn("supports_prefill_graph_extend", method_bound_into(KDA, "KDAAttnBackend"))


if __name__ == "__main__":
    unittest.main()
