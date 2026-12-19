# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""A layer that w8a8_int8 ignores gets the unquantized method its kind can use.

SGLang 1.0.0's W8A8Int8Config answers UnquantizedLinearMethod for every layer on its ignore
list (layers/quantization/w8a8_int8.py), whatever the layer is; the other configs ask the
layer's kind first. Two kinds of layer cannot use it there: VocabParallelEmbedding refuses a
method without an embedding operation when it is built ("The class UnquantizedLinearMethod
must implement the 'embedding' method, see UnquantizedEmbeddingMethod."), and an attention
layer, which asks for its KV scales, calls create_weights(layer) on it and dies. Both showed
on MiMo-V2-Flash-Channel-INT8 with --quantization w8a8_int8: the first on model CI run
50323516945 (2026-12-18), the second on a card with the CI's own command once the first was
bridged. The plugin's config-level hook answers by the layer's kind: a linear layer keeps
the config's answer, an embedding gets UnquantizedEmbeddingMethod, anything else gets None.
The host stands in as classes of this test's own; the last case runs on the real host when
it is installed.
"""

import ast
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest import mock

SOURCE = Path(__file__).resolve().parents[1] / "hcu_sglang/layers/quantization/registry.py"
TARGET = "sglang.srt.layers.quantization.w8a8_int8.W8A8Int8Config.get_quant_method"


class UnquantizedEmbeddingMethod:
    def embedding(self, layer, input_):
        return "embedded"


class UnquantizedLinearMethod:
    def apply(self, layer, *args):
        return "applied"


class LinearBase:
    pass


class VocabParallelEmbedding:
    pass


class ParallelLMHead(VocabParallelEmbedding):
    pass


class RadixAttention:
    pass


Int8LinearMethod = type("W8A8Int8LinearMethod", (), {})


def host():
    """The modules the hook imports, with the stand-ins in place of the host's classes."""
    modules = {
        name: ModuleType(name)
        for name in (
            "sglang",
            "sglang.srt",
            "sglang.srt.layers",
            "sglang.srt.layers.quantization",
            "sglang.srt.layers.quantization.unquant",
            "sglang.srt.layers.vocab_parallel_embedding",
            "sglang.srt.layers.linear",
        )
    }
    modules["sglang.srt.layers.quantization.unquant"].UnquantizedLinearMethod = (
        UnquantizedLinearMethod
    )
    modules["sglang.srt.layers.quantization.unquant"].UnquantizedEmbeddingMethod = (
        UnquantizedEmbeddingMethod
    )
    modules["sglang.srt.layers.vocab_parallel_embedding"].VocabParallelEmbedding = (
        VocabParallelEmbedding
    )
    modules["sglang.srt.layers.linear"].LinearBase = LinearBase
    return modules


def named(source, name):
    """Function ``name`` from ``source`` with its annotations left as written."""
    tree = ast.parse(source.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(ast.Module(body=[future, function], type_ignores=[]))
    return compile(module, str(source), "exec")


def around_get_quant_method():
    namespace = {}
    exec(named(SOURCE, "around_get_quant_method"), namespace)
    return namespace["around_get_quant_method"]


def registered(source):
    """(target, hook, type) for every HookRegistry.register in the source's register_hooks."""
    tree = ast.parse(source.read_text(encoding="utf-8"))
    function = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "register_hooks"
    )
    return [
        (ast.literal_eval(call.args[0]), call.args[1].id, call.args[2].attr)
        for call in ast.walk(function)
        if isinstance(call, ast.Call) and ast.unparse(call.func) == "HookRegistry.register"
    ]


class IgnoredLayerTests(unittest.TestCase):
    def answer(self, given, layer, prefix, modules):
        """What a config's get_quant_method comes back with once the hook is around it; the
        modules the hook imports are ``modules`` (the stand-ins, or nothing on the real host)."""
        hook = around_get_quant_method()
        with mock.patch.dict(sys.modules, modules):
            return hook(lambda config, layer, prefix: given, object(), layer, prefix=prefix)

    def test_an_ignored_embedding_gets_the_method_that_can_embed(self):
        answer = self.answer(
            UnquantizedLinearMethod(), VocabParallelEmbedding(), "model.embed_tokens", host()
        )
        self.assertIsInstance(answer, UnquantizedEmbeddingMethod)

    def test_an_ignored_lm_head_gets_the_method_that_can_embed(self):
        # It is built like an embedding; it is what the host gives it when a config has nothing.
        answer = self.answer(UnquantizedLinearMethod(), ParallelLMHead(), "lm_head", host())
        self.assertIsInstance(answer, UnquantizedEmbeddingMethod)

    def test_an_ignored_linear_keeps_the_method_the_config_gave(self):
        given = UnquantizedLinearMethod()
        self.assertIs(self.answer(given, LinearBase(), "lm_head", host()), given)

    def test_an_ignored_layer_of_another_kind_gets_no_method(self):
        # An attention layer asks for its KV scales and would call create_weights(layer) on it.
        self.assertIsNone(self.answer(UnquantizedLinearMethod(), RadixAttention(), "attn", host()))

    def test_a_quantized_method_is_passed_through(self):
        for layer in (LinearBase(), VocabParallelEmbedding(), RadixAttention()):
            with self.subTest(layer=type(layer).__name__):
                given = Int8LinearMethod()
                self.assertIs(self.answer(given, layer, "model.layers.0", host()), given)

    def test_the_hook_is_registered_around_the_int8_config(self):
        self.assertIn((TARGET, "around_get_quant_method", "AROUND"), registered(SOURCE))

    def test_the_real_host_accepts_what_the_hook_answers(self):
        try:
            from sglang.srt.layers.linear import LinearBase as HostLinear
            from sglang.srt.layers.quantization.base_config import method_has_implemented_embedding
            from sglang.srt.layers.quantization.compressed_tensors.utils import should_ignore_layer
            from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod as Given
            from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config
            from sglang.srt.layers.radix_attention import RadixAttention as HostAttention
            from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding as Host
        except ImportError:
            self.skipTest("SGLang is not installed")
        config = W8A8Int8Config.from_config(
            {"quant_method": "w8a8_int8", "ignore": ["embed_tokens"]}
        )
        # What puts the embedding on upstream's ignore branch, and what that branch answers.
        self.assertTrue(
            should_ignore_layer(
                "model.embed_tokens",
                ignore=config.ignore,
                fused_mapping=config.packed_modules_mapping,
            )
        )
        self.assertFalse(method_has_implemented_embedding(Given))
        answered = self.answer(Given(), Host.__new__(Host), "model.embed_tokens", {})
        self.assertTrue(method_has_implemented_embedding(type(answered)))
        # The attention layer is built with whatever is not None: create_weights(layer) is called on it.
        self.assertIsNone(self.answer(Given(), HostAttention.__new__(HostAttention), "attn", {}))
        kept = Given()
        self.assertIs(self.answer(kept, HostLinear.__new__(HostLinear), "proj", {}), kept)


if __name__ == "__main__":
    unittest.main()
