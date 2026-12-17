# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from hcu_sglang.models.qwen import qwen4_kv_fp4


QUANT_MODULE = "sglang.kernels.ops.quantization.fp4_fake_quant"


class Qwen4KvFp4Tests(unittest.TestCase):
    def test_round_trip_changes_only_k_and_v(self):
        q, k, v, gate, rounded_k, rounded_v = (object() for _ in range(6))
        prepared = q, k, v, gate

        for model_type in ("qwen4", "qwen4_moe"):
            with self.subTest(model_type=model_type):
                layer = SimpleNamespace(config=SimpleNamespace(source_model_type=model_type))
                quant = Mock(side_effect=(rounded_k, rounded_v))
                quant_module = SimpleNamespace(fake_quant_compressed_kv=quant)
                with patch.dict(sys.modules, {QUANT_MODULE: quant_module}):
                    actual = qwen4_kv_fp4.after_prepare_qkv_gate(prepared, layer)
                self.assertEqual(quant.call_args_list, [call(k), call(v)])
                self.assertEqual(actual, (q, rounded_k, rounded_v, gate))

    def test_flash_next_and_core_round_trip_return_the_original_output(self):
        prepared = tuple(object() for _ in range(4))
        qwen4 = SimpleNamespace(source_model_type="qwen4_moe")
        layers = (
            SimpleNamespace(config=SimpleNamespace(model_type="qwen4_exp")),
            SimpleNamespace(config=SimpleNamespace(source_model_type="qwen4_exp")),
            SimpleNamespace(config=qwen4, qwen4_main_kv_fp4_round_trip=True),
            SimpleNamespace(config=qwen4, kv_fp4_quant=True),
            SimpleNamespace(config=qwen4, kv_fp4_quant=False),
        )
        quant = Mock()
        quant_module = SimpleNamespace(fake_quant_compressed_kv=quant)
        with patch.dict(sys.modules, {QUANT_MODULE: quant_module}):
            for layer in layers:
                with self.subTest(layer=layer):
                    self.assertIs(qwen4_kv_fp4.after_prepare_qkv_gate(prepared, layer), prepared)
        quant.assert_not_called()


if __name__ == "__main__":
    unittest.main()
