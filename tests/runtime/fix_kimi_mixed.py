import unittest
import torch
from hcu_sglang.compat.aiter import bootstrap_aiter_compat

bootstrap_aiter_compat()
from hcu_sglang.environ import register_envs
register_envs()
from hcu_sglang.layers.quantization.slimquant_w4a8_marlin import (
    SlimQuantW4A8Int8MarlinConfig as Config,
    _KimiMixedQKVG,
)


class KimiMixedTests(unittest.TestCase):
    def test_expert_only(self):
        args = dict(ignore=['re:.*self_attn.*', 're:.*shared_experts.*'])
        self.assertFalse(Config.from_config(args).experts_only_linear)
        cfg = Config.from_config(dict(args, hf_config={'architectures': ['KimiK3ForConditionalGeneration']}))
        self.assertTrue(cfg.experts_only_linear)
        self.assertFalse(cfg.kimi_mixed_qkvg)

    def test_mixed_gate(self):
        cfg = Config.from_config(dict(hf_config={'architectures': ['KimiK31ForConditionalGeneration']},
                                      modules_to_not_convert=['self_attn.g_proj']))
        self.assertTrue(cfg.kimi_mixed_qkvg)
        self.assertFalse(cfg.experts_only_linear)
        method = _KimiMixedQKVG()
        layer = torch.nn.Module()
        method.create_weights(layer, 2, [1, 1, 1, 1], 2, 4, torch.bfloat16,
                              weight_loader=lambda *args: None)
        layer.weight.data.copy_(torch.tensor([[4, -1], [5, -3], [-8, 6], [0.125, -0.25]]))
        layer.weight_scale.data.copy_(torch.tensor([[0.5], [0.25], [2.0], [99.0]]))
        method.process_weights_after_loading(layer)
        expected = torch.tensor([[2, -0.5], [1.25, -0.75], [-16, 12], [0.125, -0.25]], dtype=torch.bfloat16)
        torch.testing.assert_close(layer.weight, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
