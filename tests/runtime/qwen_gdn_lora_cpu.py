# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from hcu_sglang.models.qwen import gdn_lora
from sglang.srt.lora import mem_pool, utils
from sglang.srt.lora.lora import LoRAAdapter
from sglang.srt.lora.lora_config import LoRAConfig
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
)
from sglang.srt.plugins.hook_registry import HookRegistry
from sglang.srt.server_args import ServerArgs


_PREFIX = "base_model.model.layers.0.linear_attn."
_CHECKPOINT_TARGETS = (
    "o_proj", "down_proj", "in_proj_b", "in_proj_z", "up_proj", "k_proj",
    "q_proj", "v_proj", "out_proj", "in_proj_qkv", "gate_proj", "in_proj_a",
)
_CHECKPOINT_REGEX = (
    r"^(model\.language_model(?=\.).*\."
    r"(o_proj|down_proj|in_proj_b|in_proj_z|up_proj|k_proj|q_proj|v_proj|out_proj|in_proj_qkv|gate_proj|in_proj_a))$"
)


def weight_name(projection, factor):
    return f"{_PREFIX}{projection}.lora_{factor}.weight"


class GdnLoRATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        gdn_lora.register_hooks()
        HookRegistry.apply_hooks()

    def normalize(self, projections, config=None):
        if config is None:
            config = LoRAConfig.from_dict(
                self.adapter_config(list(projections))
            )
        adapter = LoRAAdapter(
            "test", config, SimpleNamespace(num_hidden_layers=1), None, None
        )
        adapter.initialize_weights_from_tensors(
            {
                weight_name(projection, factor): tensor
                for projection, factors in projections.items()
                for factor, tensor in zip(("A", "B"), factors)
            }
        )
        return adapter.layers[0].weights

    @staticmethod
    def adapter_config(targets):
        return {"peft_type": "LORA", "r": 2, "lora_alpha": 4, "target_modules": targets}

    def assert_projection(self, weights, projection, expected_a, expected_b):
        torch.testing.assert_close(weights[weight_name(projection, "A")], expected_a)
        torch.testing.assert_close(weights[weight_name(projection, "B")], expected_b)

    def test_grouped_qkv_and_split_ba(self):
        qkv_a = torch.arange(8).reshape(2, 4)
        qkv_b = torch.arange(16).reshape(8, 2)
        z_a, z_b = qkv_a + 10, qkv_b[:4] + 20
        b_a, b_b = qkv_a + 30, z_b + 20
        a_a, a_b = qkv_a + 40, z_b + 30
        weights = self.normalize(
            {
                "in_proj_qkv": (qkv_a, qkv_b),
                "in_proj_z": (z_a, z_b),
                "in_proj_b": (b_a, b_b),
                "in_proj_a": (a_a, a_b),
            }
        )
        self.assertEqual(
            set(weights),
            {
                weight_name(name, factor)
                for name in ("in_proj_qkvz", "in_proj_ba")
                for factor in ("A", "B")
            },
        )
        self.assert_projection(
            weights,
            "in_proj_qkvz",
            torch.cat((qkv_a, qkv_a, qkv_a, z_a)),
            torch.cat((qkv_b, z_b)),
        )
        self.assert_projection(
            weights, "in_proj_ba", torch.cat((b_a, a_a)), torch.cat((b_b, a_b))
        )

    def test_fused_and_split_upstream_formats(self):
        shared_a = torch.arange(8).reshape(2, 4)
        qkvz_b = torch.arange(24).reshape(12, 2)
        ba_b = torch.arange(16).reshape(8, 2)
        packed = self.normalize(
            {"in_proj_qkvz": (shared_a, qkvz_b), "in_proj_ba": (shared_a, ba_b)}
        )
        self.assert_projection(packed, "in_proj_qkvz", shared_a.repeat(4, 1), qkvz_b)
        self.assert_projection(packed, "in_proj_ba", shared_a.repeat(2, 1), ba_b)

        split_a = [shared_a + offset for offset in (10, 20, 30, 40)]
        split_b = qkvz_b.split((2, 2, 4, 4))
        names = ("in_proj_q", "in_proj_k", "in_proj_v", "in_proj_z")
        split = self.normalize(dict(zip(names, zip(split_a, split_b))))
        self.assert_projection(split, "in_proj_qkvz", torch.cat(split_a), qkvz_b)

    def test_target_discovery_and_attention_tp_buffer_shapes(self):
        model = Qwen3_5ForCausalLM.__new__(Qwen3_5ForCausalLM)
        torch.nn.Module.__init__(model)
        model.config = SimpleNamespace(
            hidden_size=32, head_dim=8, num_attention_heads=4, linear_num_value_heads=4
        )
        self.assertIn(
            "in_proj_ba", Qwen3_5ForConditionalGeneration.supported_lora_modules
        )
        self.assertIn("in_proj_ba", utils.auto_detect_lora_target_modules(model))
        target_names = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "q_proj")
        self.assertEqual(
            mem_pool.get_normalized_target_modules([f"{_PREFIX}{name}" for name in target_names]),
            {"in_proj_qkvz", "in_proj_ba", "qkv_proj"},
        )
        self.assertEqual(utils.get_normalized_target_modules("all-linear"), {"all"})

        pool = mem_pool.LoRAMemoryPool.__new__(mem_pool.LoRAMemoryPool)
        pool.tp_size = 4
        pool.attn_tp_size = 2
        pool.max_loras_per_batch = 2
        pool.base_hf_config = model.config
        self.assertEqual(pool.get_lora_A_shape("in_proj_ba", model, 2, 0), (2, 4, 32))
        self.assertEqual(pool.get_lora_B_shape("in_proj_ba", model, 2, 0), (2, 4, 2))

    def test_checkpoint_regex_loads_and_infers_the_same_targets_as_list(self):
        raw_config = self.adapter_config(_CHECKPOINT_REGEX)
        with tempfile.TemporaryDirectory() as adapter_dir:
            path = Path(adapter_dir) / "adapter_config.json"
            path.write_text(json.dumps(raw_config), encoding="utf-8")
            from_disk = LoRAConfig(path=adapter_dir)
            self.assertEqual(json.loads(path.read_text())["target_modules"], _CHECKPOINT_REGEX)
        from_dict = LoRAConfig.from_dict(raw_config)
        self.assertEqual(raw_config["target_modules"], _CHECKPOINT_REGEX)
        self.assertEqual(from_disk.target_modules, list(_CHECKPOINT_TARGETS))
        self.assertEqual(from_dict.target_modules, list(_CHECKPOINT_TARGETS))

        manager = LoRAManager.__new__(LoRAManager)
        manager.configs = {"295": from_disk}
        manager.lora_refs = {"295": SimpleNamespace(lora_name="checkpoint295")}
        manager.lora_added_tokens_size = None
        manager.init_lora_shapes()
        expected = utils.get_normalized_target_modules(_CHECKPOINT_TARGETS)
        self.assertEqual(manager.target_modules, expected)
        manager.init_lora_shapes(target_modules=expected)
        with self.assertRaisesRegex(ValueError, "not included.*--lora-target-modules"):
            manager.init_lora_shapes(target_modules=expected - {"in_proj_ba"})

        pool = mem_pool.LoRAMemoryPool.__new__(mem_pool.LoRAMemoryPool)
        pool.max_lora_rank = 2
        pool.lora_added_tokens_size = 0
        pool.target_modules = expected
        self.assertTrue(pool.can_support(from_dict))
        pool.target_modules = expected - {"in_proj_ba"}
        self.assertFalse(pool.can_support(from_dict))
        weights = torch.arange(8).reshape(2, 4)
        normalized = self.normalize({"out_proj": (weights, weights.T)}, from_dict)
        self.assert_projection(normalized, "out_proj", weights, weights.T)

    def test_regex_expansion_rejects_invalid_and_unsupported_targets(self):
        cases = (
            (_CHECKPOINT_REGEX[:-2], "Invalid target_modules regex"),
            (_CHECKPOINT_REGEX.replace("out_proj", "out_.+"), "literal target module names"),
            (_CHECKPOINT_REGEX.replace("out_proj", "unknown_projection"), "unknown_projection"),
        )
        for expression, message in cases:
            with self.subTest(expression=expression), self.assertRaisesRegex(ValueError, message):
                LoRAConfig.from_dict(self.adapter_config(expression))
        for targets in ("all-linear", "all", ["q_proj"], "other_model.*q_proj"):
            with self.subTest(targets=targets):
                config = LoRAConfig.from_dict(self.adapter_config(targets))
                self.assertEqual(config.target_modules, targets)

    def test_cli_accepts_gdn_target_modules(self):
        parser = argparse.ArgumentParser(exit_on_error=False)
        ServerArgs.add_cli_args(parser)
        modules = ["in_proj_qkvz", "in_proj_ba", "out_proj", "q_proj"]
        options = parser.parse_args(["--model-path", "test", "--lora-target-modules", *modules])
        action = parser._option_string_actions["--lora-target-modules"]
        self.assertEqual(getattr(options, action.dest), modules)
        self.assertIn("all", action.choices)


if __name__ == "__main__":
    unittest.main()
