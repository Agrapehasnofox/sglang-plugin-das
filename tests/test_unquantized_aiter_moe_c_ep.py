# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Pin the MoE-C expert-parallel contract of the W16A16 AITER route."""

from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from hcu_sglang.layers.quantization import unquantized_aiter as route

GLOBAL_EXPERTS = 4
LOCAL_EXPERTS = 2


def _config(**overrides):
    values = dict(
        apply_router_weight_on_input=False,
        num_experts=GLOBAL_EXPERTS,
        num_local_experts=LOCAL_EXPERTS,
        top_k=2,
        activation="silu",
        is_gated=True,
        inplace=False,
        routed_scaling_factor=None,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _layer(config, mapping):
    from aiter.moe import MoeSolutionType

    return SimpleNamespace(
        w13_weight=torch.empty(LOCAL_EXPERTS, 8, 4, dtype=torch.bfloat16),
        w2_weight=torch.empty(LOCAL_EXPERTS, 4, 4, dtype=torch.bfloat16),
        dispatcher=SimpleNamespace(local_expert_mapping=mapping),
        _hcu_w16a16_ep_solution=MoeSolutionType.MOE_C,
        moe_runner_config=config,
    )


class AiterW16A16ExpertParallelTest(unittest.TestCase):
    def test_ep_load_selects_layout_before_forward(self):
        from aiter.moe import MoeSolutionType
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher

        for solution in [MoeSolutionType.MOE_C, MoeSolutionType.TRITON]:
            with self.subTest(solution=solution):
                config = _config(gemm1_alpha=None, gemm1_clamp_limit=None, swiglu_limit=None)
                dispatcher = object.__new__(StandardDispatcher)
                dispatcher.use_aiter_moe_runner = True
                dispatcher.moe_ep_size = 2
                layer = SimpleNamespace(
                    w13_weight=torch.zeros(2, 16, 32, dtype=torch.bfloat16),
                    w2_weight=torch.zeros(2, 32, 8, dtype=torch.bfloat16),
                    dispatcher=dispatcher, moe_runner_config=config,
                    _skip_aiter_moe_shuffle=False,
                )
                method = SimpleNamespace(with_bias=False, w13_swiglu_interleaved=False)

                def original(method, layer):
                    self.assertTrue(layer._skip_aiter_moe_shuffle)
                    return 42

                selected = [(True, SimpleNamespace(solution_type=solution))]
                if solution == MoeSolutionType.TRITON:
                    selected.insert(0, (False, None))
                with (
                    patch.object(route, "_enabled", return_value=True),
                    patch("sglang.srt.layers.moe.get_moe_a2a_backend") as backend,
                    patch("hcu_sglang.compat.aiter.install_aiter_compat"),
                    patch.object(route, "_select_config", side_effect=selected) as select,
                    patch("aiter.moe.aiter_moe_shfl_weight", return_value=(
                        layer.w13_weight + 1, layer.w2_weight + 2
                    )) as shuffle,
                ):
                    backend.return_value.is_none.return_value = True
                    self.assertEqual(route.around_process_weights(original, method, layer), 42)
                self.assertFalse(layer._skip_aiter_moe_shuffle)
                self.assertEqual(layer._hcu_w16a16_ep_solution, solution)
                self.assertEqual(select.call_args.kwargs["solution"], solution)
                packed = solution == MoeSolutionType.MOE_C
                self.assertEqual(shuffle.call_count, int(packed))
                self.assertTrue(torch.all(layer.w13_weight == int(packed)))
                self.assertTrue(torch.all(layer.w2_weight == 2 * int(packed)))

    def test_forward_selects_moe_c_with_local_experts_and_global_expert_map(self):
        from aiter.moe import MoeQuantType, MoeSolutionType

        mapping = torch.arange(LOCAL_EXPERTS, dtype=torch.int32)
        config = _config()
        layer = _layer(config, mapping)
        method = SimpleNamespace(moe_runner_config=config, with_bias=False)
        selected = SimpleNamespace(
            solution_type=MoeSolutionType.MOE_C, quant_type=MoeQuantType.W16A16
        )
        dispatch = SimpleNamespace(
            hidden_states=torch.ones(3, 4),
            topk_output=(torch.ones(3, 2), torch.zeros(3, 2, dtype=torch.int32), None),
        )
        captured = {}

        def vendor(**kwargs):
            captured.update(kwargs)
            return torch.zeros(3, 4)

        with patch.object(route, "_enabled", return_value=True), patch(
            "hcu_sglang.compat.aiter.install_aiter_compat"
        ), patch(
            "aiter.moe.get_aiter_moe_config", return_value=(True, selected)
        ) as select, patch("aiter.moe.aiter_moe", side_effect=vendor):
            result = route.around_forward_cuda(None, method, layer, dispatch)

        self.assertEqual(select.call_args.kwargs["E"], LOCAL_EXPERTS)
        self.assertIs(select.call_args.kwargs["spec_sol_type"], MoeSolutionType.MOE_C)
        self.assertEqual(captured["global_num_experts"], GLOBAL_EXPERTS)
        self.assertIs(captured["expert_map"], mapping)
        self.assertTrue(captured["use_weight_shuffle"])
        self.assertEqual(tuple(result.hidden_states.shape), (3, 4))

    def test_forward_requires_the_expert_map_on_the_moe_c_path(self):
        from aiter.moe import MoeQuantType, MoeSolutionType

        config = _config()
        layer = _layer(config, None)
        method = SimpleNamespace(moe_runner_config=config, with_bias=False)
        selected = SimpleNamespace(
            solution_type=MoeSolutionType.MOE_C, quant_type=MoeQuantType.W16A16
        )
        dispatch = SimpleNamespace(
            hidden_states=torch.ones(3, 4),
            topk_output=(torch.ones(3, 2), torch.zeros(3, 2, dtype=torch.int32), None),
        )

        with patch.object(route, "_enabled", return_value=True), patch(
            "hcu_sglang.compat.aiter.install_aiter_compat"
        ), patch("aiter.moe.get_aiter_moe_config", return_value=(True, selected)):
            with self.assertRaises(RuntimeError):
                route.around_forward_cuda(None, method, layer, dispatch)


if __name__ == "__main__":
    unittest.main()
