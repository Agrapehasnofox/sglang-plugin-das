# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import ast
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

try:
    import torch
except ModuleNotFoundError:
    torch = None


def load_router():
    source = Path(__file__).resolve().parents[1] / "hcu_sglang/layers/moe/topk_source.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    names = {
        "_should_split_lightop_shared_experts",
        "select_experts",
        "biased_grouped_topk_gpu",
        "biased_grouped_topk_impl",
        "fused_shared_expert_weight",
        "_post_process_topk_ids",
        "_biased_grouped_topk_postprocess",
        "_topk_ids_postprocess",
        "_topk_ids_postprocess_torch",
        "_padded_row_mask",
        "_mask_topk_ids_padded_region",
        "_zero_topk_weights_padded_region",
    }
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    for fn in functions:
        fn.decorator_list = []
    tree.body = [ast.parse("from __future__ import annotations").body[0], *functions]
    off = NS(get=lambda: False)
    envs = NS(
        SGLANG_SIMULATE_UNIFORM_EXPERTS=off,
        SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS=off,
        SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=off,
        SGLANG_AITER_MEGA_EPLB_PREFILL_ONLY=off,
        SGLANG_LIGHTOP_TOPK=NS(get=lambda: True),
    )
    router = dict(
        torch=torch,
        F=torch.nn.functional,
        envs=envs,
        _RENORMALIZE_SUM_EPSILON=1e-20,
        _is_hcu=True,
        _is_hip=True,
        _is_cuda=False,
        _is_musa=False,
        _is_npu=False,
        _use_aiter=False,
        _use_lightop=False,
        _skip_hip_pad_mask=False,
        _simulated_expert_balance=False,
        has_per_rank_fused_shared_slots=lambda n: False,
        expert_location_dispatch=NS(
            transform_select_experts_inputs=lambda **kw: (
                kw["router_logits"],
                kw["correction_bias"],
            )
        ),
        get_moe_a2a_backend=lambda: NS(is_megamoe=lambda: False, is_deepep=lambda: False),
        is_expert_remapping_enabled=lambda: True,
        _fused_hip_static_remap_and_pad=lambda *args, **kwargs: False,
        capture_routed_experts_if_allowed=Mock(),
        get_global_expert_distribution_recorder=Mock(),
        StandardTopKOutput=lambda weights, ids, logits: (weights, ids),
    )
    exec(compile(tree, str(source), "exec"), router)
    router["biased_grouped_topk"] = router["biased_grouped_topk_gpu"]
    return router


@unittest.skipIf(torch is None, "requires CPU PyTorch")
class LightOpGateTests(unittest.TestCase):
    def setUp(self):
        self.router = load_router()
        handoff = Mock()
        handoff.take_padded_rows_masked.return_value = False
        self.jit_gate = Mock()
        self.solver = Mock()
        modules = patch.dict(
            sys.modules,
            {
                "sglang.srt.layers.moe": NS(route_quant_handoff=handoff),
                "sglang.kernels.ops.moe.moe_fused_gate": NS(moe_fused_gate=self.jit_gate),
                "sglang.srt.eplb.lplb_solver": NS(get_global_lplb_solver=lambda _: self.solver),
            },
        )
        modules.start()
        self.addCleanup(modules.stop)
        gate = patch.object(
            torch.ops.sglang, "hcu_moe_fused_gate", create=True, side_effect=self.lightop
        )
        self.gate = gate.start()
        self.addCleanup(gate.stop)

    @staticmethod
    def lightop(logits, bias, groups, topk_group, k, shared, scale, folded):
        if groups == 1 and k not in (7, 8, 14, 22):
            raise RuntimeError(f"unsupported single-group topk={k}")
        scores = logits.sigmoid()
        choices = scores + bias
        if groups > 1:
            grouped = choices.unflatten(1, (groups, -1))
            selected = grouped.topk(2).values.sum(-1).topk(topk_group).indices
            keep = torch.zeros_like(grouped[:, :, 0], dtype=torch.bool)
            keep.scatter_(1, selected, True)
            choices = grouped.masked_fill(~keep.unsqueeze(2), -torch.inf).flatten(1)
        ids = choices.topk(k - shared).indices
        weights = scores.gather(1, ids)
        weights = weights / weights.sum(1, keepdim=True)
        if folded:
            weights *= scale
        if shared:
            shared_ids = torch.arange(logits.shape[1], logits.shape[1] + shared)
            ids = torch.cat((ids, shared_ids.expand(logits.shape[0], -1)), dim=1)
            weights = torch.nn.functional.pad(
                weights, (0, shared), value=1 if folded else 1 / scale
            )
        return weights, ids.int()

    def check_route(
        self, experts, groups, k, shared, expected_gate, folded, *,
        remap=None, redundant=0, deepep=False,
    ):
        self.gate.reset_mock()
        self.router["_use_lightop"] = folded
        self.router["envs"].SGLANG_LIGHTOP_TOPK.get = lambda: not folded
        topk_group = 4 if groups == 8 else 1
        scale = 2.5
        row = torch.linspace(-3, 3, experts) if shared else torch.zeros(experts)
        logits = torch.stack((row, row.flip(0), row.roll(32)))
        bias = torch.linspace(0, 0.01, experts)
        bias[3] = 0.125
        hidden = torch.zeros(3, 16)
        cfg = NS(
            top_k=k,
            num_shared_topk_slots=shared,
            use_grouped_topk=True,
            num_expert_group=groups,
            topk_group=topk_group,
            correction_bias=bias,
            renormalize=True,
            torch_native=False,
            custom_routing_function=None,
            routed_scaling_factor=scale,
            apply_routed_scaling_factor_on_output=folded,
            scoring_func="sigmoid",
            fused_shared_experts_scaling_factor=0.125,
        )
        physical = experts + redundant
        mapping = torch.arange(physical - 1, redundant - 1, -1, dtype=torch.int32)
        dispatch = (
            NS(
                num_physical_experts=physical,
                ep_dispatch_algorithm=remap,
                partial_logical_to_rank_dispatch_physical_map=mapping,
            )
            if remap
            else None
        )
        mapper = Mock(side_effect=lambda ids, info, prob=None: mapping[ids])
        self.router["topk_ids_logical_to_physical"] = mapper
        self.router["expert_location_dispatch"].topk_ids_logical_to_physical = mapper
        if deepep:
            self.router["get_moe_a2a_backend"] = lambda: NS(
                is_megamoe=lambda: False, is_deepep=lambda: True
            )
            self.router["get_moe_runner_backend"] = lambda: NS(is_deep_gemm=lambda: True)
        jit = expected_gate is None
        self.router["envs"].SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK = NS(get=lambda: jit)
        routed = k - shared
        ref_weights, ref_ids = self.router["biased_grouped_topk_impl"](
            hidden, logits, bias, k, True, groups, topk_group, shared, scale, folded
        )
        if jit:
            self.jit_gate.return_value = (ref_weights.clone(), ref_ids.clone())
        weights, ids = self.router["select_experts"](
            hidden,
            logits,
            cfg,
            num_token_non_padded=torch.tensor(2),
            expert_location_dispatch_info=dispatch,
        )
        if jit:
            self.gate.assert_not_called()
            self.jit_gate.assert_called_once()
            self.assertEqual(self.jit_gate.call_args.args[2], k)
            self.assertEqual(self.jit_gate.call_args.kwargs["num_fused_shared_experts"], shared)
        else:
            self.gate.assert_called_once_with(
                logits, bias, groups, topk_group, *expected_gate, scale, folded
            )
        self.assertEqual((weights.shape, weights.dtype), ((3, k), torch.float32))
        self.assertEqual((ids.shape, ids.dtype), ((3, k), torch.int64 if deepep else torch.int32))
        if not shared:
            scores = (logits.sigmoid() + bias).gather(1, ref_ids.long())
            order = scores.argsort(descending=True)
            ref_ids = ref_ids.gather(1, order)
            ref_weights = ref_weights.gather(1, order)
        if remap:
            mapper.assert_called_once()
            self.assertEqual(mapper.call_args.args[0].shape, (3, routed))
            if remap == "load_aware":
                self.assertEqual(self.solver.solve.call_args.args[0].shape, (3, routed))
                self.assertIs(mapper.call_args.args[2], self.solver.solve.return_value)
            ref_ids[:, :routed] = mapping[ref_ids[:, :routed]]
        else:
            mapper.assert_not_called()
        if shared:
            capture = self.router["capture_routed_experts_if_allowed"]
            self.assertEqual(capture.call_args.args[2].shape, (3, routed))
            recorder = self.router["get_global_expert_distribution_recorder"]()
            recorded = recorder.on_select_experts.call_args.kwargs["topk_ids"]
            self.assertTrue(torch.equal(recorded, ids[:, :routed]))
            ref_weights[:, -shared:] *= cfg.fused_shared_experts_scaling_factor
            ref_ids[:, -shared:] = torch.arange(physical, physical + shared)
            self.assertTrue((weights[:2, -shared:] == (1 if folded else 1 / scale) / 8).all())
        self.assertTrue(((ids[:2, :routed] >= 0) & (ids[:2, :routed] < physical)).all())
        if not deepep:
            ref_weights[2] = 0
        ref_ids[2] = -1 if deepep else 0
        self.assertTrue(torch.equal(ids, ref_ids))
        self.assertTrue(torch.equal(weights.view(torch.int32), ref_weights.view(torch.int32)))

    def test_glm_shared(self):
        for experts in (160, 256):
            for folded in (False, True):
                with self.subTest(experts=experts, folded=folded):
                    self.check_route(experts, 1, 9, 1, (8, 0), folded)

    def test_glm_static_eplb(self):
        self.check_route(256, 1, 9, 1, (8, 0), False, remap="static")

    def test_redundant_experts(self):
        self.check_route(256, 1, 9, 1, (8, 0), False, remap="static", redundant=8)

    def test_jit_static_eplb(self):
        self.check_route(256, 1, 9, 1, None, False, remap="static", redundant=8)

    def test_load_aware_eplb(self):
        self.check_route(256, 1, 9, 1, (8, 0), False, remap="load_aware", redundant=8)

    def test_deepep_static_eplb_padding(self):
        self.check_route(256, 1, 9, 1, (8, 0), False, remap="static", deepep=True)

    def test_deepseek_static_eplb(self):
        self.check_route(256, 8, 9, 1, (9, 1), True, remap="static", redundant=8)

    def test_multiple_shared_experts(self):
        weights, ids = self.router["biased_grouped_topk_gpu"](
            torch.zeros(2, 16), torch.zeros(2, 256), torch.zeros(256),
            10, True, 1, 1, 2, 2.5, True,
        )
        self.assertEqual(self.gate.call_args.args[4:6], (8, 0))
        self.assertEqual(ids[:, -2:].tolist(), [[256, 257], [256, 257]])
        self.assertTrue((weights[:, -2:] == 1).all())

    def test_global_lightop_without_renormalization(self):
        self.router["_use_lightop"] = True
        with self.assertRaisesRegex(RuntimeError, "unsupported single-group topk=9"):
            self.router["biased_grouped_topk_gpu"](
                torch.zeros(2, 16), torch.zeros(2, 256), torch.zeros(256),
                9, False, 1, 1, 1, 2.5, False,
            )
        self.assertEqual(self.gate.call_args.args[4:6], (9, 1))

    def test_other_supported_shapes(self):
        for experts, routed in ((128, 14), (192, 22), (288, 8), (384, 8), (512, 8)):
            with self.subTest(experts=experts, routed=routed):
                self.check_route(experts, 1, routed + 1, 1, (routed, 0), False)

    def test_unsupported_shapes_reach_lightop_unchanged(self):
        for experts, k, topk_group in ((224, 9, 1), (256, 10, 1), (256, 9, 2)):
            self.gate.reset_mock()
            with self.subTest(experts=experts, k=k, topk_group=topk_group):
                with self.assertRaisesRegex(RuntimeError, "unsupported single-group"):
                    self.router["biased_grouped_topk_gpu"](
                        torch.zeros(2, 16),
                        torch.zeros(2, experts),
                        torch.zeros(experts),
                        k,
                        True,
                        1,
                        topk_group,
                        1,
                        2.5,
                        False,
                    )
                self.gate.assert_called_once()
                self.assertEqual(self.gate.call_args.args[2:6], (1, topk_group, k, 1))

    def test_native_widths(self):
        self.check_route(256, 1, 8, 0, (8, 0), False)
        self.check_route(160, 1, 8, 1, (8, 1), True)
        self.check_route(256, 8, 9, 1, (9, 1), False)
