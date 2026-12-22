# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack
from importlib.util import find_spec
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


@unittest.skipUnless(
    all(find_spec(name) for name in ("sglang", "torch", "triton")),
    "requires the HCU SGLang runtime",
)
class SharedGatherTest(unittest.TestCase):
    def test_compact_prefill_preserves_shared_inputs(self):
        import torch
        from hcu_sglang.models.qwen import qwen4_exp as q

        x = torch.tensor([[1.25, 2.125], [3.25, 4.125]], dtype=torch.bfloat16)
        weights = torch.tensor([[0.75], [0.5]])
        ids = torch.tensor([[3], [5]], dtype=torch.int32)
        selected = q.StandardTopKOutput(topk_weights=weights, topk_ids=ids, router_logits=None)
        batch = SimpleNamespace(
            qwen4_compact_prefill=True,
            dp_padding_mode=SimpleNamespace(is_max_len=lambda: False),
        )
        method = Mock(supports_int8_prequant=True)
        experts = Mock(quant_method=method, reduce_results=False)
        mlp = SimpleNamespace(
            experts=experts, enable_shared_expert_fusion=False, shared_expert=object(),
            gate=lambda v: (v, None), topk=lambda *args: selected,
        )
        group = Mock()

        def gather(inputs, sizes):
            self.assertEqual(sizes, [2, 1])
            self.assertEqual(inputs[0].dtype, torch.bfloat16)
            return [torch.cat([t, t[:1]]) for t in inputs]

        group.all_gatherv.side_effect = gather
        expected = torch.cat([x, x[:1]])
        codes = expected.round().to(torch.int8)
        scales = torch.ones(3, 1)
        env = SimpleNamespace(
            SGLANG_QWEN4_LOCAL_ROUTING=Mock(get=lambda: True),
            SGLANG_QWEN4_ROUTED_INT8=Mock(get=lambda: True),
            SGLANG_ENABLE_DP_GATHER_INT8=Mock(get=lambda: False),
        )

        def forward(layer, hidden, fb):
            shared = q.around_dp_gather(None, hidden, fb)
            self.assertTrue(torch.equal(shared, expected))
            q.around_router(None, layer.mlp, shared)
            topk = experts.call_args.args[1]
            self.assertTrue(torch.equal(topk.topk_ids, torch.cat([ids, ids[:1]])))
            self.assertTrue(torch.equal(topk.topk_weights, torch.cat([weights, weights[:1]])))
            return q.around_moe_core(None, layer.mlp.experts, shared)

        with ExitStack() as stack:
            stack.enter_context(patch.object(q, "envs", env))
            stack.enter_context(patch.object(q, "get_tp_group", return_value=group))
            stack.enter_context(patch.object(q, "get_parallel", return_value=SimpleNamespace(attn_dp_rank=0)))
            stack.enter_context(patch.object(q.DP, "get_dp_global_num_tokens", return_value=[2, 1]))
            stack.enter_context(patch.object(q.DP, "is_dp_gatherv_active", return_value=True))
            stack.enter_context(patch.object(q.DP, "get_global_dp_buffer", return_value=torch.empty_like(expected)))
            quant = Mock(return_value=(codes, scales))
            quant_module = SimpleNamespace(per_token_quant_int8=quant)
            stack.enter_context(patch.dict(sys.modules, {"lightop.quant": quant_module}))
            q.around_ffn(forward, SimpleNamespace(mlp=mlp), x, batch)
        group.all_gatherv.assert_called_once()
        quant.assert_called_once()
        self.assertTrue(torch.equal(quant.call_args.args[0], expected))
        method.apply.assert_called_once()
        self.assertIs(method.apply.call_args.kwargs["i_q"], codes)
        self.assertIs(method.apply.call_args.kwargs["i_s"], scales)
        self.assertTrue(method.apply.call_args.kwargs["use_int8_prequant"])
        self.assertIsNone(q._ffn.get())
