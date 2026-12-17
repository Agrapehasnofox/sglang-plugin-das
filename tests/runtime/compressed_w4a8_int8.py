# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from compressed_tensors.quantization import QuantizationArgs

from hcu_sglang.layers.quantization import compressed_w4a8_int8_moe as Q
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig, CompressedTensorsFusedMoEMethod,
)


def quant_config():
    weights = dict(num_bits=4, type="int", strategy="channel",
                   group_size=-1, symmetric=True, dynamic=False)
    activations = dict(num_bits=8, type="int", strategy="token",
                       symmetric=True, dynamic=True)
    return CompressedTensorsConfig.from_config(dict(
        quant_method="compressed-tensors", format="pack-quantized",
        quantization_status="compressed", ignore=[],
        config_groups=dict(experts=dict(
            weights=weights, input_activations=activations,
            targets=[r"re:.*experts\.\d+\.(?:gate_proj|up_proj|down_proj)$"],
        )),
    ))


def pack(q):
    q = (q.to(torch.int64) + 8).reshape(*q.shape[:-1], -1, 8)
    shifts = torch.arange(8, dtype=torch.int64) * 4
    return (q << shifts).sum(-1).to(torch.int32)


def unpack_runtime(packed):
    raw = packed.view(torch.uint8)
    hi, lo = raw >> 4, raw & 15
    values = torch.stack((hi, lo), -1).flatten(-2).to(torch.int16)
    return torch.where(values >= 8, values - 16, values)


def make_layer(hidden=128, inter=64, experts=2, tp=1, rank=0, device="cpu"):
    cfg = quant_config()
    layer = object.__new__(FusedMoE)
    torch.nn.Module.__init__(layer)
    layer.moe_tp_size, layer.moe_tp_rank = tp, rank
    layer.moe_ep_size = 1
    layer.use_triton_kernels = False
    layer.use_flashinfer_trtllm_moe = False
    layer._has_fused_shared = False
    layer.use_presharded_weights = False
    layer.use_padded_loading = False
    layer.quant_config = cfg
    layer.scheme = Q.HCUCompressedTensorsW4A8Int8MoE(
        cfg, next(iter(cfg.target_scheme_map.values()))["weights"],
    )
    layer.quant_method = CompressedTensorsFusedMoEMethod(cfg)
    layer.moe_runner_config = MoeRunnerConfig(
        num_experts=experts, num_local_experts=experts,
        hidden_size=hidden, intermediate_size_per_partition=inter,
        top_k=1, activation="silu",
    )
    with torch.device(device):
        layer.quant_method.create_weights(
            layer, experts, hidden, inter, torch.bfloat16,
            weight_loader=layer._weight_loader_impl,
        )
    layer.scheme.moe_runner_config = layer.moe_runner_config
    return layer


def load_expert(layer, expert, gate, up, down, sgate, sup, sdown):
    for key, value, shard in (
        ("w13_weight_packed", pack(gate), "w1"),
        ("w13_weight_packed", pack(up), "w3"),
        ("w2_weight_packed", pack(down), "w2"),
        ("w13_weight_scale", sgate, "w1"),
        ("w13_weight_scale", sup, "w3"),
        ("w2_weight_scale", sdown, "w2"),
    ):
        param = getattr(layer, key)
        param.weight_loader(param, value, "experts." + key, shard_id=shard, expert_id=expert)


class CompressedW4A8Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import hcu_sglang
        from sglang.srt.plugins.hook_registry import HookRegistry
        hcu_sglang.register()
        HookRegistry.apply_hooks()

    def test_actual_hook_selects_channel_int4(self):
        from sglang.srt.layers.moe import MoeRunnerBackend, MoeA2ABackend
        with patch.object(Q, "is_hcu", return_value=True), patch(
            "sglang.srt.layers.moe.get_moe_runner_backend", return_value=MoeRunnerBackend.TRITON
        ), patch(
            "sglang.srt.layers.moe.get_moe_a2a_backend", return_value=MoeA2ABackend.NONE
        ), patch(
            "sglang.srt.runtime_context.get_parallel", return_value=SimpleNamespace(moe_ep_size=1)
        ):
            config = quant_config()
            scheme = config.get_moe_scheme(torch.nn.Module(), "model.layers.0.mlp.experts")
            self.assertIsInstance(scheme, Q.HCUCompressedTensorsW4A8Int8MoE)
            self.assertEqual(scheme.group_size, -1)
            draft = config.get_moe_scheme(torch.nn.Module(), "mtp.stages.0.mlp.experts")
            self.assertIsInstance(draft, Q.HCUCompressedTensorsW4A8Int8MoE)
            path = "/models/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8/config.json"
            if os.path.exists(path):
                with open(path) as stream:
                    checkpoint = json.load(stream)
                real = CompressedTensorsConfig.from_config(checkpoint["quantization_config"])
                for prefix in ("model.layers.1.mlp.experts", "mtp.stages.0.mlp.experts"):
                    selected = real.get_moe_scheme(torch.nn.Module(), prefix)
                    self.assertIsInstance(selected, Q.HCUCompressedTensorsW4A8Int8MoE)

    def test_unsupported_backend_is_not_silently_downgraded(self):
        from sglang.srt.layers.moe import MoeRunnerBackend
        config = quant_config()
        with patch.object(Q, "is_hcu", return_value=True), patch(
            "sglang.srt.layers.moe.get_moe_runner_backend", return_value=MoeRunnerBackend.DEEP_GEMM
        ):
            with self.assertRaisesRegex(ValueError, "requires --moe-runner-backend triton"):
                Q.around_get_moe_scheme(Mock(), config, torch.nn.Module(), "model.layers.0.mlp.experts")

    def test_group_int4_auto_uses_triton_only_on_supported_hcu(self):
        from sglang.srt.layers.moe import MoeRunnerBackend

        for hcu, backend, size, expected in (
            (True, MoeRunnerBackend.AUTO, 32, True),
            (True, MoeRunnerBackend.AUTO, 128, True),
            (True, MoeRunnerBackend.AUTO, 64, False),
            (False, MoeRunnerBackend.AUTO, 32, False),
            (True, MoeRunnerBackend.TRITON, 32, False),
        ):
            config = quant_config()
            entry = next(iter(config.target_scheme_map.values()))
            entry["input_activations"] = None
            entry["weights"] = QuantizationArgs(
                num_bits=4, type="int", strategy="group", group_size=size, symmetric=True,
            )
            original = Mock(return_value="original")
            with self.subTest(hcu=hcu, backend=backend, size=size), patch.object(
                Q, "is_hcu", return_value=hcu
            ), patch("sglang.srt.layers.moe.get_moe_runner_backend", return_value=backend):
                result = Q.around_get_moe_scheme(original, config, torch.nn.Module(), "model.layers.0.mlp.experts")
                if expected:
                    self.assertIsInstance(result, Q.CompressedTensorsWNA16TritonMoE)
                    original.assert_not_called()
                else:
                    self.assertEqual(result, "original")
                    original.assert_called_once()

    def test_missed_guard_retains_original(self):
        layer = torch.nn.Module()
        for change in ("fp8", "w8", "group", "no_activation", "ignored"):
            config = quant_config()
            entry = next(iter(config.target_scheme_map.values()))
            if change == "fp8":
                entry["input_activations"] = QuantizationArgs(num_bits=8, type="float", strategy="token", dynamic=True)
            elif change == "w8":
                entry["weights"] = QuantizationArgs(num_bits=8, type="int", strategy="channel", dynamic=False)
            elif change == "group":
                entry["weights"] = QuantizationArgs(num_bits=4, type="int", strategy="group", group_size=128, dynamic=False)
            elif change == "no_activation":
                entry["input_activations"] = None
            else:
                config.ignore = ["re:.*"]
            original = Mock(return_value="original")
            with patch.object(Q, "is_hcu", return_value=True):
                self.assertEqual(Q.around_get_moe_scheme(original, config, layer, "model.layers.0.mlp.experts"), "original")
            original.assert_called_once()

    def test_real_loader_tp8_packing_scales_and_reload(self):
        g = torch.Generator().manual_seed(13)
        hidden, inter, tp = 128, 288, 8
        gate = torch.randint(-8, 8, (inter * tp, hidden), generator=g, dtype=torch.int8)
        up = torch.randint(-8, 8, gate.shape, generator=g, dtype=torch.int8)
        down = torch.randint(-8, 8, (hidden, inter * tp), generator=g, dtype=torch.int8)
        sg = torch.rand((inter * tp, 1), generator=g)
        su, sd = sg + 1, torch.rand((hidden, 1), generator=g)
        for rank in (0, 7):
            layer = make_layer(hidden, inter, tp=tp, rank=rank)
            load_expert(layer, 1, gate, up, down, sg, su, sd)
            layer.quant_method.process_weights_after_loading(layer)
            expected_gate, expected_up = gate.chunk(tp)[rank], up.chunk(tp)[rank]
            torch.testing.assert_close(unpack_runtime(layer.w13_weight_packed[1]),
                                       torch.cat((expected_gate, expected_up)).to(torch.int16))
            torch.testing.assert_close(unpack_runtime(layer.w2_weight_packed[1]), down.chunk(tp, dim=1)[rank].to(torch.int16))
            torch.testing.assert_close(layer.w13_weight_scale[1], torch.cat((sg.chunk(tp)[rank], su.chunk(tp)[rank])) / 16)
            torch.testing.assert_close(layer.w2_weight_scale[1], sd / 16)
            pointer = layer.w2_weight_packed.data_ptr()
            layer.quant_method.process_weights_after_loading(layer)
            self.assertEqual(pointer, layer.w2_weight_packed.data_ptr())
            layer.quant_method.restore_weights_before_loading(layer)
            load_expert(layer, 1, gate, up, down, sg, su, sd)
            layer.quant_method.process_weights_after_loading(layer)
            torch.testing.assert_close(unpack_runtime(layer.w2_weight_packed[1]), down.chunk(tp, dim=1)[rank].to(torch.int16))

    @unittest.skipUnless(os.environ.get("HCU_TEST_W4A8_GPU") == "1", "requires an idle HCU")
    def test_tp8_shape_last_expert_eager_and_graph(self):
        import torch.nn.functional as F
        from hcu_sglang.layers.quantization import slimquant_w4a8_marlin as q
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        g = torch.Generator().manual_seed(1113)
        hidden, inter, experts, m = 5120, 288, 384, 4
        layer = make_layer(hidden, inter, experts, device="cuda")
        layer.moe_runner_config.swiglu_limit = 1.0
        layer.moe_runner_config.routed_scaling_factor = 2.5
        matrices = []
        for expert in (0, experts - 1):
            gate = torch.randint(-8, 8, (inter, hidden), generator=g, dtype=torch.int8)
            up = torch.randint(-8, 8, gate.shape, generator=g, dtype=torch.int8)
            down = torch.randint(-8, 8, (hidden, inter), generator=g, dtype=torch.int8)
            sg = torch.rand((inter, 1), generator=g) / 128 + 1 / 256
            su = torch.rand((inter, 1), generator=g) / 128 + 1 / 256
            sd = torch.rand((hidden, 1), generator=g) / 128 + 1 / 256
            load_expert(layer, expert, gate, up, down, sg, su, sd)
            matrices.append((torch.cat((gate, up)).float(), down.float(), torch.cat((sg, su)), sd))
        layer.quant_method.process_weights_after_loading(layer)
        layer.quant_method.create_moe_runner(layer, layer.moe_runner_config)
        x = (torch.randn((m, hidden), generator=g) / 4).bfloat16().cuda()
        ids = torch.tensor([[0, experts - 1]] * m, dtype=torch.int32, device="cuda")
        ids[-1].fill_(-1)
        weights = torch.tensor([[.3, .7]] * m, device="cuda")
        topk = StandardTopKOutput(weights, ids, None)
        dispatch = StandardDispatchOutput(x, None, topk)

        def run():
            return layer.quant_method.apply(layer, dispatch).hidden_states

        def reference():
            qx, sx = q.per_token_quant_int8(x)
            accum = torch.zeros((m, hidden))
            for index, (w13, w2, s13, s2) in enumerate(matrices):
                raw = (qx.float().cpu() @ w13.T) * sx.float().cpu()
                gate, up = (raw * s13.T).bfloat16().chunk(2, dim=-1)
                limit = layer.moe_runner_config.swiglu_limit
                activated = (F.silu(gate.float().clamp(max=limit)) * up.float().clamp(-limit, limit)).bfloat16().cuda()
                qa, sa = q.per_token_quant_int8(activated)
                y = ((qa.float().cpu() @ w2.T) * sa.float().cpu() * s2.T)
                valid = (ids[:, index:index + 1].cpu() == (0 if index == 0 else experts - 1))
                accum += (y * weights[:, index:index + 1].cpu() * valid).bfloat16().float()
            return accum.bfloat16().mul(layer.moe_runner_config.routed_scaling_factor)

        actual = run()
        torch.cuda.synchronize()
        torch.testing.assert_close(actual.cpu(), reference(), atol=.02, rtol=.02)
        for _ in range(2):
            run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = run()
        for multiplier in (.75, 1.25):
            x.mul_(multiplier)
            ids[0, 0] = -1
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(actual.cpu(), reference(), atol=.02, rtol=.02)
        empty = StandardDispatchOutput(x[:0], None, StandardTopKOutput(weights[:0], ids[:0], None))
        self.assertEqual(layer.quant_method.apply(layer, empty).hidden_states.shape, (0, hidden))


if __name__ == "__main__":
    unittest.main()
