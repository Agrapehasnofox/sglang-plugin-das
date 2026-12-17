from __future__ import annotations

import argparse
import ast
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, call, patch

from hcu_sglang.mem_cache import gdn_ssm_replay as replay


def config(**overrides):
    defaults = dict(
        speculative_algorithm="NEXTN", speculative_num_steps=3, speculative_num_draft_tokens=4,
        speculative_eagle_topk=1, speculative_adaptive=False,
        tp_size=2, pp_size=1, attn_cp_size=1, enable_dp_attention=False,
        page_size=64, enable_linear_replayssm=False, enable_linear_replayssm_spec=False,
        disaggregation_mode="null", enable_hierarchical_cache=False,
        enable_int8_mamba_checkpoint=False, enable_unified_memory=False,
        enable_mixed_chunk=False, enable_mis=False, mamba_ssm_dtype="float32",
        disable_radix_cache=False, mamba_radix_cache_strategy="extra_buffer_lazy",
        disable_overlap_schedule=False,
    )
    return SimpleNamespace(**(defaults | overrides))


def load_triton_launcher(filename, **modules):
    source = Path(replay.__file__).parents[1] / "layers/attention/linear/gdn_ssm_replay" / filename
    kernel = MagicMock()
    language = SimpleNamespace(constexpr=object())
    modules.update({
        "triton": SimpleNamespace(jit=lambda function: kernel, language=language),
        "triton.language": language,
    })
    with patch.dict("sys.modules", modules):
        return runpy.run_path(str(source))["launch"], kernel


class GdnSsmReplayTest(unittest.TestCase):
    def test_cli_flag_is_independent_of_cache_strategy(self):
        parser = argparse.ArgumentParser()
        choices = ("auto", "no_buffer", "extra_buffer", "extra_buffer_lazy")
        strategy = parser.add_argument("--mamba-radix-cache-strategy", choices=choices, default="auto")
        replay.add_cli_flag(parser)
        replay.add_cli_flag(parser)
        self.assertEqual(strategy.choices, choices)
        self.assertEqual(parser.parse_args([]).mamba_radix_cache_strategy, "auto")
        for name in choices:
            parsed = parser.parse_args(["--mamba-radix-cache-strategy", name])
            self.assertEqual(parsed.mamba_radix_cache_strategy, name)
            self.assertFalse(replay.selected(parsed))

    def test_cli_records_only_explicit_valid_opt_in(self):
        parser = argparse.ArgumentParser()
        replay.add_cli_flag(parser)
        configured, ordinary = config(), config()
        replay.configure_from_cli(configured, parser.parse_args([replay.CLI_FLAG], namespace=config()))
        replay.configure_from_cli(ordinary, parser.parse_args([], namespace=config(speculative_num_steps=None)))
        self.assertTrue(replay.selected(configured))
        self.assertFalse(replay.selected(ordinary))
        for overrides in (
            {"speculative_num_steps": None}, {"speculative_eagle_topk": None},
            {"speculative_num_draft_tokens": 5}, {"mamba_radix_cache_strategy": "auto"},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                raw = parser.parse_args([replay.CLI_FLAG], namespace=config(**overrides))
                replay.configure_from_cli(ordinary, raw)
        self.assertFalse(replay.selected(ordinary))

    def test_invalid_verify_and_parallel_config(self):
        for names in (
            {"speculative_algorithm": None}, {"speculative_algorithm": "EAGLE3"},
            {"speculative_num_steps": 2}, {"speculative_num_draft_tokens": 3},
            {"speculative_eagle_topk": 2}, {"speculative_adaptive": True},
            {"tp_size": 4}, {"pp_size": 2}, {"page_size": 32},
            {"enable_linear_replayssm_spec": True}, {"enable_int8_mamba_checkpoint": True},
        ):
            with self.subTest(overrides=names), self.assertRaises(ValueError):
                replay.validate_config(config(**names))
        replay.validate_config(config())
        replay.validate_config(config(speculative_algorithm="EAGLE"))

    def test_dp_attention_is_read_under_the_name_the_host_has(self):
        # SGLang 1.0 has no enable_dp_attention: attention DP is --attn-dp-size there. With the flag absent, every
        # --enable-gdn-ssm-replay launch stopped with AttributeError in validate_resolution (1.0.0 image, 2026-12-17).
        modern = {name: value for name, value in vars(config()).items() if name != "enable_dp_attention"}
        replay.validate_config(SimpleNamespace(**modern, attn_dp_size=1))
        for overrides in ({"attn_dp_size": 2}, {"attn_dp_size": 2, "enable_dp_attention": False}):
            with self.subTest(overrides=overrides), self.assertRaisesRegex(ValueError, "no DP attention"):
                replay.validate_config(SimpleNamespace(**(modern | overrides)))
        with self.assertRaisesRegex(ValueError, "no DP attention"):
            replay.validate_config(config(enable_dp_attention=True))

    def test_radix_policy_is_validated_without_rewriting(self):
        for overrides in (
            {"mamba_radix_cache_strategy": "extra_buffer"},
            {"mamba_radix_cache_strategy": "no_buffer"},
            {"disable_overlap_schedule": True},
            {"disable_radix_cache": True},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                replay.validate_config(config(**overrides))
        for strategy in ("auto", "no_buffer"):
            with self.subTest(strategy=strategy):
                cfg = config(disable_radix_cache=True, mamba_radix_cache_strategy=strategy)
                replay.validate_config(cfg)
                self.assertEqual(cfg.mamba_radix_cache_strategy, strategy)

    def test_resolution_rejects_unsupported_model_or_device(self):
        parser = argparse.ArgumentParser()
        replay.add_cli_flag(parser)
        cfg = config()
        replay.configure_from_cli(cfg, parser.parse_args([replay.CLI_FLAG], namespace=config()))
        hf_config = SimpleNamespace(
            architectures=["Qwen3_5ForCausalLM"],
            linear_num_key_heads=16,
            linear_num_value_heads=48,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
        )
        arches = ["gfx936:sramecc+"] * 2
        torch = SimpleNamespace(
            version=SimpleNamespace(hip="6.3"),
            cuda=SimpleNamespace(
                is_available=lambda: True,
                device_count=lambda: 2,
                get_device_properties=lambda index: SimpleNamespace(gcnArchName=arches[index]),
            ),
        )
        environment = SimpleNamespace(gdn_fusion=False)
        modules = {
            "torch": torch,
            "sglang.srt.arg_groups.model_override_base": SimpleNamespace(
                model_config_of=lambda args: SimpleNamespace(hf_config=hf_config),
            ),
            "sglang.srt.arg_groups.overrides": SimpleNamespace(resolving_view=lambda args: args),
            "sglang.srt.utils": SimpleNamespace(get_bool_env_var=lambda name: environment.gdn_fusion),
        }
        previous = Mock()
        with patch.dict("sys.modules", modules):
            replay.validate_resolution(cfg, previous)
            previous.assert_called_once_with(cfg)
            arches[:] = ["gfx938:sramecc+"] * 2
            replay.validate_resolution(cfg, previous)
            with patch.object(hf_config, "architectures", ["Qwen4ExpForConditionalGeneration"]):
                with self.assertRaisesRegex(ValueError, "unsupported GDN layout"):
                    replay.validate_resolution(cfg, previous)
                with patch.object(hf_config, "linear_num_value_heads", 32):
                    replay.validate_resolution(cfg, previous)
                    with patch.object(cfg, "mamba_radix_cache_strategy", "extra_buffer"):
                        with self.assertRaisesRegex(ValueError, "requires .*extra_buffer_lazy"):
                            replay.validate_resolution(cfg, previous)
            arches[:] = ["gfx936:sramecc+"] * 2
            for target, attr, value, error, message in (
                (hf_config, "architectures", [], ValueError, "Qwen GDN only"),
                (hf_config, "linear_num_value_heads", 32, ValueError, "unsupported GDN layout"),
                (environment, "gdn_fusion", True, ValueError, "forward overlays off"),
                (torch.version, "hip", None, RuntimeError, "requires HIP"),
            ):
                with self.subTest(attr=attr), patch.object(target, attr, value):
                    with self.assertRaisesRegex(error, message):
                        replay.validate_resolution(cfg, previous)
            for unsupported in ("gfx942", "gfx938:sramecc+"):
                with self.subTest(arch=unsupported), self.assertRaisesRegex(RuntimeError, "requires .*gfx936.*gfx938"):
                    arches[0] = unsupported
                    replay.validate_resolution(cfg, previous)

    def test_front_launch_uses_tensor_device_architecture_and_batch(self):
        bf16, fp32 = object(), object()
        compiler = SimpleNamespace(is_compiling=Mock())
        detection = SimpleNamespace(get_gcn_arch=("gfx936:sramecc+", "gfx938:sramecc-").__getitem__)
        launch, kernel = load_triton_launcher("front.py", **{
            "torch": SimpleNamespace(bfloat16=bf16, float32=fp32, compiler=compiler),
            "hcu_sglang.utils.detection": detection,
        })

        def check(device, heads, batch, group, packed, *, compiling=False,
                  window_address=4096, weight_address=4096):
            with self.subTest(device=device, heads=heads, batch=batch, compiling=compiling,
                              window_address=window_address, weight_address=weight_address):
                conv_width = (16 + heads) * 128
                projection_width = conv_width + heads * 128
                strides = (conv_width * 6, 1, 6, 1)
                qkvz = Mock(shape=(4 * batch, projection_width), dtype=bf16,
                            device=SimpleNamespace(index=device),
                            stride=lambda axis: projection_width if axis == 0 else 1)
                ba = Mock(shape=(4 * batch, 2 * heads), dtype=bf16,
                          stride=lambda axis: 2 * heads if axis == 0 else 1)
                state = Mock(shape=(batch, conv_width, 3), dtype=bf16,
                             stride=lambda: (conv_width * 3, 3, 1))
                windows = Mock(shape=(batch, 4, conv_width, 3), dtype=bf16,
                               stride=lambda axis=None: strides if axis is None else strides[axis])
                weight = Mock(shape=(conv_width, 4), dtype=bf16)
                windows.data_ptr.return_value = window_address
                weight.data_ptr.return_value = weight_address
                slots = Mock(numel=lambda: batch)
                k = MagicMock(shape=(batch, 4, 8, 128), dtype=fp32)
                decay = Mock(shape=(batch, 4, heads), dtype=fp32)
                a_log = Mock(shape=(heads,), dtype=fp32, numel=lambda: heads)
                dt_bias = Mock(shape=(heads,), dtype=bf16)

                compiler.is_compiling.return_value = compiling
                kernel.reset_mock()
                launch(qkvz, ba, state, windows, weight, slots, k, decay, a_log, dt_bias)
                kernel.__getitem__.assert_called_once_with((batch, conv_width // 128, 4 // group))
                args, kwargs = kernel.__getitem__.return_value.call_args
                self.assertEqual(args[-2], group)
                self.assertIs(args[-1], packed)
                self.assertEqual(kwargs, {"num_warps": 2, "num_stages": 2})
                if compiling:
                    windows.data_ptr.assert_not_called()
                    weight.data_ptr.assert_not_called()

        for batch, group, packed in (
            (1, 1, False), (8, 1, False), (9, 2, False), (16, 2, False),
            (17, 4, True), (256, 4, True), (257, 4, False),
        ):
            check(0, 16, batch, group, packed)
        for batch, group, packed in (
            (1, 2, False), (8, 2, False), (9, 4, True), (257, 4, True),
        ):
            check(1, 16, batch, group, packed)
        for device, batch in ((0, 17), (1, 9)):
            check(device, 24, batch, 4, False)
            check(device, 16, batch, 4, False, compiling=True)
            check(device, 16, batch, 4, False, window_address=4098)
            check(device, 16, batch, 4, False, weight_address=4100)

    def test_verify_launch_uses_tensor_device_architecture(self):
        output = object()
        detection = SimpleNamespace(get_gcn_arch=("gfx936:sramecc+", "gfx938:sramecc-").__getitem__)
        launch, kernel = load_triton_launcher("verify.py", **{
            "torch": SimpleNamespace(empty_like=lambda tensor: output),
            "hcu_sglang.utils.detection": detection,
        })
        state = SimpleNamespace(log4_decay=object(), temporal=SimpleNamespace(shape=(353,)), log4_delta=object())
        for v_heads in (16, 24):
            for batch in (1, 8, 9, 39, 40, 48):
                slots = SimpleNamespace(numel=lambda: batch)
                gfx938_rows = 64 if v_heads == 16 and batch >= 40 else 32
                gfx936_tile = (16, 4) if v_heads == 16 and batch <= 8 else (8, 1)
                for index, rows, warps in ((0, *gfx936_tile), (1, gfx938_rows, 4)):
                    with self.subTest(v_heads=v_heads, batch=batch, device=index):
                        v = SimpleNamespace(device=SimpleNamespace(index=index), shape=(1, 4 * batch, v_heads, 128))
                        inputs = (object(), object(), v, None, object())
                        self.assertIs(launch(inputs, state, slots), output)
                        kernel.__getitem__.assert_called_with((128 // rows, v_heads, batch))
                        args, kwargs = kernel.__getitem__.return_value.call_args
                        self.assertEqual(args[-3:], (353, rows, v_heads))
                        self.assertEqual(kwargs, {"num_warps": warps, "num_stages": 1, "enable_fp_fusion": False})

    def test_verify_deferred_route_checks_device_value_heads_and_batch(self):
        source = Path(replay.__file__).parents[1] / "layers/attention/linear/gdn_ssm_replay/verify.py"
        kernels = {name: MagicMock() for name in ("_verify", "_verify_deferred")}
        language = SimpleNamespace(constexpr=object())
        modules = {
            "torch": SimpleNamespace(empty_like=Mock()),
            "triton": SimpleNamespace(jit=lambda function: kernels.get(function.__name__, function), language=language),
            "triton.language": language,
            "hcu_sglang.utils.detection": SimpleNamespace(get_gcn_arch=("gfx936:sramecc+", "gfx938:sramecc-").__getitem__),
        }
        with patch.dict("sys.modules", modules):
            launch = runpy.run_path(str(source))["launch"]
        state = SimpleNamespace(log4_decay=object(), temporal=SimpleNamespace(shape=(353,)), log4_delta=object())
        for index, heads, batch, name in (
            (1, 16, 1, "_verify_deferred"), (1, 16, 16, "_verify_deferred"),
            (1, 16, 17, "_verify"), (1, 24, 16, "_verify"),
            (0, 16, 1, "_verify"), (0, 16, 8, "_verify"), (0, 16, 9, "_verify"),
            (0, 16, 16, "_verify"), (0, 24, 1, "_verify"),
        ):
            with self.subTest(device=index, heads=heads, batch=batch):
                for kernel in kernels.values():
                    kernel.reset_mock()
                v = SimpleNamespace(device=SimpleNamespace(index=index), shape=(1, 4 * batch, heads, 128))
                inputs = (object(), object(), v, None, object())
                slots = SimpleNamespace(numel=lambda: batch)
                launch(inputs, state, slots)
                for key, kernel in kernels.items():
                    self.assertEqual(kernel.__getitem__.call_count, int(key == name))

    def test_commit_batch_size_changes_only_the_launch_grid(self):
        detection = SimpleNamespace(get_gcn_arch=("gfx936:sramecc+", "gfx938:sramecc-").__getitem__)
        launch, kernel = load_triton_launcher("commit.py", **{"hcu_sglang.utils.detection": detection})
        accepted, checkpoint_slots, checkpoint_steps = object(), object(), object()
        for v_heads, conv_width, device, rows, warps in (
            (16, 4096, 0, 8, 4), (16, 4096, 1, 32, 2), (24, 5120, 1, 8, 4),
        ):
            tiles = v_heads * (128 // rows) + conv_width // 256
            history_strides = (353 * conv_width * 3, conv_width * 3, 3, 1)
            history = SimpleNamespace(shape=(48, 353, conv_width, 3), stride=lambda: history_strides)
            temporal = SimpleNamespace(shape=(48, 353, v_heads, 128, 128), device=SimpleNamespace(index=device))
            pool = SimpleNamespace(
                mamba_cache=SimpleNamespace(temporal=temporal, conv=[history]),
                log4_k=SimpleNamespace(shape=(48, 65)),
                log4_delta=object(), log4_decay=object(), log4_conv=object(),
            )
            for batch in (1, 64):
                slots = SimpleNamespace(numel=lambda: batch)
                for track in (False, True):
                    with self.subTest(v_heads=v_heads, device=device, batch=batch, track=track):
                        launch(pool, slots, accepted, checkpoint_slots, checkpoint_steps, disable_radix_cache=not track)
                        kernel.__getitem__.assert_called_with((tiles * batch, 48))
                        args, kwargs = kernel.__getitem__.return_value.call_args
                        self.assertEqual(args[6:8], (checkpoint_slots, checkpoint_steps) if track else (slots, accepted))
                        self.assertEqual(args[10:], (tiles, 353, 65, *history_strides, rows, v_heads, track))
                        self.assertEqual(kwargs, {"num_warps": warps, "num_stages": 1, "enable_fp_fusion": False})

    def test_pool_geometry_rejects_unsupported_state_layout(self):
        fp32, bf16 = object(), object()
        torch = SimpleNamespace(float32=fp32, bfloat16=bf16)
        params = SimpleNamespace(
            is_kda=False,
            shape=SimpleNamespace(temporal=(24, 128, 128), conv=((5120, 3),), num_k_heads_per_tp=8),
            dtype=SimpleNamespace(temporal=fp32, conv=bf16),
        )
        with patch.dict("sys.modules", {"torch": torch}):
            self.assertEqual(replay.check_geometry(params), 24)
            with patch.object(params.shape, "temporal", (16, 128, 128)):
                with self.assertRaisesRegex(ValueError, "BF16 Conv"):
                    replay.check_geometry(params)
                with patch.object(params.shape, "conv", ((4096, 3),)):
                    self.assertEqual(replay.check_geometry(params), 16)
            with patch.object(params.dtype, "temporal", bf16):
                with self.assertRaisesRegex(ValueError, "FP32 SSM"):
                    replay.check_geometry(params)

    def test_replay_commit_also_commits_ple_live_and_tracking_state(self):
        source = Path(replay.__file__).parents[1] / "layers/attention/linear/kda_backend.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        backend = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "_HybridMethods")
        method = next(node for node in backend.body if isinstance(node, ast.FunctionDef)
                      and node.name == "update_mamba_state_after_mtp_verify")
        namespace = {"pp_spec_stable_rows_enabled": lambda: False}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)

        launches = Mock()
        pool = SimpleNamespace(gdn_ssm_replay=True)
        req_pool = SimpleNamespace(mamba_pool=pool, get_speculative_mamba2_params_all_layers=Mock())
        physical_track_slots = object()
        indices = [12, 34, 56]
        linear = SimpleNamespace(
            req_to_token_pool=req_pool,
            forward_metadata=SimpleNamespace(mamba_cache_indices=indices),
            _translate_mamba_indices=Mock(return_value=physical_track_slots),
        )
        wrapper = SimpleNamespace(linear_attn_backend=linear, _update_ple_state_after_mtp_verify=launches.ple)
        last = SimpleNamespace(shape=(2,))
        virtual_track_slots, track_steps = object(), object()
        modules = {
            "sglang.srt.runtime_context": SimpleNamespace(get_memory=lambda: SimpleNamespace(disable_radix_cache=False)),
            "hcu_sglang.layers.attention.linear.gdn_ssm_replay.commit": SimpleNamespace(launch=launches.replay),
        }
        with patch.dict("sys.modules", modules):
            namespace[method.name](wrapper, last, virtual_track_slots, track_steps, model=None)
        linear._translate_mamba_indices.assert_called_once_with(virtual_track_slots)
        self.assertEqual(launches.mock_calls, [
            call.replay(pool, indices[:2], last, physical_track_slots, track_steps, disable_radix_cache=False),
            call.ple(indices[:2], last, physical_track_slots, track_steps, None),
        ])

    def test_budget_charges_live_and_verify_padding_slots(self):
        available = 16 * (1 << 30)
        slots, running, charged = replay.plan_budget(available, .9, 160, 48, 4, 48)
        self.assertEqual((slots, running), (160, 40))
        self.assertEqual(charged, (161 * 1_603_584 + 41 * 127_360) * 48)
        slots, running, charged = replay.plan_budget(available, .9, 160, 48, 4, 48, 128, v_heads=16)
        self.assertEqual((slots, running), (160, 40))
        self.assertEqual(charged, (161 * 1_073_152 + 41 * 98_560) * 48 + 161 * 128)
        self.assertEqual(replay.plan_budget(available, .9, None, 16, 1, 48)[:2], (16, 16))

    def test_auto_budget_maximizes_slots_under_combined_charge(self):
        available = 20 * (1 << 30)
        layers = 48
        ratio = 3
        budget = int(available * .9 / 1.9)
        slots, requests, charged = replay.plan_budget(available, .9, None, None, ratio, layers)
        self.assertEqual(requests, slots // ratio)
        self.assertLessEqual(charged, budget)
        self.assertGreater(replay.state_bytes(slots + 1, (slots + 1) // ratio, layers), budget)
        with self.assertRaisesRegex(RuntimeError, "insufficient Mamba/KV memory"):
            replay.plan_budget(available, .9, 1, 48, ratio, layers)
        with self.assertRaisesRegex(RuntimeError, "insufficient Mamba/KV memory"):
            replay.plan_budget(1, .9, 160, 48, 4, layers)


if __name__ == "__main__":
    unittest.main()
