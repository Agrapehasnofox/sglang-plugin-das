"""Dry-run the apply() path: identity + sources + reexec decision, no GPU."""
import json, os, sys
from pathlib import Path
import pytest
from hcu_sglang import recipes

@pytest.fixture(autouse=True)
def hcu_hardware(monkeypatch):
    from types import ModuleType

    detection = ModuleType("hcu_sglang.utils.detection")
    detection.is_hcu = lambda: True
    monkeypatch.setitem(sys.modules, detection.__name__, detection)


@pytest.fixture
def kimi_checkpoint(tmp_path, monkeypatch):
    detection = sys.modules["hcu_sglang.utils.detection"]
    monkeypatch.setattr(detection, "_detection_arch", lambda: "gfx938:sramecc+", raising=False)
    group = {"targets": ["Linear"], "weights": {
        "type": "int", "num_bits": 4, "strategy": "group", "group_size": 32, "symmetric": True,
    }}
    config = {
        "architectures": ["KimiK25ForConditionalGeneration"], "model_type": "kimi_k25",
        "text_config": {
            "model_type": "kimi_k2", "dtype": "bfloat16", "hidden_size": 7168,
            "n_routed_experts": 384, "num_hidden_layers": 61, "moe_intermediate_size": 2048,
            "num_experts_per_tok": 8,
            "quantization_config": {
                "quant_method": "compressed-tensors", "format": "pack-quantized",
                "config_groups": {"group_0": group},
            },
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    return ["serve", "--model-path", str(tmp_path), "--tp-size", "8"]


def _capture_kimi_options(monkeypatch, defaults):
    calls = []

    def capture(env, argv):
        calls.append({name: env[name] for name in defaults})

    monkeypatch.setattr(recipes, "_reexec", capture)
    return calls


def test_kimi_operator_defaults_and_overrides(kimi_checkpoint, monkeypatch):
    defaults = dict.fromkeys(("SGLANG_USE_LIGHTOP", "SGLANG_USE_OPT_CAT",
                              "SGLANG_USE_MARLIN_W4A16_MOE", "SGLANG_ROCM_USE_AITER_MOE"), "1")
    for key in defaults:
        monkeypatch.delenv(key, raising=False)
    calls = _capture_kimi_options(monkeypatch, defaults)
    monkeypatch.setattr(recipes, "_operator_config", lambda: {})
    assert recipes.apply(argv=kimi_checkpoint) == defaults
    assert calls == [defaults]
    monkeypatch.setenv("SGLANG_USE_MARLIN_W4A16_MOE", "0")
    monkeypatch.setattr(recipes, "_operator_config", lambda: {"SGLANG_USE_OPT_CAT": "0"})
    recipes.apply(argv=kimi_checkpoint)
    assert calls == [defaults, dict(defaults, SGLANG_USE_MARLIN_W4A16_MOE="0", SGLANG_USE_OPT_CAT="0")]


@pytest.mark.parametrize("extra", [["--tp=4"], ["--pp", "2"], ["--ep-size=8"],
                                   ["--moe-runner-backend=triton"], ["--quantization=fp8"]])
def test_kimi_other_launch_modes_are_untouched(kimi_checkpoint, extra):
    assert recipes.apply(argv=kimi_checkpoint + extra, restart=False) == {}


def test_kimi_other_hardware_and_quantization_are_untouched(kimi_checkpoint, tmp_path, monkeypatch):
    detection = sys.modules["hcu_sglang.utils.detection"]
    with monkeypatch.context() as patch:
        patch.setattr(detection, "_detection_arch", lambda: "gfx936")
        assert recipes.apply(argv=kimi_checkpoint, restart=False) == {}
    path = tmp_path / "config.json"
    config = json.loads(path.read_text())
    group = config["text_config"]["quantization_config"]["config_groups"]["group_0"]
    group["input_activations"] = {"num_bits": 8}
    path.write_text(json.dumps(config))
    assert recipes.apply(argv=kimi_checkpoint, restart=False) == {}


@pytest.mark.parametrize("model,arch,key", [
    ("kimi_k3", "KimiK3ForConditionalGeneration", "compression_config"),
    ("kimi_k31", "KimiK31ForConditionalGeneration", "quantization_config"),
])
def test_kimi_k3_pp_recipe(tmp_path, monkeypatch, model, arch, key):
    detection = sys.modules["hcu_sglang.utils.detection"]
    monkeypatch.setattr(detection, "_detection_arch", lambda: "gfx938", raising=False)
    cfg = {
        "architectures": [arch], "model_type": model, key: {"quant_method": "slimquant_w4a8"},
        "text_config": {
            "model_type": "kimi_linear", "dtype": "bfloat16", "hidden_size": 7168,
            "num_experts": 896, "num_hidden_layers": 93, "moe_intermediate_size": 3072,
        },
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(cfg))
    argv = ["serve", str(tmp_path), "--tp=8", "--pp-size", "2", "--quantization=slimquant_w4a8_marlin",
            "--linear-attn-prefill-backend", "flashkda"]
    defaults = {"SGLANG_KDA_USE_HCU_OP": "1", "SGLANG_USE_INT4_W4A8": "1",
                "SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE": "0"}
    for name in defaults:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(recipes, "_operator_config", lambda: {})
    calls = _capture_kimi_options(monkeypatch, defaults)
    assert recipes.apply(argv=argv) == defaults
    assert calls == [defaults]
    monkeypatch.setenv("SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE", "1")
    recipes.apply(argv=argv)
    assert calls == [defaults, dict(defaults, SGLANG_USE_LIGHTOP_W4A8_MARLIN_MOE="1")]
    for option in ("--pp=1", "--tp=16", "--quantization=fp8", "--linear-attn-prefill-backend=triton"):
        assert recipes.apply(argv=argv + [option]) == {}
    cfg[key]["quant_method"] = "slimquant_w8a8"
    path.write_text(json.dumps(cfg))
    assert recipes.apply(argv=argv) == {}


def _cfg(family):
    base = {
        "architectures": ["Qwen4ExpForConditionalGeneration"],
        "model_type": "qwen4_exp",
        "text_config": {"model_type": "qwen4_exp_text", "dtype": "bfloat16"},
    }
    if family == "none":
        return base
    kind = "float" if family == "fp8" else "int"
    base["quantization_config"] = {
        "quant_method": "compressed-tensors",
        "config_groups": {"G": {
            "weights": {"num_bits": 8, "strategy": "channel", "type": kind},
            "input_activations": {"num_bits": 8, "strategy": "token",
                                  "type": kind, "dynamic": True},
        }},
    }
    return base

def test_apply_reports_sources_and_reexecs(tmp_path, monkeypatch):
    d = tmp_path / "model-renamed-whatever"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(_cfg("fp8")))
    seen = {}
    monkeypatch.setattr(recipes, "_reexec", lambda env, argv: seen.update(env))
    monkeypatch.setattr(recipes, "_operator_config", lambda: {})
    monkeypatch.delenv("SGLANG_USE_LIGHTOP", raising=False)
    applied = recipes.apply(argv=["serve", str(d), "--tp-size", "4"])
    assert applied["SGLANG_USE_LIGHTOP"] == "1"
    assert seen["SGLANG_USE_LIGHTOP"] == "1"

def test_explicit_env_wins_over_recipe(tmp_path, monkeypatch):
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(_cfg("fp8")))
    seen = {}
    monkeypatch.setattr(recipes, "_reexec", lambda env, argv: seen.update(env))
    monkeypatch.setattr(recipes, "_operator_config", lambda: {})
    monkeypatch.setenv("SGLANG_USE_LIGHTOP", "0")
    applied = recipes.apply(argv=["serve", str(d), "--tp-size", "4"])
    assert "SGLANG_USE_LIGHTOP" not in applied
    assert seen.get("SGLANG_USE_LIGHTOP", "0") == "0"

def test_bf16_wrong_tp_refuses(tmp_path, monkeypatch):
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps(_cfg("none")))
    monkeypatch.setattr(recipes, "_reexec", lambda env, argv: pytest.fail("must not start"))
    with pytest.raises(recipes.RecipeError, match="tp-size"):
        recipes.apply(argv=["serve", str(d), "--tp-size", "4"])

def test_no_match_is_silent(tmp_path, monkeypatch):
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"model_type": "llama"}))
    monkeypatch.setattr(recipes, "_reexec", lambda env, argv: pytest.fail("must not start"))
    assert recipes.apply(argv=["serve", str(d)]) == {}



def test_reexec_keeps_module_entrypoint(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps(_cfg("fp8")))
    options = ["--model-path", str(tmp_path), "--tp-size=4"]
    original = [sys.executable, "-m", "sglang.launch_server", *options]
    monkeypatch.setattr(sys, "argv", ["sglang/launch_server.py", *options])
    monkeypatch.setattr(sys, "orig_argv", original, raising=False)
    monkeypatch.delenv(recipes.REEXEC_MARKER, raising=False)
    monkeypatch.delenv("SGLANG_USE_LIGHTOP", raising=False)
    seen = {}
    monkeypatch.setattr(os, "execve", lambda path, argv, env: seen.update(argv=argv))
    recipes.apply()
    assert seen["argv"] == original



def test_adapter_builtin_config_does_not_select_a_plugin_recipe(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "glm_moe_dsa"}))
    monkeypatch.setenv("HCU_CONFIG", "builtin:glm53-w4a8-prefill.yaml")
    assert recipes.apply(argv=["serve", str(tmp_path)]) == {}
