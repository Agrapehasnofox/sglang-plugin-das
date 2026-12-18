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
