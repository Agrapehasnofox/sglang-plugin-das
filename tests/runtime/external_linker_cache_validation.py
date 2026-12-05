from types import SimpleNamespace
from unittest.mock import patch
import sys

import pytest

from hcu_sglang import server_args_hooks as H
from sglang.srt.arg_groups import overrides


def config(linker, disabled):
    return SimpleNamespace(
        enable_unified_cache_external_linker=linker,
        disable_radix_cache=disabled,
        _resolved_overrides=[],
    )


@pytest.mark.parametrize("linker,disabled", [(False, False), (False, True), (True, False), (True, True)])
def test_flag_combinations(linker, disabled):
    record = config(linker, disabled)
    if linker and disabled:
        with pytest.raises(ValueError, match="remove --disable-radix-cache"):
            overrides.run_post_process_pass(record, H._validate_external_linker_cache)
    else:
        overrides.run_post_process_pass(record, H._validate_external_linker_cache)
    assert record.enable_unified_cache_external_linker is linker
    assert record.disable_radix_cache is disabled
    assert record._resolved_overrides == []


@pytest.mark.parametrize("field", ["disable_radix_cache", "enable_unified_cache_external_linker"])
def test_resolved_conflict_is_rejected_without_mutating_inputs(field):
    record = config(field != "enable_unified_cache_external_linker", field != "disable_radix_cache")
    overrides.declare_resolution(record, "fixture", **{field: True})
    with pytest.raises(ValueError, match="requires radix cache"):
        overrides.run_post_process_pass(record, H._validate_external_linker_cache)
    assert getattr(record, field) is False


@pytest.fixture
def registered_hooks():
    from sglang.srt.arg_groups import model_override_base, resolution_hooks
    from sglang.srt.plugins.hook_registry import HookRegistry

    with (
        patch.object(H, "_RESOLUTION_REGISTERED", False),
        patch.object(HookRegistry, "register"),
        patch.object(resolution_hooks, "_HOOKS", {}),
        patch.object(model_override_base, "register_model_override_predicate", return_value=lambda fn: fn),
        patch.object(overrides, "register_post_process"),
    ):
        H.register()
        yield resolution_hooks


def test_plugin_registers_validation_once(registered_hooks):
    H.register()
    for name in ("handle_hicache_ratio_default", "handle_cache_compatibility"):
        assert registered_hooks._HOOKS[name] == [H._cache_resolution]


@pytest.mark.parametrize("linker,disabled", [(False, False), (False, True), (True, False), (True, True)])
def test_real_resolution_pipeline_reaches_validation(registered_hooks, linker, disabled):
    from sglang.srt.server_args import prepare_server_args

    argv = ["--model-path", "dummy", "--device", "cuda"]
    if linker:
        argv.append("--enable-unified-cache-external-linker")
    if disabled:
        argv.append("--disable-radix-cache")
    record = prepare_server_args(argv)
    if linker and disabled:
        with pytest.raises(ValueError, match="remove --disable-radix-cache"):
            record.resolve_once()
        assert record._resolution_failed
    else:
        record.resolve_once()
        assert record._resolution_finished
    assert record.enable_unified_cache_external_linker is linker
    assert record.disable_radix_cache is disabled


@pytest.mark.parametrize("model", ["dummy", "/must-not-load-checkpoint"])
def test_launcher_rejects_conflict_before_model_or_service(registered_hooks, model):
    from sglang import launch_server
    from sglang.srt.arg_groups import model_path_hook
    from sglang.srt.server_args import prepare_server_args

    record = prepare_server_args([
        "--model-path", model, "--device", "cuda",
        "--enable-unified-cache-external-linker", "--disable-radix-cache",
    ])
    with (
        patch.object(model_path_hook, "handle_model_source_paths", autospec=True, side_effect=AssertionError("model resolution reached")) as model_resolution,
        patch.dict(sys.modules, {"sglang.srt.entrypoints.http_server": SimpleNamespace(launch_server=lambda _: pytest.fail("service launch reached"))}),
        pytest.raises(ValueError, match="remove --disable-radix-cache"),
    ):
        launch_server.run_server(record)
    model_resolution.assert_not_called()


def test_late_resolved_conflict_is_checked_after_previous(registered_hooks):
    record = config(True, False)
    calls = []

    def handle_cache_compatibility(seed):
        calls.append(seed)
        overrides.declare_resolution(seed, "fixture", disable_radix_cache=True)

    with pytest.raises(ValueError, match="requires radix cache"):
        registered_hooks.run_hook(handle_cache_compatibility, record)
    assert calls == [record]
    assert record.disable_radix_cache is False


def test_cache_wrapper_preserves_previous_result():
    record = config(False, True)
    marker = object()
    calls = []
    assert H._cache_resolution(record, lambda seed: calls.append(seed) or marker) is marker
    assert calls == [record]
