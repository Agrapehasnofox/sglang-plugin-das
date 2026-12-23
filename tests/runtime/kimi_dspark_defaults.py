# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from hcu_sglang import server_args_hooks as hooks
from sglang.srt.arg_groups import kimi_k3_hook, model_override_base


@pytest.mark.parametrize("arch", ["KimiK3ForConditionalGeneration", "KimiK31ForConditionalGeneration"])
@pytest.mark.parametrize(
    "hcu,algorithm,explicit,expected",
    [
        (True, "DSPARK", None, "triton"),
        (True, "DSPARK", "flashinfer", "flashinfer"),
        (True, "DSPARK", "nv_cutedsl", "nv_cutedsl"),
        (True, None, None, None),
        (True, "EAGLE", None, "nv_cutedsl"),
        (False, "DSPARK", None, "nv_cutedsl"),
    ],
)
def test_kimi_verify_resolution(monkeypatch, arch, hcu, algorithm, explicit, expected):
    monkeypatch.setattr(hooks, "is_hcu", lambda: hcu)
    monkeypatch.setattr(kimi_k3_hook, "get_platform", lambda: SimpleNamespace(is_gfx95=False, is_sm100=False))
    monkeypatch.setattr(hooks, "_model_arch", lambda args: arch)
    record = SimpleNamespace(
        enable_dsa_cache_layer_split=False,
        enable_prefill_cp=False,
        speculative_algorithm=algorithm,
        speculative_draft_attention_backend=None,
        linear_attn_verify_backend=explicit,
        _resolved_overrides=[],
    )
    hooks._model_resolution(record, kimi_k3_hook.apply_kimi_k3_spec_backend_defaults)
    assert model_override_base.resolving_view(record).linear_attn_verify_backend == expected
    assert record.linear_attn_verify_backend == explicit


def test_kimi_linear_is_not_overridden(monkeypatch):
    monkeypatch.setattr(hooks, "is_hcu", lambda: True)
    monkeypatch.setattr(hooks, "_model_arch", lambda args: "KimiLinearForCausalLM")
    record = SimpleNamespace(
        enable_dsa_cache_layer_split=False,
        enable_prefill_cp=False,
        speculative_algorithm="DSPARK",
        linear_attn_verify_backend=None,
        _resolved_overrides=[],
    )
    hooks._model_resolution(record, lambda args: None)
    assert record._resolved_overrides == []
