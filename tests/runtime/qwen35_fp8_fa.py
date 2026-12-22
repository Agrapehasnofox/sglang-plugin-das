# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import sys
from types import ModuleType, SimpleNamespace
from unittest import mock

import pytest
import torch

from hcu_sglang import server_args_hooks as args_hooks
from hcu_sglang.layers.attention import flashattention_backend as subject
from hcu_sglang.layers.attention import flashattention_interface as interface
from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
from sglang.srt.plugins.hook_registry import HookRegistry, HookType

# the host's method as the module found it (inspect.signature follows whatever wrapper the installed stack put in
# front of it, so its parameter list is the host's); bound here, before any test replaces the class attribute
HOST_PREPARE_PAGED_MHA_QUERY = FlashAttentionBackend.prepare_paged_mha_query


@pytest.mark.parametrize("dtype,expected", [(torch.bfloat16, True), (torch.float16, False), (None, False)])
def test_auto_dtype_uses_resolved_model_dtype(dtype, expected):
    config = SimpleNamespace(dtype=dtype)
    view = SimpleNamespace(dtype="auto", get_model_config=lambda: config)
    assert args_hooks._uses_bfloat16(view) is expected


@pytest.mark.parametrize("scale", [None, 0.75])
def test_registered_prepare_keeps_bf16_query_and_rejects_scales(monkeypatch, scale):
    monkeypatch.setattr(subject, "is_hcu", lambda: True)
    target = "sglang.srt.layers.attention.flashattention_backend.FlashAttentionBackend.prepare_paged_mha_query"
    registered = []
    monkeypatch.setattr(HookRegistry, "register", lambda *args: registered.append(args))
    subject.register()
    selected = [(kind, hook, None) for name, hook, kind in registered if name == target]
    assert selected == [(HookType.AROUND, subject.around_prepare_paged_mha_query, None),
                        (HookType.AROUND, subject.prepare_paged_mha_query, None)]
    original = FlashAttentionBackend.prepare_paged_mha_query
    monkeypatch.setattr(FlashAttentionBackend, "prepare_paged_mha_query", original)
    backend = SimpleNamespace(_hcu_bf16_fp8_kv_query=True, kv_cache_dtype_str="fp8_e5m2",
        kv_cache_dtype=torch.float8_e5m2, kv_cache_is_mxfp8=False, fa_impl_ver=3)
    value = torch.tensor(scale) if scale is not None else None
    layer = SimpleNamespace(head_dim=256, k_scale=value, v_scale=value)
    q = torch.randn(3, 12, 256, dtype=torch.bfloat16)
    # the host's kernel version argument (SGLang v1.0.0 passes it to every call; the wrappers forward it)
    old = original(backend, q, None, None, layer, logical_batch_size=2, kv_head_num=2, is_prefill=False, ver=3)
    assert old[0].dtype == torch.float8_e5m2
    try:
        HookRegistry._apply_target(target, selected)
        if scale is not None:
            with pytest.raises(RuntimeError, match="requires unscaled KV cache"):
                FlashAttentionBackend.prepare_paged_mha_query(backend, q, None, None, layer,
                    logical_batch_size=2, kv_head_num=2, is_prefill=False, ver=3)
        else:
            result = FlashAttentionBackend.prepare_paged_mha_query(backend, q, None, None, layer,
                logical_batch_size=2, kv_head_num=2, is_prefill=False, ver=3)
            assert result[0] is q and result[0].dtype == torch.bfloat16
            assert result[1:3] == (None, None)
            torch.testing.assert_close(result[3], torch.ones(2, 2))
            torch.testing.assert_close(result[4], torch.ones(2, 2))
    finally:
        FlashAttentionBackend.prepare_paged_mha_query = original


@pytest.mark.parametrize("case", ["non_hcu", "disabled", "float16", "large_head", "rope"])
def test_prepare_preserves_effective_fallback(monkeypatch, case):
    monkeypatch.setattr(subject, "is_hcu", lambda: case != "non_hcu")
    backend = SimpleNamespace(_hcu_bf16_fp8_kv_query=case != "disabled")
    q = torch.ones(1, 2, 256, dtype=torch.float16 if case == "float16" else torch.bfloat16)
    layer = SimpleNamespace(head_dim=384 if case == "large_head" else 256)
    rope = q if case == "rope" else None
    original = mock.Mock(return_value=object())
    result = subject.around_prepare_paged_mha_query(original, backend, q, rope, None, layer,
        logical_batch_size=1, kv_head_num=2, is_prefill=False, ver=3)
    assert result is original.return_value
    original.assert_called_once_with(backend, q, rope, None, layer,
        logical_batch_size=1, kv_head_num=2, is_prefill=False, ver=3)


def test_paged_mha_query_wrappers_take_the_host_parameters():
    """The wrappers call their first parameter, so no call-site check sees what the host hands them: SGLang v1.0.0
    passes a keyword-only ``ver`` to prepare_paged_mha_query at both call sites, and the wrappers name exactly the
    host's parameters, so nothing the host passes is collected unanswered."""
    import inspect

    def parameters(func, skip):
        return [(p.name, p.kind) for p in inspect.signature(func).parameters.values()][skip:]

    host = parameters(HOST_PREPARE_PAGED_MHA_QUERY, 0)
    assert host[0][0] == "self" and ("ver", inspect.Parameter.KEYWORD_ONLY) in host
    for wrapper in (subject.around_prepare_paged_mha_query, subject.prepare_paged_mha_query):
        # without the host function the wrapper calls first; the wrappers name the backend themselves
        got = parameters(wrapper, 1)
        assert [kind for _, kind in got] == [kind for _, kind in host] and got[1:] == host[1:]


_STAND_IN_NAMES = ("sgl_kernel.flash_attn", "sgl_fa3", "sglang.kernels.ops.attention.flash_attention_v3")


def _v1_constructor(seen, fail=None):
    """What the v1.0.0 host constructor binds: the scheduler metadata from sgl_fa3, the two kernels from
    flash_attention_v3."""
    def constructor(backend, *args, **kwargs):
        from sgl_fa3 import get_scheduler_metadata
        from sglang.kernels.ops.attention.flash_attention_v3 import flash_attn_varlen_func, flash_attn_with_kvcache
        seen.update(metadata=get_scheduler_metadata, varlen=flash_attn_varlen_func, with_kv=flash_attn_with_kvcache,
                    modules={name: sys.modules[name] for name in _STAND_IN_NAMES})
        if fail is not None:
            raise fail
        backend._fa_kernels = {3: (flash_attn_varlen_func, flash_attn_with_kvcache)}
        backend._get_scheduler_metadata = get_scheduler_metadata
        backend._get_fa_runtime_policy = object()
    return constructor


@pytest.fixture
def hcu_init(monkeypatch):
    from hcu_sglang.mem_cache import hcu_mha_pool
    from hcu_sglang.utils import detection

    monkeypatch.setattr(subject, "is_hcu", lambda: True)
    monkeypatch.setattr(detection, "get_gcn_arch", lambda: "gfx936:sramecc+")
    monkeypatch.setattr(hcu_mha_pool, "_layout_enabled", lambda: True)
    runner = SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(architectures=["Qwen3_5ForCausalLM"])))
    return runner, {name: sys.modules.get(name) for name in _STAND_IN_NAMES}


def test_constructor_imports_answer_with_the_hcu_kernels_and_are_restored(hcu_init):
    """The v1.0.0 host constructor imports its FlashAttention functions from sgl_fa3 and flash_attention_v3, CUDA
    builds the HCU image does not carry: without the stand-ins the backend cannot be built at all."""
    runner, before = hcu_init
    backend = SimpleNamespace(page_size=64, fa_impl_ver=3, kv_cache_dtype_str="fp8_e5m2")
    seen = {}
    subject.around_init(_v1_constructor(seen), backend, runner)
    kernels = (interface.flash_attn_varlen_func, interface.flash_attn_with_kvcache)
    # the constructor was answered with HCU's two kernels and the no-op metadata
    assert (seen["varlen"], seen["with_kv"]) == kernels
    assert seen["metadata"]("anything") is None
    assert seen["modules"]["sgl_fa3"] is not before["sgl_fa3"]  # a stand-in stood in during the constructor
    # the build the constructor bound and the one the hook binds after it are the same two kernels, the metadata
    # is dropped, and the host's dispatch methods are not shadowed by instance attributes
    assert tuple(backend._fa_kernels[3]) == kernels
    assert backend._get_scheduler_metadata is None and backend._get_fa_runtime_policy is None
    assert "flash_attn_varlen_func" not in vars(backend) and "flash_attn_with_kvcache" not in vars(backend)
    assert backend._hcu_bf16_fp8_kv_query
    # everything is back as it was
    assert {name: sys.modules.get(name) for name in _STAND_IN_NAMES} == before


def test_constructor_stand_ins_are_restored_when_the_constructor_raises(hcu_init):
    runner, before = hcu_init
    seen = {}
    with pytest.raises(RuntimeError, match="constructor failed"):
        subject.around_init(_v1_constructor(seen, fail=RuntimeError("constructor failed")), SimpleNamespace(), runner)
    assert seen["modules"]["sgl_fa3"] is not before["sgl_fa3"]
    assert {name: sys.modules.get(name) for name in _STAND_IN_NAMES} == before


def test_initialized_backend_binds_the_hcu_kernels_and_keeps_the_host_dispatch(initialized_backend):
    import sglang.srt.layers.attention.flashattention_backend as official
    create, original, fallback = initialized_backend
    backend = create("Qwen3_5ForCausalLM")
    # SGLang v1.0.0: every kernel call goes through the FA build bound at construction
    assert tuple(backend._fa_kernels[3]) == (interface.flash_attn_varlen_func, interface.flash_attn_with_kvcache)
    assert backend._get_scheduler_metadata is None and backend._get_fa_runtime_policy is None
    # the host's flash_attn_* are methods that read that build; no instance attribute sits over them
    for name in ("flash_attn_varlen_func", "flash_attn_with_kvcache"):
        assert name not in vars(backend)
        assert getattr(backend, name).__func__ is official.FlashAttentionBackend.__dict__[name]
    assert "sgl_fa3" not in sys.modules


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e5m2])
def test_ragged_prefill_reaches_varlen_without_rectangular_query_view(monkeypatch, dtype):
    q = torch.randn(7, 12, 256, dtype=torch.bfloat16)
    cu_q = torch.tensor([0, 2, 7], dtype=torch.int32)
    k = torch.zeros(4, 2, 64, 256, dtype=dtype)
    v = torch.zeros_like(k)
    expected = torch.ones_like(q)
    native = ModuleType("flash_attn")
    native.flash_attn_varlen_func = mock.Mock(return_value=expected)
    native.flash_attn_with_kvcache = mock.Mock(side_effect=AssertionError("unexpected fallback"))
    native.vllm_flash_attn_with_kvcache = mock.Mock(side_effect=AssertionError("unexpected decode"))
    monkeypatch.setitem(sys.modules, "flash_attn", native)
    monkeypatch.setattr(interface, "_layout_enabled", lambda: True)
    out = torch.empty_like(q)
    result = interface.flash_attn_with_kvcache(q, k.view(4, 64, 2, 256), v.view(4, 64, 2, 256),
        cache_seqlens=torch.tensor([20, 30], dtype=torch.int32), page_table=torch.tensor([[0], [1]], dtype=torch.int32),
        cu_seqlens_q=cu_q, max_seqlen_q=5, max_seqlen_k=30, causal=True, out=out)
    assert result is out
    torch.testing.assert_close(out, expected)
    kwargs = native.flash_attn_varlen_func.call_args.kwargs
    assert kwargs["q"] is q and kwargs["cu_seqlens_q"] is cu_q
    assert kwargs["k"].shape == kwargs["v"].shape == (4, 2, 64, 256)
    assert kwargs["layout"] == "bhsd" and kwargs["max_seqlen_q"] == 5
    native.flash_attn_varlen_func.assert_called_once()


@pytest.mark.parametrize("query_len", [1, 4])
def test_uniform_decode_and_verify_keep_native_query_contract(monkeypatch, query_len):
    q = torch.randn(2 * query_len, 12, 256, dtype=torch.bfloat16)
    k = torch.zeros(4, 2, 64, 256, dtype=torch.float8_e5m2)
    native = ModuleType("flash_attn")
    native.flash_attn_varlen_func = mock.Mock(return_value=q)
    native.vllm_flash_attn_with_kvcache = mock.Mock(return_value=q)
    native.flash_attn_with_kvcache = mock.Mock(side_effect=AssertionError("unexpected fallback"))
    monkeypatch.setitem(sys.modules, "flash_attn", native)
    monkeypatch.setattr(interface, "_layout_enabled", lambda: True)
    interface.flash_attn_with_kvcache(q, k.view(4, 64, 2, 256), k.view(4, 64, 2, 256),
        cache_seqlens=torch.tensor([20, 30], dtype=torch.int32), page_table=torch.tensor([[0], [1]], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, query_len, 2 * query_len], dtype=torch.int32), max_seqlen_q=query_len, causal=True)
    if query_len == 1:
        # every call carrying cu_seqlens_q routes to the wheel varlen entry
        native.flash_attn_varlen_func.assert_called_once()
        assert native.flash_attn_varlen_func.call_args.kwargs["q"] is q
        native.vllm_flash_attn_with_kvcache.assert_not_called()
    else:
        native.flash_attn_varlen_func.assert_called_once()
        assert native.flash_attn_varlen_func.call_args.kwargs["q"] is q
        native.vllm_flash_attn_with_kvcache.assert_not_called()


@pytest.fixture
def initialized_backend(monkeypatch):
    import sglang.srt.layers.attention.flashattention_backend as official
    from sglang.srt.speculative import spec_utils
    from hcu_sglang.mem_cache import hcu_mha_pool
    from hcu_sglang.utils import detection

    monkeypatch.setattr(subject, "is_hcu", lambda: True)
    monkeypatch.setattr(detection, "get_gcn_arch", lambda: "gfx936:sramecc+")
    monkeypatch.setattr(hcu_mha_pool, "_layout_enabled", lambda: True)
    monkeypatch.setattr(official, "get_parallel", lambda: SimpleNamespace(attn_cp_size=1, attn_tp_size=1))
    monkeypatch.setattr(official, "get_spec", lambda: SimpleNamespace(
        speculative_eagle_topk=1, speculative_num_draft_tokens=4, speculative_algorithm="NEXTN"))
    monkeypatch.setattr(spec_utils, "get_spec", official.get_spec)
    monkeypatch.setattr(official, "get_exec", lambda: SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=False)))
    monkeypatch.setattr(official, "get_model", lambda: SimpleNamespace(is_embedding=False))
    monkeypatch.setattr(official, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(official, "get_kv_shard_pool", lambda pool: None)
    # SGLang v1.0.0 reads the schedule, memory and model records of the published context here
    monkeypatch.setattr(official, "get_schedule", lambda: SimpleNamespace(
        prefill_only_disable_kv_cache=False, chunked_prefill_size=-1))
    monkeypatch.setattr(official, "get_memory", lambda: SimpleNamespace(disable_radix_cache=False))
    monkeypatch.setattr(official, "_should_disable_scheduler_metadata_precompute", lambda: False)
    monkeypatch.setattr(FlashAttentionBackend, "_maybe_init_local_attn_builder", lambda *args: None)
    original = FlashAttentionBackend.prepare_paged_mha_query
    fallback = mock.Mock(wraps=original)

    def effective(*args, **kwargs):
        return fallback(*args, **kwargs)

    monkeypatch.setattr(FlashAttentionBackend, "prepare_paged_mha_query", effective)
    monkeypatch.setattr(FlashAttentionBackend, "__init__", FlashAttentionBackend.__init__)
    registered = []
    monkeypatch.setattr(HookRegistry, "register", lambda *args: registered.append(args))
    subject.register()
    for target, hook, kind in registered:
        if target.endswith((".__init__", ".prepare_paged_mha_query")):
            HookRegistry._apply_target(target, [(kind, hook, None)])

    def create(architecture, page_size=64, keyword=False):
        config = SimpleNamespace(
            is_encoder_decoder=False, context_len=1024, head_dim=256,
            attention_arch=official.AttentionArch.MHA,
            hf_config=SimpleNamespace(architectures=[architecture] if architecture else []),
            hf_text_config=SimpleNamespace(num_attention_heads=12),
            get_num_kv_heads=lambda size: 2)
        # SGLang v1.0.0: the context length is read from the request pool, the id spaces from the runner, and the
        # KV pool's layer router says whether a sliding-window pool is routed
        runner = SimpleNamespace(
            model_config=config, sliding_window_size=None, device="cpu",
            req_to_token_pool=SimpleNamespace(size=2, max_context_len=1024,
                req_to_token=torch.zeros(2, 1024, dtype=torch.int32)),
            token_to_kv_pool=SimpleNamespace(layer_router=SimpleNamespace(routes_to=lambda kind: False)),
            runner_ids=SimpleNamespace(is_translating=False),
            decode_num_tokens_per_req=lambda num_draft_tokens: num_draft_tokens,
            kv_cache_dtype=torch.float8_e5m2, kv_cache_dtype_str="fp8_e5m2", page_size=page_size,
            is_draft_worker=bool(architecture and architecture.endswith("MTP")))
        if keyword:
            return FlashAttentionBackend(model_runner=runner)
        return FlashAttentionBackend(runner)

    return create, original, fallback


@pytest.mark.parametrize("architecture", [
    "HYV3ForCausalLM",
    "Qwen3_5ForConditionalGeneration",
    "Qwen3_5ForCausalLM",
    "Qwen3_5ForCausalLMMTP",
    "Qwen3_5MoeForConditionalGeneration",
])
@pytest.mark.parametrize("is_prefill", [False, True])
@pytest.mark.parametrize("scale", [None, 1.0, 0.75])
def test_initialized_page64_query_contract(initialized_backend, architecture, is_prefill, scale):
    create, original, fallback = initialized_backend
    backend = create(architecture, keyword=is_prefill)
    assert backend._hcu_bf16_fp8_kv_query
    value = torch.tensor(scale) if scale is not None else None
    heads, kv_heads, dim = (8, 1, 128) if architecture == "HYV3ForCausalLM" else (12, 2, 256)
    layer = SimpleNamespace(head_dim=dim, k_scale=value, v_scale=value)
    q = torch.randn(6 if is_prefill else 2, heads, dim, dtype=torch.bfloat16)
    kwargs = dict(logical_batch_size=2, kv_head_num=kv_heads, is_prefill=is_prefill, ver=3)
    assert original(backend, q, None, None, layer, **kwargs)[0].dtype == torch.float8_e5m2
    if scale is not None:
        with pytest.raises(RuntimeError, match="requires unscaled KV cache"):
            backend.prepare_paged_mha_query(q, None, None, layer, **kwargs)
    else:
        result = backend.prepare_paged_mha_query(q, None, None, layer, **kwargs)
        assert result[0] is q
        assert result[1:3] == (None, None)
        torch.testing.assert_close(result[3], torch.ones(2, kv_heads))
        torch.testing.assert_close(result[4], torch.ones(2, kv_heads))
    fallback.assert_not_called()


@pytest.mark.parametrize("architecture,page_size", [
    ("Qwen4ExpForConditionalGeneration", 64),
    ("Qwen4ExpForCausalLMMTP", 64),
    ("Qwen3_5ForConditionalGeneration", 16),
    ("Qwen3_5ForConditionalGeneration", 128),
    ("Qwen3_5ForCausalLMMTP", 16),
    ("Qwen3_5MoeForConditionalGeneration", 16),
    ("UnknownForCausalLM", 64),
    (None, 64),
])
@pytest.mark.parametrize("is_prefill", [False, True])
@pytest.mark.parametrize("scale", [None, 1.0, 0.75])
def test_initialized_out_of_scope_query_matches_official(
        initialized_backend, architecture, page_size, is_prefill, scale):
    create, original, fallback = initialized_backend
    backend = create(architecture, page_size, keyword=is_prefill)
    k_scale = torch.tensor(scale) if scale is not None else None
    v_scale = torch.tensor(scale * 2 if scale != 1.0 else scale) if scale is not None else None
    layer = SimpleNamespace(head_dim=256, k_scale=k_scale, v_scale=v_scale)
    q = torch.randn(6 if is_prefill else 2, 12, 256, dtype=torch.bfloat16)
    kwargs = dict(logical_batch_size=2, kv_head_num=2, is_prefill=is_prefill, ver=3)
    expected = original(backend, q, None, None, layer, **kwargs)
    actual = backend.prepare_paged_mha_query(q, None, None, layer, **kwargs)
    fallback.assert_called_once_with(backend, q, None, None, layer, **kwargs)
    assert not backend._hcu_bf16_fp8_kv_query
    assert actual[0].dtype == expected[0].dtype == torch.float8_e5m2
    assert actual[1:3] == expected[1:3] == (None, None)
    torch.testing.assert_close(actual[0].float(), expected[0].float(), rtol=0, atol=0)
    for got, want in zip(actual[3:], expected[3:]):
        if want is None:
            # the plugin fills the descale the official path leaves unset
            torch.testing.assert_close(got, torch.ones(2, 2), rtol=0, atol=0)
        else:
            assert got.shape == want.shape == (2, 2)
            assert got.untyped_storage().data_ptr() == want.untyped_storage().data_ptr()
            torch.testing.assert_close(got, want, rtol=0, atol=0)
