from types import SimpleNamespace as S
from unittest.mock import Mock, patch

import pytest
import torch

from hcu_sglang.hisparse import config as C, integration as I
from sglang.srt.model_executor.cuda_graph_config import Backend


def args(**changes):
    cfg = S(
        enable_hisparse=True, disable_radix_cache=True,
        disaggregation_mode="decode", disaggregation_transfer_backend="mooncake",
        pp_size=1, attn_cp_size=1, dcp_size=1, enable_prefill_cp=False,
        enable_encoder_swa_bounded_replay=False, enable_mixed_chunk=False,
        cuda_graph_config=S(decode=S(backend=Backend.FULL), prefill=S(backend=Backend.DISABLED)),
        enable_hierarchical_cache=False, enable_unified_cache_external_linker=False,
        disaggregation_decode_enable_radix_cache=False, kv_cache_dtype="fp8_e4m3",
        dsv4_attn_backend="flashmla", hisparse_config='{"host_to_device_ratio": 2}',
        page_size=256, speculative_algorithm="DSPARK", speculative_num_draft_tokens=5,
        speculative_adaptive=False,
    )
    vars(cfg).update(changes)
    return cfg


@pytest.fixture
def validation():
    from sglang.kernels.ops.attention.dsv4.unified_kv_kernels import env_gate
    from sglang.srt.speculative import ragged_verify

    model = S(hf_config=S(model_type="deepseek_v41", index_topk=512), compress_ratios=[0, 1, 2])
    with (
        patch.object(C, "resolving_view", side_effect=lambda cfg: cfg),
        patch.object(C, "model_config_of", return_value=model),
        patch.object(C, "is_hcu", return_value=True),
        patch.object(env_gate, "is_unified_kv_triton", return_value=False),
        patch.object(ragged_verify, "read_ragged_verify_mode", return_value=ragged_verify.RaggedVerifyMode.STATIC),
    ):
        yield model


@pytest.mark.parametrize("graph", [Backend.FULL, Backend.DISABLED])
@pytest.mark.parametrize("algorithm", [None, "DSPARK"])
def test_supported_modes(validation, graph, algorithm):
    cfg = args(speculative_algorithm=algorithm)
    cfg.cuda_graph_config.decode.backend = graph
    C.validate(cfg)


@pytest.mark.parametrize("name,value", [
    ("disable_radix_cache", False), ("disaggregation_mode", "null"),
    ("disaggregation_mode", "prefill"), ("disaggregation_transfer_backend", "nixl"),
    ("pp_size", 2), ("attn_cp_size", 8), ("dcp_size", 2),
    ("enable_prefill_cp", True), ("enable_encoder_swa_bounded_replay", True),
    ("enable_mixed_chunk", True), ("enable_hierarchical_cache", True),
    ("enable_unified_cache_external_linker", True), ("disaggregation_decode_enable_radix_cache", True),
    ("kv_cache_dtype", "bfloat16"), ("dsv4_attn_backend", "trtllm"),
    ("speculative_algorithm", "EAGLE"), ("speculative_adaptive", True),
    ("speculative_num_draft_tokens", 1), ("speculative_num_draft_tokens", 17),
    ("hisparse_config", '{"host_to_device_ratio": 0.5}'),
    ("hisparse_config", '{"host_to_device_ratio": true}'),
    ("hisparse_config", '{"device_buffer_size": 4097}'),
    ("hisparse_config", '[]'),
])
def test_invalid_modes_fail_before_allocation(validation, name, value):
    with pytest.raises(ValueError):
        C.validate(args(**{name: value}))

def test_rejects_oversized_host_to_device_ratio(validation):
    cfg = args(hisparse_config='{"host_to_device_ratio":' + str(10**309) + "}")
    with pytest.raises(ValueError, match="host_to_device_ratio"):
        C.validate(cfg)

def test_registered_validation_is_reached(validation):
    from sglang.srt.arg_groups import hisparse_hook
    from sglang.srt.plugins.hook_registry import HookRegistry

    target = "sglang.srt.arg_groups.hisparse_hook.validate_hisparse"
    assert any(item[1] is C.around_validate for item in HookRegistry._hooks[target])
    with pytest.raises(ValueError, match="requires PD decode"):
        hisparse_hook.validate_hisparse(args(disaggregation_mode="null"))
    hisparse_hook.validate_hisparse(args())


def test_validation_preserves_disabled_and_other_model_baseline(validation):
    previous = Mock(return_value=object())
    cfg = args(enable_hisparse=False)
    assert C.around_validate(previous, cfg) is previous.return_value
    validation.hf_config.model_type = "deepseek_v4"
    assert C.around_validate(previous, args()) is previous.return_value
    assert previous.call_count == 2


def test_disabled_allocator_hook_does_not_inspect_model_specific_fields():
    previous = Mock(return_value="baseline")
    seed = object()
    with patch.object(I, "get_memory", return_value=S(enable_hisparse=False)):
        assert I.around_build_allocator(previous, seed, token_to_kv_pool=object()) == "baseline"
    previous.assert_called_once_with(seed, token_to_kv_pool=previous.call_args.kwargs["token_to_kv_pool"])


def test_disabled_forward_hook_keeps_baseline_contract():
    previous = Mock(return_value="baseline")
    runner, batch = S(hisparse_coordinator=None), object()
    assert I.around_forward_raw(previous, runner, batch) == "baseline"
    previous.assert_called_once_with(runner, batch)


def test_eager_padding_keeps_real_request_count():
    coordinator = S(is_dsv41=True, num_real_reqs=torch.zeros(1, dtype=torch.int32))
    runner, batch = S(hisparse_coordinator=coordinator), S(batch_size=2)
    def previous(runner, batch):
        batch.batch_size = 8
        coordinator.num_real_reqs.fill_(8)
        return "baseline"
    assert I.around_prepare_eager(previous, runner, batch) == "baseline"
    assert coordinator.num_real_reqs.item() == 2


def test_graph_capture_masks_unadmitted_requests():
    coordinator = S(is_dsv41=True, num_real_reqs=torch.tensor([8], dtype=torch.int32))
    runner = S(model_runner=S(hisparse_coordinator=coordinator))
    marker = object()
    previous = Mock(return_value=marker)
    assert I.around_capture_prepare(previous, runner, 8) is marker
    assert coordinator.num_real_reqs.item() == 0
    previous.assert_called_once_with(runner, 8)


@pytest.mark.parametrize("real_bs", [0, 2])
def test_verify_and_idle_bind_coordinator(real_bs):
    coordinator = S(is_dsv41=True, num_real_reqs=torch.tensor([99]), wait_for_pending_backup=Mock())
    runner = S(hisparse_coordinator=coordinator)
    mode = S(is_decode=lambda: False, is_target_verify=lambda: real_bs > 0, is_idle=lambda: real_bs == 0)
    batch = S(forward_mode=mode, batch_size=real_bs)
    previous = Mock(return_value="baseline")
    assert I.around_forward_raw(previous, runner, batch, None) == "baseline"
    assert batch.hisparse_coordinator is coordinator
    assert coordinator.num_real_reqs.item() == real_bs
    coordinator.wait_for_pending_backup.assert_called_once()


def test_draft_does_not_construct_hisparse_coordinator():
    runner = S(is_draft_worker=True, enable_hisparse=True, spec_algorithm=S(is_dspark=lambda: True), model_config=S(hf_config=S(model_type="deepseek_v41")))
    previous = Mock(side_effect=AssertionError("must not allocate target buffers"))
    with patch.object(I, "get_memory", return_value=S(enable_hisparse=True)):
        I.around_init_coordinator(previous, runner)
    assert runner.enable_hisparse is False
    assert runner.hisparse_coordinator is None


def test_target_coordinator_uses_attention_group():
    from sglang.srt.layers import dp_attention
    from sglang.srt.mem_cache import sparsity
    from hcu_sglang.hisparse import coordinator

    runner = S(
        model_config=S(hf_config=S(model_type="deepseek_v41"), hf_text_config=S(index_topk=512)),
        is_draft_worker=False, spec_algorithm=S(is_dspark=lambda: True),
        req_to_token_pool=object(), token_to_kv_pool_allocator=object(), device="cuda",
    )
    group = S(cpu_group=object())
    cfg = S(device_buffer_size=4096, host_to_device_ratio=2, swap_in_block_size=960)
    with (
        patch.object(I, "get_memory", return_value=S(enable_hisparse=True)),
        patch.object(I, "get_spec", return_value=S(speculative_num_draft_tokens=6)),
        patch.object(dp_attention, "get_dp_tp_group", return_value=group),
        patch.object(sparsity, "parse_hisparse_config", return_value=cfg),
        patch.object(coordinator, "DeepSeekV41HiSparseCoordinator") as factory,
    ):
        I.around_init_coordinator(Mock(side_effect=AssertionError), runner)
    assert runner.hisparse_coordinator is factory.return_value
    assert factory.call_args.kwargs["tp_group"] is group.cpu_group
    assert factory.call_args.kwargs["num_draft_tokens"] == 6


def test_other_model_retains_allocator_and_draft_coordinator():
    runner = S(model_config=S(hf_config=S(model_type="deepseek_v4")))
    previous = Mock(return_value="baseline")
    with patch.object(I, "get_memory", return_value=S(enable_hisparse=True)):
        assert I.around_build_allocator(previous, runner) == "baseline"
        assert I.around_init_coordinator(previous, runner) == "baseline"
    assert previous.call_count == 2


def test_release_restores_original_hot_ownership_after_scratch_rotation():
    from hcu_sglang.hisparse.pool_coordinator import V41PoolCoordinator, HiSparseCoordinator

    child = object.__new__(V41PoolCoordinator)
    child.decode_producer_stream = None
    child.wait_for_pending_backup = Mock()
    child.req_device_buffer_size = torch.tensor([4])
    child.req_to_device_buffer = torch.tensor([[10, 11, 12, 13]])
    child.req_device_buffer_token_locs = torch.tensor([[[20, 21, 12, 13]], [[10, 11, 22, 23]]])
    req = S(kv=S(req_pool_idx=0))
    with patch.object(HiSparseCoordinator, "request_finished", autospec=True) as previous:
        child.request_finished(req)
    assert child.req_device_buffer_token_locs.tolist() == [[[10, 11, 12, 13]], [[10, 11, 12, 13]]]
    previous.assert_called_once_with(child, req)


def test_candidate_table_keeps_logical_indices():
    from hcu_sglang.models.deepseek.current_v4.hcu_backend import candidate_indexer_lightop as B

    indexer = object.__new__(B.LightopCandidateIndexer)
    indexer.topk_blocks, indexer.block_size = 3, 8
    metadata = S(page_table=torch.tensor([[5, 1]], dtype=torch.int32), compressed_page_size=32)
    calls = []
    def candidate(logits, lens, pages, *args):
        calls.append(pages)
        return torch.tensor([[1, 4, -1]], dtype=torch.int32), torch.tensor([16], dtype=torch.int32)
    with patch.object(B.lightop_indexer, "candidate_block_table", side_effect=candidate), patch.object(B.lightop_indexer, "schedule_rows_supported", return_value=False):
        table = indexer._block_table(torch.zeros(1, 64), torch.tensor([64]), metadata, need_raw_indices=True)
    assert calls[0].tolist() == [[0, 1]]
    assert table.logical_blocks.tolist() == [[1, 4, -1]]
    assert table.phys_blocks.tolist() == [[21, 4, -1]]


def test_candidate_consumer_restores_logical_topk():
    from hcu_sglang.models.deepseek.current_v4.hcu_backend import candidate_indexer_lightop as B

    indexer = object.__new__(B.LightopCandidateIndexer)
    indexer.topk_blocks, indexer.block_size = 3, 8
    table = B.LightopBlockTable(
        phys_blocks=torch.tensor([[21, 4, -1]], dtype=torch.int32),
        valid_lens=torch.tensor([16]), schedule=None,
        logical_blocks=torch.tensor([[1, 4, -1]], dtype=torch.int32),
    )
    output, raw = torch.empty(1, 3, dtype=torch.int32), torch.empty(1, 3, dtype=torch.int32)
    inputs = S(q_fp4=None, q_sf=None, k_cache=None, weights=None)
    def topk(logits, lens, pages, output, page_size, raw):
        raw.copy_(torch.tensor([[0, 9, -1]], dtype=torch.int32))
    with patch.object(B.lightop_indexer, "paged_mqa_logits_fp4", return_value=torch.zeros(1, 24)), patch.object(B, "topk_transform_paged", side_effect=topk):
        indexer.select_decode(table, inputs, output, raw)
    assert raw.tolist() == [[8, 33, -1]]


def test_deepep_prepares_target_and_draft_union_before_first_forward():
    from hcu_sglang.layers.moe import deepep_current as D

    group = S(size=lambda: 8)
    models = []
    for experts, tokens, topk in ((384, 256, 8), (64, 128, 4)):
        dispatcher = object.__new__(D.DeepEPDispatcher)
        dispatcher.deepep_mode = D.DeepEPMode.LOW_LATENCY
        dispatcher._low_latency_dispatcher = S(
            deepep_mode=D.DeepEPMode.LOW_LATENCY, group=group, hidden_size=5120,
            num_experts=experts, num_max_dispatch_tokens_per_rank=tokens,
            router_topk=topk, params_bytes=2,
        )
        model = S(modules=lambda d=dispatcher: [S(dispatcher=d)])
        models.append(model)
    state = S(buffer=None)
    with patch.object(D, "_is_hcu", True), patch.object(D.DeepEPBuffer, "_state", return_value=state), patch.object(D.DeepEPBuffer, "get_deepep_buffer", return_value="buffer") as allocate:
        assert D.DeepEPBuffer.prepare_for_models(*models) == "buffer"
    assert allocate.call_args.kwargs == dict(
        group=group, hidden_size=5120, param_bytes=2,
        deepep_mode=D.DeepEPMode.LOW_LATENCY,
        num_max_dispatch_tokens_per_rank=256, num_experts=384, num_topk=8,
    )


def test_deepep_preparation_is_noop_without_deepep_dispatchers():
    from hcu_sglang.layers.moe import deepep_current as D

    with patch.object(D, "_is_hcu", True), patch.object(D.DeepEPBuffer, "get_deepep_buffer") as allocate:
        assert D.DeepEPBuffer.prepare_for_models(S(modules=lambda: [S()])) is None
    allocate.assert_not_called()
