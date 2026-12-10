# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import ast
from contextlib import nullcontext
from dataclasses import dataclass
from enum import Enum, auto
import importlib.util
from itertools import accumulate
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from hcu_sglang.layers.attention.current_dsa.forward_batch_utils import (
    effective_forward_mode,
    get_flashmla_kv_valid_rows,
)


PLUGIN = Path(__file__).resolve().parents[1] / "hcu_sglang"
SOURCE = PLUGIN / "layers/attention/current_dsa/backend.py"
WIDTH = 2051
PADDED_WIDTH = 2112


class ForwardMode(Enum):
    EXTEND = auto()
    DECODE = auto()

    def is_extend(self):
        return self is self.EXTEND

    is_extend_without_speculative = is_extend
    is_context_parallel_extend = is_extend

    def is_decode_or_idle(self):
        return self is self.DECODE

    def is_target_verify(self):
        return False

    def is_draft_extend_v2(self):
        return False


class TopkTransformMethod(Enum):
    RAGGED = auto()
    PAGED = auto()


class HostBackend:
    _resolve_kpool_tail_backend = Mock(return_value="fa3")
    _check_kpool_tail_backend = Mock(
        side_effect=NotImplementedError("host KPool tail guard")
    )


def cpu_backend(**dependencies):
    tree = ast.parse(SOURCE.read_text())
    owner = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DeepseekSparseAttnBackend"
    )
    methods = {
        "init_forward_metadata",
        "set_dsa_prefill_impl",
        "get_topk_transform_method",
        "forward_extend",
        "_get_fused_topk_page_table",
        "_translate_main_kv_loc_to_compact",
        "_pad_topk_indices",
        "_resolve_kpool_tail_backend",
        "_check_kpool_tail_backend",
        "_pad_hcu_kpool_indices",
        "_forward_flashmla_sparse",
        "_gather_hcu_kpool_kv",
        "_forward_flashmla_kv",
        "prepare_mtp_seed_indices",
    }
    owner.bases = [ast.Name(id="HostBackend", ctx=ast.Load())]
    owner.body = [node for node in owner.body if getattr(node, "name", "") in methods]
    metadata = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "DSAMetadata"
    )
    future = ast.parse("from __future__ import annotations").body
    scope = {**globals(), **dependencies}
    exec(
        compile(
            ast.fix_missing_locations(
                ast.Module(body=[*future, metadata, owner], type_ignores=[])
            ),
            str(SOURCE),
            "exec",
        ),
        scope,
    )
    return scope[owner.name]()


def cu_seqlens(lengths):
    return torch.nn.functional.pad(lengths.cumsum(0, dtype=torch.int32), (1, 0))


def load_function(path, name, *, owner=None, **dependencies):
    source = PLUGIN / path
    nodes = ast.parse(source.read_text()).body
    if owner is not None:
        nodes = next(node.body for node in nodes if getattr(node, "name", "") == owner)
    method = next(node for node in nodes if getattr(node, "name", "") == name)
    future = ast.parse("from __future__ import annotations").body
    scope = {**globals(), **dependencies}
    exec(
        compile(
            ast.Module(body=[*future, method], type_ignores=[]), str(source), "exec"
        ),
        scope,
    )
    return scope[name]


def host_eager_runner_source():
    if source := os.getenv("SGLANG_SOURCE_ROOT"):
        package = Path(source).resolve() / "sglang"
    elif (spec := importlib.util.find_spec("sglang")) is not None and spec.origin:
        package = Path(spec.origin).resolve().parent
    else:
        return None
    runner_source = package / "srt/model_executor/runner/eager_runner.py"
    return runner_source if source or runner_source.is_file() else None


def cp_shard(request_lengths, rank=4, size=8):
    rows = torch.arange(sum(request_lengths))[rank::size]
    starts = list(accumulate(request_lengths, initial=0))
    counts = [
        ((rows >= start) & (rows < end)).sum().item()
        for start, end in zip(starts, starts[1:])
    ]
    requests = [i for i, count in enumerate(counts) if count]
    counts = [counts[i] for i in requests]
    return counts, torch.tensor(counts), requests, torch.tensor(requests)


class FlashFP8KPoolPrefillTests(unittest.TestCase):
    def setUp(self):
        for method in (
            HostBackend._resolve_kpool_tail_backend,
            HostBackend._check_kpool_tail_backend,
        ):
            method.reset_mock()
        self.addCleanup(HostBackend._resolve_kpool_tail_backend.reset_mock)
        self.addCleanup(HostBackend._check_kpool_tail_backend.reset_mock)
        self.packed = torch.empty((1, 1, 528), dtype=torch.float8_e4m3fn)
        self.sparse = Mock(side_effect=lambda **kw: (kw["q"], None, None))
        self.decode = Mock(side_effect=lambda **kw: (kw["q"], None))
        self.raw_sparse = Mock(side_effect=AssertionError("unexpected raw sparse call"))
        raw_module = SimpleNamespace(
            flash_mla_interface=SimpleNamespace(
                flash_mla_cuda=SimpleNamespace(sparse_prefill_fwd=self.raw_sparse)
            )
        )
        modules = patch.dict(sys.modules, {"flash_mla": raw_module})
        modules.start()
        self.addCleanup(modules.stop)
        self.dequantize = Mock(
            side_effect=lambda packed, slots: (slots % 128)
            .to(torch.bfloat16)
            .view(-1, 1, 1)
            .expand(-1, 1, 512)
        )
        self.backend = cpu_backend(
            _is_hcu=True,
            _is_xpu=False,
            is_cuda=lambda: False,
            dsa_use_prefill_cp=lambda batch: batch.cp_size == 8,
            can_dsa_prefill_cp_round_robin_split=lambda batch: batch.cp_size == 8,
            is_cp_active=lambda batch: True,
            get_cp_strategy=lambda: SimpleNamespace(
                shard_local_tokens=lambda x: x[4::8],
                shard_per_request=lambda lengths, lens: cp_shard(lengths),
            ),
            _KPoolForwardInputs=SimpleNamespace,
            compute_cu_seqlens=cu_seqlens,
            compute_dsa_seqlens=lambda **kw: kw["original_seq_lens"],
            pad_dsa_cache_seqlens=lambda batch, lens: lens,
            _cat=torch.cat,
            concat_mla_absorb_q_general=lambda nope, rope: torch.cat(
                (nope, rope), dim=-1
            ),
            dequantize_k_cache_paged=self.dequantize,
            get_flashmla_op=lambda name, *, is_hcu: {
                "flash_mla_sparse_fwd": self.sparse,
                "flash_mla_with_kvcache": self.decode,
            }[name],
            envs=SimpleNamespace(
                SGLANG_DSA_HCU_REUSE_SORTED_TOPK=Mock(**{"get.return_value": True}),
                SGLANG_DSA_FUSE_TOPK=Mock(**{"get.return_value": True}),
            ),
        )
        self.backend.__dict__.update(
            _hcu_kpool_sparse_prefill=True,
            _hcu_kpool_decode_gather=None,
            _hcu_kpool_index_width=WIDTH,
            _is_in_breakable_cuda_graph=lambda: False,
            _is_in_tc_piecewise_cuda_graph=lambda: False,
            _is_blackwell=lambda: False,
            _get_device_sm=lambda: 90,
            _clear_physical_kv_compact_plan=Mock(),
            _physical_kv_compact_model=False,
            _is_empty_kpool_verify=lambda batch: False,
            _cal_indexer_k_start_end=lambda batch, indices: (None, None),
            get_device_int32_arange=lambda rows: torch.arange(rows, dtype=torch.int32),
            _transform_table_1_to_real=lambda table: table[:, ::64],
            _init_kpool_metadata=lambda metadata, *a, **kw: metadata,
            _build_topk_v2_plan=lambda seq_lens: None,
            _maybe_compact_physical_kv=Mock(return_value=None),
            _compute_flashmla_metadata=Mock(),
            _forward_fa3=Mock(side_effect=AssertionError("unexpected FA3 dispatch")),
            _flashmla_kv_target_q_heads_for_mode=lambda mode: 1,
            _flashmla_kv_target_q_heads_for_runtime=lambda heads: heads,
            _hcu_flashmla_decode_h16_enabled=False,
            supports_mha_one_shot=False,
            enable_auto_select_prefill_impl=True,
            dsa_prefill_impl="flashmla_auto",
            dsa_decode_impl="flashmla_kv",
            dsa_kv_cache_store_fp8=True,
            dsa_index_topk=2048,
            dsa_index_kpool=4,
            dsa_topk_backend=SimpleNamespace(is_sgl_kernel=lambda: True),
            physical_page_size=64,
            device_sm_major=9,
            hisparse_coordinator=None,
            token_to_kv_pool=SimpleNamespace(
                size=65536, page_size=256, get_key_buffer=lambda layer_id: self.packed
            ),
        )
        self.layer = SimpleNamespace(
            layer_id=8,
            tp_q_head_num=64,
            head_dim=512,
            v_head_dim=512,
            scaling=0.125,
            is_cross_attention=False,
            reuse_topk_indices=True,
        )

    def batch(self, prefixes, *, cp_size=8, lengths=(9, 1, 6)):
        seq_lens = torch.tensor(
            [p + n for p, n in zip(prefixes, lengths)], dtype=torch.int32
        )
        page_table = torch.arange(seq_lens.max(), dtype=torch.int32)[None, :] + (
            torch.arange(len(lengths), dtype=torch.int32)[:, None] * 20000
        )
        self.backend.req_to_token_pool = SimpleNamespace(req_to_token=page_table)
        return SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            cp_size=cp_size,
            batch_size=len(lengths),
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens,
            seq_lens_sum=seq_lens.sum().item(),
            extend_prefix_lens_cpu=prefixes,
            extend_seq_lens=torch.tensor(lengths, dtype=torch.int32),
            extend_seq_lens_cpu=lengths,
            extend_num_tokens=sum(lengths),
            req_pool_indices=torch.arange(len(lengths)),
        )

    def assert_sparse_call(self, *, prefixes, use_fused_topk):
        backend = self.backend
        backend.use_fused_topk = use_fused_topk
        batch = self.batch(prefixes)
        backend.init_forward_metadata(batch)
        self.assertEqual(backend.dsa_prefill_impl, "flashmla_sparse")
        self.assertEqual(
            backend.get_topk_transform_method(batch.forward_mode),
            TopkTransformMethod.RAGGED,
        )
        self.assertFalse(backend.use_mha)
        self.assertEqual(backend.forward_metadata.dsa_extend_seq_lens_list, [1, 1])
        self.assertEqual(backend.forward_metadata.topk_indices_offset.tolist(), [0, 9])
        backend._compute_flashmla_metadata.assert_not_called()

        prefix = prefixes[-1]
        topk = torch.full((2, WIDTH), -1, dtype=torch.int32)
        topk[0, :5] = torch.arange(5)
        tail_start = min(prefix, 2048)
        tail = slice(tail_start, tail_start + 3)
        topk[1, :tail_start] = torch.arange(prefix - tail_start, prefix)
        topk[1, tail] = torch.arange(prefix, prefix + 3)
        expected = topk.clone()
        expected[1, expected[1] >= 0] += 9
        q_rows = 2 if use_fused_topk else 3
        q = torch.zeros((q_rows, self.layer.tp_q_head_num, 512), dtype=torch.bfloat16)
        fresh_k = (
            torch.arange(batch.extend_num_tokens, dtype=torch.bfloat16)
            .view(-1, 1, 1)
            .expand(-1, 1, 512)
        )
        if use_fused_topk:
            topk = expected
        result = backend.forward_extend(
            q,
            fresh_k,
            fresh_k,
            self.layer,
            batch,
            save_kv_cache=False,
            k_rope=fresh_k[:, :, :0],
            topk_indices=topk,
        )

        self.sparse.assert_called_once()
        args = self.sparse.call_args.kwargs
        self.assertEqual(args["q"].shape, q.shape)
        padded_width = PADDED_WIDTH if self.layer.tp_q_head_num == 64 else 2176
        self.assertEqual(args["indices"].shape, (q_rows, 1, padded_width))
        self.assertTrue(torch.equal(args["indices"][:2, 0, :WIDTH], expected))
        self.assertTrue(torch.all(args["indices"][:, :, WIDTH:] == -1))
        if q_rows > 2:
            self.assertTrue(torch.all(args["indices"][2] == -1))
        self.assertEqual(args["kv"].dtype, torch.bfloat16)
        self.assertIsNone(args["topk_length"])
        self.assertTrue(torch.equal(result, q))
        self.raw_sparse.assert_not_called()
        HostBackend._resolve_kpool_tail_backend.assert_not_called()
        HostBackend._check_kpool_tail_backend.assert_not_called()

        live_tail = args["indices"][1, 0, tail].long()
        if prefix:
            self.dequantize.assert_called_once()
            cache, slots = self.dequantize.call_args.args
            self.assertIs(cache, self.packed)
            self.assertIs(slots, backend.forward_metadata.page_table_1_flattened)
            self.assertEqual(slots.numel(), 9 + prefix + 6)
            self.assertEqual(
                slots[live_tail].tolist(), list(range(40000 + prefix, 40003 + prefix))
            )
            self.assertEqual(
                args["kv"][live_tail, 0, 0].tolist(),
                [(40000 + prefix + i) % 128 for i in range(3)],
            )
            self.assertIsNone(backend.forward_metadata.ragged_fresh_kv_rows)
        else:
            self.dequantize.assert_not_called()
            self.assertIsNone(backend.forward_metadata.page_table_1_flattened)
            self.assertEqual(args["kv"][live_tail, 0, 0].tolist(), [10, 11, 12])
            self.assertEqual(
                backend.forward_metadata.ragged_fresh_kv_rows.tolist(),
                [*range(9), *range(10, 16)],
            )
        if use_fused_topk:
            seed = backend.prepare_mtp_seed_indices(topk, batch.forward_mode)
            self.assertEqual(
                seed[1, tail].tolist(), list(range(40000 + prefix, 40003 + prefix))
            )

    def test_cold_cp8_unfused_uses_fresh_k_in_local_request_order(self):
        self.assert_sparse_call(prefixes=(0, 0, 0), use_fused_topk=False)

    def test_cold_cp8_fused_uses_same_ragged_domain_for_seed(self):
        self.assert_sparse_call(prefixes=(0, 0, 0), use_fused_topk=True)

    def test_high_reuse_cp8_fused_dequantizes_flattened_slots(self):
        self.assert_sparse_call(prefixes=(0, 0, 8192), use_fused_topk=True)

    def test_high_reuse_cp8_unfused_adds_request_offsets(self):
        self.assert_sparse_call(prefixes=(0, 0, 8192), use_fused_topk=False)

    def test_sparse_prefill_with_sharded_heads_aligns_to_two_blocks(self):
        self.layer.tp_q_head_num = 32
        self.assert_sparse_call(prefixes=(0, 0, 0), use_fused_topk=True)

    def assert_short_prefill_rows(
        self, *, tokens, min_tokens, cp_v2, expected_cp, eager_source=None
    ):
        backend = self.backend
        backend.use_fused_topk = False
        batch = self.batch((0,), lengths=(tokens,))
        batch.input_ids = torch.arange(tokens)
        batch.positions = torch.arange(tokens)
        batch.needs_forward_metadata_init = lambda: True
        strategy = SimpleNamespace(cp_size=8)
        strategy.can_apply = load_function(
            "models/deepseek/current_v4/hcu_backend/interleave.py",
            "can_apply",
            owner="InterleaveCPStrategy",
        ).__get__(strategy)
        enable_cp_v2 = load_function("cp_token_counts.py", "enable_cp_v2")
        is_cp_active = load_function(
            "cp_runtime.py",
            "is_cp_active",
            C=SimpleNamespace(get_cp_strategy=lambda: strategy),
            enable_cp_v2=enable_cp_v2,
        )
        runtime = SimpleNamespace(
            enable_cp_v2=enable_cp_v2,
            is_cp_active=is_cp_active,
            is_cp_v2_active=is_cp_active,
        )
        env = SimpleNamespace(
            SGLANG_ENABLE_CP_V2=SimpleNamespace(
                get=lambda: os.environ["SGLANG_ENABLE_CP_V2"] == "1"
            ),
            SGLANG_PREFILL_CP_MIN_TOKENS_PER_SEQUENCE=SimpleNamespace(
                get=lambda: min_tokens
            ),
        )
        with (
            patch.dict(os.environ, {"SGLANG_ENABLE_CP_V2": str(int(cp_v2))}),
            patch.dict(
                sys.modules,
                {
                    "sglang.srt.environ": SimpleNamespace(envs=env),
                    "sglang.srt.utils": SimpleNamespace(
                        is_musa=lambda: False, is_npu=lambda: False
                    ),
                    "sglang.srt.layers.cp.utils": runtime,
                    "sglang.srt.layers.cp.padding": SimpleNamespace(
                        get_cp_padding_align_size=lambda: 8
                    ),
                    "hcu_sglang.cp_token_counts": runtime,
                    "hcu_sglang.utils.detection": SimpleNamespace(is_hcu=lambda: True),
                },
            ),
        ):
            self.assertEqual(is_cp_active(batch), expected_cp and cp_v2)
            for rank in range(8):
                with self.subTest(rank=rank, tokens=tokens, cp_v2=cp_v2):
                    local = lambda x: x[rank::8]
                    request_rows = lambda lengths, lens: cp_shard(lengths, rank)
                    strategy.shard_local_tokens = Mock(side_effect=local)
                    strategy.shard_per_request = request_rows
                    legacy_shard = Mock(side_effect=local)
                    parallel = SimpleNamespace(
                        attn_cp_size=8, attn_cp_rank=rank, attn_dcp_size=1
                    )
                    architecture = (
                        "Glm5NextForConditionalGeneration"
                        if eager_source is not None
                        else "DeepseekV4ForCausalLM"
                    )
                    scope = {
                        "is_dsa_prefill_cp_round_robin_split": lambda: True,
                        "get_parallel": lambda: parallel,
                        "is_hcu": lambda: True,
                        "process_model_config": lambda: SimpleNamespace(
                            hf_config=SimpleNamespace(architectures=[architecture])
                        ),
                    }
                    helper = load_function(
                        "layers/attention/current_dsa/cp_helpers.py",
                        "can_dsa_prefill_cp_round_robin_split",
                        **scope,
                    )
                    padding_gate = load_function(
                        "dsa_utils.py", "can_dsa_prefill_cp_round_robin_split"
                    )
                    pad_lengths = lambda fb, lengths: lengths
                    with patch.dict(
                        sys.modules,
                        {
                            "hcu_sglang.layers.attention.current_dsa.cp_helpers": SimpleNamespace(
                                can_dsa_prefill_cp_round_robin_split=helper
                            )
                        },
                    ):
                        physical_rows = None
                        if eager_source is not None:
                            batch.global_num_tokens_cpu = [tokens]
                            batch.dp_padding_mode = SimpleNamespace(
                                is_max_len=lambda: True
                            )
                            utils = SimpleNamespace(
                                get_parallel=lambda: parallel,
                                ceil_div=lambda a, b: (a + b - 1) // b,
                                torch=torch,
                            )
                            cal_padded_tokens = load_function(
                                "dsa_utils.py",
                                "cal_padded_tokens",
                                U=utils,
                                ceil_align=lambda n, p: ((n + p - 1) // p) * p,
                                can_dsa_prefill_cp_round_robin_split=padding_gate,
                            )
                            physical_rows = cal_padded_tokens(batch)
                            pad_lengths = load_function(
                                "dsa_utils.py",
                                "pad_dsa_cache_seqlens",
                                U=utils,
                                can_dsa_prefill_cp_round_robin_split=helper,
                                cal_padded_tokens=cal_padded_tokens,
                            )
                        else:
                            self.assertEqual(padding_gate(batch), expected_cp)
                    with patch.dict(
                        backend.init_forward_metadata.__func__.__globals__,
                        {
                            "can_dsa_prefill_cp_round_robin_split": helper,
                            "is_cp_active": is_cp_active,
                            "get_cp_strategy": lambda: strategy,
                            "dsa_cp_round_robin_split_data": legacy_shard,
                            "dsa_cp_round_robin_split_q_seqs": request_rows,
                            "pad_dsa_cache_seqlens": pad_lengths,
                        },
                    ):
                        if eager_source is None:
                            backend.init_forward_metadata(batch)
                        else:
                            backend.prepare_prefill_shared_read_snapshot = Mock()
                            ordinary_forward = Mock(
                                side_effect=lambda ids, pos, fb: ids
                            )
                            runner = SimpleNamespace(
                                enable_pdmux=False,
                                load_batch=lambda fb, proxies: fb,
                                model_runner=SimpleNamespace(
                                    _extend_forward_kwargs=lambda fb, proxies: {},
                                    attn_backend=backend,
                                    model=SimpleNamespace(forward=ordinary_forward),
                                    device="cpu",
                                    device_timer=None,
                                ),
                            )
                            execute_extend = load_function(
                                eager_source,
                                "_execute_extend",
                                owner="EagerRunner",
                                is_cp_active=is_cp_active,
                                get_parallel=lambda: parallel,
                                device_timer_ctx=lambda *args: nullcontext(),
                                maybe_publish_prefill_shared_read_done=lambda *args: None,
                            )
                            with patch.dict(
                                sys.modules,
                                {
                                    "hcu_sglang.layers.attention.current_dsa.cp_helpers": SimpleNamespace(
                                        can_dsa_prefill_cp_round_robin_split=helper
                                    )
                                },
                            ):
                                runner_rows = execute_extend(runner, batch)
                            ordinary_forward.assert_called_once()
                    lengths = backend.forward_metadata.dsa_seqlens_expanded
                    master_rows = torch.arange(1, tokens + 1, dtype=torch.int32)
                    expected = local(master_rows) if expected_cp else master_rows
                    rows = (
                        expected.numel()
                        if eager_source is None
                        else runner_rows.shape[0]
                    )
                    q = torch.zeros((rows, 64, 512), dtype=torch.bfloat16)
                    fresh_k = torch.zeros((tokens, 1, 512), dtype=torch.bfloat16)
                    indices = torch.arange(WIDTH, dtype=torch.int32).expand(
                        lengths.numel(), -1
                    )
                    self.sparse.reset_mock()
                    backend.forward_extend(
                        q,
                        fresh_k,
                        fresh_k,
                        self.layer,
                        batch,
                        save_kv_cache=False,
                        k_rope=fresh_k[..., :0],
                        topk_indices=indices.masked_fill(
                            indices >= lengths[:, None], -1
                        ),
                    )
                    sent = self.sparse.call_args.kwargs["indices"][:, 0]
                    visible = (sent >= 0).sum(dim=-1).tolist()
                    self.assertEqual(visible, expected.tolist())
                    if eager_source is not None:
                        self.assertEqual(physical_rows, rows)
                        self.assertEqual(rows, tokens)
                        self.assertEqual(
                            backend.forward_metadata.dsa_cache_seqlens_int32.tolist(),
                            expected.tolist(),
                        )
                        if rank == 4:
                            print(
                                f"locked runner: rank=4 Q rows={rows}, padded lengths={physical_rows}"
                            )
                    if rank == 4:
                        print(f"rank=4 tokens={tokens} cp_v2={cp_v2} visible={visible}")
                    self.assertTrue(
                        torch.equal(
                            sent[:, :tokens],
                            torch.where(
                                torch.arange(tokens) < expected[:, None],
                                torch.arange(tokens),
                                -1,
                            ).to(torch.int32),
                        )
                    )
                    self.assertEqual(lengths.tolist(), expected.tolist())
                    self.assertEqual(
                        strategy.shard_local_tokens.called, expected_cp and cp_v2
                    )
                    self.assertEqual(legacy_shard.called, expected_cp and not cp_v2)

    def test_cp_v2_threshold_rejects_sixteen_token_batch_on_cp8(self):
        self.assert_short_prefill_rows(
            tokens=16, min_tokens=32, cp_v2=True, expected_cp=False
        )

    def test_cp_v2_admits_uneven_batch_on_cp8(self):
        self.assert_short_prefill_rows(
            tokens=35, min_tokens=32, cp_v2=True, expected_cp=True
        )

    def test_legacy_keeps_round_robin_for_model_owned_cp(self):
        self.assert_short_prefill_rows(
            tokens=16, min_tokens=32, cp_v2=False, expected_cp=True
        )

    def test_glm_legacy_cp8_matches_locked_eager_runner_q_rows(self):
        source = host_eager_runner_source()
        if source is None:
            self.skipTest("requires the host sglang source (SGLANG_SOURCE_ROOT)")
        self.assert_short_prefill_rows(
            tokens=16,
            min_tokens=32,
            cp_v2=False,
            expected_cp=False,
            eager_source=source,
        )

    def test_ifb_and_decode_keep_lightop_gather_contract(self):
        backend = self.backend
        backend._hcu_kpool_sparse_prefill = False
        backend._hcu_kpool_decode_gather = Mock()
        backend._hcu_kpool_gather_workspace = (
            torch.empty((1, PADDED_WIDTH, 512), dtype=torch.bfloat16),
            torch.empty((1, PADDED_WIDTH), dtype=torch.int32),
        )
        batch = self.batch((0, 0, 8192), cp_size=1)
        backend.set_dsa_prefill_impl(batch)
        self.assertEqual(backend.dsa_prefill_impl, "flashmla_kv")
        self.assertEqual(
            backend.get_topk_transform_method(batch.forward_mode),
            TopkTransformMethod.PAGED,
        )
        topk = torch.arange(WIDTH, dtype=torch.int32).view(1, -1)
        lengths = torch.tensor([WIDTH], dtype=torch.int32)
        schedule = object()
        metadata = SimpleNamespace(
            dsa_cache_seqlens_int32=lengths,
            flashmla_metadata=SimpleNamespace(
                flashmla_metadata=schedule, num_splits=None
            ),
        )
        q = torch.zeros((1, 64, 512), dtype=torch.bfloat16)
        for mode in (ForwardMode.EXTEND, ForwardMode.DECODE):
            with self.subTest(mode=mode):
                batch.forward_mode = mode
                self.decode.reset_mock()
                backend._hcu_kpool_decode_gather.reset_mock()
                phase = "prefill" if mode is ForwardMode.EXTEND else "decode"
                self.assertEqual(
                    backend._resolve_kpool_tail_backend(topk, "flashmla_sparse"),
                    "flashmla_sparse",
                )
                backend._check_kpool_tail_backend(topk, "flashmla_kv", phase)
                backend._forward_flashmla_kv(
                    q, self.packed, 512, 0.125, self.layer, metadata, topk, batch
                )
                packed, padded, gathered, seqlens, compact = (
                    backend._hcu_kpool_decode_gather.call_args.args
                )
                self.assertEqual(packed.dtype, torch.uint8)
                self.assertEqual(packed.data_ptr(), self.packed.data_ptr())
                self.assertTrue(torch.equal(padded[:, :WIDTH], topk))
                self.assertTrue(torch.all(padded[:, WIDTH:] == -1))
                self.assertIs(seqlens, lengths)
                kwargs = self.decode.call_args.kwargs
                self.assertFalse(kwargs["is_fp8_kvcache"])
                self.assertIs(kwargs["cache_seqlens"], lengths)
                self.assertIs(kwargs["tile_scheduler_metadata"], schedule)
                self.assertEqual(kwargs["k_cache"].shape, (33, 64, 1, 512))
                self.assertEqual(kwargs["k_cache"].data_ptr(), gathered.data_ptr())
                self.assertEqual(kwargs["indices"].data_ptr(), compact.data_ptr())
