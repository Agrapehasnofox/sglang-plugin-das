# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import sys
import unittest
from runpy import run_path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from hcu_sglang.disagg import kv_storage
from tests.runtime.test_dsa_cp_interleave import (
    CURRENT,
    HOST,
    MODE,
    TOPK,
    definitions,
)


class HiSparseSendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registry = NS(**run_path(str(HOST / "plugins/hook_registry.py")))
        with patch.dict(sys.modules, {"sglang.srt.plugins.hook_registry": registry}):
            kv_storage.register_hooks()
        target = (
            "sglang.srt.disaggregation.mooncake.conn.MooncakeKVManager.send_kvcache"
        )
        [(kind, hook, _)] = registry.HookRegistry._hooks[target]
        cls.original = staticmethod(
            definitions(
                HOST / "disaggregation/mooncake/conn.py",
                "send_kvcache",
                "MooncakeKVManager",
                get_memory=lambda: NS(enable_unified_memory=False),
            ).send_kvcache
        )
        cls.send = staticmethod(registry._wrap_fn(cls.original, hook, kind))

    def setUp(self):
        self.kv = NS(
            kv_layer_ids=[1, 3],
            kv_data_ptrs=[11, 13],
            kv_item_lens=[32, 32],
            mla_compression_ratios=None,
            num_draft_entries=0,
        )
        self.transfer = Mock(return_value=7)
        self.manager = NS(
            kv_args=self.kv,
            _validate_envelope_kv_layout=Mock(),
            _send_kvcache_generic=self.transfer,
        )
        self.ptrs = [20, 21, 22, 23, 24]
        self.layers = [0, 1, 2, 3, 4]
        self.device = torch.tensor([41, 42], dtype=torch.int32)
        self.host = torch.tensor([31, 32], dtype=torch.int32)
        self.args = (self.manager, "session", [5, 6], self.ptrs, self.host, object())
        self.context = NS(
            get_spec=Mock(return_value=NS(speculative_algorithm="EAGLE")),
            process_model_config=Mock(return_value=NS(num_hidden_layers=4)),
        )
        imports = patch.dict(sys.modules, {"sglang.srt.runtime_context": self.context})
        imports.start()
        self.addCleanup(imports.stop)

    def transfer_args(self, **kwargs):
        self.assertEqual(self.send(*self.args, **kwargs), 7)
        self.transfer.assert_called_once()
        sent = self.transfer.call_args.kwargs
        self.assertIs(sent["dst_data_indices"], self.host)
        self.assertIs(sent["dst_data_ptrs"], self.ptrs)
        self.assertIs(sent["dst_layer_ids"], kwargs.get("dst_layer_ids"))
        self.assertIs(sent["executor"], self.args[-1])
        return sent

    def test_target_only_sender_omits_device_indices(self):
        with self.assertRaisesRegex(ValueError, "device-only"):
            self.original(
                *self.args, dst_layer_ids=self.layers, dst_device_kv_indices=self.device
            )
        sent = self.transfer_args(
            dst_layer_ids=self.layers,
            dst_device_kv_indices=self.device,
            dst_kv_item_len=32,
            dst_attn_tp_size=4,
        )
        self.manager._validate_envelope_kv_layout.assert_called_with(self.ptrs, 32, 4)
        self.assertIsNone(sent["dst_device_data_indices"])
        self.assertIsNone(sent["dst_device_data_ptrs"])
        self.assertEqual(self.layers, [0, 1, 2, 3, 4])

    def test_draft_sender_keeps_device_indices(self):
        self.kv.num_draft_entries = 1
        self.kv.kv_layer_ids.append(4)
        self.kv.kv_data_ptrs.append(14)
        self.kv.kv_item_lens.append(32)
        sent = self.transfer_args(
            dst_layer_ids=self.layers, dst_device_kv_indices=self.device
        )
        self.assertIs(sent["dst_device_data_indices"], self.device)
        self.assertEqual(sent["dst_device_data_ptrs"], {24})
        self.context.get_spec.assert_not_called()

    def test_ordinary_send_without_optional_arguments(self):
        sent = self.transfer_args()
        self.assertIsNone(sent["dst_device_data_indices"])
        self.context.get_spec.assert_not_called()

    def test_compressed_layout_preserves_device_indices(self):
        self.kv.mla_compression_ratios = [4, 4, 4, 4, 128]
        sent = self.transfer_args(
            dst_layer_ids=self.layers, dst_device_kv_indices=self.device
        )
        self.assertIs(sent["dst_device_data_indices"], self.device)
        self.assertEqual(sent["dst_device_data_ptrs"], {24})
        self.context.get_spec.assert_not_called()

    def test_spec_disabled_preserves_native_error_without_model_lookup(self):
        self.context.get_spec.return_value.speculative_algorithm = None
        with self.assertRaisesRegex(ValueError, "device-only"):
            self.send(
                *self.args,
                dst_layer_ids=self.layers,
                dst_device_kv_indices=self.device,
            )
        self.context.process_model_config.assert_not_called()
        self.transfer.assert_not_called()

    def test_missing_draft_metadata_preserves_native_error(self):
        for layers in (None, [0, 1, 2, 4], [0, 1, 2, 3, 3]):
            with (
                self.subTest(layers=layers),
                self.assertRaisesRegex(ValueError, "device-only"),
            ):
                self.send(
                    *self.args,
                    dst_layer_ids=layers,
                    dst_device_kv_indices=self.device,
                )
        self.transfer.assert_not_called()


class HiSparseVerifyTests(unittest.TestCase):
    def _build_backend(self):
        effective = run_path(str(CURRENT / "forward_batch_utils.py"))[
            "effective_forward_mode"
        ]
        methods = definitions(
            CURRENT / "backend.py",
            "forward_extend get_topk_transform_method _translate_main_kv_loc_to_compact _pad_topk_indices",
            "DeepseekSparseAttnBackend",
            effective_forward_mode=effective,
            ForwardMode=MODE,
            TopkTransformMethod=TOPK,
            transform_index_page_table_prefill=Mock(
                return_value=torch.zeros((2, 2048), dtype=torch.int32)
            ),
        )
        backend = type("Backend", (), vars(methods))()
        backend.dsa_decode_impl = "flashmla_kv"
        backend.dsa_prefill_impl = "flashmla_sparse"
        backend.dsa_kv_cache_store_fp8 = backend._hcu_kpool_sparse_prefill = False
        backend.use_mha = backend.use_fused_topk = backend.dcp_enabled = False
        backend.dcp_size, backend.dcp_rank = 1, 0
        backend._resolve_kpool_tail_backend = lambda _, impl, **kwargs: impl
        backend._check_kpool_tail_backend = Mock()
        backend._get_fused_topk_page_table = lambda idx: idx
        return backend

    def test_mlp_sync_verify_swaps_pages_before_attention(self):
        backend = self._build_backend()
        batch = NS(
            batch_size=1,
            req_pool_indices=torch.tensor([3]),
            forward_mode=MODE.EXTEND,
            _original_forward_mode=MODE.TARGET_VERIFY,
        )
        layer = NS(
            is_cross_attention=False,
            layer_id=7,
            tp_q_head_num=1,
            head_dim=8,
            v_head_dim=4,
            scaling=0.5,
        )
        indices = torch.arange(2048, dtype=torch.int32).repeat(2, 1)
        indices[1] += 2048
        pages = (indices + 1).view(1, 2, 2048)
        lengths = torch.tensor([5484, 5485], dtype=torch.int32)
        backend.forward_metadata = NS(
            dsa_seqlens_expanded=lengths,
            dsa_extend_seq_lens_list=[2],
            page_table_1=None,
            cu_seqlens_q=None,
        )
        backend.speculative_num_draft_tokens = 2
        translate = Mock(return_value=torch.zeros_like(indices))
        backend.token_to_kv_pool = NS(
            get_key_buffer=Mock(), translate_loc_to_hisparse_device=translate
        )
        swap = Mock(return_value=pages)
        backend.hisparse_coordinator = NS(swap_in_selected_pages=swap)
        backend._forward_flashmla_kv = Mock()
        result = backend.forward_extend(
            torch.ones(2, 1, 8),
            None,
            None,
            layer,
            batch,
            topk_indices=indices,
            lightop_fused_q=True,
        )
        swap.assert_called_once()
        requests, seq_lens, grouped, layer_id = swap.call_args.args
        self.assertIs(requests, batch.req_pool_indices)
        self.assertIs(seq_lens, lengths)
        self.assertEqual(layer_id, 7)
        torch.testing.assert_close(grouped, indices.view(1, 2, 2048))
        translate.assert_not_called()
        self.assertEqual(backend._check_kpool_tail_backend.call_args.args[2], "decode")
        backend._forward_flashmla_kv.assert_called_once()
        consumed = backend._forward_flashmla_kv.call_args.kwargs["page_table_1"]
        torch.testing.assert_close(consumed, pages.view(2, 2048))
        self.assertIs(result, backend._forward_flashmla_kv.return_value)

    def test_mlp_sync_padded_fused_topk_verify_slices_and_repads(self):
        backend = self._build_backend()
        backend.use_fused_topk = True
        batch = NS(
            batch_size=1,
            req_pool_indices=torch.tensor([5]),
            forward_mode=MODE.EXTEND,
            _original_forward_mode=MODE.TARGET_VERIFY,
        )
        layer = NS(
            is_cross_attention=False,
            layer_id=9,
            tp_q_head_num=1,
            head_dim=8,
            v_head_dim=4,
            scaling=0.5,
        )
        indices = torch.arange(2048, dtype=torch.int32).repeat(3, 1)
        indices[1] += 2048
        indices[2] += 4096
        pages = (indices + 10).view(1, 3, 2048)
        lengths = torch.tensor([5484, 5485, 5486], dtype=torch.int32)
        backend.forward_metadata = NS(
            dsa_seqlens_expanded=lengths,
            dsa_extend_seq_lens_list=[3],
            page_table_1=None,
            cu_seqlens_q=None,
        )
        backend.speculative_num_draft_tokens = 3
        translate = Mock()
        backend.token_to_kv_pool = NS(
            get_key_buffer=Mock(), translate_loc_to_hisparse_device=translate
        )
        swap = Mock(return_value=pages)
        backend.hisparse_coordinator = NS(swap_in_selected_pages=swap)
        backend._forward_flashmla_kv = Mock()
        result = backend.forward_extend(
            torch.ones(4, 1, 8),
            None,
            None,
            layer,
            batch,
            topk_indices=indices,
            lightop_fused_q=True,
        )
        swap.assert_called_once()
        requests, seq_lens, grouped, layer_id = swap.call_args.args
        self.assertIs(requests, batch.req_pool_indices)
        self.assertIs(seq_lens, lengths)
        self.assertEqual(layer_id, 9)
        self.assertEqual(tuple(grouped.shape), (1, 3, 2048))
        torch.testing.assert_close(grouped, indices.view(1, 3, 2048))
        translate.assert_not_called()
        consumed = backend._forward_flashmla_kv.call_args.kwargs["page_table_1"]
        self.assertEqual(tuple(consumed.shape), (4, 2048))
        torch.testing.assert_close(consumed[:3], pages.view(3, 2048))
        self.assertTrue(torch.all(consumed[3] == -1))
        self.assertIs(result, backend._forward_flashmla_kv.return_value)
