# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from hcu_sglang.layers.attention import minimax_m31_cp as cp


class TestMiniMaxCPPrefillInputs(unittest.TestCase):
    def setUp(self):
        self.language_model = object()
        self.embed_tokens = Mock()
        self.model = SimpleNamespace(
            model=self.language_model,
            get_input_embeddings=Mock(return_value=self.embed_tokens),
            is_mrope_enabled=False,
        )
        self.batch = SimpleNamespace(
            input_ids=[1, 2, 3, 4],
            positions=[0, 1, 2, 3],
            mrope_positions=[[0, 1, 1, 2], [0, 1, 2, 2], [0, 1, 1, 2]],
            contains_mm_inputs=Mock(return_value=False),
        )

    def test_constructor_hook_preserves_the_existing_cp_entry_point(self):
        original = Mock()
        self.model.prepare_cp_inputs = original
        cp._install_multimodal_cp_inputs(None, self.model)
        self.assertIs(self.model.prepare_cp_inputs, original)

    def test_prepares_full_multimodal_embeddings_before_cp_sharding(self):
        cp._install_multimodal_cp_inputs(None, self.model)
        self.model.is_mrope_enabled = True
        self.batch.contains_mm_inputs.return_value = True
        helpers = ModuleType("sglang.srt.managers.mm_utils")
        embeds = object()
        helpers.prepare_mm_inputs = Mock(return_value=embeds)
        proxy = object()

        with patch.dict(sys.modules, {helpers.__name__: helpers}):
            actual, positions, kwargs = self.model.prepare_cp_inputs(
                self.batch, input_embeds=object(), pp_proxy_tensors=proxy
            )

        self.assertIs(actual, embeds)
        self.assertIs(positions, self.batch.mrope_positions)
        helpers.prepare_mm_inputs.assert_called_once_with(
            self.batch.input_ids, self.batch, self.language_model,
            {"pp_proxy_tensors": proxy}, multimodal_model=self.model,
        )
        self.assertEqual(kwargs, {"pp_proxy_tensors": proxy})
        self.embed_tokens.assert_not_called()

    def test_text_prefill_preserves_token_lookup_and_input_embeds(self):
        cp._install_multimodal_cp_inputs(None, self.model)
        supplied = object()
        generated = object()
        self.embed_tokens.return_value = generated

        self.assertEqual(
            self.model.prepare_cp_inputs(self.batch, input_embeds=supplied),
            (supplied, self.batch.positions, {}),
        )
        self.embed_tokens.assert_not_called()
        self.assertEqual(
            self.model.prepare_cp_inputs(self.batch),
            (generated, self.batch.positions, {}),
        )
        self.embed_tokens.assert_called_once_with(self.batch.input_ids)
