# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import torch
from sglang.srt.layers.logits_processor import LogitsProcessorOutput as _NativeLogitsProcessorOutput
from hcu_sglang.utils.detection import is_hcu


@dataclass
class LogitsProcessorOutput(_NativeLogitsProcessorOutput):
    # Draft decode VP returns a deterministic top-1 proposal without full logits.
    draft_top1_token_ids: Optional[torch.Tensor] = None
    draft_top1_probs: Optional[torch.Tensor] = None
    # Greedy EAGLE3 fast path.  When populated, the draft worker consumes
    # these ids directly and ``next_token_logits`` is intentionally None.
    draft_topk_index: Optional[torch.Tensor] = None
    cp_sharded_eagle_hidden: Optional[torch.Tensor] = None


def _ensure_logits_metadata_fields() -> None:
    from hcu_sglang.forward_batch import _ensure_dataclass_fields
    from sglang.srt.layers.logits_processor import LogitsMetadata

    _ensure_dataclass_fields(
        LogitsMetadata,
        {
            "prefill_last_rows_gathered": (bool, False),
            "skip_extend_logits_and_sample": (bool, False),
        },
    )


def _after_from_forward_batch(result, cls, forward_batch):
    result.skip_extend_logits_and_sample = getattr(
        forward_batch, "skip_extend_logits_and_sample", False
    )
    return result


def _around_get_pruned_states(
    original,
    self,
    hidden_states,
    hidden_states_before_norm,
    aux_hidden_states,
    logits_metadata,
):
    if is_hcu() and getattr(logits_metadata, "prefill_last_rows_gathered", False):
        return hidden_states, None, None, None, None, []
    return original(
        self,
        hidden_states,
        hidden_states_before_norm,
        aux_hidden_states,
        logits_metadata,
    )


def _around_get_logits(original, self, hidden_states, lm_head, logits_metadata):
    if is_hcu() and getattr(logits_metadata, "skip_extend_logits_and_sample", False):
        return hidden_states.new_empty((0, self.vocab_size), dtype=torch.float32)
    return original(self, hidden_states, lm_head, logits_metadata)


def register_hooks():
    if not is_hcu():
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    _ensure_logits_metadata_fields()
    HookRegistry.register("sglang.srt.layers.logits_processor.LogitsProcessorOutput", LogitsProcessorOutput, HookType.REPLACE)
    HookRegistry.register(
        "sglang.srt.layers.logits_processor.LogitsMetadata.from_forward_batch",
        _after_from_forward_batch,
        HookType.AFTER,
    )
    HookRegistry.register(
        "sglang.srt.layers.logits_processor.LogitsProcessor._get_pruned_states",
        _around_get_pruned_states,
        HookType.AROUND,
    )
    HookRegistry.register(
        "sglang.srt.layers.logits_processor.LogitsProcessor._get_logits",
        _around_get_logits,
        HookType.AROUND,
    )
