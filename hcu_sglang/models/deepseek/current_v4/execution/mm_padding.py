# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from array import array

from sglang.srt.managers.mm_utils import MultiModalityDataPaddingPatternMultimodalTokens
from sglang.srt.managers.schedule_batch import MultimodalInputs


def pad_mm_tokens(input_ids: array, mm_inputs: MultimodalInputs) -> array:
    return MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens(
        input_ids, mm_inputs
    )
