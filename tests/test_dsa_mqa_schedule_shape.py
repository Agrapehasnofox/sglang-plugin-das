# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""lightop's paged MQA schedule takes a one-dimensional int32 vector; the host passes (batch, 1).

The 1.0.0 release image ships lightop 0.6.0, whose native op answers a column tensor with
"paged MQA metadata requires a contiguous GPU int32 vector". Every schedule of the DSA backend
goes through hcu_sglang.layers.attention.current_dsa.mqa_schedule, so the column is flattened
there. tests/runtime/dsa_mqa_schedule_gpu.py covers the kernel on a card; this one needs no card.
"""

import sys
import types
import unittest
from unittest.mock import patch

import torch


def lightop_double(seen):
    """A lightop package whose paged MQA schedule takes a contiguous int32 vector only."""
    def get_paged_mqa_logits_metadata(context_lens, block_kv, num_sms):
        seen.append((tuple(context_lens.shape), context_lens.dtype, context_lens.is_contiguous(),
                     block_kv, num_sms))
        if context_lens.dim() != 1 or context_lens.dtype != torch.int32 or not context_lens.is_contiguous():
            raise RuntimeError("paged MQA metadata requires a contiguous GPU int32 vector")
        return torch.empty((context_lens.numel(), 2), dtype=torch.int32)

    package = types.ModuleType("lightop")
    package.__path__ = []
    module = types.ModuleType("lightop.attention")
    module.get_paged_mqa_logits_metadata = get_paged_mqa_logits_metadata
    return package, module


class PagedMqaScheduleShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from hcu_sglang.compat.aiter import bootstrap_aiter_compat
            bootstrap_aiter_compat()
            from hcu_sglang.layers.attention.current_dsa import mqa_schedule
        except ImportError as exc:  # the host sglang or another dependency is not installed here
            raise unittest.SkipTest("hcu_sglang cannot be imported: %s" % exc)
        cls.schedule = mqa_schedule

    def hcu_planner(self, seen):
        package, module = lightop_double(seen)
        with patch.dict(sys.modules, {"lightop": package, "lightop.attention": module}), \
                patch.object(self.schedule.detection, "is_hcu", return_value=True):
            return self.schedule.resolve_paged_mqa_logits_metadata_fn()

    def test_hcu_resolver_hands_lightop_a_vector(self):
        seen = []
        planner = self.hcu_planner(seen)
        lens = torch.tensor([[63], [129]], dtype=torch.int32)
        schedule = planner(lens, 64, 304)
        self.assertEqual(seen, [((2,), torch.int32, True, 64, 304)])
        self.assertEqual((tuple(schedule.shape), schedule.dtype), ((2, 2), torch.int32))

    def test_a_vector_reaches_lightop_untouched_and_another_shape_is_not_flattened(self):
        seen = []
        planner = self.hcu_planner(seen)
        vector = torch.tensor([63, 129], dtype=torch.int32)
        planner(vector, 64, 304)
        self.assertEqual(seen, [((2,), torch.int32, True, 64, 304)])
        with self.assertRaises(RuntimeError):
            planner(torch.tensor([[63, 1], [129, 2]], dtype=torch.int32), 64, 304)

    def test_without_an_hcu_the_native_resolver_answers(self):
        native = object()
        with patch.object(self.schedule.detection, "is_hcu", return_value=False), \
                patch.object(self.schedule, "native_resolver", return_value=native):
            self.assertIs(self.schedule.resolve_paged_mqa_logits_metadata_fn(), native)


if __name__ == "__main__":
    unittest.main()
