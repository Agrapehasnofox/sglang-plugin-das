# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Req.auxiliary_swa_host_hit_length must not die on a host that names its window slots dynamically.

The property reads the auxiliary window's host hit off the staged prefetch plan through ComponentType.AUXILIARY_SWA,
a member SGLang v1.0.0 no longer has (window slots get their id by name). There the plan's per-window host hits
(window_host_hit_lengths, which needs_host_load_back already sums over) carry the auxiliary window, so the separate
count is zero. This needs no card.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch


class AuxiliarySwaHostHitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from hcu_sglang import prefill_request
        except ImportError as exc:  # the host sglang or another dependency is not installed here
            raise unittest.SkipTest("hcu_sglang.prefill_request cannot be imported: %s" % exc)
        cls.module = prefill_request

    def length(self, plan, component_type):
        req = SimpleNamespace(staged_prefetch_plan=plan)
        with patch.object(self.module, "ComponentType", component_type):
            return self.module.Req.auxiliary_swa_host_hit_length.__get__(req)

    @staticmethod
    def plan(window_tokens):
        return SimpleNamespace(window_tokens=lambda slot: window_tokens)

    def test_a_host_without_the_auxiliary_slot_counts_no_separate_hit(self):
        self.assertEqual(self.length(self.plan(7), SimpleNamespace(FULL=1, SWA=2)), 0)

    def test_a_host_with_the_slot_still_reads_it_off_the_plan(self):
        self.assertEqual(self.length(self.plan(7), SimpleNamespace(AUXILIARY_SWA=9)), 7)

    def test_no_plan_and_a_legacy_plan_count_zero(self):
        for component_type in (SimpleNamespace(FULL=1), SimpleNamespace(AUXILIARY_SWA=9)):
            with self.subTest(component_type=vars(component_type)):
                self.assertEqual(self.length(None, component_type), 0)
                legacy = object.__new__(self.module._LEGACY_PLAN[0])
                self.assertEqual(self.length(legacy, component_type), 0)


if __name__ == "__main__":
    unittest.main()
