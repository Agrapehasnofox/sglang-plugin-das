# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""PrefillAdder and the prefill budgets are hooked only where the host lacks the fork's prefill admission.

SGLang v1.0.0 carries that admission itself (bounded encoder replay, the staged-admission deferral, window host
hits), and went on from there. On such a host the copies of hcu_sglang.prefill_admission and
hcu_sglang.prefill_memory_budget -- cut from v0.5.22 -- traded the newer implementation for the older one: the
first request died in PrefillAdder.add_one_req on _mamba_gap_budget_for_req, a method v1.0.0 no longer has, and
past it the check_prefill copies would refuse the keywords the host's own PrefillAdder passes. This needs no card.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

THE_SET = ("_replay_len", "_defer_staged_for_capacity_if_idle", "_select_prefill_admission")


class PrefillAdmissionHostGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from hcu_sglang import prefill_admission, prefill_memory_budget
        except ImportError as exc:  # the host sglang or another dependency is not installed here
            raise unittest.SkipTest("hcu_sglang.prefill_admission cannot be imported: %s" % exc)
        cls.admission, cls.budget = prefill_admission, prefill_memory_budget

    @staticmethod
    def host_adder(*names):
        return type("HostAdder", (), {name: staticmethod(lambda *a, **k: None) for name in names})

    def registered(self, adder):
        """Targets register_hooks() hands to the registry of each module while the host's PrefillAdder is `adder`."""
        out = []
        with patch("sglang.srt.plugins.hook_registry.HookRegistry.register") as register, patch.object(
            self.admission.N, "PrefillAdder", adder
        ), patch.object(self.admission, "is_hcu", return_value=True), patch.object(
            self.budget, "is_hcu", return_value=True
        ):
            for module in (self.admission, self.budget):
                register.reset_mock()
                module.register_hooks()
                out.append([call.args[0] for call in register.call_args_list])
        return out

    def gate(self, adder):
        """host_carries_prefill_admission() while the host's PrefillAdder is `adder`."""
        with patch.object(self.admission.N, "PrefillAdder", adder):
            return self.admission.host_carries_prefill_admission()

    def test_a_host_without_the_admission_gets_both(self):
        self.assertFalse(self.gate(self.host_adder()))
        admission, budget = self.registered(self.host_adder())
        self.assertEqual(admission, ["sglang.srt.managers.schedule_policy.PrefillAdder"])
        self.assertEqual(
            budget,
            [
                "sglang.srt.mem_cache.prefill_budget.PrefillBudget.check_prefill",
                "sglang.srt.mem_cache.prefill_budget.SWAPrefillBudget.check_prefill",
                "sglang.srt.mem_cache.prefill_budget.SharedSWAPrefillBudget.check_prefill",
            ],
        )

    def test_a_host_with_part_of_it_still_gets_both(self):
        self.assertFalse(self.gate(self.host_adder("_replay_len")))
        admission, budget = self.registered(self.host_adder("_replay_len"))
        self.assertEqual(len(admission), 1)
        self.assertEqual(len(budget), 3)

    def test_a_host_with_the_whole_set_gets_neither(self):
        self.assertTrue(self.gate(self.host_adder(*THE_SET)))
        self.assertEqual(self.registered(self.host_adder(*THE_SET)), [[], []])

    def test_this_host_is_served_the_way_its_prefill_adder_calls_for(self):
        native = self.admission.N.PrefillAdder
        carries = all(hasattr(native, name) for name in THE_SET)
        self.assertEqual(self.admission.host_carries_prefill_admission(), carries)
        admission, budget = self.registered(native)
        self.assertEqual(admission, [] if carries else ["sglang.srt.managers.schedule_policy.PrefillAdder"])
        self.assertEqual(budget == [], carries)


if __name__ == "__main__":
    unittest.main()
