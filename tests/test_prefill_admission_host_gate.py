# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""PrefillAdder and the prefill budgets are hooked only where the host lacks the fork's prefill admission.

SGLang v1.0.0 carries that admission itself (bounded encoder replay, the staged-admission deferral, window host
hits), and went on from there. On such a host the copies of hcu_sglang.prefill_admission and
hcu_sglang.prefill_memory_budget -- cut from v0.5.22 -- traded the newer implementation for the older one: the
first request died in PrefillAdder.add_one_req on _mamba_gap_budget_for_req, a method v1.0.0 no longer has, and
past it the check_prefill copies would refuse the keywords the host's own PrefillAdder passes. This needs no card.

register_hooks() asks two things of the host, and the tests stand in for both: its PrefillAdder (the admission
set) and its prefill_budget (ChainPrefillBudget, asked first). A host is not its PrefillAdder alone: the
regression of 2026-12-18 -- on SGLang 1.0.0, whose prefill_budget carries ChainPrefillBudget, the tests of a host
without the admission were red, the host having been stood in for by its adder alone while register_hooks()
returned before it looked at it.
"""

import unittest
from contextlib import contextmanager
from unittest.mock import patch

THE_SET = ("_replay_len", "_defer_staged_for_capacity_if_idle", "_select_prefill_admission")
BUDGETS = [
    "sglang.srt.mem_cache.prefill_budget.PrefillBudget.check_prefill",
    "sglang.srt.mem_cache.prefill_budget.SWAPrefillBudget.check_prefill",
    "sglang.srt.mem_cache.prefill_budget.SharedSWAPrefillBudget.check_prefill",
]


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

    @contextmanager
    def host(self, adder, chain_budget):
        """The host as register_hooks() asks about it: its PrefillAdder is `adder`, and its prefill_budget carries
        ChainPrefillBudget as `chain_budget` says -- put there or taken away for the duration, whatever the host
        this runs on has. `chain_budget` None leaves the prefill_budget of this host as it is."""
        from sglang.srt.mem_cache import prefill_budget

        names = vars(prefill_budget)
        had = "ChainPrefillBudget" in names
        saved = names.get("ChainPrefillBudget")
        if chain_budget is True and not had:
            names["ChainPrefillBudget"] = type("ChainPrefillBudget", (), {})
        elif chain_budget is False and had:
            del names["ChainPrefillBudget"]
        try:
            with patch.object(self.admission.N, "PrefillAdder", adder), patch.object(
                self.admission, "is_hcu", return_value=True
            ), patch.object(
                self.budget, "is_hcu", return_value=True
            ):
                yield
        finally:
            if chain_budget is True and not had:
                del names["ChainPrefillBudget"]
            elif chain_budget is False and had:
                names["ChainPrefillBudget"] = saved

    def registered(self, adder, chain_budget=None):
        """Targets register_hooks() hands to the registry of each module while the host's PrefillAdder is `adder`
        and its prefill_budget carries ChainPrefillBudget as `chain_budget` says (None: as this host has it)."""
        out = []
        with self.host(adder, chain_budget), patch(
            "sglang.srt.plugins.hook_registry.HookRegistry.register"
        ) as register:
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
        admission, budget = self.registered(self.host_adder(), chain_budget=False)
        self.assertEqual(admission, ["sglang.srt.managers.schedule_policy.PrefillAdder"])
        self.assertEqual(budget, BUDGETS)

    def test_a_host_with_part_of_it_still_gets_both(self):
        self.assertFalse(self.gate(self.host_adder("_replay_len")))
        admission, budget = self.registered(self.host_adder("_replay_len"), chain_budget=False)
        self.assertEqual(admission, ["sglang.srt.managers.schedule_policy.PrefillAdder"])
        self.assertEqual(budget, BUDGETS)

    def test_a_host_with_the_whole_set_gets_neither(self):
        self.assertTrue(self.gate(self.host_adder(*THE_SET)))
        self.assertEqual(self.registered(self.host_adder(*THE_SET), chain_budget=False), [[], []])

    def test_a_host_with_chain_prefill_budget_gets_neither_before_its_adder_is_asked(self):
        # register_hooks() returns on the host's ChainPrefillBudget first: an adder without the set does not get the
        # copies on such a host (the gate of #304, which the two tests above ran into on SGLang 1.0.0)
        self.assertFalse(self.gate(self.host_adder()))
        self.assertEqual(self.registered(self.host_adder(), chain_budget=True), [[], []])

    def test_the_standin_puts_back_what_it_took(self):
        from sglang.srt.mem_cache import prefill_budget

        before = dict(vars(prefill_budget))
        for chain_budget in (True, False):
            self.registered(self.host_adder(), chain_budget=chain_budget)
            self.assertEqual(vars(prefill_budget), before)

    def test_this_host_is_served_the_way_its_prefill_adder_calls_for(self):
        from sglang.srt.mem_cache import prefill_budget

        native = self.admission.N.PrefillAdder
        carries = all(hasattr(native, name) for name in THE_SET)
        # nothing is hooked where either gate says the host is ahead: the admission set, or ChainPrefillBudget
        ahead = carries or hasattr(prefill_budget, "ChainPrefillBudget")
        self.assertEqual(self.admission.host_carries_prefill_admission(), carries)
        admission, budget = self.registered(native)
        self.assertEqual(admission, [] if ahead else ["sglang.srt.managers.schedule_policy.PrefillAdder"])
        self.assertEqual(budget == [], ahead)


if __name__ == "__main__":
    unittest.main()
