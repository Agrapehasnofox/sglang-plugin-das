# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""adapter_module() resolves the adapter modules across the adapter's layout change (adapter-das #152 moved
``hcu_adapter.mapped_host_dtk``, ``hcu_env`` and ``lightop_metadata`` under ``hcu_adapter.infra``). The PLE
host mapping, the HCU arch probe and the LightOp pipeline rewriter go through it; on the release/sglang_v1.0.0
adapter only the new names exist, on an older adapter only the former ones. No card and no adapter needed.
"""

import unittest
from importlib import import_module as real_import_module
from types import ModuleType
from unittest.mock import patch

from hcu_sglang.utils import adapter_modules

CURRENT = "hcu_adapter.infra.mapped_host_dtk"
FORMER = "hcu_adapter.mapped_host_dtk"


def missing(name):
    return ModuleNotFoundError("No module named %r" % name, name=name)


class AdapterModule(unittest.TestCase):
    def resolve(self, available):
        """adapter_module(CURRENT, FORMER) against an adapter that serves only `available` (module names)."""
        def import_module(name):
            if name in available:
                return ModuleType(name)
            raise missing(name)

        with patch("importlib.import_module", side_effect=import_module):
            return adapter_modules.adapter_module(CURRENT, FORMER).__name__

    def test_the_current_name_is_used_when_the_adapter_has_it(self):
        self.assertEqual(self.resolve({CURRENT, FORMER}), CURRENT)
        self.assertEqual(self.resolve({CURRENT}), CURRENT)

    def test_an_adapter_built_before_the_move_is_still_read(self):
        self.assertEqual(self.resolve({FORMER}), FORMER)

    def test_an_adapter_without_either_name_reports_the_former_one(self):
        for available in (set(), {"hcu_adapter"}, {"hcu_adapter", "hcu_adapter.infra"}):
            with self.subTest(available=sorted(available)):
                self.assertIsNone(self.resolve_with_error(available))

    def resolve_with_error(self, available):
        def import_module(name):
            if name == "hcu_adapter" and "hcu_adapter" in available:
                return ModuleType("hcu_adapter")
            raise missing(name)

        with patch("importlib.import_module", side_effect=import_module):
            with self.assertRaises(ModuleNotFoundError) as caught:
                adapter_modules.adapter_module(CURRENT, FORMER)
        self.assertEqual(caught.exception.name, "hcu_adapter.mapped_host_dtk")
        return None

    def test_a_broken_module_is_not_mistaken_for_an_old_adapter(self):
        # The module exists but one of its own imports fails: that error names something else and must surface.
        def import_module(name):
            raise missing("some_dependency_of_the_module")

        with patch("importlib.import_module", side_effect=import_module):
            with self.assertRaises(ModuleNotFoundError) as caught:
                adapter_modules.adapter_module(CURRENT, FORMER)
        self.assertEqual(caught.exception.name, "some_dependency_of_the_module")

    def test_no_name_is_a_programming_error(self):
        with self.assertRaises(TypeError):
            adapter_modules.adapter_module()

    def test_the_real_adapter_in_this_environment_resolves_if_installed(self):
        try:
            real_import_module("hcu_adapter")
        except ModuleNotFoundError:
            self.skipTest("no adapter installed here")
        module = adapter_modules.adapter_module(CURRENT, FORMER)
        self.assertIn(module.__name__, (CURRENT, FORMER))


if __name__ == "__main__":
    unittest.main()
