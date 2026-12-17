# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The PLE host mapping follows the adapter module across its rename.

adapter-das moved `hcu_adapter.mapped_host_dtk` to `hcu_adapter.infra` (#152). ple.py still imported the
old name at five places, so every `--ple-offload-embedding` launch and the runtime script
tests/runtime/qwen4_ple_prefetch.py stopped with ModuleNotFoundError on an adapter built after that.
This one needs no card; the script above is the red/green evidence in the image.
"""

import unittest
from types import ModuleType
from unittest.mock import patch


class MappedHostModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from hcu_sglang.models.qwen import ple
        except ImportError as exc:  # the host sglang or torch is not installed here
            raise unittest.SkipTest("hcu_sglang.models.qwen.ple cannot be imported: %s" % exc)
        cls.ple = ple

    def resolve(self, available):
        """_mapped_host_dtk() against an adapter that serves only `available` (a set of module names)."""
        current = ModuleType("hcu_adapter.infra.mapped_host_dtk")
        legacy = ModuleType("hcu_adapter.mapped_host_dtk")
        self.ple._mapped_host_dtk.cache_clear()
        self.addCleanup(self.ple._mapped_host_dtk.cache_clear)

        def import_module(name):
            if name in available:
                return current if name.startswith("hcu_adapter.infra") else legacy
            raise ModuleNotFoundError("No module named %r" % name, name=name)

        with patch("importlib.import_module", side_effect=import_module):
            return self.ple._mapped_host_dtk()

    def test_an_adapter_that_moved_the_module_is_found_under_its_current_name(self):
        self.assertIs(self.resolve({"hcu_adapter.infra.mapped_host_dtk"}).__name__, "hcu_adapter.infra.mapped_host_dtk")

    def test_an_adapter_built_before_the_move_is_still_read(self):
        self.assertIs(self.resolve({"hcu_adapter.mapped_host_dtk"}).__name__, "hcu_adapter.mapped_host_dtk")

    def test_the_current_name_wins_when_both_exist(self):
        self.assertIs(self.resolve({"hcu_adapter.infra.mapped_host_dtk", "hcu_adapter.mapped_host_dtk"}).__name__, "hcu_adapter.infra.mapped_host_dtk")

    def test_a_broken_adapter_is_not_mistaken_for_an_old_one(self):
        # A missing symbol inside the module is an ImportError of another kind: it must surface as is.
        self.ple._mapped_host_dtk.cache_clear()
        self.addCleanup(self.ple._mapped_host_dtk.cache_clear)
        broken = ModuleNotFoundError("No module named 'hcu_adapter.infra.mapped_host_dtk.dep'", name="hcu_adapter.infra.mapped_host_dtk.dep")
        with patch("importlib.import_module", side_effect=broken):
            with self.assertRaises(ModuleNotFoundError):
                self.ple._mapped_host_dtk()


if __name__ == "__main__":
    unittest.main()
