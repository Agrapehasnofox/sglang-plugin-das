# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The MambaComponent copies are hooked only where the host lacks what they add.

SGLang v1.0.0 took them upstream behind its state storage (the lazy-buffer lock release before an evicting slot
allocation, the request handed to that allocation, the external linker transfers of a Mamba state, the ReplaySSM
cursor of a finished request and of a loaded state). The copies of hcu_sglang.mem_cache.cpu_cache_methods are the
v0.5.22 shape of the class: on the release 1.0.0 image the first request of a GDN model died in
prepare_for_caching_req on int8_ckpt_pool, a member v1.0.0 no longer has. This needs no card.
"""

import unittest
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

MODULE = "sglang.srt.mem_cache.unified_cache.components.mamba"
THE_SET = ("_state", "_try_alloc_mamba_slot", "_defers_checkpoint")
COPIED = (
    "_alloc_mamba_slot",
    "prepare_for_caching_req",
    "build_external_linker_transfer",
    "update_external_linker_load",
)
TARGETS = tuple("%s.MambaComponent.%s" % (MODULE, name) for name in COPIED + ("__init__",))
OTHER = "sglang.srt.mem_cache.layout.token_major.build_mamba_entry_views"


class MambaComponentHostGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from hcu_sglang.mem_cache import cpu_cache
        except ImportError as exc:  # the host sglang or another dependency is not installed here
            raise unittest.SkipTest("hcu_sglang.mem_cache.cpu_cache cannot be imported: %s" % exc)
        cls.cache = cpu_cache

    @staticmethod
    def host_component(*names):
        return type("HostComponent", (), {name: staticmethod(lambda *a, **k: None) for name in names})

    def gate(self, component):
        """host_carries_mamba_checkpoint_state() while the host's MambaComponent is `component`."""
        with patch.object(self.cache, "import_module", return_value=SimpleNamespace(MambaComponent=component)):
            return self.cache.host_carries_mamba_checkpoint_state()

    def registered(self, component):
        """Targets register_hooks() hands to the registry while the host's MambaComponent is `component`."""
        with patch("sglang.srt.plugins.hook_registry.HookRegistry.register") as register, patch.object(
            self.cache, "is_hcu", return_value=True
        ), patch.object(
            self.cache, "import_module", return_value=SimpleNamespace(MambaComponent=component)
        ), patch.object(self.cache, "find_spec", return_value=None):
            self.cache.register_hooks()
            return [call.args[0] for call in register.call_args_list]

    def test_a_host_without_the_state_storage_gets_the_copies(self):
        self.assertFalse(self.gate(self.host_component()))
        registered = self.registered(self.host_component())
        for target in TARGETS:
            self.assertIn(target, registered)

    def test_a_host_with_part_of_it_still_gets_the_copies(self):
        self.assertFalse(self.gate(self.host_component("_state")))
        registered = self.registered(self.host_component("_state"))
        for target in TARGETS:
            self.assertIn(target, registered)

    def test_a_host_with_the_whole_set_gets_none_of_them_and_the_rest_as_before(self):
        self.assertTrue(self.gate(self.host_component(*THE_SET)))
        registered = self.registered(self.host_component(*THE_SET))
        for target in TARGETS:
            self.assertNotIn(target, registered)
        self.assertIn(OTHER, registered)

    def test_a_host_without_the_component_is_not_taken_for_one_that_carries_the_set(self):
        with patch.object(
            self.cache,
            "import_module",
            side_effect=ImportError("No module named 'sglang.srt.mem_cache.unified_cache'"),
        ):
            self.assertFalse(self.cache.host_carries_mamba_checkpoint_state())
        registered = self.registered(self.host_component())
        for target in TARGETS:
            self.assertIn(target, registered)

    def test_the_gate_probes_the_module_the_copies_are_bound_into(self):
        group_modules = [group[0] for group in self.cache._GROUPS if group[2] == "MambaComponent"]
        self.assertEqual(group_modules, [self.cache.MAMBA_COMPONENT_MODULE])
        namespace = SimpleNamespace(MambaComponent=self.host_component(*THE_SET))
        with patch.object(self.cache, "import_module", return_value=namespace) as probe:
            self.assertTrue(self.cache.host_carries_mamba_checkpoint_state())
        self.assertEqual(probe.call_args_list[0].args, (self.cache.MAMBA_COMPONENT_MODULE,))

    def test_this_host_is_served_the_way_its_mamba_component_calls_for(self):
        try:
            native = import_module(MODULE).MambaComponent
        except ImportError as exc:  # the host sglang is not installed here
            self.skipTest("the host component is not installed: %s" % exc)
        carries = all(hasattr(native, name) for name in THE_SET)
        self.assertEqual(self.gate(native), carries)
        registered = self.registered(native)
        self.assertEqual(any(target in registered for target in TARGETS), not carries)


if __name__ == "__main__":
    unittest.main()
