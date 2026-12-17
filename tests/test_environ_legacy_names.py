# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""A legacy environment name must not stay set once the host stops the server on it.

register_envs() folds SGL_CHUNKED_PREFIX_CACHE_THRESHOLD into SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD.
SGLang 1.0 then stopped the launch anyway: validate_removed_options refuses every legacy `SGL_`
spelling of a registered field that is still in the environment. The 1.0.0 image answered seven
launches of the model comparison with "Environment variable SGL_CHUNKED_PREFIX_CACHE_THRESHOLD was
removed in SGLang 1.0". tests/runtime/hyv4_legacy_env.py covers the values; this one needs no card.
"""

import os
import sys
import unittest
from unittest.mock import patch


class LegacyEnvironmentNames(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from hcu_sglang import environ
        except ImportError as exc:  # the host sglang or another dependency is not installed here
            raise unittest.SkipTest("hcu_sglang cannot be imported: %s" % exc)
        cls.environ = environ

    def fold(self, legacy, current):
        """register_envs() with only the legacy name set: the current value, and whether the old name stays."""
        with patch.dict(os.environ):
            os.environ.pop(current, None)
            os.environ[legacy] = "7"
            self.environ.register_envs()
            return os.environ.get(current), legacy in os.environ

    def test_the_sgl_prefix_does_not_stay_in_an_environment_the_host_refuses(self):
        host = sys.modules.get("sglang.srt.environ")  # imported by hcu_sglang.environ above
        if host is None or not hasattr(host, "REMOVED_ENVS"):
            self.skipTest("this host SGLang does not stop on removed environment names")
        self.assertTrue(hasattr(host.envs, "SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD"))
        self.assertEqual(
            self.fold("SGL_CHUNKED_PREFIX_CACHE_THRESHOLD", "SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD"),
            ("7", False),
        )

    def test_a_legacy_name_the_host_keeps_is_copied_and_left_in_place(self):
        self.assertEqual(self.fold("SGLANG_NSA_FUSE_TOPK", "SGLANG_DSA_FUSE_TOPK"), ("7", True))


if __name__ == "__main__":
    unittest.main()
