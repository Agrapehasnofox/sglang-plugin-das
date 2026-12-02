# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class HiSparseHostRegistrationTests(unittest.TestCase):
    def _run_register(self, *, infra_available: bool, fail_on_register: bool = False):
        from hcu_sglang.mem_cache import hisparse_host_registration as mod

        registered = []
        unregister = Mock(return_value=[])
        cudart = SimpleNamespace()

        def fake_register(c, buf, limit, hugepage, out):
            self.assertIs(c, cudart)
            self.assertEqual(limit, 16 * 1024**2)
            self.assertEqual(hugepage, 2 * 1024**2)
            out.append((0x1000, 0x2000))
            registered.append((buf, limit))
            if fail_on_register:
                raise RuntimeError("boom")

        env_mod = ModuleType("sglang.srt.environ")
        env_mod.envs = SimpleNamespace(
            SGLANG_HUGEPAGE_SIZE=SimpleNamespace(get=lambda: 2 * 1024**2)
        )
        common_mod = ModuleType("sglang.srt.mem_cache.pool_host.common")
        common_mod._CUDA_HOST_REGISTERED_RANGES_ATTR = "_hcu_reg_ranges"
        common_mod._cuda_host_unregister_ranges = unregister
        torch_mod = ModuleType("torch")
        torch_mod.cuda = SimpleNamespace(cudart=lambda: cudart)

        adapter_pkg = ModuleType("hcu_adapter")
        modules = {
            "torch": torch_mod,
            "sglang": ModuleType("sglang"),
            "sglang.srt": ModuleType("sglang.srt"),
            "sglang.srt.environ": env_mod,
            "sglang.srt.mem_cache": ModuleType("sglang.srt.mem_cache"),
            "sglang.srt.mem_cache.pool_host": ModuleType("sglang.srt.mem_cache.pool_host"),
            "sglang.srt.mem_cache.pool_host.common": common_mod,
            "hcu_adapter": adapter_pkg,
        }
        if infra_available:
            infra_pkg = ModuleType("hcu_adapter.infra")
            dtk_mod = ModuleType("hcu_adapter.infra.mapped_host_dtk")
            dtk_mod.register_mapped_host_chunks = fake_register
            modules["hcu_adapter.infra"] = infra_pkg
            modules["hcu_adapter.infra.mapped_host_dtk"] = dtk_mod
            modules["hcu_adapter.mapped_host_dtk"] = None
        else:
            dtk_mod = ModuleType("hcu_adapter.mapped_host_dtk")
            dtk_mod.register_mapped_host_chunks = fake_register
            modules["hcu_adapter.infra"] = None
            modules["hcu_adapter.infra.mapped_host_dtk"] = None
            modules["hcu_adapter.mapped_host_dtk"] = dtk_mod

        buf = SimpleNamespace()
        token = mod._chunk_limit_bytes.set(16 * 1024**2)
        try:
            with patch.dict("sys.modules", modules):
                if fail_on_register:
                    with self.assertRaisesRegex(RuntimeError, "boom"):
                        mod.around_cuda_host_register(Mock(), buf)
                    unregister.assert_called_once()
                else:
                    mod.around_cuda_host_register(Mock(), buf)
                    self.assertEqual(buf._hcu_reg_ranges, [(0x1000, 0x2000)])
                    self.assertEqual(len(registered), 1)
        finally:
            mod._chunk_limit_bytes.reset(token)

    def test_prefers_adapter_main_infra_mapped_host_dtk(self):
        self._run_register(infra_available=True)

    def test_falls_back_to_adapter_release_mapped_host_dtk(self):
        self._run_register(infra_available=False)

    def test_rolls_back_registered_ranges_on_failure(self):
        self._run_register(infra_available=True, fail_on_register=True)


class MooncakeDcpPackingTests(unittest.TestCase):
    def test_caps_pack_buffer_bytes_within_context(self):
        from hcu_sglang.disagg import mooncake_dcp_packing as mod

        self.assertEqual(mod.around_dcp_pack_buffer_bytes(lambda: 100), 100)
        token = mod._pack_limit_bytes.set(32)
        try:
            self.assertEqual(mod.around_dcp_pack_buffer_bytes(lambda: 100), 32)
            self.assertEqual(mod.around_dcp_pack_buffer_bytes(lambda: 16), 16)
        finally:
            mod._pack_limit_bytes.reset(token)

    def test_splits_large_dcp_transfer_into_bounded_batches(self):
        from hcu_sglang.disagg import mooncake_dcp_packing as mod

        calls = []

        def fake_orig(self_obj, sid, prefill_idx, dst_ptrs, dst_idx, **kw):
            calls.append((list(prefill_idx), kw["src_page_offset"], kw["num_kv_tokens"]))
            return 0

        mgr = SimpleNamespace(
            enable_custom_mem_pool=False,
            kv_args=SimpleNamespace(page_size=4, num_draft_entries=0),
        )
        pack_buf = SimpleNamespace(get_size=lambda: 16)
        with patch.object(mod, "_bounded_packing_enabled", return_value=True):
            rc = mod.around_send_kvcache_dcp(
                fake_orig,
                mgr,
                "sid",
                [10, 11, 12, 13, 14],
                [],
                [],
                pack_buffer=pack_buf,
                num_kv_tokens=20,
                dst_dcp_size=2,
                dcp_token_item_lens=[4],
                src_page_offset=3,
            )
        self.assertEqual(rc, 0)
        # bytes_per_page = ceil(4/2)*4 = 8; pages_per_batch = 16 // 8 = 2 -> 8 tokens/batch
        self.assertEqual(calls, [([10, 11], 3, 8), ([12, 13], 5, 8), ([14], 7, 4)])


class GrammarSyncTests(unittest.TestCase):
    def test_syncs_ready_intersection_and_failed_union_across_cp_ranks(self):
        from hcu_sglang import grammar_sync as mod

        def fake_all_gather(out, local, group=None):
            out[:] = [({1, 2, 3}, {9}), ({2, 3, 4}, {8})]

        dist_mod = ModuleType("torch.distributed")
        dist_mod.all_gather_object = fake_all_gather
        torch_mod = ModuleType("torch")
        torch_mod.distributed = dist_mod

        rt_mod = ModuleType("sglang.srt.runtime_context")
        rt_mod.get_parallel = lambda: SimpleNamespace(
            attn_dp_enabled=True,
            attn_cp_size=2,
            attn_cp_group=SimpleNamespace(world_size=2, cpu_group="cpu"),
        )
        orig = Mock(return_value="ok")
        self_obj = SimpleNamespace(pp_rank=0)

        with (
            patch.object(mod, "is_hcu", return_value=True),
            patch.dict(
                "sys.modules",
                {
                    "torch": torch_mod,
                    "torch.distributed": dist_mod,
                    "sglang": ModuleType("sglang"),
                    "sglang.srt": ModuleType("sglang.srt"),
                    "sglang.srt.runtime_context": rt_mod,
                },
            ),
        ):
            res = mod.around_pp_sync_ready_failed(orig, self_obj, {1, 2, 3}, {9})
        self.assertEqual(res, "ok")
        orig.assert_called_once_with(self_obj, {2, 3}, {8, 9})


if __name__ == "__main__":
    unittest.main()
