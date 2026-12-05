import unittest
from types import SimpleNamespace as S
from unittest.mock import patch

import torch
from hcu_sglang.compat.aiter import bootstrap_aiter_compat

bootstrap_aiter_compat()
from hcu_sglang.environ import register_envs

register_envs()
from hcu_sglang.mem_cache import hcu_v4_integration as I
from sglang.kernels.ops.kvcache import hicache as K
from sglang.srt.mem_cache import memory_pool_host as H
from sglang.srt.plugins.hook_registry import HookRegistry


class V4HiCacheAutoTests(unittest.TestCase):
    def test_plugin_leaves_official_writeback_initializers_unhooked(self):
        with patch.object(HookRegistry, "register") as register:
            I.register_hooks()
        targets = [call.args[0] for call in register.call_args_list]
        for name in ("DeepSeekV4PagedHostPool", "DeepSeekV4StateHostPool"):
            self.assertNotIn(
                "sglang.srt.mem_cache.memory_pool_host."
                + name + "._init_write_back_staging_buffers",
                targets,
            )

    def test_official_jit_probe_load_success_and_failure(self):
        for size in (149760, 17408, 74880, 8704):
            for succeeds in (True, False):
                with self.subTest(size=size, succeeds=succeeds):
                    with patch.object(
                        K, "_jit_hicache_staged_module",
                        side_effect=None if succeeds else RuntimeError("test load failure"),
                    ) as load:
                        self.assertEqual(
                            K.can_use_write_back_jit_kernel(element_size=size), succeeds
                        )
                        load.assert_called_once()
        with patch.object(K, "_jit_hicache_staged_module") as load:
            self.assertFalse(K.can_use_write_back_jit_kernel(element_size=17))
            load.assert_not_called()

    def test_official_page_first_writeback_automatic_selection(self):
        for cls, size_name in (
            (H.DeepSeekV4PagedHostPool, "item_bytes"),
            (H.DeepSeekV4StateHostPool, "state_page_bytes"),
        ):
            for use_jit in (True, False):
                with self.subTest(pool=cls.__name__, use_jit=use_jit):
                    host = torch.zeros(4, 3, 32, dtype=torch.uint8)
                    ptrs = torch.zeros(3, dtype=torch.uint64)
                    indices = torch.tensor([1, 3], dtype=torch.int64)
                    pool = S(
                        layout="page_first", layer_num=3, slot_page_size=1,
                        page_aligned_only=True, device_ptrs=ptrs, kv_buffer=host,
                        num_host_pages=4, dtype=torch.uint8, gpu_device="cpu",
                        can_use_write_back_jit=False,
                        _has_transfer_indices=lambda *args: True,
                        _to_page_indices=lambda value: value,
                    )
                    setattr(pool, size_name, 32)
                    platform = S(capabilities=S(hicache_device_kernels=True))
                    with patch.object(H, "current_platform", platform), \
                         patch.object(H, "_is_cuda", True), \
                         patch.object(H, "can_use_write_back_jit_kernel", return_value=use_jit) as probe:
                        cls._init_write_back_staging_buffers(pool)
                    probe.assert_called_once_with(element_size=32)
                    self.assertEqual(pool.can_use_write_back_jit, use_jit)
                    self.assertIsNotNone(pool.staging_buffer)
                    with patch.object(H, "jit_transfer_hicache_all_layer_mla_staged_lf_pf") as jit, \
                         patch.object(H, "transfer_kv_all_layer_mla_lf_pf") as aot:
                        cls.backup_from_device_all_layer(pool, None, indices, indices, "kernel")
                        if use_jit:
                            jit.assert_called_once_with(
                                ptr_src=ptrs, src_indices=indices, dst_indices=indices,
                                staging=pool.staging_buffer, dst=host,
                                page_size=1, element_size=32,
                            )
                            aot.assert_not_called()
                        else:
                            jit.assert_not_called()
                            aot.assert_called_once_with(
                                src_layers=ptrs, dst=host,
                                src_indices=indices, dst_indices=indices,
                                item_size=32, dst_layout_dim=96, num_layers=3,
                            )


if __name__ == "__main__":
    unittest.main()
