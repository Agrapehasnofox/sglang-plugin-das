from types import SimpleNamespace
import unittest

import torch

from hcu_sglang.environ import register_envs

register_envs()
from hcu_sglang.layers.moe import topk_source


class TestDsv41FusedStaticRemapPad(unittest.TestCase):
    def test_fused_kernel_matches_reference_matrix(self):
        if not torch.cuda.is_available():
            self.skipTest("requires HCU/CUDA device")
        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(42)
        E = 384
        K = 6
        for m in (6, 48, 192):
            for id_dtype in (torch.int32, torch.int64):
                for map_dtype in (torch.int32, torch.int64):
                    for zero_weights in (False, True):
                        phys_map = torch.randperm(E, device=device, generator=gen).to(map_dtype)
                        ids = torch.randint(0, E, (m, K), device=device, generator=gen, dtype=id_dtype)
                        weights = torch.randn((m, K), device=device, generator=gen, dtype=torch.float32)
                        n_valid = torch.tensor([max(0, m - 2)], device=device, dtype=torch.int32)

                        ref_ids = ids.clone()
                        ref_weights = weights.clone()
                        valid_rows = torch.arange(m, device=device)[:, None] < n_valid
                        ref_ids = torch.where(valid_rows, phys_map[ref_ids.clamp(min=0)], phys_map[0]).to(id_dtype)
                        if zero_weights:
                            ref_weights = torch.where(valid_rows, ref_weights, torch.zeros_like(ref_weights))

                        got_ids = ids.clone()
                        got_weights = weights.clone()
                        ok = topk_source._fused_hip_static_remap_and_pad(
                            got_ids, got_weights, phys_map, n_valid, zero_weights=zero_weights
                        )
                        self.assertTrue(ok)
                        self.assertTrue(torch.equal(got_ids, ref_ids))
                        if zero_weights:
                            self.assertTrue(torch.equal(got_weights, ref_weights))

    def test_post_process_topk_ids_wires_fused_static_path(self):
        if not torch.cuda.is_available():
            self.skipTest("requires HCU/CUDA device")
        from sglang.srt.layers.moe.topk import TopKConfig
        from sglang.srt.plugins.hook_registry import HookRegistry

        HookRegistry.reset()
        import hcu_sglang
        hcu_sglang.register()
        HookRegistry.apply_hooks()

        device = torch.device("cuda")
        phys_map = torch.arange(384, device=device, dtype=torch.int64).flip(0)
        info = SimpleNamespace(
            ep_dispatch_algorithm="static",
            partial_logical_to_rank_dispatch_physical_map=phys_map,
        )
        ids = torch.randint(0, 384, (16, 6), device=device, dtype=torch.int32)
        weights = torch.ones((16, 6), device=device, dtype=torch.float32)
        n_valid = torch.tensor([12], device=device, dtype=torch.int32)
        # since SGLang 1.0 the shared-expert count is not a TopKConfig field (it comes from the model)
        cfg = TopKConfig(top_k=6)
        from sglang.srt.layers.moe.topk import _post_process_topk_ids

        orig_remap = topk_source.is_expert_remapping_enabled
        topk_source.is_expert_remapping_enabled = lambda: True
        try:
            out_ids, out_w, _ = _post_process_topk_ids(
                topk_ids=ids.clone(),
                topk_weights=weights.clone(),
                router_logits=torch.empty((16, 384), device=device, dtype=torch.float32),
                topk_config=cfg,
                layer_id=0,
                num_token_non_padded=n_valid,
                expert_location_dispatch_info=info,
            )
        finally:
            topk_source.is_expert_remapping_enabled = orig_remap
        self.assertTrue(torch.equal(out_ids[:12], phys_map[ids[:12].long()].to(torch.int32)))
        self.assertTrue(torch.all(out_ids[12:] == phys_map[0]))
        self.assertTrue(torch.all(out_w[12:] == 0))
