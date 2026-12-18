import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
from hcu_sglang.compat.aiter import bootstrap_aiter_compat

bootstrap_aiter_compat()
from hcu_sglang.environ import register_envs
register_envs()
from hcu_sglang.layers.attention.linear import kda_backend as P
P.register_hooks()
H = P.H


class StateRouterTests(unittest.TestCase):
    def test_legacy(self):
        pool = NS(mamba2_layer_cache=lambda layer: layer + 1)
        self.assertEqual(P._kda_layer_cache(NS(req_to_token_pool=pool), 9), 10)

    @unittest.skipUnless(hasattr(H.MambaAttnBackendBase, 'state_layer_cache'), 'legacy')
    def test_routed_state(self):
        router = Mock()
        view = NS(mamba2_layer_cache=lambda layer: layer)
        router.part_view.return_value = view
        router.read.return_value = NS(view=view, view_layer_id=3)
        ids = Mock()
        ids.state_ids.return_value = NS(ids=lambda slot: slot + 4)
        runner = NS(device='cpu', is_draft_worker=False, server_args=NS(enable_mis=False),
                    token_to_kv_pool=NS(layer_router=router), runner_ids=ids,
                    req_to_token_pool=NS(state_sub_pool='state', holds_state_slots=True))
        backend = object.__new__(P.K.KDAAttnBackend)
        with patch.object(H, 'get_spec', return_value=NS(speculative_eagle_topk=0)), \
             patch.object(H, 'get_memory', return_value=NS(enable_unified_memory=False)):
            H.MambaAttnBackendBase.__init__(backend, runner)
        self.assertEqual(backend.handoff_rows_list, [])
        self.assertEqual(backend._translate_mamba_indices(7), 11)
        self.assertEqual(P._kda_layer_cache(backend, 70), 3)
        router.read.assert_called_once_with(70, H.STATE_PART)


if __name__ == '__main__':
    unittest.main()
