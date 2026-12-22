from __future__ import annotations

import os

from hcu_sglang.utils.detection import is_hcu


def requested():
    if "SGLANG_USE_DEEPGEMM_MOE" in os.environ:
        from sglang.srt.utils import get_bool_env_var

        if not get_bool_env_var("SGLANG_USE_DEEPGEMM_MOE"):
            return False
    if not is_hcu():
        return False
    from sglang.srt.layers.moe import get_moe_a2a_backend, get_moe_runner_backend

    if not get_moe_a2a_backend().is_deepep():
        return False
    runner = get_moe_runner_backend()
    if runner.is_deep_gemm():
        return True
    is_auto = getattr(runner, "is_auto", None)
    if not (callable(is_auto) and is_auto()):
        return False
    from hcu_sglang.layers.moe.backend_selection import will_use_aiter_moe

    return not will_use_aiter_moe()
