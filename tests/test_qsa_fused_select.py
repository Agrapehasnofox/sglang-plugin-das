import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "qsa_select_test_target", ROOT / "hcu_sglang/models/qwen/qsa_select.py")
S = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = S
SPEC.loader.exec_module(S)

BF16 = object()
INT32 = object()
INT64 = object()


class Tensor:
    def __init__(self, shape, dtype=BF16, cuda=True):
        self.shape = tuple(shape)
        self.dtype = dtype
        self.is_cuda = cuda
        self.device = SimpleNamespace(index=0)

    def dim(self):
        return len(self.shape)

    def numel(self):
        total = 1
        for size in self.shape:
            total *= size
        return total

    def to(self, **_):
        return self

    def contiguous(self):
        return self

    def __getitem__(self, _):
        return self


def fake_torch():
    return SimpleNamespace(
        bfloat16=BF16, int32=INT32, int64=INT64,
        arange=lambda n, dtype=None, device=None: Tensor((n,), dtype),
    )


def fake_envs(fused=True, decode_impl="native-paged"):
    return SimpleNamespace(envs=SimpleNamespace(
        SGLANG_HCU_QSA_FUSED_SELECT=SimpleNamespace(get=lambda: fused),
        SGLANG_HCU_QSA_DECODE_IMPL=SimpleNamespace(get=lambda: decode_impl),
    ))


def fake_flash_attn(fn):
    """Module tree that satisfies ``from flash_attn.flash_attn_interface import``."""
    interface = SimpleNamespace(qsa_paged_select_tokens_func=fn)
    package = SimpleNamespace(flash_attn_interface=interface)
    package.__path__ = []
    return {"flash_attn": package,
            "flash_attn.flash_attn_interface": interface}


def fake_detection(arch="gfx936"):
    return SimpleNamespace(
        is_hcu=lambda: True,
        get_gcn_arch=lambda index: arch + ":sramecc+:xnack-",
    )


def indexer(heads=4, head_dim=128, budget=2048, ratio=4, kv_heads=1):
    return SimpleNamespace(
        index_n_heads=heads, index_kv_heads=kv_heads,
        index_head_dim=head_dim, token_topk=budget, compress_ratio=ratio,
    )


def decode_inputs(rows=2, extra_heads=4, page_dim=128, ratio=4):
    q = Tensor((rows, extra_heads, page_dim))
    cache = Tensor((8, 16, 1, page_dim))
    table = Tensor((rows, 4))
    lengths = Tensor((rows,), INT32)
    positions = Tensor((rows,), INT64)
    seqlens = Tensor((rows,), INT32)
    return q, cache, table, lengths, positions, seqlens


class EligibleTests(unittest.TestCase):
    def check(self, fused=True, impl="native-paged", arch="gfx936", **overrides):
        idx = indexer(**{k: v for k, v in overrides.items()
                         if k in ("heads", "head_dim", "budget", "ratio", "kv_heads")})
        rows = overrides.get("rows", 2)
        q, cache, table, lengths, positions, seqlens = decode_inputs(
            rows=rows, extra_heads=overrides.get("extra_heads", 4),
            page_dim=overrides.get("page_dim", 128))
        modules = {
            "torch": fake_torch(),
            "sglang.srt.environ": fake_envs(fused, impl),
            "hcu_sglang.utils.detection": fake_detection(arch),
        }
        with patch.dict(sys.modules, modules):
            return S.eligible(idx, q, cache, table, lengths, positions, seqlens,
                              overrides.get("max_model_len", 262144))

    def test_matching_contract_is_eligible(self):
        self.assertTrue(self.check())

    def test_padded_query_heads_are_eligible(self):
        self.assertTrue(self.check(extra_heads=8))

    def test_non_gfx936_keeps_upstream(self):
        self.assertFalse(self.check(arch="gfx938"))

    def test_triton_decode_impl_keeps_upstream(self):
        self.assertFalse(self.check(impl="triton"))

    def test_fp8_compressed_cache_keeps_upstream(self):
        idx = indexer()
        q, cache, table, lengths, positions, seqlens = decode_inputs()
        cache.dtype = object()
        modules = {"torch": fake_torch(), "sglang.srt.environ": fake_envs(),
                   "hcu_sglang.utils.detection": fake_detection()}
        with patch.dict(sys.modules, modules):
            self.assertFalse(S.eligible(idx, q, cache, table, lengths,
                                        positions, seqlens, 262144))

    def test_host_query_keeps_upstream(self):
        idx = indexer()
        q, cache, table, lengths, positions, seqlens = decode_inputs()
        q.is_cuda = False
        modules = {"torch": fake_torch(), "sglang.srt.environ": fake_envs(),
                   "hcu_sglang.utils.detection": fake_detection()}
        with patch.dict(sys.modules, modules):
            self.assertFalse(S.eligible(idx, q, cache, table, lengths,
                                        positions, seqlens, 262144))

    def test_short_context_keeps_upstream(self):
        self.assertFalse(self.check(max_model_len=511))
        self.assertTrue(self.check(max_model_len=512))

    def test_multi_kv_head_indexer_keeps_upstream(self):
        self.assertFalse(self.check(kv_heads=2))

    def test_ratio_mismatch_keeps_upstream(self):
        self.assertFalse(self.check(budget=2046))

    def test_row_mismatch_keeps_upstream(self):
        idx = indexer()
        q, cache, table, lengths, positions, seqlens = decode_inputs()
        seqlens.shape = (3,)
        modules = {"torch": fake_torch(), "sglang.srt.environ": fake_envs(),
                   "hcu_sglang.utils.detection": fake_detection()}
        with patch.dict(sys.modules, modules):
            self.assertFalse(S.eligible(idx, q, cache, table, lengths,
                                        positions, seqlens, 262144))


class HookTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.sentinel = object()

    def original(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.sentinel

    def run_hook(self, env, **kwargs):
        idx = indexer()
        q, cache, table, lengths, positions, seqlens = decode_inputs()
        args = (idx, q, cache, table, lengths, 262144, positions, seqlens)
        with patch.dict(sys.modules, {
            "torch": fake_torch(),
            "sglang.srt.environ": env,
            "hcu_sglang.utils.detection": fake_detection(),
        }):
            return S.around_select_decode_tokens(self.original, *args, **kwargs)

    def test_disabled_flag_delegates_with_defer_kwarg(self):
        result = self.run_hook(fake_envs(fused=False), defer_expansion=True)
        self.assertIs(result, self.sentinel)
        self.assertEqual(self.calls[-1][1], {"defer_expansion": True})

    def test_triton_decode_delegates(self):
        result = self.run_hook(fake_envs(decode_impl="triton"), defer_expansion=False)
        self.assertIs(result, self.sentinel)
        self.assertEqual(self.calls[-1][1], {"defer_expansion": False})

    def test_missing_optional_export_delegates(self):
        modules = {"flash_attn": SimpleNamespace(flash_attn_interface=SimpleNamespace())}
        with patch.dict(sys.modules, modules):
            result = self.run_hook(fake_envs(), defer_expansion=True)
        self.assertIs(result, self.sentinel)
        self.assertEqual(self.calls[-1][1], {"defer_expansion": True})

    def test_unexpected_contract_is_rejected(self):
        idx = indexer()
        q, cache, table, lengths, positions, seqlens = decode_inputs()
        modules = {"torch": fake_torch(),
                   **fake_flash_attn(lambda *a: Tensor((2, 10), INT32))}
        with patch.dict(sys.modules, modules):
            with self.assertRaises(RuntimeError):
                S.select(modules["flash_attn.flash_attn_interface"].qsa_paged_select_tokens_func,
                         idx, q, cache, table, positions, seqlens)

    def test_contract_width_and_dtype_are_enforced(self):
        idx = indexer()
        q, cache, table, lengths, positions, seqlens = decode_inputs()
        self.assertEqual(idx.token_topk + idx.compress_ratio - 1, 2051)
        modules = {"torch": fake_torch(),
                   **fake_flash_attn(lambda *a: Tensor((2, 2051), INT32))}
        with patch.dict(sys.modules, modules):
            self.assertIsNotNone(
                S.select(modules["flash_attn.flash_attn_interface"].qsa_paged_select_tokens_func,
                         idx, q, cache, table, positions, seqlens))


class SourceTests(unittest.TestCase):
    def test_fused_selector_supersedes_defer_expansion(self):
        text = (ROOT / "hcu_sglang/models/qwen/qsa_select.py").read_text()
        self.assertIn("defer_expansion", text)
        self.assertNotIn("if defer_expansion:\n        return False",
                         text.replace("\r\n", "\n"))

    def test_paged_sparse_attention_is_the_only_downstream_contract(self):
        text = (ROOT / "hcu_sglang/models/qwen/qsa_select.py").read_text()
        self.assertIn('envs.SGLANG_HCU_QSA_DECODE_IMPL.get() != "native-paged"', text)
