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


def fake_envs(deterministic=False, key_span=0):
    return SimpleNamespace(envs=SimpleNamespace(
        SGLANG_HCU_QSA_DETERMINISTIC=SimpleNamespace(get=lambda: deterministic),
        SGLANG_HCU_QSA_PREFILL_KEY_SPAN=SimpleNamespace(get=lambda: key_span),
        SGLANG_HCU_QSA_PREFILL_LOGITS_MIB=SimpleNamespace(get=lambda: 0),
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
    def check(self, arch="gfx936", **overrides):
        idx = indexer(**{k: v for k, v in overrides.items()
                         if k in ("heads", "head_dim", "budget", "ratio", "kv_heads")})
        rows = overrides.get("rows", 2)
        q, cache, table, lengths, positions, seqlens = decode_inputs(
            rows=rows, extra_heads=overrides.get("extra_heads", 4),
            page_dim=overrides.get("page_dim", 128))
        modules = {
            "torch": fake_torch(),
            "hcu_sglang.utils.detection": fake_detection(arch),
        }
        with patch.dict(sys.modules, modules):
            return S.eligible(idx, q, cache, table, lengths, positions, seqlens,
                              overrides.get("max_model_len", 262144))

    def test_matching_contract_is_eligible(self):
        self.assertTrue(self.check())

    def test_padded_query_heads_are_eligible(self):
        self.assertTrue(self.check(extra_heads=8))

    def test_paged_architectures(self):
        self.assertTrue(self.check(arch="gfx938:xnack-"))
        self.assertFalse(self.check(arch="gfx928"))

    def test_fp8_compressed_cache_keeps_upstream(self):
        idx = indexer()
        q, cache, table, lengths, positions, seqlens = decode_inputs()
        cache.dtype = object()
        modules = {"torch": fake_torch(),
                   "hcu_sglang.utils.detection": fake_detection()}
        with patch.dict(sys.modules, modules):
            self.assertFalse(S.eligible(idx, q, cache, table, lengths,
                                        positions, seqlens, 262144))

    def test_host_query_keeps_upstream(self):
        idx = indexer()
        q, cache, table, lengths, positions, seqlens = decode_inputs()
        q.is_cuda = False
        modules = {"torch": fake_torch(),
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
        modules = {"torch": fake_torch(),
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

    def run_hook(self, *, deterministic=False, **kwargs):
        idx = indexer()
        q, cache, table, lengths, positions, seqlens = decode_inputs()
        args = (idx, q, cache, table, lengths, 262144, positions, seqlens)
        with patch.dict(sys.modules, {
            "torch": fake_torch(),
            "hcu_sglang.utils.detection": fake_detection(),
            "sglang.srt.environ": fake_envs(deterministic),
        }):
            return S.around_select_decode_tokens(self.original, *args, **kwargs)

    def test_default_uses_fa_with_deferred_expansion(self):
        selected = Tensor((2, 2051), INT32)
        with patch.dict(sys.modules, fake_flash_attn(lambda *args: selected)):
            result = self.run_hook(defer_expansion=True)
        self.assertIs(result, selected)
        self.assertEqual(self.calls, [])

    def test_missing_package_delegates(self):
        with patch.dict(sys.modules, {"flash_attn": None}):
            result = self.run_hook(defer_expansion=True)
        self.assertIs(result, self.sentinel)
        self.assertEqual(self.calls[-1][1], {"defer_expansion": True})

    def test_missing_optional_export_delegates(self):
        modules = {"flash_attn": SimpleNamespace(flash_attn_interface=SimpleNamespace())}
        with patch.dict(sys.modules, modules):
            result = self.run_hook(defer_expansion=True)
        self.assertIs(result, self.sentinel)
        self.assertEqual(self.calls[-1][1], {"defer_expansion": True})

    def test_deterministic_flag_reaches_fa(self):
        values = []

        def selector(*args, deterministic=False):
            values.append(deterministic)
            return Tensor((2, 2051), INT32)

        with patch.dict(sys.modules, fake_flash_attn(selector)):
            self.run_hook()
            self.run_hook(deterministic=True)
        self.assertEqual(values, [False, True])
        self.assertEqual(self.calls, [])

    def test_old_fa_falls_back_only_with_opt_in(self):
        with patch.dict(sys.modules, fake_flash_attn(lambda *args: Tensor((2, 2051), INT32))):
            self.assertIsNot(self.run_hook(), self.sentinel)
            with self.assertLogs(S.__name__, level="WARNING"):
                result = self.run_hook(deterministic=True)
            self.assertIs(result, self.sentinel)

    def test_prefill_passes_deterministic_and_workspace(self):
        values = []

        def selector(*args, deterministic=False, max_seq_len=None, workspace_mib=None):
            values.append((deterministic, max_seq_len, workspace_mib))
            return Tensor((2, 2051), INT32)

        q, cache, table, _, positions, lengths = decode_inputs()
        q.ndim = 3
        positions.to = lambda _: positions
        cache.reshape = lambda *args: cache
        pool = SimpleNamespace(
            qsa_compressed_dtype=BF16, qsa_compressed_page_size=16,
            qsa_index_kv_heads=1, qsa_index_head_dim=128,
            get_qsa_compressed_k_buffer=lambda _: cache,
        )
        meta = SimpleNamespace(
            token_to_kv_pool=pool, is_cuda_graph=False, compress_ratio=4, block_topk=512,
            token_to_batch_idx=positions, get_seqlens_int32=lambda: lengths,
        )
        attention = SimpleNamespace(hcu_sparse_prefill=SimpleNamespace(page_table=table))
        with patch.dict(sys.modules, {
            **fake_flash_attn(selector), "torch": fake_torch(),
            "sglang.srt.environ": fake_envs(deterministic=True),
            "hcu_sglang.utils.detection": fake_detection(),
            "sglang.srt.runtime_context": SimpleNamespace(
                get_parallel=lambda: SimpleNamespace(attn_tp_size=1)),
        }):
            with patch.dict(sys.modules, {
                "hcu_sglang.utils.detection": fake_detection("gfx938"),
                "sglang.srt.environ": fake_envs(key_span=4096),
            }):
                self.assertIsNone(S.prefill_plan(meta, attention, positions, [250000]))
                self.assertIsNotNone(S.prefill_plan(meta, attention, positions, [32767]))
                sys.modules["sglang.srt.environ"] = fake_envs()
                self.assertIsNotNone(S.prefill_plan(meta, attention, positions, [250000]))
            plan = S.prefill_plan(meta, attention, positions, [4096, 2048])
            self.assertIsNotNone(plan)
            inputs = S.PagedPrefillInputs(plan, meta, 0, positions, self.original)
            S.select_prefill(self.original, indexer(), q, inputs, positions, lengths)
        self.assertEqual(values, [(True, 4096, 128)])
        self.assertEqual(self.calls, [])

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
