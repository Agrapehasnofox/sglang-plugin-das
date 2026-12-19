# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The query the kpool indexer hands its paged top-k is INT8 on HCU, under both schedulings.

The compressed index-K cache of the kpool indexer is INT8 with an FP32 scale: its write-cache kernels
quantize the compressed keys to int8. lightop's paged MQA logits answers an int8 query for an int8 cache
and stops on anything else (csrc/mqa_logits/paged/paged_mqa_logits.cu, "kv_is_int8 ? q_is_int8 :
(q_is_fp8 || q.scalar_type() == torch::kBFloat16)"). The sequential scheduling quantized the query; the
dual-stream one, which is what a graph capture runs, still passed the bf16 query on HCU. With the CI's own
command for GLM-5.3-Flash-Channel-FP8 TP8 (EAGLE, --attention-backend dsa) the first target-verify capture
died there on 2026-12-19, once the startup failure before it was gone.

The two paths are run here from their source on tensor stand-ins, down to the kernel call, which is
replaced by its dtype rule.
"""

import ast
import functools
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest import mock

KPOOL = Path(__file__).resolve().parents[1] / "hcu_sglang/layers/attention/glm5_next/kpool"
INDEXER = KPOOL / "indexer.py"
KERNELS = KPOOL / "kernels.py"
METHODS = (
    "_forward_cuda_target_verify",
    "_get_topk_paged_verify",
    "forward_cuda",
    "_forward_cuda_impl",
    "_get_topk_paged",
)


class Tensor:
    """Shape and dtype are all the two paths ask of a tensor before the kernel."""

    def __init__(self, shape, dtype):
        self.shape, self.dtype = tuple(shape), dtype

    def dim(self):
        return len(self.shape)

    def __getitem__(self, item):  # a slice or an index on the leading axis
        if isinstance(item, int):
            return Tensor(self.shape[1:], self.dtype)
        stop = self.shape[0] if item.stop is None else min(item.stop, self.shape[0])
        return Tensor((max(stop, 0),) + self.shape[1:], self.dtype)

    def unsqueeze(self, axis):
        shape = list(self.shape)
        shape.insert(axis, 1)
        return Tensor(shape, self.dtype)

    def squeeze(self, axis):
        shape = list(self.shape)
        if shape[axis] == 1:
            del shape[axis]
        return Tensor(shape, self.dtype)

    def float(self):
        return Tensor(self.shape, "float32")

    def view(self, *args):
        if len(args) == 1 and isinstance(args[0], str):
            return Tensor(self.shape, args[0])
        return Tensor(args, self.dtype)


class KernelReached(Exception):
    """The path got as far as the paged logits kernel."""


class PagedLogitsKernel:
    """lightop's dtype rule at the entry of paged_mqa_logits; the arithmetic after it is not stood in for."""

    def __init__(self):
        self.seen = []

    def paged_mqa_logits(self, q, kv, weights, *rest):
        self.seen.append((q.dtype, kv.dtype))
        q_is_fp8 = q.dtype in ("float8_e4m3", "float8_e5m2")
        kv_is_int8 = kv.dtype == "int8"
        if not (
            kv_is_int8
            and q.dtype == "int8"
            or not kv_is_int8
            and (q_is_fp8 or q.dtype == "bfloat16")
        ):
            raise AssertionError(
                "Assertion error (paged_mqa_logits): kv_is_int8 ? q_is_int8 : "
                "(q_is_fp8 || q.scalar_type() == torch::kBFloat16)"
            )
        raise KernelReached()


def methods():
    """The four methods of IndexerKPool as plain functions, to be run in a namespace of the caller's stand-ins."""
    tree = ast.parse(INDEXER.read_text(encoding="utf-8"))
    owner = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "IndexerKPool")
    wanted = [n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
    assert sorted(n.name for n in wanted) == sorted(METHODS)
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    return compile(
        ast.fix_missing_locations(ast.Module(body=[future, *wanted], type_ignores=[])),
        str(INDEXER),
        "exec",
    )


class Stream:
    def __init__(self, log):
        self.log = log

    def wait_stream(self, other):
        self.log.append("wait")


class Scene:
    """One decode-sized batch: 2 requests, 4 draft tokens each, on a 64-token index page."""

    rows, requests, draft_tokens = 8, 2, 4

    def __init__(self, kernel, dual_stream):
        self.kernel, self.log = kernel, []
        current, alt = Stream(self.log), Stream(self.log)
        plan = SimpleNamespace(
            num_draft_tokens=self.draft_tokens,
            max_closed_pools=1,
            write_loc=Tensor((self.requests,), "int32"),
            req=Tensor((self.requests,), "int32"),
            write_start=Tensor((self.requests,), "int32"),
            tail_logical_start=Tensor((self.requests,), "int32"),
            effective_n_per_batch=None,
            pool_seqlens_per_q=Tensor((self.rows,), "int32"),
            seqlens_per_q=Tensor((self.rows,), "int32"),
            paged_page_table=Tensor((self.rows, 3), "int32"),
        )
        self.metadata = SimpleNamespace(
            attn_metadata=SimpleNamespace(kpool_write_plan=plan),
            get_page_table_64=lambda: Tensor((self.requests, 6), "int32"),
            get_seqlens_int32=lambda: Tensor((self.requests,), "int32"),
        )
        mode = SimpleNamespace(
            is_extend_without_speculative=lambda: False,
            is_decode_or_idle=lambda: True,
            is_target_verify=lambda: False,
            is_draft_extend_v2=lambda: False,
        )
        self.forward_batch = SimpleNamespace(
            seq_lens_cpu=[70, 130],
            forward_mode="decode",
            out_cache_loc=Tensor((self.rows,), "int64"),
            attn_cp_metadata=None,
        )
        self.indexer = SimpleNamespace(
            alt_stream=alt,
            current_stream=current,
            head_dim=128,
            index_topk=2048,
            index_kpool=2,
            dsa_enable_prefill_cp=False,
            index_kpool_compress_ape=Tensor((2, 128), "float32"),
            scale_fmt=None,
            _get_q_k_bf16=lambda *args, **kwargs: (
                Tensor((self.rows, 64, 128), "bfloat16"),
                Tensor((self.rows, 128), "bfloat16"),
                None,
            ),
            _compute_gate_score_if_missing=lambda x, gate: Tensor((self.rows, 1), "float32"),
            _get_logits_head_gate=lambda x, q_scale: Tensor((self.rows, 64, 1), "float32"),
            _get_bf16_logits_head_gate=lambda x: Tensor((self.rows, 64, 1), "float32"),
            _compress_write_decode=lambda **kwargs: self.log.append("compress"),
            _get_kpool_decode_metadata=lambda *args: (
                Tensor((self.requests,), "int32"),
                Tensor((self.requests, 3), "int32"),
                None,
            ),
        )
        pool = SimpleNamespace(
            index_page_size=64,
            get_compress_tail_buffers=lambda layer_id: (
                Tensor((self.requests, 8, 128), "bfloat16"),
                Tensor((self.requests, 8), "float32"),
            ),
            get_index_k_with_scale_buffer=lambda layer_id: Tensor((4096, 64 * 132), "uint8"),
        )
        triton_kernel = ModuleType("hcu_sglang.layers.attention.glm5_next.triton_kernel")
        triton_kernel.act_quant = lambda query, block_size, scale_fmt: (
            Tensor(query.shape, "float8_e4m3"),
            Tensor(query.shape[:-1] + (1,), "float32"),
        )
        lightop = ModuleType("lightop")
        lightop.gemmopt = SimpleNamespace(paged_mqa_logits=kernel.paged_mqa_logits)
        torch = SimpleNamespace(
            int8="int8",
            cuda=SimpleNamespace(
                current_stream=lambda: current,
                stream=lambda stream: _OnStream(stream),
            ),
        )
        self.globals = dict(
            torch=torch,
            Optional=__import__("typing").Optional,
            get_token_to_kv_pool=lambda: pool,
            get_attn_backend=lambda: SimpleNamespace(
                get_indexer_metadata=lambda layer_id, batch: self.metadata
            ),
            get_kpool_write_buffer=lambda pool, layer_id: object(),
            kpool_write_tail_and_maybe_compress=lambda **kwargs: self.log.append("compress"),
            commit_kpool_write_buffer=lambda pool, layer_id, write_loc: None,
            _ensure_min_heads=lambda query: query,
            is_hcu=lambda: True,
            is_hip=lambda: False,
            is_npu=lambda: False,
            effective_forward_mode=lambda batch: mode,
            is_in_breakable_cuda_graph=lambda: False,  # a decode batch of the decode graph
            get_is_capture_mode=lambda: dual_stream,
            DUAL_STREAM_TOKEN_THRESHOLD=1024,
            dsa_use_prefill_cp=lambda batch, enabled: False,
            per_token_quant_int8=lambda query: (
                Tensor(query.shape, "int8"),
                Tensor(query.shape[:-1] + (1,), "float32"),
            ),
        )
        self.modules = {
            "hcu_sglang.layers.attention.glm5_next.triton_kernel": triton_kernel,
            "lightop": lightop,
        }


class _OnStream:
    def __init__(self, stream):
        self.stream = stream

    def __enter__(self):
        return self.stream

    def __exit__(self, *exc):
        return False


class KPoolPagedQueryTests(unittest.TestCase):
    def run_path(self, method, dual_stream):
        """(query dtype, cache dtype) the paged logits kernel was given by ``method``."""
        kernel = PagedLogitsKernel()
        scene = Scene(kernel, dual_stream)
        namespace = dict(scene.globals)
        exec(methods(), namespace)
        for name in ("_get_topk_paged_verify", "_get_topk_paged", "_forward_cuda_impl"):
            setattr(scene.indexer, name, functools.partial(namespace[name], scene.indexer))
        with mock.patch.dict(sys.modules, scene.modules):
            with self.assertRaises(KernelReached):
                if method == "_forward_cuda_target_verify":
                    namespace[method](
                        scene.indexer,
                        Tensor((scene.rows, 7168), "bfloat16"),
                        Tensor((scene.rows, 128), "bfloat16"),
                        Tensor((scene.rows,), "int64"),
                        scene.forward_batch,
                        0,
                        scene.metadata,
                        enable_dual_stream=dual_stream,
                    )
                else:
                    namespace[method](
                        scene.indexer,
                        Tensor((scene.requests, 7168), "bfloat16"),
                        Tensor((scene.requests, 128), "bfloat16"),
                        Tensor((scene.requests,), "int64"),
                        scene.forward_batch,
                        0,
                    )
        return kernel.seen

    def test_verify_hands_the_paged_logits_an_int8_query_under_both_schedulings(self):
        for dual_stream in (True, False):
            with self.subTest(dual_stream=dual_stream):
                self.assertEqual(
                    self.run_path("_forward_cuda_target_verify", dual_stream), [("int8", "int8")]
                )

    def test_decode_hands_the_paged_logits_an_int8_query_under_both_schedulings(self):
        for captured in (True, False):
            with self.subTest(captured=captured):
                self.assertEqual(self.run_path("forward_cuda", captured), [("int8", "int8")])

    def test_the_compressed_cache_the_query_must_match_is_written_as_int8(self):
        # The premise of the two cases above: no write-cache kernel of the kpool quantizes to fp8.
        tree = ast.parse(KERNELS.read_text(encoding="utf-8"))
        used = sorted(
            node.func.id
            for function in tree.body
            if isinstance(function, ast.FunctionDef)
            for node in ast.walk(function)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id.startswith("_hadamard_quantize_")
        )
        self.assertEqual(used, ["_hadamard_quantize_int8", "_hadamard_quantize_int8"])


if __name__ == "__main__":
    unittest.main()
