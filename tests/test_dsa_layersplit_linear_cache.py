# SPDX-License-Identifier: Apache-2.0

import importlib.util
import inspect
import os
import sys
import unittest
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock, create_autospec, patch

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None

CACHE = Path(__file__).resolve().parents[1] / "hcu_sglang/mem_cache"
PAGE_BYTES = 64 * 132


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = module
    spec.loader.exec_module(module)
    return module


def inputs(n):
    keys = torch.arange(n * 128).to(torch.uint8).view(n, 128)
    keys[:, 0] = torch.arange(n).to(torch.uint8) + 1
    return keys.view(torch.float8_e4m3fn), torch.arange(1, n + 1, dtype=torch.float32)


class LinearIndexCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if torch is None:
            raise unittest.SkipTest("torch is required for linear index cache tests")
        root = os.getenv("SGLANG_SOURCE_ROOT")
        if root:
            source = Path(root) / "sglang"
        else:
            spec = importlib.util.find_spec("sglang")
            if spec is None:
                raise unittest.SkipTest("Set SGLANG_SOURCE_ROOT to the SGLang 1.0.0 package root")
            source = Path(next(iter(spec.submodule_search_locations)))
        tl = NS(constexpr=int)
        with patch.dict(
            sys.modules,
            {
                "triton": NS(jit=lambda fn: fn, language=tl),
                "triton.language": tl,
                "sglang.kernels.ops.quantization.fp8_kernel": NS(is_fp8_fnuz=lambda: False),
                "sglang.srt.layers.attention.dsa.utils": NS(
                    INDEXER_K_CACHE_PRESHUFFLE_TILE=16,
                    aiter_can_use_preshuffle_paged_mqa=lambda: True,
                ),
                "aiter.ops.cache": NS(cp_gather_indexer_k_quant_cache=Mock()),
                "sglang.srt.utils": NS(
                    is_hip=lambda: True, is_xpu=lambda: False, get_bool_env_var=Mock()
                ),
                "sglang.srt.constants": NS(GPU_MEMORY_TYPE_KV_CACHE="kv"),
                "sglang.srt.layers.cp.utils": NS(
                    get_layer_owner=Mock(), get_layer_shard_range=Mock()
                ),
                "sglang.srt.mem_cache.memory_pool": NS(
                    DSATokenToKVPool=object,
                    GPU_MEMORY_TYPE_KV_CACHE="kv",
                    RadixAttention=object,
                    get_tensor_size_bytes=Mock(),
                    maybe_detect_oob=Mock(),
                    unwrap_write_loc=Mock(),
                ),
                "sglang.srt.runtime_context": NS(get_parallel=Mock()),
                "hcu_sglang.utils.detection": NS(
                    is_hcu=lambda: True, is_hcu_native_fp8_supported=lambda: True
                ),
            },
        ):
            cls.ops = load(source / "kernels/ops/kvcache/dsa_index_k_cache.py")
            sys.modules["hcu_sglang.compat.cache_kernels"] = NS(dsa_index_k_cache=cls.ops)
            sys.modules["sglang.srt.layers.attention.dsa.hcu_int8_index_k_cache"] = None
            cls.mode = load(CACHE / "dsa_index_cache_mode.py")
            sys.modules["hcu_sglang.mem_cache.dsa_index_cache_mode"] = cls.mode
            cls.base = load(CACHE / "dsa_index_key_cache.py")
            sys.modules["hcu_sglang.mem_cache.dsa_index_key_cache"] = cls.base
            cls.split = load(CACHE / "dsa_cache_layer_split.py")

    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.assertTrue(self.ops._use_aiter_preshuffle)
        for name, impl in (
            ("_set_k_and_s_triton_kernel", self.write),
            ("_get_k_and_s_triton_kernel", self.read),
        ):
            kernel = MagicMock()
            fn = getattr(self.ops, name)
            kernel.arg_names = list(inspect.signature(fn).parameters)
            kernel.__getitem__.return_value = create_autospec(fn, side_effect=impl)
            self.stack.enter_context(patch.object(self.ops, name, kernel))
        self.get = self.stack.enter_context(patch.object(self.ops.GetKAndS, "execute"))
        self.put = self.stack.enter_context(patch.object(self.ops.SetKAndS, "execute"))
        self.triton = self.stack.enter_context(
            patch.object(self.ops.GetKAndS, "triton", wraps=self.ops.GetKAndS.triton)
        )

    def write(self, buf, scales, loc, k, s, stride, **params):
        names = self.ops._set_k_and_s_triton_kernel.arg_names
        page_arg = (
            {"BUF_PAGE_STRIDE": buf.stride(0)}
            if "BUF_PAGE_STRIDE" in names
            else {"BUF_NUMEL_PER_PAGE": PAGE_BYTES}
        )
        self.assertEqual(
            params,
            {
                "PAGE_SIZE": 64,
                **page_arg,
                "NUM_K_ELEMS_PER_TOKEN": 128,
                "S_OFFSET_NBYTES_IN_PAGE": 8192,
                "PRESHUFFLE_TILE": 0,
            },
        )
        self.assertEqual(buf.shape[1], PAGE_BYTES)
        self.assertEqual((loc.dtype, stride), (torch.int64, 128))
        pages, offsets = loc // 64, loc % 64
        buf.view(torch.uint8)[:, :8192].view(-1, 64, 128)[pages, offsets] = k.view(torch.uint8)
        scales[pages, 2048 + offsets] = s.flatten()

    def read(self, *, buf_ptr, page_indices_ptr, k_out_ptr, s_out_ptr, **params):
        names = self.ops._get_k_and_s_triton_kernel.arg_names
        if "buf_page_stride" in names:
            self.assertEqual(params["buf_page_stride"], buf_ptr.stride(0))
        else:
            self.assertTrue(buf_ptr.is_contiguous())
        self.assertEqual((params["page_size"], params["s_offset_in_page"]), (64, 8192))
        self.assertEqual(buf_ptr.shape[1], PAGE_BYTES)
        rows = buf_ptr[page_indices_ptr.flatten()]
        k_out_ptr.copy_(rows[:, :8192].reshape(-1, 128)[: len(k_out_ptr)])
        s_out_ptr.copy_(rows[:, 8192:].reshape(-1, 4)[: len(s_out_ptr)])

    def cache(self, size, split=True, mode="fp8_scaled", kpool=1):
        pool = object.__new__(self.split.LayerSplitDSATokenToKVPool)
        vars(pool).update(
            index_k_cache_mode=self.mode.IndexKCacheMode(mode),
            index_kpool=kpool,
            use_int8_index_k_cache=mode == "int8_scaled",
            page_size=size,
            index_page_size=64,
            index_head_dim=128,
            index_key_bytes_per_token=128,
            quant_block_size=128,
            index_k_with_scale_buffer_dtype=torch.uint8,
            index_k_buffer_dtype=torch.bfloat16,
            memory_saver_adapter=NS(region=nullcontext),
            custom_mem_pool=None,
            device="cpu",
            device_module=NS(Event=object),
            layer_shard_enabled=split,
            layer_shard_rank=0,
            layer_transfer_counter=None,
            indexer_layer_num=2,
            indexer_layer_ids=[0, 1],
            start_layer=0,
            _should_allocate_index_layer=lambda i: True,
            _is_layer_owned=lambda i: i == 0,
            _get_indexer_cache_index=lambda i: i,
            prefetch_kv_buffer=Mock(),
            _compact_index_k_enabled=False,
            cpu_offloading_chunk_size=size,
            _acquire_main_kv_scratch=Mock(),
            _active_main_kv_batch_marker=None,
            pending_remote_kv_broadcast=False,
            num_pool_pages=5,
            physical_to_compact_main_kv_page=torch.empty(5, dtype=torch.int32),
        )
        cls = self.split.LayerSplitIndexKeyCache if split else self.base.IndexKeyCache
        cache = pool.index_key_cache = cls(pool, 4 * size)
        if split:
            cache.remote_layer_id = 0
        return cache

    def gather(self, cache, layer, pages, n):
        k, s = cache.get_k_and_scale(layer, torch.tensor([n]), pages, n, n)
        self.get.assert_not_called()
        self.put.assert_not_called()
        self.triton.assert_called()
        return k, s.view(torch.float32).flatten()

    def test_linear_dispatch_and_owner_mirror(self):
        for split in (False, True):
            for size in (64, 128, 256):
                with self.subTest(split=split, size=size):
                    cache = self.cache(size, split)
                    width = size if split else 64
                    shape = (4 * size // width + 1, width * 132)
                    self.assertEqual(cache.buffer[0].shape, shape)
                    if split:
                        self.assertEqual(cache.buffer[1].shape, (0, width * 132))
                        self.assertEqual(cache.remote_buffer.shape, shape)
                        self.assertEqual(cache.state_buf_infos()[2], [width * 132])
                    loc = torch.tensor([size + 2, 2 * size - 1], dtype=torch.int32)
                    k, s = inputs(2)
                    writer = self.ops._set_k_and_s_triton_kernel
                    writer.reset_mock()
                    self.triton.reset_mock()
                    cache.store_quantized(0, loc, k, s)
                    self.assertEqual(writer.__getitem__.call_count, 2 if split else 1)
                    if split:
                        self.assertTrue(torch.equal(cache.buffer[0], cache.remote_buffer))
                        self.assertEqual(
                            cache.get_write_buffer(0).data_ptr(), cache.buffer[0].data_ptr()
                        )
                        cache.remote_buffer.zero_()
                        cache.remote_buffer[1, 0] = 17
                        cache.commit_write_buffer(0, loc)
                        self.assertEqual(cache.remote_buffer[1, 0], 17)
                        cache.remote_buffer[1, 0] = 0
                        self.assertTrue(torch.equal(cache.buffer[0], cache.remote_buffer))
                    pages = torch.arange(size // 64, 2 * size // 64).view(1, -1)
                    keys, scales = self.gather(cache, 0, pages, size)
                    self.triton.assert_called_once()
                    self.assertTrue(torch.equal(keys[loc - size], k.view(torch.uint8)))
                    self.assertTrue(torch.equal(scales[loc - size], s))

    def test_strided_release_writer(self):
        storage = torch.zeros(3, PAGE_BYTES + 16, dtype=torch.uint8)
        buf = storage[:, :PAGE_BYTES]
        k, s = inputs(2)
        if "BUF_PAGE_STRIDE" not in self.ops._set_k_and_s_triton_kernel.arg_names:
            with self.assertRaises(AssertionError):
                self.base._set_linear_k_and_scale(buf, torch.tensor([63, 128]), k, s[:, None])
            return
        self.base._set_linear_k_and_scale(buf, torch.tensor([63, 128]), k, s[:, None])
        self.assertTrue(torch.equal(buf[2, :128], k[1].view(torch.uint8)))
        self.assertEqual(buf[2, 8192:].view(torch.float32)[0], s[1])
        self.assertFalse(storage[:, PAGE_BYTES:].any())
        cache = self.cache(64, split=False)
        cache.buffer[0] = buf
        keys, scales = self.gather(cache, 0, torch.tensor([[0, 2]]), 65)
        self.assertTrue(torch.equal(keys[63:], k.view(torch.uint8)))
        self.assertTrue(torch.equal(scales[63:], s))

    def test_writer_without_host_page_stride(self):
        def legacy(*args, BUF_NUMEL_PER_PAGE, **kwargs):
            pass

        kernel = MagicMock()
        host = NS(_is_fp8_fnuz=False, _set_k_and_s_triton_kernel=kernel)
        launch = kernel.__getitem__.return_value
        loc = torch.tensor([0])
        k, s = inputs(1)
        padded = torch.empty(2, PAGE_BYTES + 16, dtype=torch.uint8)[:, :PAGE_BYTES]
        old, new = "BUF_NUMEL_PER_PAGE", "BUF_PAGE_STRIDE"
        self.stack.enter_context(patch.object(self.base, "dsa_index_k_cache", host))
        for names, signature, expected in (
            ([new], legacy, new),
            ([old], self.write, old),
            ([old, new], legacy, new),
            (None, legacy, old),
            (None, self.write, new),
        ):
            with self.subTest(names=names, signature=signature.__name__):
                kernel.arg_names = names
                kernel.__signature__ = inspect.signature(signature)
                layouts = [(padded[:1], PAGE_BYTES), (padded.contiguous(), PAGE_BYTES)]
                if expected == old:
                    launch.reset_mock()
                    with self.assertRaises(AssertionError):
                        self.base._set_linear_k_and_scale(padded, loc, k, s)
                    launch.assert_not_called()
                else:
                    layouts.append((padded, PAGE_BYTES + 16))
                for buf, stride in layouts:
                    launch.reset_mock()
                    self.base._set_linear_k_and_scale(buf, loc, k, s)
                    launch.assert_called_once()
                    params = launch.call_args.kwargs
                    self.assertEqual(params[expected], stride)
                    self.assertNotIn(new if expected == old else old, params)

    def test_invalid_page_strides(self):
        kernel = self.ops._set_k_and_s_triton_kernel
        for name in ("BUF_PAGE_STRIDE", "BUF_NUMEL_PER_PAGE"):
            kernel.arg_names = [name]
            for strides in ((PAGE_BYTES * 2, 2), (PAGE_BYTES - 4, 1), (PAGE_BYTES + 2, 1)):
                with self.subTest(name=name, strides=strides):
                    buf = torch.empty_strided((2, PAGE_BYTES), strides, dtype=torch.uint8)
                    with self.assertRaises(AssertionError):
                        self.base._set_linear_k_and_scale(buf, torch.tensor([0]), *inputs(1))
                    kernel.__getitem__.assert_not_called()

    def test_compact_history_and_current_writes(self):
        self.stack.enter_context(
            patch.dict(os.environ, {"SGLANG_HCU_COMPACT_INDEX_BROADCAST": "1"})
        )
        self.split.get_parallel.return_value = NS(
            attn_cp_group=NS(pynccl_comm=None, ranks=[0, 1], device_group=None)
        )
        payloads = []

        def broadcast(tensor, src, group):
            if src == 0:
                payloads.append(tensor.clone())
            else:
                tensor.copy_(payloads.pop())

        self.stack.enter_context(
            patch.object(torch.distributed, "broadcast", side_effect=broadcast)
        )
        for size in (64, 128, 256):
            with self.subTest(size=size):
                cache = self.cache(size)
                pool = cache.pool
                pool._get_layer_owner_rank = lambda layer: layer
                pool.layer_broadcast_comm = None
                pool.indexer_prefetch_layer_ids = {0, 1}
                k, s = inputs(2)
                cache.store_quantized(0, torch.tensor([4 * size - 1]), k[:1], s[:1])
                cache.remote_buffer.zero_()
                plan = self.split.MainKVPagePlan(torch.tensor([3]), torch.tensor([3, 4]))
                pool.configure_main_kv_page_plan(plan, cache, compact_index_k=True)
                self.assertEqual(pool._compact_index_k_enabled, size == 64)
                pages = torch.arange(3 * size // 64, 5 * size // 64).view(1, -1)
                loc = torch.tensor([4 * size + 1])
                for layer in (0, 1):
                    cache.prefetch(layer)
                    if layer == 0:
                        self.assertEqual(payloads[0].shape, (1, size * 132))
                    else:
                        scratch = cache.get_write_buffer(layer)
                        self.assertEqual(scratch.shape, (5 * size // 64, PAGE_BYTES))
                        self.assertEqual(scratch.data_ptr(), cache.remote_buffer.data_ptr())
                    cache.store_quantized(layer, loc, k[1:], s[1:])
                    table = pool.translate_index_k_read_page_table(layer, pages)
                    compact = layer == 1 and size == 64
                    self.assertEqual(table.tolist(), [[1, 2]] if compact else pages.tolist())
                    if layer == 0 and size == 64:
                        self.assertFalse(cache.remote_buffer[2:].any())
                    keys, scales = self.gather(cache, layer, table, 2 * size)
                    self.assertTrue(torch.equal(keys[[size - 1, size + 1]], k.view(torch.uint8)))
                    self.assertTrue(torch.equal(scales[[size - 1, size + 1]], s))
                    cache.remote_buffer.zero_()
                self.assertFalse(payloads)

    def test_move_and_offload(self):
        self.stack.enter_context(patch.object(torch.cuda, "synchronize"))
        for size in (64, 128, 256):
            with self.subTest(size=size):
                cache = self.cache(size)
                k, s = inputs(2)
                src = torch.tensor([2 * size - 1, size])
                dst = torch.tensor([2 * size, 3 * size - 1])
                cache.store_quantized(0, src, k, s)
                cache.move(dst, src)
                self.assertIsNone(cache.remote_layer_id)
                indices = torch.arange(2 * size, 3 * size)
                saved = cache.cpu_copy(indices)
                self.assertEqual(saved[0][0].shape, (1, size * 132))
                self.assertEqual(saved[1], [])
                cache.buffer[0].zero_()
                cache.load_cpu_copy(saved, indices + size)
                buf = cache.get_local_buffer(0)
                self.assertEqual(buf.shape, (5 * size // 64, PAGE_BYTES))
                self.assertTrue(torch.equal(buf[3 * size // 64, :128], k[0].view(torch.uint8)))
                self.assertTrue(
                    torch.equal(buf[4 * size // 64 - 1, 8064:8192], k[1].view(torch.uint8))
                )
                self.assertEqual(buf[3 * size // 64, 8192:].view(torch.float32)[0], s[0])
                self.assertEqual(buf[4 * size // 64 - 1, 8192:].view(torch.float32)[-1], s[1])

    def test_other_layouts(self):
        loc = torch.tensor([1])
        k, s = inputs(1)
        for split in (False, True):
            cache = self.cache(256, split, kpool=4)
            self.assertFalse(cache._hcu_linear_fp8_index_cache)
            cache.store_quantized(0, loc, k, s)
            self.assertEqual(self.put.call_count, 2 if split else 1)
            self.put.reset_mock()
            result = cache.get_k_and_scale(0, torch.tensor([1]), torch.tensor([[0]]), 1, 1)
            self.assertIs(result, self.get.return_value)
            self.get.assert_called_once()
            self.get.reset_mock()
        self.triton.assert_not_called()
        self.ops._set_k_and_s_triton_kernel.__getitem__.assert_not_called()

        with patch.dict(sys.modules, {"hcu_sglang.mem_cache.dsa_index_cache_mode": self.mode}):
            for kpool in (1, 4):
                cache = self.cache(64 * kpool, mode="int8_scaled", kpool=kpool)
                self.assertFalse(cache._hcu_linear_fp8_index_cache)
                cache.store_quantized(0, loc, k.view(torch.int8), s)
                keys, scales = self.gather(cache, 0, torch.tensor([[0]]), 2)
                self.assertTrue(torch.equal(keys[1], k[0].view(torch.uint8)))
                self.assertEqual(scales[1], s[0])
        cache = self.cache(64, mode="bf16")
        values = torch.ones((1, 1, 128), dtype=torch.bfloat16)
        cache.store_bf16(0, loc, values)
        self.assertIs(cache.get_buffer(0), cache.remote_buffer)
        self.assertTrue(torch.equal(cache.buffer[0][0, loc], values))
        self.assertTrue(torch.equal(cache.buffer[0], cache.remote_buffer))
        self.ops._set_k_and_s_triton_kernel.__getitem__.assert_not_called()
