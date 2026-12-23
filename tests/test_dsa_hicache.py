# SPDX-License-Identifier: Apache-2.0

import importlib
import os
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

SOURCE = os.getenv("SGLANG_SOURCE_ROOT") or os.getenv("SGLANG_REF_SRC")
CACHE = "sglang.srt.mem_cache."
PLUGIN = "hcu_sglang.mem_cache."
GLM = (0, 1, *range(4, 77, 4))


def load_runtime(torch, memory):
    for name in list(sys.modules):
        if name.startswith(("sglang.", PLUGIN)):
            del sys.modules[name]
    for name in (
        "dsa_cache_layer_split",
        "dsa_layer_split_integration",
        "dsa_pool_methods",
        "dsa_index_cache_mode",
        "glm5_index_cache",
        "glm53_index_k_host",
    ):
        vars(sys.modules[PLUGIN[:-1]]).pop(name, None)
    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.layers",
        "sglang.srt.layers.cp",
        "sglang.srt.layers.dcp",
        "sglang.srt.plugins",
    ):
        package = ModuleType(name)
        package.__path__ = [str(Path(SOURCE).joinpath(*name.split(".")))]
        sys.modules[name] = package

    dependencies = """
        kernels.ops.kvcache.cache_move kernels.ops.kvcache.cache_ops
        kernels.ops.kvcache.kvcache kernels.ops.kvcache.mla_buffer
        kernels.ops.kvcache.hicache kernels.ops.quantization.dsa_quant_k_cache
        kernels.ops.quantization.fp8_kernel srt.configs.mamba_utils srt.constants
        srt.layers.attention.dsa.utils srt.layers.quantization.fp4_kv_cache_quant_method
        srt.layers.radix_attention srt.layers.cp.base srt.layers.cp.interleave
        srt.layers.cp.padding srt.layers.cp.zigzag srt.layers.moe.utils
        srt.mem_cache.allocation_sizing srt.mem_cache.allocator.mamba
        srt.mem_cache.index_key_cache srt.mem_cache.kv.alloc.id_space
        srt.mem_cache.kv.router srt.mem_cache.kv.state_storage
        srt.mem_cache.kv_vmm_backing srt.mem_cache.layout.token_major
        srt.mem_cache.host_memory srt.mem_cache.storage.mmap
        srt.mem_cache.storage.mmap.mmap_allocator srt.utils.async_probe
        srt.mem_cache.memory_pool_host srt.mem_cache.pool_host.mha
        srt.mem_cache.pool_host.mamba srt.mem_cache.pool_host.npu_host_memory
        srt.mem_cache.pool_host.page_interleave srt.mem_cache.pool_host.qsa
        srt.mem_cache.pool_host.unified srt.mem_cache.allocator.page_interleave
        srt.mem_cache.base_prefix_cache srt.mem_cache.radix_cache srt.observability.trace
        srt.mem_cache.unified_cache.component_type srt.mem_cache.kv.layout.base
    """
    for name in dependencies.split():
        sys.modules["sglang." + name] = Mock()
    parallel = NS(attn_dcp_size=1, dcp_enabled=False, attn_cp_group=NS(world_size=1))
    utils = Mock()
    for name in ("cpu", "cuda", "mps", "hip", "npu", "xpu", "gfx95_supported"):
        setattr(utils, "is_" + name, lambda: False)
    utils.get_bool_env_var.return_value = False
    utils.get_device_module.return_value = torch.cpu
    language = NS(constexpr=int)
    sys.modules.update(
        {
            "triton": NS(language=language, jit=lambda fn: fn),
            "triton.language": language,
            "sglang.srt.utils": utils,
            "sglang.srt.environ": NS(envs=Mock()),
            "sglang.srt.runtime_context": Mock(
                get_parallel=lambda: parallel, get_memory=lambda: memory
            ),
            "sglang.srt.platforms": NS(
                current_platform=NS(capabilities=NS(hicache_device_kernels=False))
            ),
            "sglang.srt.utils.torch_memory_saver_adapter": NS(
                TorchMemorySaverAdapter=NS(create=lambda **kw: NS(region=lambda *_: nullcontext()))
            ),
            CACHE + "kv_cache_configurator": NS(KVCacheConfigurator=object),
            "sglang.srt.managers.cache_controller": Mock(
                HiCacheController=object, StorageOperation=object
            ),
            CACHE + "utils": Mock(maybe_init_custom_mem_pool=lambda **kw: (False, None, None)),
            CACHE + "pool_host.hisparse": NS(
                HiSparseHostPoolMixin=type("HiSparseHostPoolMixin", (), {})
            ),
            CACHE + "page_interleave_pool": NS(
                PageInterleaveKVPoolMixin=type("Interleave", (), {})
            ),
            CACHE + "dsa_cache_layer_split": ModuleType(CACHE + "dsa_cache_layer_split"),
            "hcu_sglang.utils.detection": NS(
                is_hcu=lambda: True, is_hcu_native_fp8_supported=lambda: True
            ),
            "hcu_sglang.compat.cache_kernels": Mock(),
            "sglang.srt.layers.attention.dsa.hcu_int8_index_k_cache": None,
        }
    )
    sys.modules["sglang.srt.environ"].envs.SGLANG_TEST_HICACHE_H2D_DELAY_CYCLES.get.return_value = 0
    modules = [
        importlib.import_module(CACHE + name)
        for name in (
            "memory_pool",
            "hybrid_cache.host_pool_config",
            "hybrid_cache.hybrid_pool_assembler",
            "pool_host.mla",
            "pool_host.dsa",
            "l2_transfer",
        )
    ]
    for module in modules:
        assert Path(module.__file__).is_relative_to(Path(SOURCE).resolve())
    native, config, assembler, mla, dsa, transfer = modules
    base = importlib.import_module(CACHE + "pool_host.base")
    dsa.host_memory_preflight = base.host_memory_preflight = lambda *args: (1, 2)
    mla.ALLOC_MEMORY_FUNCS["cpu"] = lambda shape, dtype, **kw: torch.zeros(shape, dtype=dtype)
    storage = importlib.import_module(CACHE + "hicache_storage")
    hooks = importlib.import_module("sglang.srt.plugins.hook_registry").HookRegistry
    plugin = importlib.import_module(PLUGIN + "dsa")
    split = importlib.import_module(PLUGIN + "dsa_cache_layer_split")
    original = native.DSATokenToKVPool.get_device_pool_infos
    plugin.register_hooks()
    importlib.import_module(PLUGIN + "glm5_layer_split").register_hooks()
    targets = tuple(
        CACHE + p for p in ("memory_pool.DSATokenToKVPool.", "hybrid_cache.", "pool_host.")
    )
    for target, registered in hooks._hooks.items():
        if target.startswith(targets):
            hooks._apply_target(target, registered)
    return NS(
        pool=native.DSATokenToKVPool,
        hybrid=native.HybridLinearKVPool,
        split=split.LayerSplitDSATokenToKVPool,
        original=original,
        config=config,
        assembler=assembler,
        mla=mla,
        dsa=dsa,
        transfer=transfer,
        storage=storage,
    )


@unittest.skipUnless(SOURCE, "set SGLANG_SOURCE_ROOT to the unpacked SGLang 1.0.0 root")
class DSAHiCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        import torch

        cls.memory = NS(
            hicache_ratio=1.2,
            hicache_size=0,
            hicache_storage_backend=None,
            hicache_mem_layout="page_first",
        )
        import hcu_sglang.mem_cache

        cls.enterClassContext(patch.dict(vars(hcu_sglang.mem_cache)))
        cls.enterClassContext(patch.dict(sys.modules))
        cls.rt = load_runtime(torch, cls.memory)

    def pool(
        self,
        active=GLM,
        rank=None,
        start=0,
        layers=78,
        kpool=1,
        dtype=None,
        kv_lora_rank=32,
        rope_dim=32,
        **kwargs,
    ):
        if rank is not None:
            kwargs.update(layer_shard_rank=rank, layer_shard_size=4)
        return (self.rt.pool if rank is None else self.rt.split)(
            size=4 * 64 * kpool,
            page_size=64 * kpool,
            kv_lora_rank=kv_lora_rank,
            dtype=dtype or torch.float8_e4m3fn,
            qk_rope_head_dim=rope_dim,
            layer_num=layers,
            device="cpu",
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=kv_lora_rank + rope_dim,
            start_layer=start,
            end_layer=start + layers,
            skip_topk_layers=[i not in active for i in range(layers)],
            index_kpool=kpool,
            **kwargs,
        )

    def prepare(self, pool, drafts=(), *, root=None):
        self.assertIs(
            self.rt.assembler.prepare_host_pool_config, self.rt.config.prepare_host_pool_config
        )
        return self.rt.assembler.prepare_host_pool_config(
            root=pool if root is None else root,
            full_layer_mapping={i: i for i in range(pool.layer_num)},
            transfer_layer_id_max=pool.layer_num,
            transfer_page_size=pool.page_size,
            packed_draft_device_pools=drafts,
        )

    def test_original_failure(self):
        pool = self.pool()
        self.assertEqual(len(pool.index_key_cache.buffer), 21)
        with (
            patch.object(self.rt.pool, "get_device_pool_infos", self.rt.original),
            self.assertRaises(IndexError),
        ):
            self.prepare(pool)

    def check_mapping(self, pool, owned, active, drafts=()):
        kv, index = pool.get_device_pool_infos()
        self.assertEqual(kv.buffer_info.layer_indices, tuple(owned))
        self.assertEqual(kv.layer_ids, tuple(pool.model_layer_ids[i] for i in owned))
        self.assertEqual(
            kv.buffer_info.data_ptrs.tolist(), [pool.kv_buffer[i].data_ptr() for i in owned]
        )
        slots = [i for i in active if i in owned]
        self.assertEqual(index.layer_ids, tuple(pool.model_layer_ids[i] for i in slots))
        info = index.buffer_info
        self.assertEqual(
            (info.page_size, info.compress_ratio, info.kernel_page_size),
            (pool.page_size, pool.index_kpool, 64),
        )
        self.assertEqual(info.key_layout.name, "PAGED_FP8_KEYS_WITH_SCALES")
        self.assertEqual(info.page_bytes, 64 * 132)
        for i, buf in zip(slots, info.buffers, strict=True):
            self.assertIs(buf, pool.index_key_cache.buffer[active.index(i)])
            self.assertEqual(buf.shape, (5, 64 * 132))
        if slots:
            info.validate(layer_ids=index.layer_ids)
        config = self.prepare(pool, drafts)
        if drafts and drafts[0].kv_buffer[0].numel():
            slots.append(pool.layer_num)
        if slots:
            (sidecar,) = config.sidecars
            self.assertEqual(sidecar.device_to_host_layer, {i: n for n, i in enumerate(slots)})
            self.assertEqual(sidecar.layer_mapping, {i: i for i in slots})
        else:
            self.assertFalse(config.sidecars)
        return config

    def install_copy_ops(self, group):
        pointers = {}
        for entry in group.entries:
            host = entry.host_pool
            if isinstance(host, self.rt.mla.MLATokenToKVPoolHost):
                buffers = host.device_kv_buffers
                tensor = host.kv_buffer
            else:
                buffers = host.packed_device_index_buffers
                tensor = host.index_k_with_scale_buffer
            self.assertEqual(len(buffers), host.layer_num)
            for buf in buffers:
                self.assertGreater(buf.numel(), 0)
                pointers[buf.data_ptr()] = buf
            if host.layout == "layer_first":
                pointers.update({buf.data_ptr(): buf for buf in tensor})

        def copy(src, dst, src_indices, dst_indices, item_size=None):
            if item_size is not None:
                self.assertEqual(src[0].nbytes, item_size)
                self.assertEqual(dst[0].nbytes, item_size)
            dst.index_copy_(
                0, dst_indices, src.index_select(0, src_indices).view_as(dst[: len(dst_indices)])
            )

        def backup(
            src_layers,
            src_indices,
            dst_indices,
            item_size,
            num_layers,
            dst_layers=None,
            dst=None,
            dst_layout_dim=None,
        ):
            self.assertEqual(len(src_layers), num_layers)
            if dst is not None:
                self.assertEqual(dst.shape[1], num_layers)
                self.assertEqual(dst[0].nbytes, dst_layout_dim)
            for i, ptr in enumerate(src_layers.tolist()):
                target = dst[:, i] if dst is not None else pointers[dst_layers[i].item()]
                copy(pointers[ptr], target, src_indices, dst_indices, item_size)

        def load(src, dst, src_indices, dst_indices, layer_id, item_size, src_layout_dim):
            self.assertEqual(src[0].nbytes, src_layout_dim)
            copy(src[:, layer_id], dst, src_indices, dst_indices, item_size)

        def direct(src_layers, dst_layers, src_indices, dst_indices, page_size):
            for src, dst in zip(src_layers, dst_layers, strict=True):
                copy(src, dst, src_indices, dst_indices)

        def direct_pages(src_ptrs, dst_ptrs, src_indices, dst_indices, page_size, layer_id=None):
            src_pages = src_indices[::page_size] // page_size
            dst_pages = dst_indices[::page_size] // page_size
            if layer_id is None:
                for i, src in enumerate(src_ptrs):
                    copy(
                        src.view(-1, page_size, *src.shape[1:]),
                        dst_ptrs[0][:, i],
                        src_pages,
                        dst_pages,
                    )
            else:
                dst = dst_ptrs[0]
                copy(
                    src_ptrs[0][:, layer_id],
                    dst.view(-1, page_size, *dst.shape[1:]),
                    src_pages,
                    dst_pages,
                )

        for module in (self.rt.mla, self.rt.dsa):
            module.transfer_kv_all_layer_mla = backup
            module.transfer_kv_all_layer_mla_lf_pf = backup
            module.transfer_kv_per_layer_mla_pf_lf = load
            module.transfer_kv_per_layer_mla = copy
            module.transfer_kv_direct = direct
            module.transfer_kv_all_layer_direct_lf_pf = direct_pages
            module.transfer_kv_per_layer_direct_pf_lf = direct_pages

    def round_trip(self, config, layout, backend):
        self.memory.hicache_mem_layout = layout
        group = self.rt.assembler.build_host_pool_group(config=config)
        self.install_copy_ops(group)
        pool = config.root
        page = pool.page_size
        engine = self.rt.transfer.L2TransferEngine(backend)
        source = torch.arange(page, 2 * page)
        host = torch.arange(2 * page, 3 * page)
        dest = torch.arange(3 * page, 4 * page)
        controller_class = self.rt.assembler.HybridCacheController
        controller = controller_class.__new__(controller_class)
        controller.mem_pool_host = group
        controller.transfer_layer_id_max = pool.layer_num

        def resolve(indices):
            extra = [
                self.rt.storage.PoolTransfer(
                    name=c.pool_name, indices_from_pool=c.sidecar_spec().indices_from_pool
                )
                for c in config.sidecars
            ]
            return controller._resolve_device_transfers(extra, indices, host)

        checks = []
        host_pages = []
        for entry in group.entries:
            main = entry.is_primary_index_anchor
            expected_layers = []
            for device in (pool, *config.packed_draft_device_pools):
                if main:
                    layers = enumerate(device.kv_buffer)
                else:
                    layers = zip(
                        device.indexer_layer_ids,
                        device.index_k_with_scale_buffer or device.index_k_buffer,
                        strict=True,
                    )
                for i, buf in layers:
                    if not buf.numel():
                        continue
                    value = i + 1 if device is pool else 99
                    pages = buf.view(torch.uint8).view(5, -1)
                    pages[1].fill_(value)
                    pages[1, -1] = value + 100
                    expected_layers.append(pages[1].clone())
                    checks.append(pages)
            self.assertEqual(len(expected_layers), entry.host_pool.layer_num)
            expected = torch.stack(expected_layers)
            if main and layout == "page_first":
                expected = expected.view(len(expected_layers), page, -1).transpose(0, 1)
            if not main:
                self.assertEqual(
                    entry.host_pool.indexer_page_stride_size, expected_layers[0].numel()
                )
            host_pages.append((entry.host_pool, expected.flatten()))
        engine.submit_device_to_host(controller._l2_transfers(host, source, resolve(source)))
        for host_pool, expected in host_pages:
            actual = host_pool.get_data_page(2 * page).view(torch.uint8)
            self.assertTrue(torch.equal(actual, expected))
        loads = controller._l2_load_transfers(host, dest, resolve(dest))
        events = []
        engine.submit_host_to_device(
            loads, transfer_layer_id_max=pool.layer_num, on_layer_done=events.append
        )
        self.assertEqual(events, list(range(pool.layer_num)))
        for pages in checks:
            self.assertTrue(torch.equal(pages[1], pages[3]))
            self.assertEqual(pages[2].count_nonzero().item(), 0)

    def test_regular(self):
        for active in (GLM, tuple(range(78))):
            pool = self.pool(active, start=7)
            pool.model_layer_ids = tuple(range(7, 163, 2))
            config = self.check_mapping(pool, range(78), active)
            self.round_trip(config, "page_first", "kernel")

    def test_layer_split(self):
        for rank, owned in enumerate((range(20), range(20, 40), range(40, 59), range(59, 78))):
            for layout, backend in (
                ("page_first", "kernel"),
                ("page_first_direct", "direct"),
                ("layer_first", "kernel"),
                ("layer_first", "direct"),
            ):
                with self.subTest(rank=rank, layout=layout, backend=backend):
                    pool = self.pool(rank=rank, start=7)
                    for i, buf in enumerate(pool.kv_buffer):
                        self.assertEqual(buf.shape[0], 320 if i in owned else 0)
                    for i, buf in zip(GLM, pool.index_key_cache.buffer, strict=True):
                        self.assertEqual(buf.shape[0], 5 if i in owned else 0)
                    config = self.check_mapping(pool, owned, GLM)
                    self.round_trip(config, layout, backend)
                    self.assertEqual(pool.remote_kv_buffer[:64].count_nonzero().item(), 0)
                    self.assertEqual(pool.index_key_cache.remote_buffer.count_nonzero().item(), 0)

    def test_layer_split_capacity(self):
        def allocate(shape, dtype, **kwargs):
            return torch.empty(shape, dtype=dtype, device="meta")

        with (
            patch.dict(self.rt.mla.ALLOC_MEMORY_FUNCS, cpu=allocate),
            patch.object(self.rt.mla.MLATokenToKVPoolHost, "clear"),
            patch.object(self.memory, "hicache_mem_layout", "page_first"),
        ):
            for rank, owned in enumerate((20, 20, 19, 19)):
                pool = self.pool(rank=rank, kv_lora_rank=512, rope_dim=64)
                for gb, pages in ((288, 390_626), (0, 5)):
                    with self.subTest(rank=rank, gb=gb):
                        host = self.rt.assembler.build_kv_host_pool(
                            kv_pool=pool, page_size=64, host_size=gb
                        )
                        self.assertEqual((host.page_num, host.size), (pages, pages * 64))
                        self.assertEqual(host.kv_buffer.nbytes, host.size * owned * 576)
                        self.assertEqual(host.get_mapping_lengths(), [host.kv_buffer.nbytes])

    def hybrid(self, pool):
        return self.rt.hybrid(
            size=pool.size,
            dtype=pool.dtype,
            page_size=pool.page_size,
            head_num=1,
            head_dim=64,
            full_attention_layer_ids=list(range(pool.layer_num)),
            device="cpu",
            mamba_pool=None,
            use_mla=True,
            use_dsa=True,
            full_kv_pool=pool,
        )

    def test_hybrid_layer_split_owned_key_rows(self):
        pool = self.pool(active=(0,), rank=0, dtype=torch.bfloat16)
        hybrid = self.hybrid(pool)
        config = self.prepare(pool, root=hybrid)
        anchor = self.rt.assembler.build_kv_host_pool(kv_pool=config.root, page_size=64)
        host = self.rt.assembler._build_sidecar_host_pool(
            config=config.sidecars[0], root=hybrid, root_host_pool=anchor
        )
        self.assertIsInstance(host, self.rt.dsa.DSAIndexerPoolHost)
        self.assertEqual(
            host.packed_device_index_buffers[0].data_ptr(), pool.index_k_buffer[0].data_ptr()
        )

    def test_hybrid_layer_split_empty_key_rows(self):
        pool = self.pool(active=(0,), rank=2, dtype=torch.bfloat16)
        hybrid = self.hybrid(pool)
        info = pool.get_device_pool_infos()[1].buffer_info
        self.assertEqual(info.key_layout.name, "KEY_ROWS")
        self.assertEqual(info.buffers, ())
        config = self.prepare(pool, root=hybrid)
        self.assertIs(config.root, pool)
        group = self.rt.assembler.build_host_pool_group(config=config)
        self.assertEqual(config.sidecars, ())
        self.assertEqual(len(group.entries), 1)
        cls = self.rt.assembler.HybridCacheController
        controller = cls.__new__(cls)
        controller.mem_pool_host = group
        with patch.object(group.anchor_entry, "device_pool", hybrid):
            with self.assertRaisesRegex(NotImplementedError, "L1/L2"):
                controller.attach_storage_backend("file")

    def test_layer_split_rejects_external_linker(self):
        from hcu_sglang.layer_split_pipeline import validate_pipeline

        view = NS(enable_dsa_cache_layer_split=True, hicache_storage_backend=None)
        validate_pipeline(view)
        view.hicache_storage_backend = "file"
        with self.assertRaisesRegex(NotImplementedError, "--hicache-storage-backend"):
            validate_pipeline(view)
        view.hicache_storage_backend = None
        view.enable_unified_cache_external_linker = True
        with self.assertRaisesRegex(NotImplementedError, "--enable-unified-cache-external-linker"):
            validate_pipeline(view)
        view.enable_dsa_cache_layer_split = False
        validate_pipeline(view)

    def test_no_owned_indexer(self):
        pool = self.pool(active=(0,), rank=2)
        config = self.check_mapping(pool, range(40, 59), (0,))
        self.round_trip(config, "page_first", "kernel")

    def test_no_indexer(self):
        pool = self.pool(active=())
        self.assertEqual(len(pool.get_device_pool_infos()), 1)
        self.assertEqual(self.prepare(pool).sidecars, ())

    def test_layer_split_rejects_storage_attach(self):
        pool = self.pool(rank=2)
        cls = self.rt.assembler.HybridCacheController
        controller = cls.__new__(cls)
        controller.mem_pool_host = self.rt.assembler.build_host_pool_group(
            config=self.prepare(pool)
        )
        with self.assertRaisesRegex(NotImplementedError, "L1/L2"):
            controller.attach_storage_backend("file")

    def test_wide_storage_row(self):
        pool = self.pool(rank=3)
        pool.page_size = 256
        pool.size = pool.index_buf_size = 4 * pool.page_size
        pool._create_buffers()
        pool.data_ptrs = torch.tensor([b.data_ptr() for b in pool.kv_buffer], dtype=torch.uint64)
        pool.index_key_cache = pool._create_index_key_cache()
        config = self.prepare(pool)
        info = config.sidecars[0].buffer_info
        self.assertEqual((info.page_bytes, info.kernel_page_bytes), (256 * 132, 64 * 132))
        self.round_trip(config, "page_first", "kernel")

    def test_compressed(self):
        for compress in (False, True):
            with self.subTest(compress=compress):
                pool = self.pool(
                    rank=3, kpool=4, index_kpool_compress=compress, max_running_requests=4
                )
                self.assertEqual(pool.kpool_use_compress, compress)
                config = self.check_mapping(pool, range(59, 78), GLM)
                self.round_trip(config, "page_first", "kernel")

    def test_int8(self):
        mode = sys.modules[PLUGIN + "dsa_index_cache_mode"]
        with (
            patch.object(mode, "is_hcu_gfx936", return_value=True),
            patch.object(mode, "get_bool_env_var", return_value=True),
        ):
            pool = self.pool(rank=1)
        self.assertTrue(pool.use_int8_index_k_cache)
        config = self.check_mapping(pool, range(20, 40), GLM)
        self.round_trip(config, "page_first", "kernel")

    def test_bf16(self):
        for rank in (None, 2):
            pool = self.pool(rank=rank, dtype=torch.bfloat16)
            config = self.prepare(pool)
            self.assertEqual(config.sidecars[0].buffer_info.page_bytes, 64 * 256)
            self.round_trip(config, "page_first", "kernel")
            self.round_trip(config, "layer_first", "direct")

    def test_single_sharded_draft(self):
        for rank, owned in ((0, range(20)), (3, range(59, 78))):
            pool = self.pool(rank=rank)
            draft = self.pool(
                rank=rank,
                active=(0,),
                layers=1,
                layer_shard_rank_offset=3,
                layer_split_scratch_source=pool,
            )
            config = self.check_mapping(pool, owned, GLM, (draft,))
            self.assertEqual(pool.layer_num in config.layer_mapping, rank == 3)
            self.round_trip(config, "page_first", "kernel")
            with patch.object(self.memory, "hicache_size", 0.00042):
                group = self.rt.assembler.build_host_pool_group(config=config)
                self.assertEqual(group.anchor_entry.host_pool.page_num, 5)
