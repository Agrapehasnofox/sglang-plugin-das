# MoriDAS 插件后端开发导读

MoriDAS 在 SGLang v0.5.22 的 HCU Plugin 中负责专家并行通信。DeepSeek-V4 Flash W8A8 INT8 的 1P1D 部署有三条执行路径。启动时统一使用 `--moe-a2a-backend mori-das --moe-runner-backend deep_gemm`，Prefill 再用 `MORI_GEMM_BACKEND` 选择本卡的专家计算实现。

## 模式与数据流

| 场景 | 选择方式 | Dispatch → 专家计算 → Mori Combine |
| --- | --- | --- |
| 单节点 EP8 Prefill · DeepGEMM | `--deepep-mode normal`，`MORI_GEMM_BACKEND=deepgemm`（默认） | IntraNode 返回 INT8 激活、FP32 scale、本地专家 ID 和计数。ID 转为 INT64，计数按 256 行对齐；复用 DeepEP 的 Scatter → contiguous GEMM1 → SwiGLU/量化 → contiguous GEMM2 → Gather。 |
| 单节点 EP8 Prefill · FuseMoE | `--deepep-mode normal`，`MORI_GEMM_BACKEND=fusemoe` | IntraNode 保留接收行和全局 TopK ID/权重。AITER 用本地 `expert_map` 和 CK sorting 组织路由，执行两次 GEMM 和本地加权归约；每个接收行返回一个 BF16 结果。 |
| 多节点 Decode · DeepGEMM（实测双节点 EP16） | `--deepep-mode low_latency`，默认 kernel 为 `InterNodeV1LLChunkedSync`；SingleChunk 对应 `SGLANG_MORI_DAS_CHUNKED_SYNC_IMPL=0` | Dispatch 按专家组织 INT8 激活、scale 和有效行数。独立的 masked GEMM1 → SwiGLU/量化 → masked GEMM2 路径将 BF16 结果直接写入 ChunkedSync 注册的 Combine 缓冲区。 |

多节点低延迟通过 `SGLANG_MORI_DAS_KERNEL_TYPE` 选择 kernel。缺省或显式选择 `InterNodeV1LLChunkedSync` 时，GEMM2 直接写入 Mori 注册的 Combine 缓冲区。显式选择 `InterNodeV1LLNative` 时，Combine 接收 GEMM2 的普通 BF16 输出。旧 `InterNodeV1LLChunked` 已从 Plugin 下线。原部署请删除该环境变量或改为 `InterNodeV1LLChunkedSync`。固定低延迟和多节点 Auto 均在初始化时拒绝旧值。

`--deepep-mode auto`（或省略 mode）按节点数构造 dispatcher。单节点 EP8 构造高吞吐，多节点构造低延迟。Plugin 对多节点低延迟没有额外的 EP 大小限制。运行时 `get_is_extend_in_batch()` 为真选高吞吐，否则选低延迟，Combine 沿用本轮 Dispatch 的选择。单节点 EP8 遇到 decode、多节点遇到 extend 均会在通信前报错。当前支持范围为 PD 分离；同一 EP 组混跑两种 batch 的 IFB，以及 TBO/SBO，均未支持。

高吞吐的每 rank 输入容量随 Prefill 预算推导，可用 `SGLANG_MORI_DAS_NUM_MAX_DISPATCH_TOKENS_PER_RANK` 覆盖。CP8 interleave 下，16,384 和 32,768 的满 chunk 分别对应 2,048 和 4,096 token/rank。DeepGEMM 默认在 Dispatch 后取得专家计数，设 `MORI_EP_INTRANODE_EARLY_COUNTS=1` 可提前发布计数。

EP8 高吞吐的 `MORI_EP_LAUNCH_CONFIG_MODE` 默认沿用基准的 `MANUAL`。Plugin 为 Dispatch 传入 288 个 block、每 block 14 个 warp，为 Combine 传入 40 个 block、每 block 16 个 warp。启动前显式设为 `AUTO` 可选用 Mori 的 IntraNode 启动参数。流水 Combine 的 Push 和 Accum 子阶段另有各自的启动参数。

EP8 FuseMoE 按 rank 连续放置全局专家，每个专家仅有一个物理位置。请关闭 EPLB，保留 `--init-expert-location trivial` 和 `--ep-num-redundant-experts 0`。固定高吞吐和 Auto 选中 FuseMoE 时，权重准备会检查这三项配置。

## 源码审阅顺序

1. **注册与分发。** `hcu_sglang.register()` 注册 MoriDAS Hook。`around_create_dispatcher()` 根据 mode、节点数和 EP 大小创建 dispatcher。两种高吞吐类共享 Dispatch/Combine 基类，仅封装各自计算端需要的路由数据。[插件入口](../hcu_sglang/__init__.py) · [dispatcher 定义](../hcu_sglang/layers/moe/mori_das.py)
2. **权重准备。** 服务启动、权重加载完成后，`process_weights_after_loading()` 按 dispatcher 准备 contiguous、masked 或 AITER 布局。FuseMoE 按配置决定是否 shuffle；需要时替换层上的权重，运行中按实际接收行数选择与已加载布局兼容的 MOE_C 配置。[权重入口](../hcu_sglang/layers/quantization/compressed_moe_marlin.py) · [FuseMoE 权重与选型](../hcu_sglang/layers/moe/mori_fusemoe.py)
3. **逐层执行。** `around_run_moe_core()` 将高吞吐 DeepGEMM 交给 `deepep_int8.run_moe_core()`，高吞吐 FuseMoE 交给 `mori_fusemoe.run_moe_core()`，低延迟交给 `mori_das.run_moe_core()`。三条路径的跨卡 Dispatch/Combine 均由 Mori 执行。[计算分流](../hcu_sglang/layers/moe/deepep_fp8.py) · [共享的 contiguous 计算](../hcu_sglang/layers/moe/deepep_int8.py)

**FuseMoE 的激活融合。** Plugin 将 `swiglu_limit=10` 传入高层 `aiter_moe()`。已核对的 AITER `f9c68a23` 包含提交 `cd65090f`：GEMM1 后的一个 Triton kernel 按 CK 排序得到的有效路由执行 clamp、SiLU 乘法和逐行 INT8 量化，直接写出 GEMM2 读取的 INT8 激活与 FP32 scale。Dispatch 提供的 scale 用于 GEMM1；GEMM2 使用融合 kernel 新生成的 scale。升级 AITER 时应核对 `silu_and_mul_quant_int8` 的带限幅分支。[Plugin 调用点](../hcu_sglang/layers/moe/mori_fusemoe.py)

## 验证

在仓库根目录运行 `python3 -m unittest discover -s tests -p 'test_mori_das.py'` 检查 dispatcher 和缓冲区契约。服务验证先核对 P/D 的 `/server_info`，再看 P 的 `gemm_backend` 日志；FuseMoE 还应出现 `FuseMoE auto unpacked` 和 `backend=moe_c`。修改 Hook 时可按模型、拓扑和改动入口使用[插件开发指南](../skills/hcu-plugin-dev/SKILL.md)。FakePrefill、FakeDecode 与 DSpark 验证范围见[开发记录](hcu-sglang-development.md)。

2026-12-01 的 1P1D 精度对照关闭 DSpark，P 为 CP8/EP8，D 为 EP16。两组 MoriDAS 共用低延迟 DeepGEMM Decode，DeepEP 对照组的 P、D 均使用 DeepEP + DeepGEMM。MATH-500 按五个难度各取 40 题，每题输出上限为 8,192 token。

| Prefill 后端 | GSM8K | HumanEval pass@1 | MATH-500 |
| --- | ---: | ---: | ---: |
| MoriDAS + DeepGEMM | 196/200 | 142/164 | 197/200 |
| MoriDAS + FuseMoE | 199/200 | 142/164 | 194/200 |
| DeepEP + DeepGEMM | 198/200 | 143/164 | 193/200 |
