# Mooncake L4 与 PD Router 迁移说明

## 适用范围

本轮在 plugin 的 `L4_hi_cache` 分支上迁入 SGLang DAS Spark !27、!39 和 !45 的相应功能。组合基线为官方 SGLang v0.5.22 `baa9befa381511cd4d56f83980951e5a45fffc6d`、adapter `1573258`、plugin 起点 `e77c086`。Mooncake 的 DFS 存储、Master RPC 和 Native wheel 保留在其各自交付链。DAS fork 与 adapter 本轮无源码变更。

对应的能力开发方法见 [hcu-plugin-dev](../skills/hcu-plugin-dev/SKILL.md)。逐项实现、兼容取舍和验证边界见 [开发迁移记录](hcu-sglang-development.md)。

`sglang_v0.5.22_dev4.1` 的适配差异与本地回归结果见 [dev4.1 合入记录](hcu-sglang-development.md#2026-12-05-mooncake-l4-合入-dev41)。

| 来源 | 本地提交 | 实施结果 |
| --- | --- | --- |
| !27 `00d6c63895` | `d839038` | 官方 request-private 槽位上的 load-back 一致回滚。请求仍持有外部加载的私有槽位时，PD 不提前发 cached prefix |
| !27 `00d6c63895` | `a712e5c` | DFS 读写探测、rank 策略同步、业务超时收紧与退出清理 |
| !27 `00d6c63895` | `ff367b9` | 逐层/整页/ReadPlan 与等待队列 DFS 预取。prefetch 与正式读取共享原生 session 引用 |
| !39 `6d68ce969a` | `1fd5633` | 未显式覆盖的探测预算从 5 秒变为 25 秒，保留配置优先级和数据 I/O 超时 |
| !45 `6c193ad8ef` | `7a441dc`、`298abb7` | 原生包能力、初始化参数和诊断端口协商。Engine 预取和恢复指标，HTTP/gRPC sidecar client 快照 |
| !45 `6c193ad8ef` | `fd2485c` | [官方 v0.5.22 的独立 Rust Router 补丁](../patches/sglang-v0.5.22-router-mr45.patch) |

## 部署与回退

沿用原 adapter + plugin 启动参数和普通 Mooncake 配置。确认 SGLang wheel、Mooncake wheel、Master 及 standalone daemon 的构建版本与哈希。旧包具备 range session 时可以保留 L3 路径。L4 健康、预取、ReadPlan、ReadLayout 和 client 指标各自依赖原生能力。

- 设备整页读由 `--mooncake-enable-page-wise-load` 开启。Python range 路径使用 `--mooncake-page-wise-load-threshold`，默认为 10 个 key。
- `SGLANG_MOONCAKE_READ_PLAN=1` 请求原生计划。地址复用需逐层 ReadPlan。缺原生能力时告警并回到会话 range 读。若有完整 ReadLayout 描述符与 API，可使用原生逐层布局读。
- `--mooncake-enable-waiting-queue-dfs-prefetch` 默认关闭。适用 FCFS、PP=1、普通服务或 PD Prefill，并需支持原生会话预取和 arena。默认每 rank 8 个任务、2 个 worker，分别由 `--mooncake-waiting-queue-dfs-prefetch-max-requests` 和 `--mooncake-waiting-queue-dfs-prefetch-workers` 控制。先接受原生 on-demand L4，再打开预取。
- 使用分布式 DFS 后端描述符 `MOONCAKE_OFFLOAD_STORAGE_BACKEND_DESCRIPTOR=distributed_storage_backend` 时接入健康探测。可用 `--mooncake-dfs-health-probe-timeout-s` 设置探测预算。嵌套显式配置优先，其次 CLI、环境变量和默认值。在生产回退探测预算时可显式使用 5 秒。
- `--enable-metrics` 启用 Engine 指标。Prometheus 抓 SGLang 的 `/metrics` 或 gRPC 的 HTTP sidecar。Master 物理读和有效消费指标仍从配套 Master 采集。原 `MOONCAKE_CLIENT_METRICS_PORT_BASE` 不再用于分配端口。
- Router 按 [迁移记录里的构建步骤](hcu-sglang-development.md#das-45-的独立-router-源码补丁) 在官方源码应用补丁并独立构建。可分开回退 Engine wheel、Router wheel 和兼容的 Mooncake 部署组合。

## 验证情况与剩余范围

本机 Windows Python 3.13 上跑了 49 项 Mooncake 相关 CPU 测试及 9 项已有 PD 退队契约测试。HTTP/gRPC 认证用例基于固定的官方 auth 模块。Rust 补丁通过官方源码应用检查，6 个 Rust 文件通过语法解析。

仓库 L0 门禁通过，18 个新增 Hook 目标都能在同一固定版本的宿主源码定位。该检查覆盖源码符号及关键字调用契约。完整的 entry-point 加载和实际运行分支仍以目标镜像的启动与命中记录为准。

当前预取通过官方 Scheduler 批次准入接入。DAS 在 forward 执行期间把请求提前拉入调度线程的 ingress 优化未接入，暂不产生 `forward_received`。官方健康接口保留已有的 heartbeat 行为。既有 plugin 的 PD drain 与 ACK 保持为状态所有者。

真实 HCU 的多 rank collective、KV 字节/模型输出、实际 DFS 与原生 wheel 组合、Rust Cargo 测试、Router wheel 和性能验证仍需要目标训练或服务容器。实测时固定模型与并行拓扑，依次验证关闭新功能、L3 恢复、L4 on-demand、L4 排队预取，以及单 rank I/O 失败和 PD 取消。
