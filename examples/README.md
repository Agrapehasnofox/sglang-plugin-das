
## DeepSeek V4.1 W4A8

[HCU Adapter / Plugin P/D 示例](deepseek_v41_w4a8/README.md)：CP8/EP8 Prefill、DP8/EP8 Decode、源码锁定清单和当前精度边界。

## Qwen3.8 Flash Next Mixed W4A8

[单机 DPEP 启动脚本](qwen38-w4a8/launch.sh) 使用 SGLang 1.0.0、HCU adapter 和
plugin，按可见卡的顺序传递 NUMA 节点。P 使用 attention DP2/EP2，D 使用
attention DP4/EP4 和 EAGLE 3/1/4。两端均开启 PLE offload。

在安装好两仓的环境中，将 `MODEL_PATH` 指向可信的本地 checkpoint，脚本开启
`--trust-remote-code`。核对六张空闲卡的物理编号和 `hy-smi --showtoponuma`，
替换以下卡号。两端分别在独立终端运行，示例用同机 Mooncake TCP。

```bash
HIP_VISIBLE_DEVICES=0,1 MC_FORCE_TCP=1 bash examples/qwen38-w4a8/launch.sh prefill
HIP_VISIBLE_DEVICES=2,3,4,5 MC_FORCE_TCP=1 bash examples/qwen38-w4a8/launch.sh decode
```

脚本读取 `hy-smi --showtoponuma --json`。查询失败或容器内编号有变化时，
用 `NUMA_NODES` 传入空格分隔的节点列表，顺序与该进程的 `HIP_VISIBLE_DEVICES`
一致。同一节点上的多张卡各填一项。检查启动日志中的 `numa_node`、每个 rank 的
`PLE int8 mapped CUDA view ok` 和两端全部 DP rank 的预热结果。

默认监听 127.0.0.1，P 和 D 的 HTTP 端口分别为 28927 和 28937。每端的
bootstrap 和 NCCL 端口默认为本端 HTTP 端口加 2 和加 4。可按角色分别设置
`HOST`、`PORT`、`BOOTSTRAP_PORT`、`NCCL_PORT`。经 PD 路由器请求，
或向两端发送相同输入和相同 bootstrap room，指向 P 端的 bootstrap 服务。
本例的上下文长度为 16384，总 token 上限为 65536。跨机传输和大容量部署需另行配置。
