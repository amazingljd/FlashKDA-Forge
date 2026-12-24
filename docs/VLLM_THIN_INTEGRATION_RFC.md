# vLLM 薄接入 RFC（未实施）

## 目标

为 vLLM 准备一个默认关闭、可审计、可随时回到 Triton 正确实现的
FlashKDA-Forge 接入方案。该方案只讨论薄 dispatch，不把实验 overlay 包装成
生产后端，不修改 vLLM 源码，也不提交 PR。

## 非目标

- 不在本阶段替换默认 KDA 后端。
- 不引入隐式 workspace 全局缓存、隐藏 CUDA Graph replay 或跨请求 state 缓存。
- 不承诺 APC、TP2、Graph、服务重启和长时间稳定性已经验证。
- 不在 dispatch 中继续扩展 kernel 或做性能调参。

## 配置与依赖

建议新增明确 opt-in 值，例如：

```yaml
kda_prefill_backend: triton
kda_overlay_backend: flashkda-forge  # 默认 none；仅为 RFC 提议名
```

`kda_prefill_backend: triton` 始终作为正确性基线。未配置 overlay 时不得导入
FlashKDA-Forge。配置为 forge 但扩展不存在、ABI 不匹配或非 SM90a 时，应在启动
阶段给出明确错误，而不是请求处理中途静默改变性能路径。

需要冻结 Python、PyTorch 和 CUDA ABI，并在启动日志记录分发版本、扩展路径、
SHA256、GPU UUID、vLLM/Triton revision、CompilationMode、Graph 模式与 APC 状态。
这些字段用于实际观测，不应将缺失自动推导为某个默认值。

## 第一版允许域与回退

第一版建议只允许 V11 strict 域，宁可保守回退：

- 单个 packed varlen 序列，`B=1`；
- 总 token 数为 16 的倍数；
- 本 rank `H=16`，head dimension `D=128`；
- Q/K/V/raw-gate/raw-beta/output 为连续 BF16 CUDA tensor；
- `A_log`、`dt_bias` 为连续 FP32；
- initial/final state 同时存在，形状为 `[1,H,128,128]`，均为 FP32；
- `lower_bound=None`，即 Kimi softplus gate；
- 当前设备为 SM90a，workspace 大小满足 `get_workspace_size`。

不满足任一条件时，在启动任何 forge kernel 之前直接调用现有
`chunk_kda_with_fused_gate` Triton 路径，并使用该路径要求的 `int32`
`cu_seqlens`。非对齐长度、多序列 ragged、其他 head 数、BF16 state、无 state、
bounded gate、非连续或错误 dtype 全部属于首版回退域，即使部分情况已有算子级
历史证据，也不提前扩大生产允许域。

只能在 dispatch 前回退。已经执行部分 forge kernel 后发生异常时，不得在同一
输出/state 上再跑 Triton 来掩盖错误；应保留最小复现并失败退出请求或 worker。

## 薄层结构

建议在现有 KDA operator 入口增加一个小函数：

1. 检查 opt-in 和全部允许域；
2. 不满足则返回 Triton 结果；
3. 从 vLLM 执行上下文取得正确 device/stream 的 workspace；
4. 调用 `fwd_adapter`，明确 `qk_normalized=False`；
5. 返回 output/final state，不改变 gate、beta、APC 或 state 语义。

该函数不复制实验目录，不读取实验环境变量，不操纵 `PYTHONPATH`，不将 V3 等
历史变体纳入选择逻辑。扩展名与导入名冲突需在打包层解决或明确要求隔离环境。

## Workspace 与 CUDA Graph

每次调用可显式传入 workspace；复用只限同一 CUDA stream 上互不重叠的调用。
多 stream/多请求必须使用独立 workspace。任何 cache 都必须纳入 device、stream、
大小和生命周期，不得只按 shape 复用，也不得跨服务重启保留指针。

Graph capture 前需用相同静态 tensor 和 workspace 预热；capture/replay 的地址、
`cu_seqlens`、state 指针必须稳定。原生 Graph 的 descriptor 生命周期问题已定位并
整合修复，主源码回归测试覆盖 capture 后两次精确 replay；服务诊断也观测到双 rank
`cudaGraphLaunch`。这不等于支持任意动态地址，正式接入仍须验证执行上下文中的
workspace 生命周期、不同请求交错和 worker 重启；不满足这些约束时应回退 Triton。

## APC、并发和恢复语义

APC Off/On 必须分别验证首次请求、重复前缀、部分前缀、reset 后请求与不同前缀
交错。每个请求保存 token IDs、logprobs、`cached_tokens`、stream `include_usage`
和 `/metrics` 证据。客户端首个非空输出与服务 TTFT 分开记录。

并发测试至少覆盖两个及多个请求、不同长度和 ragged fallback 混合。服务异常或
重启后重新加载同一 SSD 模型 revision，确认没有旧 workspace/state 被复用；再进行
重复前缀与长请求，检查输出和缓存命中。不得使用删除共享编译缓存的方式“修复”。

## 测试门禁

1. 源码构建与哈希审计；确认实际加载的是新构建扩展。
2. 对 Triton 的 output/final state 数值门禁，覆盖 16、17、31、1024、4096、
   8192、16384、32768 以及 ragged。
3. workspace 重复、独立 stream 并发、CUDA Graph capture/replay。
4. 两个独立 GPU rank 后，再执行真实 TP2 模型；二者不可互相替代。
5. vLLM 服务 APC Off/On、并发、reset/recovery、重启和稳定性。
6. 每个不支持形状检查确实进入 Triton，并检查结果正确；支持域运行错误不得
   静默回退。
7. 公平性能对照固定模型 revision、TP、Graph、编译配置、缓存初态和请求集合。
   正式计分不启用 profiler/编译诊断；诊断另跑。

只有全部目标服务门禁有本轮原始证据后，才可讨论“生产可用”。当前 RFC 本身
不提供该声明。

## 未来补丁边界

未来补丁应仅包含配置枚举、薄 dispatch、fallback 单测、服务测试和文档，不包含
实验 runner、历史 overlay 或无关变体。先由维护者审查允许域与生命周期，再考虑
是否向上游提交。
