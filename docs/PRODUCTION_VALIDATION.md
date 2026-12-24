# FlashKDA-Forge 验证状态

本文区分历史 V11 证据、发布前 staging 实测和未验证项。公开证据已脱敏；本地路径、设备标识和内部任务信息不属于复现所必需的内容。

## 范围

FlashKDA-Forge 是独立、实验性的 Hopper KDA forward 算子，不是正式 vLLM 后端。以下结果只覆盖记录中的 H100/CUDA/PyTorch 环境，不构成其他硬件、dtype、版本或生产服务的认证。

## 算子与源码验证

| 项目 | 状态 | 结果与边界 |
| --- | --- | --- |
| 冻结源码与公开文件哈希 | 已验证 | `tools/audit_freeze.py` 检查公开文件和随包参考辅助源码 |
| V11 fragment/shared 静态复算 | 已验证 | `tools/verify_v11_static.py`；记录 fragment 坐标、payload 和逻辑流量 |
| 源码构建 | 已验证 | `sm_90a`；strict split4 为 128 registers、0 stack、0 spill；未做 SASS 验证 |
| 发布导出完整测试 | 已验证 | 249 passed，包含原生 CUDA Graph capture 后两次精确 replay |
| 无 GPU 包装器检查 | 已验证 | 公开构建为 1 passed、3 skipped；跳过项需要 CUDA，不计为通过 |
| 固定长度 | 已验证 | 16/17/31/1024/4096/8192/16384/32767/32768，9/9 对 Triton output/final state 通过 |
| 多序列 ragged | 已验证 | 3/3，通过非对齐和总长 8192 情形 |
| 同 stream workspace 复用 | 已验证 | 两次结果精确一致，且对 Triton 数值检查通过 |
| 两 stream 独立 workspace | 已验证 | 2/2 算子请求通过；不等同于服务并发认证 |
| 原生 CUDA Graph | 已验证但有限制 | capture 后两次 replay 逐 bit 一致；要求兼容预热以及稳定的地址/workspace 生命周期 |
| 双独立 GPU rank | 已验证 | 2/2 通过；不等同于 TP2 服务测试 |

完整测试的 249 项结果属于发布前集成源码实测。公开版只清理文档、证据元数据和 staging 文件，不修改 CUDA kernel 或数值测试。

## 历史 V11 证据

- 历史完整测试：248 passed，1067.50 秒。
- 历史 stress：192/192，通过两个 seed，覆盖 ordinary/mixed/ill_conditioned、16/64/1024/4096、不同 initial-state scale 和 beta 极值。
- softplus、bounded、ragged 和实际 split4 路径见 `evidence/v11/`。
- 历史公平 P16：TP2、APC Off、无 profiler，10/10 client/server TTFT 配对获胜，所有 token IDs 与 Triton 相同。
- 这些结果是描述性证据，不是统计显著性、多请求并发、APC On 或长稳声明。

运行公开数值字段复算：

```bash
python3 tools/verify_evidence.py
python3 tools/verify_v11_static.py
```

## CUDA Graph 根因与限制

独立复现和 sanitizer 将原生 Graph 故障定位到 prepare 阶段的 TMA store。capture 中从临时宿主栈异步上传 descriptor，导致 replay 使用无效 descriptor。修复在 capture 时复用预热阶段同一 workspace 中已有 descriptor，非 capture 路径保持不变。

该修复不意味着任意动态地址均可 capture。调用方必须保证：

- capture 前使用兼容的 tensor 地址、shape 和 workspace 预热；
- Graph 生命周期内相关地址和 workspace 保持有效；
- 多 stream 或重叠调用使用独立 workspace；
- 不满足约束时使用经过验证的 Triton fallback。

## Staging 服务验证摘要

发布前 staging overlay 曾用于真实 Kimi Linear TP2 服务检查：

- APC Off、APC On、共享/不同前缀和双请求并发；
- reset 后缓存从命中变为未命中，再次请求恢复命中；
- 两个独立服务生命周期的重启检查；
- 请求窗口内观察到双 rank CUDA Graph replay；
- 非 capture 使用 Forge，capture 的薄回退路径另有 16/16 算子验证。

这些 runner、overlay 和原始服务日志不属于公开源码包。上述结果不能替代正式可配置后端，也不证明长时间稳定性或任意 workspace 生命周期。

## 性能复现边界

历史 V11 full-adapter 8192 均值与一次集成修复后的复测为：

| Track | 历史 V11 mean | 复测 mean | 复测 correctness |
| --- | ---: | ---: | --- |
| ordinary | 0.659951 ms | 0.732108 ms | 通过 |
| steep16 | 0.862972 ms | 0.935892 ms | 通过 |
| steep91 | 0.850341 ms | 0.919393 ms | 通过 |

复测三项均慢于历史结果，且没有同轮公平 Triton 性能计时，因此不能据此声称新的端到端加速比。公开仓库保留该差异，不用历史最好值替代复测值。

## 仍未完成

- 正式、默认关闭且可配置的 vLLM 后端及上游接入 PR。
- 多小时/天长时稳定性、内存泄漏和完整 worker 生命周期。
- 其他 GPU 架构、CUDA/PyTorch 版本和 backward/autograd。
- 任意动态地址下的原生 Graph 通用支持。
- 极端 FP32 prefix cancellation 的彻底数值修复。

这些项目保持未验证或后续工作，不以计划代替执行。
