# FlashKDA-Forge 公开发布审查

日期：2026-12-24（北京时间）。

## 发布范围

本审查针对独立、实验性的 FlashKDA-Forge v0.11.0 源码发布。公开 main 从单一脱敏发布提交开始，不携带私有 staging 历史，也不代表正式 vLLM 后端已经完成。

主 CUDA 源码 SHA256：
`c1a091eaa8be0a42c8335555f560e5f155b71b018b6514409a1030053b113ba9`。

Graph 回归测试文件 SHA256：
`a29dc3a6783a0f38ea7c4cd46a851f99ca57f06e6533eba95addffe60e4035e9`。

公开整理未修改 CUDA kernel、Python 数值 API 或测试源码。

## 内容、脱敏与凭据检查

- 公开工作树包含 52 个跟踪文件；不包含符号链接。
- sdist 包含 58 个文件，必需源码、测试、文档、证据和许可证均存在。
- 没有 `.env`、私钥、常见 GitHub/AWS 凭据、Bearer token 或常见 API key。
- 没有本地绝对路径、内部资源标识、内部任务记录或容器调度运行态。
- 没有模型、共享编译缓存、二进制扩展、core dump、Nsight/SQLite、PyTorch tensor、pytest 缓存或服务原始日志。
- staging 服务 runner、overlay 和内部生成配置不进入公开仓库或 sdist。
- 历史证据仅清洗元数据；6 个原始内容 SHA256 已对私有基线逐项复核，公开数值字段复算通过。
- `.gitignore` 排除后续本地构建、测试和服务产物。

## 许可证与归属

- MIT LICENSE 保留 MoonshotAI 和 INT21 AI 版权声明。
- NOTICE 明确本项目不是 Moonshot AI/NVIDIA 官方项目，也不是上游 FlashKDA。
- KDA-H100、FlashKDA、vLLM 和 Triton 的归属文本保存在 `licenses/`。
- vLLM、Triton、PyTorch、CUDA 和 Kimi 权重均为外部依赖，不随仓库再分发。
- 当前没有发现主源码许可证不明的阻塞；名称、归属和发布授权已经所有者发布流程复核。

## 最终验证

- Python compileall：通过。
- `tools/verify_evidence.py`：通过；8192 三轨均值、90 样本/行、P16 10/10 配对、192 条 stress、split4 观测和 prefix cancellation 限制均保持一致。
- `tools/verify_v11_static.py`：通过；update/output 各 4096 个坐标均完整且恰好一次，静态 payload/shared/流量复算完成。
- `tools/audit_freeze.py`：31 个公开记录文件通过，无缺失或哈希不匹配。
- sdist 内容、必需文件、敏感信息和常见凭据扫描：通过。
- 非特权源码构建：通过；目标 `sm_90a`，使用 README 所述分离 CUDA 头文件环境。
- 构建扩展导入：`flashkda-forge==0.11.0`，实际加载新构建扩展。
- 无 GPU 包装器测试：1 passed、3 skipped；跳过项需要 CUDA。
- 公开构建的原生 CUDA Graph capture + 两次 replay 回归：1 passed。
- 历史集成源码完整测试保持 249 passed；本轮没有修改该数值源码，因此不将其冒充为公开文档清洗后的全量 GPU 重跑。
- `git diff --check`：通过。

## 发布定位与剩余门槛

公开发布定位为 experimental / research preview。以下仍是后续工作：

- 正式、默认关闭且可配置的 vLLM 后端与上游接入 PR。
- 多小时/天长时稳定性，以及其他 GPU 架构、CUDA/PyTorch 版本和 backward。
- 任意动态地址下的通用原生 Graph 支持和极端 prefix cancellation 修复。

这些缺口不妨碍公开实验源码，但不得被描述为生产认证或正式 vLLM 接入已完成。
