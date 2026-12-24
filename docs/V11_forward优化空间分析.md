# V11 forward 优化空间分析

## 0. 范围、口径与结论

本报告只分析冻结的 FlashKDA-Forge V11 forward，不修改 kernel，不把历史 V3 的绝对性能当成 V11 数据。冻结 CUDA 源码 SHA256 为 `f9938dc29d526a937b828ba608534ce80df34895f84811abfb0ec5d9b1ac1a26`，原扩展 SHA256 为 `395b676065be5a3732af163629736ba7f2b24324c4242384ca19ca44b851fe27`。

标记约定：

- **实测**：已有 V11 CUDA Event、NCU、端到端原始 JSON 直接记录或由其做的算术复算。
- **静态**：由冻结源码、ptxas 或逻辑字节公式得到，不等于实测硬件流量或收益。
- **推测**：有证据支持的研究假设，但当前材料没有完成因果验证。

核心结论：

1. **rolling suffix-product 对当前 V11 forward 热点是 no-go，不是可直接迁移的优化。** V11 strong K1 的 direct-pairwise 已经用 FP32 前缀差把每个 `(i,j,d)` 的区间衰减化为一次减法和一次 `EX2`；没有 backward 的重复区间连乘，也没有 pair→gate 范围累加。把 rolling 搬进来不会得到 backward 的复杂度下降，更不能引用其约 4 倍结果。
2. **普通长序列优先看 K2，强衰减增量优先看 K1。** 8192 NCU 中 ordinary K1/K2 为 152.480/505.248 us，strong16 为 359.136/505.120 us；strong 相对 ordinary 的 K2 基本不变，增量在 K1 direct-pairwise。
3. V11 的 register-master 已消除大部分原有 K2 state shared 流量和冲突；**仍保留 output 所需的 BF16 shared state 读与每 tile 镜像写**。继续“只增加 BF16 私有寄存器”几乎没有明确流量可省，真正的工作是 output/update fragment 所有权重构。
4. 当前 anchored、简单转置/行距调整、split8、V12 store32 均有不采用或无一致收益证据；不能改名后重复盲试。进一步 Tensor 化必须解决对角块、多 warp 和准备/同步成本，而不是只打开已有 anchored。
5. **工程上 P0 是完成当前生产验证，不在验证期间 fork 新 kernel。** 本报告读取 `docs/PRODUCTION_VALIDATION.md` 时，本轮单卡矩阵仍在等待资源，双 rank、真实 TP2、APC、并发和重启等仍未验证；历史公平端到端结果不能替代这些门禁。

## 1. V11 实际执行路径

### 1.1 Python 到 CUDA launcher

`full_adapter` 的调用链为：

1. `flash_kda/__init__.py:214-252`：`fwd_adapter()` 创建/复用 workspace，调用 `_fwd_adapter_raw`；`qk_normalized=False` 时传 `normalize_qk=True`。
2. `csrc/flashkda_cuda.cu:7502-7520`：C++ `fwd_adapter()` 调用 `fwd_impl(..., use_tma_varlen=true, use_tma_recurrence_varlen=true, normalize_qk)`。
3. `csrc/flashkda_cuda.cu:6700-6828`：检查 state/varlen 合同、建立 workspace 和 TMA map，设置 `ws.softplus` 与默认关闭的 `ws.anchored`。
4. `csrc/flashkda_cuda.cu:6803-6818`：varlen 先启动 `prepare_tile_meta`。
5. `csrc/flashkda_cuda.cu:6887-7000`：启动 K1 prepare。V11 8192 NCU 实际模板为 `<ScaleOne=0, IsVarlen=1, FullTiles=0, UseTmaKrStore=1, UseTmaInputLoad=0, ..., NormalizeQK=1>`。
6. `csrc/flashkda_cuda.cu:7023-7063`：满足 strict 条件时启动 `<4,true,true>` fixed-split K2。

strict single-varlen split4 条件在 `csrc/flashkda_cuda.cu:7029-7031`：varlen、单序列、总长度是 16 的倍数、H=16、`ws.softplus==2`、同时有 input/output state 且 state 为 FP32。该 launcher 直接选择 `RegisterMaster=true`，不是仅设置一个运行时标志。非 strict 输入继续走通用或旧 fixed-split 实例，不能套用 register-master 的资源数字。

### 1.2 K1 prepare：普通与强衰减的分界

共同部分：

- 输入装载和可选 raw-QK 归一化：`csrc/flashkda_cuda.cu:3764-3923`。
- 每通道 FP32 gate prefix：`csrc/flashkda_cuda.cu:3925-3998`。
- tile 分类：`csrc/flashkda_cuda.cu:4000-4004`。softplus 下任一通道 `tile_gate_total < -126` 就通过 `__syncthreads_or` 让整个 tile 进入 direct-pairwise；这是 tile 级判定，不是逐 pair 判定。
- beta、workspace 和严格 block inverse 等后续处理仍执行：`csrc/flashkda_cuda.cu:4175-4194`、`4241-4321`。

普通/温和 tile：

- `direct_pairwise=false` 时走 `mma_prepare_l_mqk_16x16`，见 `csrc/flashkda_cuda.cu:4186-4188` 和 `1586-1642`。
- 先把衰减融入 BF16 Q/K 操作数，再做 Tensor Core 矩阵乘，见 `csrc/flashkda_cuda.cu:4081-4134`。
- 因而 ordinary K1 不应被描述为 direct-pairwise。现有 V11 证据没有给出每个输入池的精确危险 tile 比例，只能按实际分支条件和 NCU 管线构成归因。

危险 tile 的默认 V11 路径：

- 调用 `direct_pairwise_l_mqk_16x16`，见 `csrc/flashkda_cuda.cu:4010-4013`。
- 每线程持有一个 destination `row` 和相邻两个 source `col`，沿 `d=0..127` 做标量点积；核心在 `csrc/flashkda_cuda.cu:1324-1404`。
- 每个通道直接计算 `ptx_ex2(g_row[d]-g_col[d])`，再以 FMA 累加 L 和 QK 两个点积，见 `1367-1372`、`1393-1395`。
- 默认 `KDA_H100_ANCHORED` 未设置，`ws.anchored=0`，所以不是 anchored。V11 split/ragged 原始 JSON 也记录 `anchored_env=null`。

已有 anchored 仅是 opt-in：`csrc/flashkda_cuda.cu:4008-4009` 要求 dangerous、完整 16-token tile、严格 softplus 且环境开关开启。此时 direct 只保留两个对角 8×8 块，非对角块经 `mma_anchored_off_diagonal_16x8`，见 `4015-4048` 和 `1407-1435`。V11 源码中没有另一套可直接等同于历史 FlashKDA adaptive 的完整实现。

### 1.3 K2 strict split4：shared BF16 + FP32 register master

grid 为 `(n_seq=1, H=16, splits=4)`，即 64 个 CTA，每 CTA 256 线程；每个 CTA 负责 32 行 state，见 `csrc/flashkda_cuda.cu:5703-5709`、`5734-5757`、`7039-7048`。

每个 tile 的顺序必须保持为：

1. 双缓冲装载 K1 workspace、V、beta 等：`csrc/flashkda_cuda.cu:5814-5852`；具体 workspace 读在 `3194-3320`。
2. **先 output**：`mma_recurrence_output_tile_16x128_split` 在 `5854-5869` 被调用。它在 `1944-1959` 从 shared BF16 state 加载 fragment，此时还是本 tile 更新前的旧 state。split4 output 仅 `warp<2` 活跃，见 `1925-1934`。
3. output 还生成并使用 shared `u_tile`，再计算 intra-tile 输出，见 `1961-2046`。本路径 `kUseTmaOut=false`，`store_recurrence_output_fragment` 最终直接写全局 out，见 `1883-1891`；这里的“output shared 镜像”应指 BF16 **state** 镜像，不是一个额外的 TMA out 镜像。
4. **后 update**：预载 KR/gate 并同步，见 `5870-5880`；随后调用 register-master update，见 `5881-5890`。
5. update 使用 8 个 warp，每线程两个 16×16 tile、16 个 FP32 master 值；`fmaf(master,gate,add)` 在 `2547-2557`，MMA 和更新在 `2561-2630`。它不读旧 BF16 state，但仍把更新后的值转 BF16 并写 shared state，见 `2618-2623`。
6. initial/final FP32 master 按 update fragment 所有权直接从全局导入/导出，见 `5573-5634`、`5638-5683`、`5913-5922`。

因此 V11 不是完整 state 寄存器化，也不是每 tile 往返 HBM。output 与 update 的 warp/fragment 所有权正交，是后续删除 BF16 shared 镜像的主要结构障碍。

## 2. Rolling suffix-product 是否适用

### 2.1 Backward 为什么有效

`pr-prep/cudnn-bwd-evidence/ROLLING_READY_REVIEW.md:74-155` 给出的 backward 热点是：

- 固定 source `j`、推进 destination `i`，同一 `D(j,i)=prod(G[j+1..i])` 被不同目标 gate 反复从头扫描；
- pair 系数也随目标 gate 重复计算；
- 一个 pair 还要向 `[j+1,i]` 内多个 gate 累加。

rolling 把 decay 乘法从 O(n^4) 降为 O(n^2)，pair 系数从 O(n^3) 降为 O(n^2)，但保留 O(n^3) pair→gate 累加。这些条件来自 backward 特有语义，不是“凡有区间乘积都适用”。

### 2.2 V11 forward 不满足该热点结构

源码证据是 `csrc/flashkda_cuda.cu:1344-1397`：内层循环变量是 channel `d`，不是从 `j+1` 到 `i` 扫描 token；衰减只读两个已经算好的前缀并做一次 `EX2`。当前 thread mapping 也是固定 `(row,col)`，不存在固定 source 后顺序推进 destination 的循环。

令 tile 长度为 n：

- 当前 direct-pairwise 对下三角 pair、每 channel 做一次前缀差/指数和点积累加，规模是 O(n²D)，不是 backward 的 O(n⁴) 区间乘法。
- 若对每个 `(i,j)` 从头连乘实现 rolling，反而会引入 O(n³D) 乘法。
- 若重排为固定 `j`、递增 `i`，可以做到每对相邻 destination 只多乘一个 `G_i`，但这只是以 O(n²D) 乘法替换 O(n²D) `EX2`，**没有删除重复区间扫描，也没有渐近复杂度收益**。
- 这种重排还会引入 destination 方向的串行依赖、不同的 Q/K 访问与 fragment 写回布局；FMA 点积、L/QK 两份输出和后续 inverse 都仍在。是否降低 XU 压力而不被依赖链和额外指令抵消，目前没有证据。
- forward 没有 backward 的“一个 pair 向多个 gate 导数累加”，所以 rolling 报告中的 pair→gate 优化没有对应物。

**结论：rolling 在数学上可以另写一种 forward，但作为 V11 当前性能优化前提不成立，结论为 no-go。** 只有未来出现“固定 source、destination 推进、相同重叠区间被重复扫描”的新 forward 循环，才应重新评估；不能复制 backward 的复杂度表或加速比。

### 2.3 数值边界

V11 的 `g_cumsum` 是 FP32，direct 仍计算 `G_i-G_j`。已知 prefix cancellation 用例中，理想 token8 均值约 `0.0441941738`，实际为 `0.08837890625`，见 `evidence/v11/split-ragged-correctness.json:176-184`。rolling 若仍消费该前缀，不会修复此问题；若改为逐 token 真乘积，则已经改变数值算法和误差路径，需要独立 FP64、hard-reset、近零参考和回放验证，不能把它当作“顺便修复”，也不能与性能收益混为一谈。

## 3. 已有性能与 NCU 证据

### 3.1 正式算子与公平端到端

V11 `full_adapter` CUDA Event 每行 90 个样本，且计时前 correctness gate 通过：

| Track | 8192 mean | P50 | P95 |
|---|---:|---:|---:|
| ordinary | 0.659951 ms | 0.659392 ms | 0.664448 ms |
| steep16 | 0.862972 ms | 0.860896 ms | 0.874848 ms |
| steep91 | 0.850341 ms | 0.857216 ms | 0.861184 ms |

来源：`evidence/v11/performance.json:406-498`。16/64/1024/4096 也在同一原始文件，不用 V3 补齐 V11 矩阵。

公平 P16、TP2、APC Off、无 profiler 的 10 个配对样本中：

- client TTFT mean：Triton 0.448824 s，V11 0.429660 s，均值比 `1.044603×`，10/10 获胜；
- server TTFT mean：Triton 0.438154 s，V11 0.419101 s，均值比 `1.045460×`，10/10 获胜；
- server prefill mean：Triton 0.433464 s，V11 0.414331 s；
- TPOT 基本持平。

来源：`evidence/v11/fair-e2e.json` 中的历史 P16 逐请求结果。这是描述性、单请求 P16 结果，不是并发、APC On、长时稳定性或新 kernel 的收益承诺。

### 3.2 V11 NCU 主表

以下为独立 NCU 诊断轮；日志显示每个 kernel 40-pass replay 且未锁时钟，不能把这些时间冒充正式 CUDA Event。raw CSV 的实际 kernel 名确认 K2 为 `<4,true,true>`。

| 指标 | ordinary K1 | ordinary K2 | strong16 K1 | strong16 K2 |
|---|---:|---:|---:|---:|
| GPU duration | 152.480 us | 505.248 us | 359.136 us | 505.120 us |
| grid | 8192 CTA | 64 CTA | 8192 CTA | 64 CTA |
| registers/thread | 64 | 128 | 64 | 128 |
| dynamic shared/block | 41.504 KiB | 54.336 KiB | 41.504 KiB | 54.336 KiB |
| achieved active warps | 47.751% | 12.499% | 48.559% | 12.499% |
| register block limit | 4 | 2 | 4 | 2 |
| shared block limit | 5 | 4 | 未列于摘要 | 未列于摘要 |
| Tensor pipe active | 1.735% | 10.118% | 0.076% | 10.120% |
| FMA issue active | 23.734% | 12.887% | 32.406% | 12.889% |
| XU issue active | 14.214% | 0 | 31.737% | 0 |
| ALU issue active | 36.102% | 22.729% | 41.723% | 22.734% |
| LSU issue active | 28.515% | 18.577% | 31.813% | 18.580% |
| shared bank conflicts | 3,648,730 | 1,680,058 | 6,216,522 | 1,675,358 |
| local spilling requests | 0 | 0 | 0 | 0 |

来源：`v11-ordinary-ncu-comparison.json`、`v11-strong16-ncu.json`、`anchored-strong16-ncu-comparison.json` 及对应 `ncu/*raw.csv`。其中 ordinary/strong 的 K2 时间和几乎所有计数一致，支持“强衰减新增成本在 K1”。

meta kernel 实测为 ordinary 3.456 us、strong16 3.424 us。ordinary 的 meta+K1+K2 合计 661.184 us，strong 为 867.680 us；K2 分别占三者总和约 76.4% 和 58.2%。

### 3.3 K2 DRAM、occupancy 与剩余 shared

NCU raw CSV 实测：

| 指标 | ordinary K2 | strong16 K2 |
|---|---:|---:|
| DRAM read | 146.051072 Mbyte | 146.039296 Mbyte |
| DRAM write | 30.808320 Mbyte | 33.215744 Mbyte |
| DRAM cycles active / elapsed peak | 17.169% | 17.405% |
| L1TEX throughput / elapsed peak | 22.046% | 22.034% |
| LTS throughput / elapsed peak | 21.159% | 21.170% |
| waves/SM | 0.28 | 0.28 |
| active warps per active SM cycle | 约 8.0 | 约 8.0 |

这些数字不支持“K2 全核 DRAM 带宽饱和”。64 CTA、0.28 waves 和约 12.5% achieved occupancy 说明可用并行度不足是重要现象；128 regs 虽将理论 block 限为 2，但当前 grid 本身也不足以填满机器。**推测**是顺序 tile 依赖、fragment 映射和延迟共同限制，现有汇总没有足够 stall/source 计数来指定唯一主因，不能只凭 occupancy 就断言 split8 会更快。

静态上，V11 split4 每 CTA/tile 仍有 output BF16 state 读 8 KiB 和 update BF16 镜像写 8 KiB。若 64 CTA、512 tile 全走 strict，剩余 state shared 逻辑流量为 `64×512×16 KiB=512 MiB`；这不是 HBM 流量，也不等于冲突字节。对应分配和公式见 `evidence/v11/static-verification.json:72-91`。

V9→V11 的同形状 NCU 仅用于验证当前方法已取得的收益：K2 648.480→505.248 us，shared conflicts 9,956,973→1,680,058，shared wavefronts 38.53M→18.65M，occupancy 约 12.5% 不变。它同时说明：**旧 master LD/ST 已不应继续作为 V11 热点，剩余冲突也不能全部归给 BF16 state。** 当前没有 V11 逐指令 SASS 证据把剩余 1.68M 冲突精确分配给 KR、state 或其他 buffer。

## 4. 各优化方向的判断

### 4.1 Rolling：当前停止

- 收益依据：只有“EX2 可能换成乘法”这一局部假设；没有重复区间扫描可删。
- 风险：destination 串行化、额外 gate 读取/乘法、布局重排、累加顺序和数值路径变化；strong K1 还有大量 FMA/ALU/LSU 工作，不会因 rolling 消失。
- 决策：**no-go，不进入当前原型队列。**
- 重新开启条件：先有 forward 专属操作数/动态指令模型，证明总工作和关键路径确有下降；随后原型至少保持 K1 64 regs、零 spill，NCU 证明 XU/关键路径改善，并通过独立 FP64、tail/ragged、hard-reset、prefix cancellation 和 16–8192 全轨道性能门禁。任何一项不成立即停止，不用 backward 结果补缺。

### 4.2 Anchored/adaptive 与 K1 Tensor 化

已有 V11 同一扩展的 anchored 实测（V13 只是环境开关，不是 V11 新基线）：

| Track | V11 同卡 | Anchored |
|---|---:|---:|
| ordinary 8192 | 0.667769 ms | 0.659598 ms |
| strong16 8192 | 0.899250 ms | 0.902268 ms |
| strong91 8192 | 0.867950 ms | 0.877009 ms |

strong16 K1 NCU 从 359.136 增至 391.456 us。FMA 32.406%→27.045%、XU 31.737%→26.961%、conflicts 6.217M→5.150M，但 Tensor pipe 仅 0.076%→0.217%。这证明 MMA 确实执行，也证明减少标量工作被 anchor 准备、单 warp off-diagonal MMA 和同步成本抵消。来源：`anchored-strong16-ncu-comparison.json`、`combined-v13-k1-anchored/{performance.json,v11-same-gpu-performance.json}`。

- **现有 anchored：停止，不采用。** ordinary 非危险路径本来就不应受益；strong 也没有收益。
- **历史 FlashKDA adaptive：只能作为设计参考，不能作为 V11 收益证据。** 它属于另一实现/资源点；V11 自身已经按危险程度选择 direct，ragged tail 仍 direct。
- **新 Tensor 化：有条件保留为强衰减专用第二优先级。** 必须同时设计对角块安全分解、多 warp/流水和 shared 布局，解释如何避免 V13 的准备与同步成本。仅做 QK accumulator post-scale 在数学上不等价，因为衰减在 channel 维归约之前。

### 4.3 K1 布局与标量循环

V11 strong K1 的 6.216M shared conflicts、FMA/XU/LSU 压力和近零 Tensor 利用率都是实测，说明 direct 循环仍有优化空间。可是历史上完整 Q/K/G transpose、gate-only transpose、vec4、shared atomic 都已出现回退或负收益；V9 的双列阻塞已经是 V11 当前实现，不应重复。

可考虑的原型不是盲目换 stride，而是**以 direct 循环为单位的布局/调度重构**：明确每个 lane 的 row/column/channel 所有权、向量化访问、双点积复用和后续 L/MQK fragment 写回，静态证明不会增加重复 pair 工作。

Go 条件：保持约 64 regs、零 spill 和当前占用；NCU source/SASS 能确认冲突与指令下降；ordinary、mild、strong16/91、ragged/tail 分开计时。若靠增加寄存器或全量转置换取冲突下降，历史证据已表明很可能被 occupancy/staging 抵消，应停止而不是扫参数。

### 4.4 K2 output/update 所有权与 BF16 shared 镜像

这是普通路径最值得研究的结构方向，因为 K2 占 ordinary 诊断时间约四分之三，且仍有静态 512 MiB/call 的 state shared 逻辑读写。但收益不能从该字节数直接推算。

仅把 BF16 fragment 再放进 update 私有寄存器没有意义：output 仍必须读 shared，镜像仍必须写。要删除流量，必须让 output 和 update 共享同一状态所有权，或重新推导 output 的跨 warp partial-result 归约。

当前障碍是静态确定的：split4 output 只用 2 个 warp，每个 warp 固定一个 V row block、遍历 8 个 K block；update 用 8 个 warp，每个 warp 固定 K col block、遍历 2 个 V row block。简单对齐 output 会把 update 活跃 warp 降为 2，并提高活跃线程 payload；保留 8-warp update 则 output 需要跨 warp 归约。

决策：**有条件作为第一优先级的结构设计/小原型，不是立即可做的局部补丁。** 先给出无重复坐标、无读写竞态、保持“旧 state output→FP32 FMA update”顺序的映射，再谈实现。若方案需要大量跨 warp 归约、动态索引 master、超过 128 regs 或 spill，no-go。

### 4.5 进一步寄存器化

当前 strict split4 为 128 regs、0 stack、0 spill，每线程已有 16 个跨 tile FP32 master 值。128×256×2 已用满每 SM 65,536 registers 的两-block预算。

- 只增加 BF16 私有副本：不释放 shared，也不删除 output 读/镜像写，停止。
- 完整 BF16+FP32 寄存器化：只有完成上节所有权设计后才有意义；不能直接扩大现有数组。
- 通过动态索引或更大 fragment 强塞寄存器：有高 spill/调度风险，当前无依据。

### 4.6 Split 调整

split8 虽能把每线程 master payload 从 16 降为 8，并把 grid 从 64 增至 128 CTA，但会增加 workspace/stage 重复装载和 block 调度。历史 shared split8 在长序列各轨道约 4%–6.6% 回退，见 `combined-v4-split8/split8-summary.json`；这不是 V11 的绝对性能，却是明确的负先验。

决策：**当前不盲做 split8/split2 扫描。** 只有先补齐 V11 K2 stall、每 SM 活跃 CTA、重复 workspace 字节和 tail/wave 证据，并提出能抵消重复工作的具体方案，才允许单个 split8 假设验证。若只因 occupancy 低就增加 split，no-go。

### 4.7 K1/K2 fusion、workspace 与 launch/meta

K1 仍写 kd/qd/kr/inv/mqk 等到 workspace，K2 再读，源码见 `csrc/flashkda_cuda.cu:4241-4321` 与 `3194-3320`。cuDNN ordinary fused NCU 为 483.584 us，而 V11 K1+K2 为 657.728 us，说明存在结构差距，但不证明差距全由 workspace 或 launch 引起。

K2 DRAM 指标并不支持先做“HBM 带宽削减”这一单一归因。完整 fusion 还牵涉跨 tile state 所有权、K1 的 tile 并行与 K2 顺序递推，属于比 register-master 更大的重写。决策：保留为长期研究，先补逐类全局字节、stall 与流水线证据，不作为当前小原型。

8192 下 meta 仅约 3.4 us，占三 kernel 总时长约 0.4%–0.5%，不是长序列主线。16/64 的 V11 总延迟只有约 30–40 us，launch/meta/host descriptor 可能更重要，但现有材料没有短序列逐项分解。若未来专门优化短序列，应先采集 launch 与 host 时间线；当前不凭比例猜测收益。

## 5. 优先级与 go/no-go 总表

| 优先级 | 方向 | 当前决策 | 必须满足的条件 |
|---|---|---|---|
| P0 | 生产验证 | 继续，不被优化打断 | 完成本轮单卡、双 rank、TP2、APC、Graph、并发、重启/恢复矩阵；历史结果不替代本轮 |
| P1（验证后） | K2 output/update state 所有权与 BF16 镜像 | 先做设计评审，满足后才小原型 | 无跨 warp 昂贵归约；保持数值顺序；坐标/同步静态覆盖；128 regs、零 spill；NCU 与无插桩 ordinary 收益闭环 |
| P2（强衰减专项） | K1 direct 布局 + 对角/多 warp Tensor 化 | 有具体新设计才原型 | 解释并避开 V13 anchored 开销；约 64 regs、零 spill；strong 改善且 ordinary/ragged/tail 不回退 |
| 停止 | rolling suffix-product | 不适用于当前热点 | 只有 forward 新循环真实出现重复区间扫描才重审 |
| 停止 | 现有 anchored、简单转置/stride、vec4/atomic | 已有负收益或开销证据 | 除非新设计改变已被实测的开销项 |
| 停止 | 只增加 BF16 寄存器、动态索引 master | 无流量收益或高 spill 风险 | 必须先解决 fragment 所有权 |
| 暂缓 | split8/split2、完整 K1/K2 fusion | 缺关键证据或结构跨度过大 | 先补 stall、流量、并行度和重复工作证据，不做参数扫描 |
| 暂缓 | 8192 launch/meta | 占比很小 | 短序列另立项并先补分解证据 |

## 6. 后续原型统一验证要求

任何未来改动都应在独立实验分支/目录进行，不修改本次冻结证据，并至少满足：

1. **绑定实现**：记录源码和扩展 SHA256、实际导入路径、实际模板 kernel 名、GPU、构建参数；NCU 诊断轮与正式计分轮分离。
2. **资源门禁**：读取实际活跃实例的 ptxas register/stack/spill/shared；若讨论指令收益，补 V11 对应版本的 SASS/source 关联，不能只用数组大小或旧 V3 SASS。
3. **数值门禁**：同时检查 output 和 final FP32 state；覆盖 strict ordinary/strong、非零 initial state、16 对齐与 ragged/tail、非 strict 回退、hard-reset、近零参考、replay/batch invariance。改变 direct 求值顺序时用独立 FP64 参考，不把“与 V11 非逐 bit 相同”自动判错，也不放宽容差掩盖 prefix cancellation。
4. **并发与生命周期**：workspace 复用、独立 stream、CUDA Graph capture/replay 和 state 生命周期不能因 shared/register 重映射而退化。
5. **性能门禁**：沿用相同输入池、CUDA Event、多轮 ordinary/strong16/strong91 和 16–8192 矩阵；NCU 只用于解释。只有收益稳定、无正确性/资源回退才进入公平端到端复测。
6. **停止纪律**：若冲突下降被寄存器/occupancy/staging 抵消，或无一致正式收益，记录负结果并停止；不继续盲扫 split、stride、launch bounds 或 register 数组。

## 7. 证据索引

仓库内：

- `csrc/flashkda_cuda.cu`：V11 K1/K2、launcher 和 fragment 所有权源码。
- `flash_kda/__init__.py`：Python adapter/backend 调用链。
- `docs/V11_冻结与方法.md`：strict 域、寄存器/shared 方法与已知数值限制。
- `docs/开源准备与生产验证复盘.md`：冻结、历史结果与生产边界。
- `docs/PRODUCTION_VALIDATION.md`：本报告读取时的本轮验证状态。
- `evidence/v11/performance.json`：V11 16–8192 正式 CUDA Event 与 correctness。
- `evidence/v11/static-verification.json`：fragment 坐标、payload、shared 和逻辑流量。
- `evidence/v11/split-ragged-correctness.json`：实际 `<4,true,true>` 路径、ragged 和 prefix cancellation。

外部历史材料：

以下材料未随公开源码分发，只保留方法和结论索引，不包含本地路径：

- V11 原始构建、测试和分析快照。
- V9/V11 ordinary 与 strong16 NCU 对照，以及 register-master 模板、grid、DRAM、管线和占用计数。
- anchored 候选的定点 NCU 与同条件 V11 对照。
- split8 历史负收益结果。
- 公平 P16 端到端逐请求与配对结果。
- backward rolling 的适用条件、复杂度、数值和实测边界。

公开可复核的数值字段和来源哈希以 `evidence/v11/`、`freeze/manifest.json` 与 `freeze/release-sanitization.json` 为准。
