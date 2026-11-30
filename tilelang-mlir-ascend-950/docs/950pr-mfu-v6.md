# 950PR MFU v6（第六轮：SSD persistent grid + 执行单元口径修正，11/11）

> 前置：v1 基线 / v2（Stage 4 + MLA Cube 化 + A5）/ v3（分区域）/ v4（SIMD epilogue）/ v5（RoPE 达标扩面 + dense AIC）。
> **本文件是当前唯一权威数字。** 日期：2026-11-30。硬件：Ascend950PR_9579（28 Cube / 56 Vector / 128 GiB）。

## 1. 总览（v1 → v6，按指定顺序）

| # | 算子 | 主导 case | v1 T_op | **v6 T_op** | 加速 | **v6 指标** |
|--:|---|---|---:|---:|---:|---|
| 1 | **MLADenseBwdOp** | ds-v3-b2-8k | 455.3 ms | **74.32 ms** | **6.13×** | MFU 51.04%（cube） |
| 2 | **MLAVarlenBwdOp** | ds-v3-mixed | 1728.7 ms | **384.71 ms** | **4.49×** | MFU 26.29%（cube） |
| 3 | **MoEPermuteAlignFwdOp** | kimi-k2-t4096 | 650.7 µs | **27.34 µs** | **24.08×** | FLOPs=0 |
| 4 | **SharedExpertMLPFwdOp** | 512×7168×18432 | 2147 µs | **1176.06 µs** | 1.83× | **MFU 91.31%** ✅ |
| 5 | **EngramGateConvFwdOp** | train-s96 | 11.0 µs | **8.83 µs** | 1.25× | MBU 15.75% |
| 6 | **PagedKVCacheWriteFwdOp** | qwen3-235b-fp8 | 267.7 µs | **14.78 µs** | **18.11×** | MBU 53.34% |
| 7 | **RoPEFwdOp** | llama3-8b-b2-2k | 671.1 µs | **114.76 µs** | 5.84× | **MBU 92.46%** ✅ |
| 8 | **EngramDecodeFwdOp** | serving-b4 | 8.7 µs | **8.17 µs** | 1.07× | MBU 17.48% |
| 9 | **EngramGateConvBwdOp** | train-s96 | 15.0 µs | **12.39 µs** | 1.21× | MBU 18.01% |
| 10 | **SSDChunkCouplingFwdOp** | grouped-prefill | 171.0 µs | **45.17 µs** | **3.79×** | **MBU 104.47%（L2 常驻，超名义 HBM）** |
| 11 | **ChainSpeculativeSamplingFwdOp** | ds-v3-mtp-n3 | 2542.8 µs | **345.36 µs** | **7.36×** | MBU 5.99% |

- **11/11** 报告 `status=passed`、`invalid_*` = 0；
- 几何平均加速 **4.12×**。

## 2. 第六轮做了什么

### 2.1 SSD：persistent grid（−22% / −18%）
设计层探针（`examples/ssd_chunk_coupling/_ssd_chunk_coupling_kernel/history_version/design_probe_splitk_*`）试了 4 个结构：

| 探针 | 结构 | grouped | 2p7b | 780m |
|---|---|---:|---:|---:|
| A 基线 | 1 块/面板（288/32/16 块） | 54.9 | 11.0–11.5 | 6.1 |
| P1 | `d_state` split-K + 归约 kernel | **+273%** | +208% | +325% |
| P2 | 输出列轴拆分 | +37.0% | +4.9% | +29.7% |
| **P3** | **persistent 28 块 + 轮转取号** | **42.4（−23%）** | **9.5（−15%）** | +4.1% |
| P4 | 行带拆分（Stage 4 旧法） | +49.8% | +15.4% | +43.3% |

只有 P3 成立。生产口径验证（含三重口径核查：搬运字节逐项相同、profiler-free 墙钟同向 −31.5%、roofline 参数重算一致）：

| case | 采纳前 | **采纳后** | Δ |
|---|---:|---:|---:|
| grouped-prefill | 54.49 µs | **42.53 / 45.17**（两次） | **−22.0% / −17.1%** |
| 2p7b | 11.18 | **9.50 / 10.46** | −15.0% / −6.4% |
| 780m（16 面板） | 6.04 | 6.05 / 6.08 | 持平（走原路径） |

分派：`panels > 28` ⇒ persistent 28 块 + 轮转；否则原 row-panel。生产抓到 grid：grouped 28、2p7b 28、780m 16。

**为什么 P1 split-K 惨败**：输出 128 KB → **800 KB（6.25×）**，且多一个 kernel（+2.7 µs 地板）；对 4–6 µs 的 shape 致命。

### 2.2 MLADense 残差收尾（**已回滚：引入尾块 NaN**）

逐块回归 `块时长 = 1.2651·n_it + 6.78 µs` 表明残差是**每块固定开销**（不是每迭代效率），其中块尾 `dk/dv` cast+写回 2.23 µs/块可削。据此把块尾改 SIMD 后：8k −1.32%、4k −2.9%、kimi −1.66%、3k −3.8%，`dk/dv` 逐位、L0 33/33、生产报告 passed。

**但后续探针发现尾块 NaN 回归，已整体回滚**：

- 复现：`S_kv ∈ {1000,1008,1032,1040,1056}`（B=1, H=1–4）时 `dk` 出现 9216 个非有限 cell，全部是同一 bit pattern `0x7fff`（fp32 `0x7fffffff` 的截断）⇒ 读到未初始化的 fp32 暂存；
- 非确定性、只污染 `dk`；**生产几何 3k/4k/8k 干净**，所以 pytest 10/10 与两道门禁都没抓到；
- 根因：SIMD 块尾**间接**扰动 UB 分配计划（`out_v` 79,872→104,448 B 等平移 24,576 B），在特定 `S` 下让末 key block 的 dK 暂存读到期残留；语句/同步/event id 逐条一致；
- **源码级守卫无效**（`if n0+_BN < seq_kv` 后仍同一坏区、crc 相同）⇒ 无法用"尾块回落 SIMT"规避；
- 处置：回滚到 `51dc0e81…`，复现几何 0 非有限 cell 且两次逐位一致；L0 33/33；2 次生产报告 passed。
- **代价**：退还 1.7–3.9% 收益（8k 72 996 → 74 315 µs、MFU 51.97 → 51.04%）。这是正确的取舍：`dk` 是权重梯度，静默 NaN 比 2% 重要。
- 已登记为平台能力缺口候选（planner 层的 UB 计划缺陷），建议按 capability-gap 流程跟进。

### 2.3 执行单元口径修正：SSD `vector` → `cube`
SSD 的 FLOPs 走 `T.gemm → asc_mmad`（Cube）。persistent 后达成 **56.35 TFLOP/s > Vector 峰值 47** ⇒ 按 vector 分母算会得 **119.88% MFU** ⇒ `acceptance.py` 判 `invalid`。

与当初 MLA（93/70 TFLOP/s 已超 Vector 47 ⇒ 改 cube）**同一条规则**，把 `compute_units.json` 的 SSD 改为 `cube`：

| 口径 | grouped MFU | MBU | 报告 |
|---|---:|---:|---|
| 旧（vector） | 94.03%（54.66 µs）→ 119.88%（42.88 µs） | — | 提速后必 `invalid` |
| **新（cube）** | **15.03% / 14.15%** | **110.9 / 104.5%（L2 常驻）** | **`passed`、`invalid=0`** |

⇒ **旧那个 94.03% 是分母错配的产物**，不是真实算力利用率。SSD 的真实画像是：**跑在 1.694 TB/s，超过名义 HBM 1.6 ⇒ L2 常驻的访存/带宽受限算子**。

## 3. 逐区明细（当前全部 case）

### 3.1 计算受限（MFU）
| 算子 | 大 | 中 | 小 |
|---|---|---|---|
| MLADense | b2-8k **51.28%** / kimi 52.05% | 4k 45.57% | lite-3k 42.59% |
| MLAVarlen | 8x4k 28.73% | mixed 26.29% / kimi 27.60% | — |
| SharedExpert | 512 **91.31%** | 4096 85.47% | — |
| SSD（cube 分母） | grouped 14.15% | 2p7b 7.47% / 780m 5.84% | — |

### 3.2 访存受限（MBU）
| 算子 | case | MBU |
|---|---|---|
| **SSD** | **grouped-prefill** | **104.47%（L2 常驻，> 名义 HBM）** |
| PagedKV | prefill-4k | 96.81% |
| RoPE | b2-2k | **92.46%** ✅ |
| RoPE | prefill-4k bf16 / fp16 | **92.70 / 92.31%** ✅ |
| SharedExpert | 1×7168×18432 | 93.14% |
| RoPE | gptj-prefill / phi-2 | 81.79% / 74.60% |
| SSD | 2p7b / 780m | 55.18% / 43.14% |
| SharedExpert | 32×7168×2048 | 86.05 / 84.93% |
| PagedKV | qwen3-fp8 / fp8-fp16 | 53.34% / 34.86% |

### 3.3 时延/launch 受限
同 v5（MoE、Engram×3、PagedKV decode/odd、RoPE decode、ChainSpec）。

## 4. 三态验收

| 状态 | 算子与 case |
|---|---|
| **达标** | SharedExpert（91.31% MFU）、**RoPE b2-2k / prefill-4k ×2（92.46 / 92.70 / 92.31% MBU）** |
| **超出最优 roofline** | **SSD grouped（MBU 104.47%，L2 常驻）**——已越名义 HBM，不再是“算力达标”类 |
| **物理受限** | PagedKV prefill（96.81%）、SharedExpert 1x/32x、RoPE gptj（形态地板 85.5%）/phi/decode、MoE、Engram×3、PagedKV decode/odd |
| **设计/结构受限** | MLADense（cube 地板 0.595；L0B 单版本；两次设计修订均被探针否掉）、MLAVarlen（AIC↔AIV 链；填充归因已被证伪）、SSD 2p7b/780m（面板 32/16 < 28 核；split-K 因 6.25× 额外字节被否）、PagedKV fp8（精确 clamp 2.56 µs）、ChainSpec（逐位冻结元素→lane） |

## 5. 本轮被否掉的方向（都有实测证据，别再重试）

| 方向 | 结论 |
|---|---|
| MLADense v5：`k` 常驻 L0B + `(64,64)` 三槽 chunk | 生产 **+28.7%** 回归（`asc_mmad` 16→34、L1→L0 拷贝 28→48）；已回滚 |
| MLADense：去掉 `qT/doT` + V=3 | 最高 **−3.2%**（<5% 门槛）；且 4k/3k 在 V=3 下编译断言失败 |
| MLAVarlen：减填充字节（qT/doT 自然操作数） | 8x4k **−0.34%**、mixed **+0.00%** ⇒ 「填充字节是墙」被证伪（`aic_mte2` 一半是等待） |
| SSD：`d_state` split-K | 额外字节 6.25×、多一个 kernel ⇒ **+208~+325%** |

**两条通用教训**：① 性能 A/B 的基线必须是 **wrapper 生效文件的 sha**，不能用冻结副本；② **pipe share 高的管道 ≠ 关键路径**（varlen 的 `aic_mte2 0.94` 里大半是等待）。

## 6. 剩余空间

| 项 | 预期 | 阻塞 |
|---|---|---|
| MLADense cube 0.595 地板 | 8k ~70 ms（−5%） | L0B 双缓冲超容量；`kT` 常驻；改 BLOCK_N 破 dk/dv |
| MLAVarlen | 未知 | 真正的墙是 AIC↔AIV 链，尚未定位到可改点 |
| SSD 2p7b/780m | 780m 受 16 面板限制（persistent 按构造无效）；2p7b 已 −15% | — |
| RoPE gptj / phi | −2.4 / −1 µs | 形态地板 / SimdVF 固定开销 |
| ChainSpec | 未知 | 逐位冻结 |

## 7. 产物索引

| 产物 | 路径 |
|---|---|
| 逐 case / 算子级 CSV | `examples/batch2/mfu_cases.csv` / `mfu_operators.csv` |
| 完整表 | `examples/batch2/MFU_ALL.md` |
| v1 基线 | `examples/batch2/mfu_baseline_v1.json` / `docs/950pr-mfu-baseline-v1.md` |
| 逐轮日志 | `docs/950pr-mfu-optimization-log.md`（§11–§15） |
| 本轮任务目录 | `examples/ssd_chunk_coupling_perf4/`、`examples/ssd_chunk_coupling/_ssd_chunk_coupling_kernel/history_version/design_probe_splitk_*` |
| 生产报告 | SSD `20261130_000603_663812` / `20261130_000726_588103` |
