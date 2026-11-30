# 950PR MFU v5（第五轮：RoPE 达标扩面 + MLADense AIC 装载重排，11/11）

> **已被 `docs/950pr-mfu-v6.md` 取代。** 本文件保留第五轮记录。

> 前置：`docs/950pr-mfu-baseline-v1.md`（v1）、`docs/950pr-mfu-v2.md`、`docs/950pr-mfu-v3.md`、`docs/950pr-mfu-v4.md`。
> **本文件是当前唯一权威数字。** 日期：2026-11-27。硬件：Ascend950PR_9579（28 Cube / 56 Vector / 128 GiB）。

## 1. 总览（v1 → v5，按指定顺序）

| # | 算子 | 主导 case | v1 T_op | **v5 T_op** | 加速 | **v5 指标** |
|--:|---|---|---:|---:|---:|---|
| 1 | **MLADenseBwdOp** | ds-v3-b2-8k | 455.3 ms | **73.93 ms** | **6.16×** | **MFU 51.31%** |
| 2 | **MLAVarlenBwdOp** | ds-v3-mixed | 1728.7 ms | **384.71 ms** | **4.49×** | MFU 26.29%（8x4k 28.73%） |
| 3 | **MoEPermuteAlignFwdOp** | kimi-k2-t4096 | 650.7 µs | **27.34 µs** | **24.08×** | FLOPs=0 |
| 4 | **SharedExpertMLPFwdOp** | 512×7168×18432 | 2147 µs | **1176.06 µs** | 1.83× | **MFU 91.31%** ✅ |
| 5 | **EngramGateConvFwdOp** | train-s96 | 11.0 µs | **8.83 µs** | 1.25× | MBU 15.75% |
| 6 | **PagedKVCacheWriteFwdOp** | qwen3-235b-fp8 | 267.7 µs | **14.78 µs** | **18.11×** | MBU **53.34%** |
| 7 | **RoPEFwdOp** | llama3-8b-b2-2k | 671.1 µs | **114.76 µs** | 5.84× | **MBU 92.46%** ✅ |
| 8 | **EngramDecodeFwdOp** | serving-b4 | 8.7 µs | **8.17 µs** | 1.07× | MBU 17.48% |
| 9 | **EngramGateConvBwdOp** | train-s96 | 15.0 µs | **12.39 µs** | 1.21× | MBU 18.01% |
| 10 | **SSDChunkCouplingFwdOp** | grouped-prefill | 171.0 µs | **54.66 µs** | 3.13× | **MFU 94.03%** ✅ |
| 11 | **ChainSpeculativeSamplingFwdOp** | ds-v3-mtp-n3 | 2542.8 µs | **345.36 µs** | **7.36×** | MBU 5.99% |

- **11/11** 报告 `status=passed`、`invalid_*` = 0；
- **达标 3 个算子 / 5 个 case**：SSD（94.03% MFU）、SharedExpert（91.31% MFU）、
  **RoPE 三个 case ≥90% MBU**（b2-2k 92.46 / prefill-4k bf16 92.70 / fp16 92.31）；
- 几何平均加速 **4.05×**。

## 2. 第五轮做了什么

### 2.1 RoPE：中区冲过 90%（prefill-4k 两档）
| case | 前 | 后 | Δ | MBU |
|---|---:|---:|---:|---|
| prefill-4k bf16 | 61.9 µs | **57.31** | −7.3% | 84.8 → **91.52%（表口径 92.70%）** |
| prefill-4k fp16 | 61.7 µs | **57.64** | −6.6% | 85.0 → **91.00%（表口径 92.31%）** |
| gptj-prefill | 58.0 µs | **51.61** | −10.9% | 72.4 → **81.28%（表口径 81.79%）** |
| phi-2 query-only | 10.19 µs | **8.33** | −18.3% | 62.8 → **76.91%** |
| b2-2k（大区） | 114.39 | 114.44 | 噪声，**设备码逐字节相同** | 91.64% |
| decode-b64 | 5.785 | **5.761** | −0.4% | 14.23% |

三个关键机制：
1. **`nsub == num_stages`**：块内子 tile 数**就是**流水深度（npuir 的 transform 只做多缓冲）——prefill 512→342 块、mte2 占空 45.1%→53.5%；邻近值 nsub 2/4/5 全回退。
2. **cos/sin 的 lane pattern 在寄存器里构造**（`vselr` + 符号向量），取代 `(step×64)` 的标量 staging 遍——phi scalar 0.237→0.187。
3. **phi 块数拉到一波**（112→50 块，−13%）；同时定位并修掉上一轮 "phi `bt=step` 会 L0 失败" 的谜团：ILV/small-half 路径没强制 `step == bt·nsub`。

**双变体分派（消掉取舍）**：`_STEP_PRE=24`（大 shape 优）与 `16`（decode 优）编两份，调用期按 token 数选，
阈值实测 **384**（交叉点）。证据：tokens=64 走 small、4096 走 large，输出与 golden 逐位相同。
这是用「同一 prim_func 两份编译产物 + host 侧按 token 数选择」，不是 kernel 内 Python 分派。

> 顺带否证：`vcvt(part=0/1)` 不能拆 16-bit 整寄存器的低/高半；fp16 与 bf16 的 RoPE 指令序列相同（只差类型拼写）。

### 2.2 MLADense：AIC 装载重排（−4.3~−6.3%）
| case | 前 | 后 | Δ | MFU | cube |
|---|---:|---:|---:|---|---|
| ds-v3-b2-8k | 77 265 µs | **73 928** | **−4.32%** | 49.10 → **51.31%** | 0.537 → **0.562** |
| kimi-k2-8k | 19 455 | **18 225** | **−6.32%** | 48.74 → **52.03%** | 0.531 → 0.569 |
| ds-v3-4k（bf16/fp16） | 11 053 | **10 416 / 10 421** | −5.8% | 42.9 → 45.5% | 0.505 → 0.539 |
| ds-v2-lite-3k | 3 349 | **3 146** | −6.08% | 39.8 → 42.4% | 0.488 → 0.523 |

**唯一改动**：GEMM 组顺序改为 **dQ→dK→dV**，并把 `kT_s→b_hi`（36 864 B，唯一「生产者与迭代无关」的操作数）
从组尾挪进 `_scores` 的 `s` MAD 窗口。纯装载顺序，tiling/L1/L0/epilogue 未动；`dk/dv` 全 case 逐位。

**地板已量化**：AIC 时间线 = `cube 0.784 + B 操作数 118 784 B ÷ 284 GB/s = 0.418 + 不可隐藏 A 36 864 B = 0.130`
⇒ **1.317 µs/迭代（cube ≤0.595，8k ≈70.0 ms）**；实测 1.393（残差 5.8%）。
再往下需要 **L0B 双缓冲**（`2×36 864 > 65 536`，只剩 4 KiB）或 `kT` 常驻（36 864 B）——都被容量锁死。
预取深度经消融证明**不是**约束（`q/do` 提前 ±0.01%，`pT/dsT` 提前回退 0.6–1.4%）。

### 2.3 被证否的方向（留下证据，不再重试）
| 方向 | 结论 |
|---|---|
| **消 `ZerosLike`**（8k −964 µs，实测 −983 µs） | **语义不成立**：dq 的每个 (行块, head) 有 1–86 个并发 CTA 各写一次，"首个写回"并非时间上先到 ⇒ 8k **85.4%** / 4k **77.3%** cell 越界；且违反冻结契约 `L0-14 store-atomic-prefilled`（P5）。要落地需设计层改契约 + 跨 block barrier。 |
| **合并 `_delta`** | 数据流阻塞：delta 是全 key 轴归约，`_bwd_main` 的 CTA 只看到 96 个 key 且无 `o` 入参；内联重算要多读 22.7 GB（≥8.4 ms）换 0.715 ms。 |
| **MLA `dq` 逐位** | 生产 `dq` **本身 run-to-run 不逐位复现**（原子顺序抖动：4k 6 485 cell / max 4.9e-4；8k 38 561 / 9.8e-4）⇒ 验收口径应表述为「同一求和结构、仅原子顺序抖动」。 |
| **`ZerosLike` 2.7 TB/s 常数** | 误引：实测 **1.67（1.61 GB）/ 1.84–1.89（403 MB）/ 2.61 TB/s（151 MB < 1.2×L2）**，大 shape 已在写地板。 |

## 3. 逐区明细

### 3.1 计算受限（MFU）
| 算子 | 大 | 中 | 小 |
|---|---|---|---|
| MLADense | b2-8k **51.31%** / kimi 52.03% | 4k 45.53% | lite-3k 42.41% |
| MLAVarlen | 8x4k 28.73% | mixed 26.29% / kimi 27.60% | — |
| SharedExpert | 512 **91.31%** | 4096 85.47% | — |
| SSD | grouped **94.03%** | 2p7b 48.37% / 780m 46.36% | — |

### 3.2 访存受限（MBU）
| 算子 | case | MBU |
|---|---|---|
| PagedKV | prefill-4k | **96.81%** |
| RoPE | b2-2k | **92.46%** ✅ |
| RoPE | prefill-4k bf16 / fp16 | **92.70 / 92.31%** ✅ |
| SharedExpert | 1×7168×18432 | 93.14% |
| RoPE | gptj-prefill | **81.79%**（形态地板 85.5%） |
| SharedExpert | 32×7168×2048 | 86.05 / 84.93% |
| SharedExpert | 32×5120×1536 | 80.26% |
| RoPE | phi-2 | 74.60% |
| PagedKV | qwen3-fp8 / fp8-fp16 | 53.34% / 34.86% |

### 3.3 时延/launch 受限
| 算子 | case | T_op |
|---|---|---|
| MoE | t4096 / t512 / t32 / t1 | 25.4–27.3 / 16.8–17.2 / 10.5–12.0 / 10.1–11.5 µs |
| Engram Fwd / Bwd / Decode | s96 / s96 / b4 | 8.83 / 12.39 / 8.17 µs |
| PagedKV | decode / odd | 3.2 / 1.9 µs |
| RoPE | decode b64 / b32 | 5.76 / 3.5 µs |
| ChainSpec | b16 / b17 / qwen3 / n3 | 132.7 / 139.2 / 355.8 / 345.4 µs |

## 4. 三态验收

| 状态 | 算子与 case |
|---|---|
| **达标** | SSD（94.03% MFU）、SharedExpert（91.31% MFU）、**RoPE b2-2k / prefill-4k ×2（92.46 / 92.70 / 92.31% MBU）** |
| **物理受限** | PagedKV prefill（96.81%）、SharedExpert 1x/32x、RoPE gptj（形态地板 1.368 TB/s ⇒ 上限 85.5%）、RoPE phi/decode、MoE、Engram×3、PagedKV decode/odd（launch 地板） |
| **设计/结构受限** | MLADense（L0B 单版本 ⇒ cube 地板 0.595）、MLAVarlen（MTE2 0.94 + L0B 4 KiB）、SSD 中 shape（面板 < 28 核）、PagedKV fp8（精确 clamp 2.56 µs）、ChainSpec（逐位冻结元素→lane）、MLADense 辅助 launch（P5 契约 + 跨 CTA 首写） |

## 5. 剩余空间

| 项 | 预期 | 阻塞（性质） |
|---|---|---|
| MLADense cube 0.595 地板 → 8k ≈70 ms | −5% | L0B 双缓冲需 `2×36 864 > 65 536`；或 `kT` 常驻；或改 BLOCK_N（会破 `dk/dv` 逐位）⇒ **设计层** |
| MLAVarlen mixed 384.7 → ~375 ms | −2.5% | aic_mte2 0.94 + L0B 4 KiB ⇒ **设计层** |
| SSD 中 shape 2× | −8.8 µs 合计 | 面板 < 28 核 ⇒ **设计层 split-K** |
| ChainSpec 中/大 B | 未知 | 逐位冻结元素→lane；需 `T.copy` 区域搬入（未验证） |
| RoPE gptj 81.8 → 85.5% | −2.4 µs | 形态地板 |
| RoPE phi 74.6% → ? | ~−1 µs | 9→50 块已做；SimdVF 固定开销 |
| MLADense 辅助 launch（1.25–2%） | 8k −0.96 ms | P5 契约 + 跨 CTA 首写 ⇒ **设计层** |

## 6. 产物索引

| 产物 | 路径 |
|---|---|
| 逐 case（69 行）/ 算子级（11 行） | `examples/batch2/mfu_cases.csv` / `mfu_operators.csv` |
| 完整表 | `examples/batch2/MFU_ALL.md` |
| v1 冻结基线 | `examples/batch2/mfu_baseline_v1.json` / `docs/950pr-mfu-baseline-v1.md` |
| 逐轮日志 | `docs/950pr-mfu-optimization-log.md`（§11 三轮、§12 四轮、§13 RoPE 达标、§14 五轮） |
| 本轮任务目录 | `examples/rope_perf7/`、`examples/mla_dense_bwd_aic_perf1/`、`examples/mla_dense_bwd_aux_perf1/`（证否） |
| 生产报告 | dense `20261127_103123_687414`；RoPE `20261127_081114_380167` / `20261127_081320_789404` |
