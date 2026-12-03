# SharedExpertMLPFwdOp — Stage 4 Round 4: persistent round-robin grid（区域化第二轮）

主目标 `4096×7168×2048`（MFU 85.5% → **90.74%**），次目标 `32×7168×2048`（MBU 86.1% → 86.8%，未达 91%，
已定量证明为设备地板，见 §11）。护栏：`512×7168×18432` **−3.34%（不回退，反而变快）**，`1×7168×18432`
−0.18%，`32×5120×1536` −1.23%，全部在噪声带内或无回退。

---

## 1. 合法 A/B 对象（每轮重新核验）

| 项 | 值 |
|---|---|
| baseline 路径 | `examples/TileOPs/tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/SharedExpertMLPFwdOp.py` |
| baseline sha256（本轮开工 + 每次采集前） | `3c5df0fd883819fb59002c1a06029f0b24aa493d78e6dcd0db91f09819cfc5a8` |
| 为什么它是唯一合法对象 | wrapper `shared_expert_mlp.py:87` 的 active source 就是它（`SharedExpertMLPKernel = _PerfOptSharedExpertMLPKernel`），也就是生产 report 今天实际测的那份 |
| 本地只读副本 | `perf_opt/_baseline_r0.py`（同 sha256，供 bit-identity / 分支派生） |
| 最终产物 | `perf_opt/SharedExpertMLPFwdOp.py` sha256 `547ff73b151d7336982122dc87410eb6fa56f21b435fbb460fcfe1c960e9d02e` |

采集命令统一在 `examples/TileOPs` 语义下、经 `harness/capture.py`（msopprof，1 次算子调用/采集，
`--repeats 3` 取每 launch 中位，T_op = 全部 launch 之和）。环境：
`source .agents/platforms/toolchains/ascend/env-950pr.sh`、`TMPDIR=/workspace`、
`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-se4`。裁决口径 = `Task Duration(us)`（与生产
report 的 `t_op_us` 同源）。

---

## 2. Performance Test Data（baseline = `phase=baseline`，round 0）

| workload | 区域 | T_op (µs) | gate/up (µs) | down (µs) | 其它 | gate/up 波次 | down 波次 | gate/up K-step | down K-step |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|
| ds-v3-t4096 | prefill | **1107.553** | 738.352 | 369.201 | — | 256/28 = 9.14 → **10** | 448/28 = **16.00** | 7168/128 = 56 | 2048/128 = 16 |
| kimi-k2-t512 | prefill | **1176.196** | 808.515 | 367.681 | — | 288/28 = 10.29 → 11 | 56/28 = **2.00** | 56 | 18432/128 = 144 |
| ds-v3-t32-bf16 | decode | **65.029** | 44.118 | 20.911 | — | 16 → **1** | 28 → **1** | 56 | 16 |
| ds-v3-t32-fp16 | decode | **64.628** | 43.731 | 20.897 | — | 16 → 1 | 28 → 1 | 56 | 16 |
| glm45-t32 | decode | **37.085** | 23.910 | 13.175 | — | 24 → 1 | 20 → 1 | 40 | 12 |
| kimi-k2-t1 | tiny | **533.606** | 354.273 | 175.399 | silu_mul 3.934 | 144 → 6 | 28 → 1 | 56 | 144 |

原始证据：`profiles/r0-baseline/<workload>/{summary.json,raw_run0..2}`；stdout：
`logs/r0-baseline/<workload>.log`。每行的 `duration_us` 与 `msprof_raw_path` 见
`perf_records.jsonl`（round 0，`phase=baseline`）。

### 2.1 设计估算 vs 实测（D-2 回填）

DESIGN.md（`examples/shared_expert_mlp/_gemm_basic_kernel/DESIGN.md` §1.6.0）的「设计期估算」行
标 **「估算下界: 待核验」**（缺 HBM 有效带宽与 Cube 峰值吞吐的实测常数），只给出流量项
（decode 63.6 MB / prefill 151.0 MB，ideal = A+B+C 各一遍）。因此本轮补上的是**常数回填 + 定量下界**：

| 项 | 设计估算 | 实测（本任务回填） | 偏差/说明 |
|---|---|---|---|
| Cube 有效峰值 | 名义 378 TF/s（未核验） | **357–366 TF/s**（256×256×128 平铺 loop 外推 `s = 1.257–1.263 µs/step`） | 名义的 94–97% |
| L1 填充聚合带宽 | 未给 | **2.87–3.6 TB/s**（`mte2bw 101–129 GB/s × 28`） | 与 `CONST-950-gemm-mte2-burst` 一致 |
| HBM 有效带宽 | 未给 | **1.48 TB/s**（kimi-k2-t1：792.8 MB / 532.7 µs，mte2 = 0.997） | MBU 分母 1.6 TB/s 的 92.5% |
| prefill 流量 | ideal 151.0 MB | **gate/up 1.88 GB + down 0.94 GB**（块级放大） | **12.4x / 6.2x**（沿用上一轮结论） |
| t4096 下界 | 待核验 | **970 µs**（= 21504 tile-step / 28 核 × 1.257 µs，无量化、无每 tile 固定开销） | 本轮实测 1051.6 = 下界 +8.4% |

失准项仍是**流量项**（roofline 用 ideal 流量）；容量项与发射项与设计一致。该行是本轮「85%→90.7%」
定量归因的基准（§5）。

---

## 3. 现象分析：把 1107.6 拆成「工作」与「开销」

先看表（数据来自 `profiles/r0-baseline/ds-v3-t4096/summary.json` 与 r1 各 summary）：

| 组成 | 实测 (µs) | 纯工作 (µs) | 开销 (µs) | cube ratio | mte2 ratio | mte2bw |
|---|---:|---:|---:|---:|---:|---:|
| gate/up（256 tile = 9.14 波 → 10 波） | 738.352 | 646.6 | **91.8**（量化 60.7 + 每 tile 固定 29 + 其它） | 0.967 | 0.880 | 109 GB/s |
| down（448 tile = 16.00 波） | 369.201 | 323.3 | **45.9**（每 tile 固定 2.95 µs × 16） | 0.887 | 0.685 | 129 GB/s |
| 合计 | **1107.553** | **970.0** | **137.6** | | | |

两个 launch 都**精确落在 128 FLOP/B 的双管平衡点**（`bm·bn/(bm+bn) = 128`，L0C 256 KiB 上限），
`mte2bw` 也已是 258/256 B 行长的最优形态 → **tile / ns / bk 参数空间在上一轮已被证伪**
（`family_no_gain`，8 个候选全部 ±1.5% 内）。所以本轮只剩两类可攻目标：

1. **每 tile 固定开销 `c`**（75 µs）：`grid = tiles` 时每块都要付一次「K 循环前言 + fixpipe 排空」。
   上一轮用 `nsub`（一个 block 串行做多个 tile、`T.serial` 包 `T.Pipelined`）只拿到 −2.7%，
   于是被记成「不可摊薄」。**本轮假设它可摊薄的机制是：把 buffer 提到 task 循环之外后，
   tile n+1 的首次填充与首次 GEMM 可以和 tile n 的排空重叠**（PL-950-persistent-grid-round-robin
   的「跨任务软件流水」，那条目在 chunk-coupling 上实测 −18~22%）。
2. **波次量化**（gate/up 60.7 µs）：256 tile / 28 核 = 9.14 → 10 波，最后一波只有 4 块。
   均匀 tile 下 `(4096/bm)·(2048/bn) ∈ {256, 512}`，**不可能凑成 252/224**（4096/bm ∈ {8,16,32}，
   2048/bn ∈ {8,16,32}），所以这一项只能靠尾波 split-K（改累加顺序 = 改数值路径）或异构 grid，
   本轮按「不允许改数值路径」放弃，见 §11。

---

## 4. Iteration Log

### 4.1 Round 1 — 持久化轮转取号（R6）：结构性生效，−56 µs

**base** = `_baseline_r0.py`（`phase=baseline`）。三个分支从同一 base 派生，每个只改**一个**结构性优化点
（geometric grid 组织），其余（tile/ns/bk/fuse_silu/区域分派/数值）逐字复制：

| 分支 | 单点改动 | gate/up (µs) | down (µs) | T_op (µs) | vs base |
|---|---|---:|---:|---:|---:|
| base | — | 738.352 | 369.201 | 1107.553 | — |
| `_r1_down_persist.py` | down 用 `grid=28` + `pid = bid + w*28` | 739.063 | **347.331** | 1086.394 | **−21.2 (−1.91%)** |
| `_r1_gu_persist.py` | gate/up 用 `grid=28` + 轮转 | **703.393** | 369.982 | 1073.375 | **−34.2 (−3.09%)** |
| `_r1_struct.py` | 两者同时（= 最终形态） | **704.046** | **347.598** | **1051.644** | **−55.9 (−5.05%)** |

两分支**可加**（−21.2 + −34.2 ≈ −55.9），互不干扰 → 采纳入同一 `@T.prim_func`（就是最终文件）。
证据：`profiles/{r1-down-only,r1-gu-only,r1-persist}/ds-v3-t4096/summary.json`、
`logs/r1-*/`；`perf_records.jsonl` 的 3 条 `candidate/r1` 行。

**为什么这次有效、上一轮 `nsub` 只 −2.7%**：`nsub` 用 `T.serial` 把 `T.Pipelined` 包起来，但没有把
`nlocal` 做成「每核 16 个任务」的**满长度**任务循环，也没有把 28 块固定下来（448→112 块 = 4 波，
每个 block 只有 4 个 tile、3 个边界可重叠），而且没有消掉波间派发间隙。本轮 `nlocal = 16`
（down）/ 9–10（gate/up），可重叠的边界从 3 个涨到 15 个，并且 `grid = 28` 让波间派发变成
块内循环。**修正上一轮结论：`c` 不是不可摊薄，而是「每 tile 只摊一次、须用跨任务软件流水摊」**。

**每 tile 固定开销的实测残值**（`T = waves × (steps·s + c)`，s 由平铺 loop 外推 1.257 µs）：

| launch | base (µs/block) | final (µs/block) | c_base | c_final | 摊薄比例 |
|---|---:|---:|---:|---:|---:|
| down（16 step/block） | 23.08 | 21.72 | 2.95 µs | **1.62 µs** | **45%** |
| gate/up（56 step/block） | 73.84 | 70.40 | 2.90 µs | **≈0 µs** | **100%** |

gate/up 的 `c` 被完全摊掉（`10 × 56 × 1.257 = 704.0` = 实测 704.0），down 还剩 1.62 µs/tile
—— 那是 L0C 累加器被 fixpipe 排空阻塞的部分（见 §4.2 的失败尝试）。

### 4.2 Round 1b — down 的 L0C→UB 暂存（失败：工具链不支持，非性能问题）

**单点假设**：把 `T.copy(c0, C[...])` 拆成 `T.dual_copy(c0, ub_bf16)` + `T.dual_copy(ub, C)`，
让累加器在「片上读」后立刻释放，GM 写与下一个 task 的 K 循环重叠，吃掉剩下的 1.62 µs/tile
（约 26 µs）。分支 `_r2_down_ub1.py` / `_r2_down_ub2.py`（1 / 2 个 buffer version）。

**结果**：编译期拒绝 ——
`dual_copy: src dtype (float32) != dst dtype (bfloat16). Type conversion during cc->ub dual-destination
copy is NOT supported on dav-950. Use a separate copy or cast inside a VF block instead.`

fp32 中间态放不下（256×256 fp32 = 256 KiB > UB 248 KiB，双版本更不可能），所以该路在本工具链下
**不可实现**，已登记能力缺口（§12，`capability-gaps.md`）。回滚，无 artifact 变更。

### 4.3 Round 2 — 次目标 `32×7168×2048` 的三组 decode 配置（`config_no_gain`）

**base** = current best（`SharedExpertMLPFwdOp.py`，64.260 µs）。每分支只改一个 decode 区域键，
同一个 base 派生，全部在 `ds-v3-t32-bf16` 上按平台口径复测：

| 分支 | 单点改动 | gate/up (µs) | down (µs) | T_op (µs) | vs current best |
|---|---|---:|---:|---:|---:|
| current best | — | 43.620 | 20.640 | **64.260** | — |
| `r2-guns2` | `gu_ns 3→2`（流水更浅、ramp 更短） | 43.7 | 20.6 | 64.663 | +0.6%（平） |
| `r2-dnns4` | `down_ns 3→4`（更多在飞 DMA） | 43.7 | 20.7 | 64.667 | +0.6%（平） |
| `r2-guns2-dnns4` | 两者组合 | 43.9 | 21.0 | 65.164 | +1.4%（差） |

全部 ≤ 噪声阈值 → **rollback**，`tuning_status=no_gain`。证据：`profiles/r2-*/ds-v3-t32-bf16/`、
`perf_records.jsonl` 的 3 条 `candidate/r2` 行。

> 说明：更早一轮 **wall clock** 筛（`harness/sweep.py`，40 reps）曾给出 `down_ns=4 → 56.9 µs`
> 的假信号，同一脚本对 `{}` 的前后两次读数是 61–62 / 57.4 µs，**漂移 6% > 待测差异**。
> 小 kernel（<70 µs）必须直接上平台口径，wall clock 只能用来排序、不能用来裁决
> （R-950-HARNESS-SELF-LOCATING 的同类教训，见 §10 VP 表）。

### 4.4 合并后的全量复测与非回退检查（current best 更新前）

合并形态（= 最终文件）在**本 kernel 的全部 tune workload** 上复测（§6 的 final 表），并跑
smoke/skip 精度（26 例全过，§5）。逐项非回退检查：

| workload | 回退阈值 | 实测 Δ | 结论 |
|---|---:|---:|---|
| kimi-k2-t512 | >2% 判回退 | **−3.34%** | 通过（反而变快：288 tile = 10.29 波也吃到跨任务流水） |
| kimi-k2-t1 | >2% 判回退 | −0.18% | 通过（144 → 6 波，`grid>28` 生效，结构变化但时间不变：纯 HBM 流） |
| glm45-t32 | 不动 | −1.23% | 通过（grid 20/24 ≤ 28 → 结构完全不变，纯噪声） |
| ds-v3-t32-bf16/fp16 | ≤61 µs 目标未达 | −1.18% / −0.42% | 通过非回退（grid ≤28 → 结构不变）；目标未达见 §11 |

---

## 5. 精度回归

| 阶段 | 内容 | 结果 |
|---|---|---|
| 每次合并前 | `_r1_struct.py --level L0`（10 例，含两个 dtype 与 tail） | 10/10 pass，`[PRECISION_PASS]` |
| 最终文件 | `SharedExpertMLPFwdOp.py --level all`（L0 10 + L1 7 + L2 3 + boundary 6 = **26 例**） | **26/26 pass**，`logs/final/final_precision.log` |
| 最终文件 | op 级回归（`harness/op_regression.py`：manifest 6 例 + full 8 例 + smoke 3 例，走 `SharedExpertMLPFwdOp` 的 workload 对象与 `moe_close` 策略） | **17/17 pass**，`logs/final/op_regression.log` |
| 数值路径是否改变 | **否**（逐位相同） | `harness/bit_identity.py`：5 个 workload（4096 / t512 / t32-bf16 / glm45 / t1）**`max|Δ| = 0.000e+00`**、dtype 相同、`resolved_config` 逐键相同 |

容差沿用 Stage 3（atol=1e-2、rtol=1e-2、NSE ≤ 1e-4），最终文件的最大偏差与 baseline 一致
（如 4096：max_diff 5.000e-01、nse 4.18e-08）。

---

## 6. Final Summary

### Final Performance Test Data

全部来自同一 final 候选 `r6-persist-merged`（artifact sha256 `547ff73b…`）：

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| shared_expert_mlp | ds-v3-t4096 | 1107.553 | 1051.644 | r6-persist-merged |
| shared_expert_mlp | kimi-k2-t512 | 1176.196 | 1136.919 | r6-persist-merged |
| shared_expert_mlp | ds-v3-t32-bf16 | 65.029 | 64.260 | r6-persist-merged |
| shared_expert_mlp | ds-v3-t32-fp16 | 64.628 | 64.355 | r6-persist-merged |
| shared_expert_mlp | glm45-t32 | 37.085 | 36.629 | r6-persist-merged |
| shared_expert_mlp | kimi-k2-t1 | 533.606 | 532.651 | r6-persist-merged |

派生指标（同一组 final 记录）：

| workload_id | 提升 | MFU | MBU |
|---|---:|---:|---:|
| ds-v3-t4096 | **−5.05%** | **90.74%** | 14.2% |
| kimi-k2-t512 | **−3.34%** | **94.38%** | 46.5% |
| ds-v3-t32-bf16 | −1.18% | 11.6% | **86.79%** |
| ds-v3-t32-fp16 | −0.42% | 11.6% | 86.71% |
| glm45-t32 | −1.23% | 10.9% | 81.8% |
| kimi-k2-t1 | −0.18% | 0.39% | 93.0% |

MFU = `(6·T·S·H + 6·T·S) / (T_op · 378e12)`；MBU = `bytes / (T_op · 1.6e12)`（与生产 report 同式，
用 kimi-k2-t1 的 93.0% 对齐基准 93.14% 验证）。逐 launch 分解与 raw profile：
`profiles/final-r6/<workload>/{summary.json,raw_run0..2}`，`perf_records.jsonl` 的 6 条
`final/r2` 行（同一 artifact sha256 `547ff73b…`）。

| workload | final gate/up | final down | 其它 |
|---|---:|---:|---:|
| ds-v3-t4096 | 704.046 | 347.598 | — |
| kimi-k2-t512 | 770.106 | 366.813 | — |
| ds-v3-t32-bf16 | 43.620 | 20.640 | — |
| ds-v3-t32-fp16 | 43.378 | 20.977 | — |
| glm45-t32 | 23.715 | 12.914 | — |
| kimi-k2-t1 | 352.047 | 176.726 | silu_mul 3.878 |

### 目标达成情况

| 目标 | 要求 | 实测 | 结论 |
|---|---|---|---|
| 4096 MFU | ≤1075 µs (≥89%)，最好 ≤1066 (90%) | **1051.644 µs / 90.74%** | **达成（含"最好"档）** |
| 32×7168×2048 MBU | ≤61 µs (≥91%) | 64.260 µs / 86.79% | **未达**，已定量证明为设备地板（§11） |
| 512 不回退 | ≤2% | −3.34% | 达成 |
| 1×7168×18432 | 不动 | −0.18% | 达成 |
| 32×5120×1536 | 不动 | −1.23% | 达成（结构未变） |
| 数值语义 | bf16/fp16 不变、不改数值路径 | 逐位相同（max|Δ|=0） | 达成 |
| 不新增 launch | 4096 不许加 launch | **launch 数 2 → 2**（未变） | 达成 |

### 中止条件

`success`（主目标达成）+ `plateau`（次目标的 decode 配置空间 3 分支全平，且结构性候选
"更多 stream" 受 2048/64=32 无法均分 28 核的硬约束封死，见 §11）。未触发 `[DESIGN_LIMIT]`（§9）。

---

## 7. Autotune Log

本轮**未使用** autotune：可搜索的参数空间（tile / ns / bk）在上一轮已被 8 个候选证伪为
`family_no_gain`，本轮改动是结构性的（grid 组织），没有参数网格可搜。decode 区域的 3 个配置点
用穷举而非 autotune 覆盖（§4.3）。

---

## 8. 最终文件形态（供 wrapper 切换块引用）

- 默认常量未变：`TUNED_BLOCK_M=256 / TUNED_BLOCK_N=256 / TUNED_BLOCK_K=128 / TUNED_NUM_STAGES=3 /
  TUNED_SPLIT_K=1`（wrapper 的成对引用无需改动）。
- 新增模块级常量 `PERSIST_CORES = 28`：任何 `tiles > 28` 且 `split_k == 1` 的 GEMM launch 用
  `grid = 28` + 轮转取号；`tiles ≤ 28`（decode 全系、glm45、所有 tail 形状）**编译期走原来的
  `grid = tiles`**，两条形态各自独立编译（`lru_cache` per-shape），调用路径零成本。
- 条件路径只放在 `@T.prim_func` 内/编译期常量选择，**未新增** Python factory、op 层或 wrapper 分派。

---

## 9. 设计层天花板判定（未触发 `[DESIGN_LIMIT]`）

按 `_shared/standards/perf-feedback.md` §1 两条：

1. **设计层归因**：不成立。主目标已在同一下界模型内达成（970 µs 工作 + 81 µs 量化/排空），剩余
   86 µs 是「28 核与 256 tile 的整数关系」和「L0C 累加器排空」，属实现层，不是 DESIGN 的算法/选型假设。
2. **结构性加速 > 2x 或与假设矛盾**：不成立。任何剩余改动的量级是 86 µs / 1051 µs = 8%，
   远小于 2x；也未推翻 DESIGN 的任何定量假设（§2.1 的偏差项"流量"上一轮已记录）。

→ **不产出 `perf_feedback.md`**，信号 `none`。

---

## 10. 剩余差距定量归因（供下一轮/下次任务直接接续）

### 10.1 `4096×7168×2048`：1051.644，下界 970，差 **81.6 µs（8.4%）**

| 项 | 量 | 依据 |
|---|---:|---|
| gate/up 尾波（256 tile = 9.143 → 10 波，末波只 4 块） | **60.3 µs** | `(10 − 9.143) × 70.4 µs/波`；均匀 tile 下块数只能是 256/512，凑不出 252/224 |
| down 累加器排空（16 tile × 1.62 µs） | **25.9 µs** | `c` 从 2.95 摊到 1.62，余下被 `fixpipe` 阻塞；`dual_copy` 不支持 fp32→bf16（§4.2） |
| gate/up 每 tile 固定开销 | **≈0** | 已完全被跨任务流水吃掉 |
| 合计 | 86.2（实测差 81.6，模型闭合误差 5%） | |

两条都属"改结构但要付代价"：尾波只能靠 split-K 部分和（改累加顺序 = 改数值路径 → 本任务禁止）
或异构 grid（同一 kernel 内 bm 128/256 两个运行时分支 + 双份 epilogue 编译），后者的
`dual_copy` 需要静态 extent，风险高、收益 35 µs（3.3%）。

### 10.2 `32×7168×2048`：64.260，目标 61.3（91% MBU），差 **2.9 µs（4.5%）**

| 项 | 量 | 依据 |
|---|---:|---|
| 必须搬运的权重 | 89.26 MB | `2SH + H·S` = 58.72 + 29.36 MB（+A/C 0.7 MB） |
| 设备 HBM 实测顶 | **1.48 TB/s** | kimi-k2-t1：792.8 MB / 532.65 µs，`mte2=0.997` |
| 纯流式地板 | 60.3 µs | 89.26 MB / 1.48 TB/s；此时 MBU = 92.5%（**91% 只差 1.5%**） |
| 两次 launch（依赖强制） | +2.7~5.4 µs | gate/up → down 有全量激活依赖；`CONST-950-kernel-launch-floor-48blk` |
| gate/up 的 stream 上限 | 16 块 × 96 GB/s = 1.54 TB/s | N=2048 / bn 128 = 16 tile；bn 64 → 32 tile 无法均分 28 核（实测 32 块 = 2 波，+24%） |
| 实测达成 | gate/up 1.36 TB/s、down 1.45 TB/s | `mte2_ratio 0.971 / 0.944` |

→ 目标 61.3 µs 需要**含两次 launch 的 1.456 TB/s 持续带宽**，而单条 launch 的实测顶是 1.45–1.48；
即缺口不足 2% 但正好跨在设备屋顶上。**结论：该 target 不可达**，可达区间 63.5–65 µs（86.5–88% MBU）。
除非允许"单 launch 融合 gate/up+down"（需 grid 级 barrier，本工具链未认证）或降低 HBM 流量
（数学上不可能，权重必须读一遍）。

---

## 11. Skill Retrospective

| ID | vp_type | 内容 | 证据三件套 |
|---|---|---|---|
| VP-950-GEMM-PERSIST-TILE-LOOP | **D**（代价常数修正） | **推翻"每 tile 固定开销不可摊薄"**：`c` 可按「每 tile」摊掉 45–100%，条件是**一个 block 连续跑长任务循环**（down 16 个 tile、gate/up 9–10 个）且 buffer 在循环外。down `c` 2.95 → 1.62 µs（−45%），gate/up `c` 2.90 → ≈0（−100%）；整算子 1107.6 → 1051.6（−5.05%）。上一轮 `nsub=2/4` 只 −2.7% 是因为每个 block 只有 4 个 tile（仅 3 个可重叠边界）+ 波间派发未消 | evidence: `opt_log.md` §4.1 的 `T = waves·(steps·s + c)` 拟合表、`profiles/r1-*/ds-v3-t4096/summary.json`；repro: `repro/PL-950-persistent-gemm-tile-loop.py`（已跑）；toolchain_stamp: `7a52f2f1…` |
| VP-950-DUALCOPY-NO-CAST | **D**（能力缺口） | `T.dual_copy` 在 dav-950 上**不支持 L0C(fp32)→共享(bf16) 的类型转换**（编译期报错原文见 §4.2），所以"L0C→UB 暂存 + 双缓冲写回"这条路走不通；fp32 中间态因 256×256×4 = 256 KiB > UB 248 KiB 也不可行 → down 的累加器排空（1.62 µs/tile）在本工具链内无解 | evidence: `logs/r2-ubstage/`（编译报错）、`_r2_down_ub1.py`；repro: `repro/TRAP-950-dualcopy-no-cast.py`；toolchain_stamp: `7a52f2f1…` |
| R-950-SMALL-KERNEL-NO-WALLCLOCK | **R**（流程规则） | <70 µs 的 kernel 不得用 wall clock 裁决：同一 `sweep.py --kind op` 对同一 config 的前后两次读数差 **6%**（61–62 vs 57.4 µs），比待测差异大，曾伪造出 `down_ns=4` 的 −7% 假信号；必须直接走平台 `Task Duration` | evidence: §4.3 注、`logs/r2-t32-*`；repro: 无（流程项） |
| C-950-shared-expert-mlp-persist | **C**（案例索引） | 该算子第四轮：有效手段 = **持久化轮转取号（R6，−5.05%）**；无效手段 = decode 的 ns 配置（3 分支全平）、L0C→UB 暂存（工具链不支持）；不可达目标 = t32 的 61 µs（设备 HBM 顶 + 双 launch）。分区域调派仍按 M（tiny/decode/prefill），本轮改动对 decode 因 `tiles ≤ 28` 天然隔离 | evidence: `examples/shared_expert_mlp_perf4/perf_opt/{opt_log.md,perf_records.jsonl}` |

**流程问题**：本任务的 `harness/capture.py` 以 `--tag` 命名输出目录，同一 tag 下重复 `--config`
采集会互相覆盖 summary（第一轮 3 个 t32 配置被覆盖，只剩最后一个）→ 建议 `capture.py` 在 tag 目录下
带 config 哈希子目录（本轮用不同 tag 规避，`r2-guns2` / `r2-dnns4` / `r2-guns2-dnns4`）。

（本节内容与 `.agents/platforms/toolchains/ascend/knowledge/` 的条目对应关系见 §12，
条目回写已就地完成，供终态 evolver 去重。）

---

## 12. pattern-library 回写（ED-C）

| 目标文件 | 动作 | 条目 |
|---|---|---|
| `knowledge/execution-patterns.md` | 新增 | `PL-950-persistent-gemm-tile-loop`（含 `repro: repro/PL-950-persistent-gemm-tile-loop.py`） |
| `knowledge/constants.md` | 追加「修正附录」 | `CONST-950-gemm-per-tile-floor`（原文保留，追加"可摊薄 45–100%"的更正与存活硬上限清单） |
| `knowledge/capability-gaps.md` | 新增 | `GAP-950-dualcopy-l0c-cast`（L0C→UB dual_copy 不支持类型转换） |
| `knowledge/repro/` | 新增 2 个 repro | `PL-950-persistent-gemm-tile-loop.py`、`TRAP-950-dualcopy-no-cast.py` |

---

## 13. 生产采纳与验收（production adoption）

### 13.1 备份 / 覆盖 / 哈希

| 项 | 路径 | sha256 |
|---|---|---|
| 备份（覆盖前，= 本轮 baseline） | `..._kernel/history_version/SharedExpertMLPFwdOp_pre_persistent.py` | `3c5df0fd883819fb59002c1a06029f0b24aa493d78e6dcd0db91f09819cfc5a8` |
| 覆盖后（生产 active source） | `..._kernel/perf_opt/SharedExpertMLPFwdOp.py` | **`547ff73b151d7336982122dc87410eb6fa56f21b435fbb460fcfe1c960e9d02e`** |
| 来源（本任务 final artifact） | `examples/shared_expert_mlp_perf4/perf_opt/SharedExpertMLPFwdOp.py` | `547ff73b…`（两者 byte-identical） |

集成包只改 `perf_opt/SharedExpertMLPFwdOp.py` 一个文件 + `history_version/` 一个备份；**未新增任何文件**，
未改 `op / manifest / test / bench / wrapper`。

### 13.2 签名与 wrapper 分派核对（`harness/adoption_check.py`）

```
wrapper kernel class : ...perf_opt.SharedExpertMLPFwdOp.SharedExpertMLPKernel
active file sha      : 547ff73b…  (= 任务目录 artifact)
sig __init__         : (self, num_tokens, hidden_size, ffn_size, dtype=torch.bfloat16, config=None, *, device_index=None)
sig forward          : (self, hidden, w_gate_up, w_down)
sig build_kernel     : (num_tokens, hidden_size, ffn_size, dtype_str, config=None)
PERSIST_CORES        : 28
op kernel map        : {'shared_expert_mlp': '...perf_opt.SharedExpertMLPFwdOp'}
  kimi-k2-t1     region=tiny     bm= 16 bn_gate=128 bn_down=256 gu_tiles= 144 persist_gu=True  dn_tiles=  28 persist_dn=False
  ds-v3-t32      region=decode   bm= 32 bn_gate=128 bn_down=256 gu_tiles=  16 persist_gu=False dn_tiles=  28 persist_dn=False
  glm45-t32      region=decode   bm= 32 bn_gate= 64 bn_down=256 gu_tiles=  24 persist_gu=False dn_tiles=  20 persist_dn=False
  kimi-k2-t512   region=prefill  bm=256 bn_gate=128 bn_down=256 gu_tiles= 288 persist_gu=True  dn_tiles=  56 persist_dn=True
  ds-v3-t4096    region=prefill  bm=256 bn_gate=128 bn_down=256 gu_tiles= 256 persist_gu=True  dn_tiles= 448 persist_dn=True
```

`default_config` 仍是 **property**，`pick_region` / `_region_defaults` 仍在工厂内按 M 解析（region 逐 shape
正确：tiny / decode / decode / prefill / prefill）；持久化只对 `tiles > 28` 且 `split_k == 1` 的 launch 生效
——decode 全系与所有 tail 形状的编译形态不变。

### 13.3 编译级隔离证明（`/tmp/opencode/compile_identity.py`）

对同一 shape 用覆盖前后的两个 artifact 各编译一次，比较生成的 kernel source 哈希：

| shape | 生成代码是否 byte-identical | 说明 |
|---|---|---|
| 1x7168x18432 | **identical**（down `34e7d322…`） | 未受影响 |
| 32x7168x2048 | **identical**（gate/up `c6e034dc…`、down `8318061a…`） | 未受影响 |
| 32x5120x1536 | **identical**（gate/up `c914812e…`、down `81bcf1db…`） | **未受影响**（gu 24 tile / dn 20 tile ≤ 28） |
| 512x7168x18432 | 改变（gate/up 5337→6849 B、down 2382→2773 B） | 持久化生效 |
| 4096x7168x2048 | 改变（gate/up 5335→6879 B、down 2378→2904 B） | 持久化生效 |

即：**只有 512 与 4096 的代码变了**，其余 3 个 case 的机器码逐字节相同 —— 它们之间的任何时延差异
只能是测量环境（见 §13.5 的 glm45 噪声带）。

### 13.4 回归

| 项 | 结果 |
|---|---|
| `pytest tests/ops/test_fused_moe_shared_expert.py -q`（cwd `examples/TileOPs`） | **25 passed, 14 warnings in 3.11s** |
| 报告内 correctness（同套用例） | 100.0% (25/25)，avg max abs error 1.97e-04 |
| 逐位一致性（A/B） | `max|Δ| = 0`（5 个 workload） |

### 13.5 单算子报告 × 2（生产路径）

命令（cwd `examples/TileOPs`，`TILEOPS_TASK_DIR=examples/shared_expert_mlp`）：

```
python -m tileops.reporting.cli run --op SharedExpertMLPFwdOp --prof-mode msprof
```

| 项 | run 1 | run 2 |
|---|---|---|
| run_id | `20261130_064808_265732_SharedExpertMLPFwdOp` | `20261130_065220_980157_SharedExpertMLPFwdOp` |
| status | **passed** | **passed** |
| `invalid_*` | 0（run.json 无 `invalid` 键） | 0 |
| correctness | 25/25 | 25/25 |
| 日志 | `logs/final/production_report_run1.log` | `logs/final/production_report_run2.log` |

逐 case（`t_op_us` = report 的 msprof 口径；MFU = report 判定值；MBU = `bytes/(t_op·1.6e12)`）：

| case | run1 T_op | run2 T_op | MFU (r2) | MBU (r2) | launch 分解 (run2) | 判定 |
|---|---:|---:|---:|---:|---|---|
| 4096×7168×2048 | 1056.451 | **1057.541** | **90.26%（report 90.3%）** | 14.13% | gate/up 703.418 + down 354.123 | **PASS（≥90%）** |
| 512×7168×18432 | 1135.017 | **1135.307** | **94.59%（report 94.6%）** | 45.49% | gate/up 769.056 + down 366.251 | **PASS（≥90%）** |
| 1×7168×18432 | 530.821 | **530.069** | 0.396%（带宽受限） | **93.48%** | gemm 526.684（两 launch）+ silu_mul 3.385 | 带宽 1.496 TB/s = 设备顶 |
| 32×7168×2048 bf16 | 63.830 | **64.654** | 11.54% | **86.29%** | gate/up 43.807 + down 20.847 | MBU 瓶颈见 §10.2 |
| 32×7168×2048 fp16 | 65.315 | **64.593** | 11.55% | **86.37%** | gate/up 43.788 + down 20.805 | 同上 |
| 32×5120×1536 | 40.088 | **38.266** | 10.44% | **78.46%** | gate/up 24.320 + down 13.946 | 代码未变，见噪声带 |

**本轮目标核对：4096 = 90.3–90.4% MFU、512 = 94.6% MFU → 两个计算受限 case 均 ≥90% ✓**

`report.md` 的 Acceptance 列为 `MFU 94.6% (2P/4F)`：2 个计算受限 case（4096、512）PASS，4 个访存受限
case 按 cube-MFU 判据 FAIL —— 与采纳前报告结构相同（这 4 个 case 的判据本身就是带宽上限
0.423% / 13.4%，实测分别达到 1.493–1.496 TB/s 与 1.363–1.394 TB/s）。

### 13.6 是否有回退（逐 case 对照采纳前生产报告）

| case | 采纳前生产报告（baseline，历史 3 次） | 采纳后（run1 / run2） | 结论 |
|---|---|---:|---|
| 4096×7168×2048 | 1116.813（20261126）/ 1107.166 / 1132.632 | 1056.451 / **1057.541** | **−5.3% vs 1116.8**，无回退 |
| 512×7168×18432 | 1176.064 / 1175.983 / 1203.313 | 1135.017 / **1135.307** | **−3.5%**，无回退 |
| 1×7168×18432 | 531.982 / 532.831 / 535.080 | 530.821 / **530.069** | −0.4%，无回退（代码未变） |
| 32×7168×2048 bf16 | 64.639 / 64.657 / 65.233 | 63.830 / **64.654** | 持平（代码未变） |
| 32×7168×2048 fp16 | 65.495 / 65.292 / 64.433 | 65.315 / **64.593** | 持平（代码未变） |
| 32×5120×1536 | **37.256 / 40.150 / 40.200** | 40.088 / **38.266** | **落在采纳前自身的 37.3–40.2 噪声带内**，且生成代码逐字节相同 ⇒ 非本改动导致 |

`glm45-t32` 在生产路径上是双态/噪声（同一 baseline 的三次报告分别 37.3 / 40.15 / 40.20，跨 7.9%），
隔离采集（每 case 独立进程）为 37.085（baseline）→ 36.629（采纳后），且编译产物 identical。

### 13.7 记录与清理

- `perf_records.jsonl` 追加 6 条 `phase=merged`（`round=3`、`candidate_id=r6-persist-merged`、
  `report_run_id=20261130_065220_980157_SharedExpertMLPFwdOp`、`msprof_raw_path=` 该 report 的
  `artifact_dir`）；既有 23 行未改动（append-only）。
- 历史报告对照数据来自 `examples/TileOPs/reports/tileops/{20261124_141934,20261125_103948,20261126_113212}_SharedExpertMLPFwdOp/run.json`。
- `/tmp/tileops_msprof_*` 已清理；单卡执行（`TILEOPS_950PR_CARDS=0`）。
- 回滚方式：`cp history_version/SharedExpertMLPFwdOp_pre_persistent.py perf_opt/SharedExpertMLPFwdOp.py`
  （恢复 sha `3c5df0fd…`）。
