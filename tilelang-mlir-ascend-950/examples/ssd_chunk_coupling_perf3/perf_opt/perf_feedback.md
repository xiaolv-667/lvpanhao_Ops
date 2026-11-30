# 性能反馈（[DESIGN_LIMIT]）

## 触发判定

- **设计层归因**：`examples/ssd_chunk_coupling/_ssd_chunk_coupling_kernel/DESIGN.md`
  - **§6.3 流水线优化**："不做 split-K：`N ≤ 128`，单核可一次累完，**跨核归约代价大于收益**（§1.6.0 R3「跨核代价」列）。"
  - **§5.5 分核策略**：并行轴只有独立输出单元——`num_logical_kernels = B·NC·G·nlt·nst`，
    并逐 workload 评估为 "smoke 2 / wl1 64 / wl2 128 / wl3 1152 块，无跨核"。
  - 二者共同决定了：**当一个 chunk 的输出单元数（`B·NC·G`，即面板数）小于物理 Cube 核数 28 时，没有第二个并行来源**。
    这是选型（是否拆分单个 chunk 的累加维），不是 tiling 参数：本轮已实测 `BL`、块粒度（1 面板/块 vs 1 行带/块）、
    `SimtVF` 线程数、零块切片高度、零块发射顺序等可调维度，**均不能改善中等 shape**（拆分反而回退 10%–48%，见「实测」）。
- **实测与设计假设直接矛盾 + 结构性差距 1.95–2.03x**（同一内核、同一口径、同一台机器）：

  | 区域 | 面板数 `B·NC·G` | 波次 | T_op | 理想 | **roofline** | 实测聚合带宽 |
  |---|---:|---|---:|---:|---:|---:|
  | 大 shape（grouped-prefill, G=8） | 288 | 10.3 | 54.66 µs | 51.4 | **94.0%** | 1.38 TB/s（≈峰值 1.42） |
  | 中 shape（2p7b, G=1） | 32 | 1.14→**2** | 11.81 µs | 5.7 | **48.4%** | 0.72 TB/s |
  | 中 shape（780m, G=1） | 16 | 0.57→**1** | 6.16 µs | 2.9 | **46.4%** | 0.69 TB/s |

  94.0 / 48.4 = **1.94x**，94.0 / 46.4 = **2.03x**。§6.3 用"单核可一次累完"否决 split-K 时只考虑了大 shape
  （288 面板足以填满 28 核）；实测在 `B·NC·G < 28` 的两个 manifest 案例上，并行度不足使效率**直接减半**，
  这是 §6.3 该否决理由未覆盖的情形，构成与设计假设的直接矛盾。

## 参照锚定

- **参照实现**：同族 `examples/TileOPs/tileops/kernels/mamba/ssd_chunk_scan/ssd_chunk_scan_kernel/perf_opt/_ssd_chunk_scan_fwd_kernel.py`
  （Stage 4 已优化版：任务级持久流水 + 任务级 L1 驻留 + AIV subid 分片）；知识条目
  `.agents/platforms/toolchains/ascend/knowledge/gemm-tiles.md`（`PL-950-gemm-l1-fill`）与
  `.agents/platforms/toolchains/ascend/references/programming.md`（同步/flag 认证边界）。
- **不可移植论证**（逐条结构差异 + 依据）：
  1. `ssd_chunk_scan` 的持久任务流水依赖**显式跨核 flag 配对 + 手工深度 2 流水**（`PL-950-manual-sync`），
     而 `programming.md`「同步与缓冲版本」明确"手工跨核 flag、循环复用下的复杂同步和跨 block batch barrier
     仍未认证"。本算子的中等 shape 需要"把一个 chunk 拆到多核并在核间归约"，正落在该未认证区内。
     依据：文档条款。
  2. 该持久流水解决的是"每核多个任务时摊薄启动"，**不增加并行度来源**；而中等 shape 的缺口恰恰是并行度
     （16/32 个单元 < 28 核）。依据：条目正文 + 本轮实测（拆块后并行度上升但性能回退）。
  3. 仓库内**未找到**与 `mamba2 chunk coupling`（`tril(C·Bᵀ)` per chunk）同 shape 族的第二个实现；
     因此"必须引入 chunk 内并行才能捕获该 2x"的结论**置信度降级**（未找到参照）。
     但"当前并行轴在 panel 粒度已耗尽、且拆块会回退"这一结论不依赖参照，由本轮实测直接给出。
  4. **纯推理否决标注**：本反馈**不**断言"中等 shape 在 4.0/7.0 µs 内不可达"——只陈述
     "在本设计冻结的并行结构族内不可达"，并给出实测边界（拆块/参数/零块调度均无效）。

## 假设

被质疑的 DESIGN.md 原文要点：

1. §6.3：「**不做 split-K**：`N ≤ 128`，单核可一次累完，跨核归约代价大于收益（§1.6.0 R3「跨核代价」列）。」
2. §5.5：「**逻辑核数计算**：`num_logical_kernels = B·NC·G·nlt·nst = grid`……wl1 64 块（2.29 波）、wl2 128 块（4.57 波）、
   wl3 1152 块（41 波）」，并据此认为中等规模"保留 BL=128"即可（未评估 `B·NC·G < 28` 的形态）。
3. §1.6.0 R3 表「可并行度 / 跨核代价」列：所有候选均记 "无跨核"，未把"并行度不足"列为需规避的维度。

隐含假设（本轮实测证伪）：**"只要输出单元互相独立，并行度就足够；面板/块粒度拆到单元即可"** ——
实测在 `B·NC·G = 16 / 32` 时该假设失效：拆到更细的块会带来 1.25x 读放大与每块前言暴露，
净效果为 −10%…−48%（见下表），因此**并行度不能靠"继续拆块"获得，只能靠"拆分 chunk 内的累加/归约"**。

## 实测

- **平台与口径**：`ascend-950pr-9579` / `ascend`（tilelang 0.1.15、CANN 9.2.1 compiler 12.3.0、
  runtime/OPP CANN 9.2.1）；设备 Ascend950PR_9579（cube 28 / vector 56）。
  测量 = 平台 `measurement`：`msopprof` kernel-only **`Task Duration(us)`**，`--launch-count=1 --warm-up=0
  --aic-metrics=Roofline`，**一次采集只跑一次算子调用**（每次调用只产生 1 个 kernel `main_kernel`）。
  原始采集：`examples/ssd_chunk_coupling_perf3/perf_opt/profiles/{baseline,experiments,final}/`
  （含 `OpBasicInfo.csv`、`PipeUtilization.csv`）；结构化记录：同目录 `perf_records.jsonl`。
- **dispatch**：`perf_opt/experiments/bench_one.py --module <candidate.py> --workload <wl>`（cwd `examples/TileOPs`，
  `TILEOPS_TASK_DIR=examples/ssd_chunk_coupling_perf3`），小 shape 3 次独立进程取中位。
- **候选实测（每个只改一个主要点，全部同口径）**：

| 候选 | 改动 | 780m | 2p7b | grouped-prefill | 结论 |
|---|---:|---:|---:|---|
  | round-2 内核（现状） | — | 6.075 | 11.664 | 55.428 | 保留 |
  | 行带拆分（块数 ×2） | 一块 = 一个 128 行带 | **8.860 (+46%)** | **12.794 (+10%)** | **82.158 (+48%)** | REJECT |
  | 零块提前发射 | 零块（无 GEMM 依赖）提到最前 | 6.036 | 11.084 | 55.58 | 平局(<1%) |
  | 零块切片 16/32 行 | 减少 store 次数 | 6.35 / 6.36 | 11.92 / 11.51 | 57.6 / 58.0 | REJECT |

- **受限机理（`profiles/baseline/`，逐 block PipeUtilization）**：
  - 780m（16 块）：AIC 4.215 µs（mte2 **2.344** = 128 KB @ **55 GB/s/核**；fixpipe 1.186；mte1 0.855；cube 0.776）、
    AIV 5.066 µs（vec 2.049；mte3 1.192；`aiv_vec_wait_ratio` 0.85）、block wall **6.08**。
  - grouped-prefill（288 块）：同样代码 mte2 仅 1.549 µs（85 GB/s/核，来自 G=8 时邻块共享 2048 B cache line 的 L2 命中），
    且 10.3 波使同核相邻面板覆盖前一面板的载入/写回 → 内存占空比 ≈100%。
  - 因此中等 shape 的 wall ≈ **单面板串行链**（载入 2.34 + 掩码 2.05 + 写回 2.4，部分重叠 = 6.08），
    聚合带宽只有峰值的一半；而**块数一旦增加，读放大与前言的代价高于并行度收益**。

## 影响面

- **算子族**：所有"per-chunk 三角/独立 tile"结构的 mamba-2 / SSD 类 kernel——`SSDChunkCouplingFwdOp`
  （本仓库 780m / 2p7b 两个 manifest 案例）、`SSDChunkScanFwdOp` 的 intra-chunk 段、`SSDChunkState` / decay 类同构段。
- **shape 范围**：判定量是 **`B·NC·G`（面板数）< 28**（物理 Cube 核数）。
  本仓库触发：`mamba2-780m`（16）、`mamba2-2p7b`（32，1.14 波 → 2 波）；不触发：`mamba2-grouped-prefill`（288）。
  真实模型中对应 **小 batch × 单 group 的 prefill/decode 前置段**，属常见推理形态。
- **改设计预期影响的阶段与工作量**：Stage 1 DESIGN（§6.3 的 split-K 否决需按 shape 分区重评 + §5.5 分核表增加
  "面板数 < 核数"分支）+ Stage 3 一次照设计重实现（新增一个 chunk 内并行/归约的 kernel 变体，
  含 fp32 累加或两阶段归约的语义与流量核算），IO 契约与数值语义不变；预计 1 个 kernel 变体 + L0/L1 回归。

## 反馈结论

当前设计把并行度完全放在"独立输出单元"上、并显式否决 split-K；实测在 `B·NC·G = 16 / 32`
（面板数 < 28 Cube 核）的两个 manifest 案例上 roofline 达成率只有 46.4% / 48.4%，而大 shape 为 94.0%
（结构性差距 1.94–2.03x），且**继续拆块的实测结果是 −10%…−48%**，说明该并行轴已耗尽、缺口只能靠
chunk 内并行 + 归约（split-K 或两阶段）捕获——§6.3 的否决理由需要按区域重评。

建议路由: 附录补记
