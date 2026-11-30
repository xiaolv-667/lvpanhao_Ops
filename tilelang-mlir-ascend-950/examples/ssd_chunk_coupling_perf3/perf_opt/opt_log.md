# opt_log.md — `SSDChunkCouplingFwdOp` Stage 4 round 3（分区域调优：中等 shape）

- 任务：`examples/ssd_chunk_coupling_perf3`（scenario=optimize, mode=full，平台 `ascend-950pr-9579` / `ascend`）
- **只读基线（本轮输入）**：`examples/ssd_chunk_coupling_perf2/perf_opt/SSDChunkCouplingFwdOp.py`
  （round-2 内核，sha256 `491dab80…c8b2`；生产报告 `20261125_183730`：6.160 / 11.808 / 54.664 µs）
- 产物：`perf_opt/SSDChunkCouplingFwdOp.py` —— **内核体与 round-2 完全一致**（仅在文件头加注释说明本轮结论）；
  无 shape 分派新增（原因见 §3）
- 设计：`examples/ssd_chunk_coupling/_ssd_chunk_coupling_kernel/DESIGN.md`
- **测量口径**：`msopprof` kernel-only `Task Duration(us)`，`--launch-count=1 --warm-up=0 --aic-metrics=Roofline`，
  一次采集 = 一次算子调用（每次调用只产生 1 个 kernel `main_kernel`）；`bench_one.py` 逐行留 `per_op`。
  小 shape 用 **3 次独立进程取中位**；<5% 差异按交错 A/B 多 run 裁决。
  工作目录 `examples/TileOPs`，`TMPDIR=/workspace`，`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd3`。

---

## 0. 区域画像（本轮起点，逐 case profile）

| case | 面板数 = B·NC·G | T_op | 理想 | roofline | 块数/波次 | 实测聚合带宽 |
|---|---:|---:|---:|---:|---|---:|
| grouped-prefill fp16 | 288 | 54.66 | 51.4 | **94.0%** | 288 / 10.3 波 | 1.38 TB/s（峰值 1.42） |
| mamba2-2p7b bf16 | 32 | 11.81 | 5.7 | **48.4%** | 32 / **1.14 波 → 实际 2 波** | 0.72 TB/s |
| mamba2-780m fp16 | 16 | 6.16 | 2.9 | **46.4%** | 16 / **0.57 波 → 28 核空闲 43%** | 0.69 TB/s |
| smoke | 2 | 2.7 | — | 走 Stage-3 回落工厂 | 2 | — |

**逐 block 分解（`profiles/baseline/`，每 task 均值）**

| 资源项 | 780m（16 块） | 2p7b（32 块） | wl3（288 块） | 说明 |
|---|---:|---:|---:|---|
| AIC 总 | 4.215 | 5.83 | 3.58 | |
| ├ mte2（读面板） | **2.344** | — | 1.549 | 128 KB @ **55 GB/s/核**（G=1 无 L2 共享邻块） |
| ├ fixpipe（写） | 1.186 | — | 1.217 | |
| ├ mte1 / cube / scalar | 0.855 / 0.776 / 0.489 | — | 0.83 / 0.78 / 0.29 | |
| AIV 总 | **5.066** | — | 4.453 | |
| ├ vec（掩码+零块） | 2.049 | — | 2.049 | |
| ├ mte3（写） | 1.192 | — | 1.220 | 20 次小块 store |
| └ 等待 | ≈1.3 | — | ≈1.1 | `aiv_vec_wait_ratio` 0.85 |
| **block wall** | **6.08** | 5.83 | 5.32/波 | |

**结论（本轮的分析主线）**：中等 shape 不是"面板数不足导致带宽不够"，而是
**每个面板的串行链（≈5.8 µs = 载入 2.34 + 计算/掩码 2.05 + 写回 2.4，部分重叠）无法被隐藏**：
- wl3 有 10.3 波，同核上相邻面板的载入会覆盖前一面板的计算/写回 → 内存占空比 ≈100%（1.38 TB/s）。
- 780m/2p7b 每核只有 1–2 个面板，**没有第二个面板可覆盖** → 内存占空比 ≈50%（0.69–0.72 TB/s）。

---

## 1. Phase 1 — Inventory 与 Baseline

`workload_inventory.json`：5 个参数化案例（3 tune + 2 smoke）。Baseline（round 0，median of 3）：

| workload_id | baseline_us | 生产报告交叉核对 |
|---|---:|---|
| mamba2-780m-fp16 | **6.075** | 6.160 ✓ |
| mamba2-2p7b-bf16 | **11.664** | 11.808 ✓ |
| mamba2-grouped-prefill-fp16 | **55.428** | 54.664 ✓ |

排序：wl2（11.7，2 波）→ wl1（6.1，1 波）→ wl3（55.4，不回退约束）。

---

## 2. Iteration Log

### Round 1（从 round-2 内核派生，每个分支一个主要点）

| candidate_id | 主要优化点（单一） | wl1 780m | wl2 2p7b | wl3 | L0 | 结论 |
|---|---:|---:|---:|---|---|
| current best → baseline-round2 | — | 6.075 | 11.664 | 55.428 | pass | — |
| **c-band** | **行带拆分**：一块 = 一个 (b,c,g,128 行带)，块数 ×2（16→32 / 32→64），让不足 28 核的面板数填满机器 | **8.860** | **12.794** | **82.158** | 9/9 | **否决**（全面回退） |
| c-hoist | 把不依赖任何 GEMM 的"严格上三角零块"提到最前，让 AIV 在 AIC 载入期间写零 | 6.036 | 11.084 | 55.58 | 9/9 | **平局**（交错 A/B：wl2 11.19 vs 11.08 中位，<1%；wl1 6.04 vs 6.07）→ 不采纳 |
| c-zs16 / c-zs32 | 零块切片高度 16 / 32 行（减少 store 次数） | 6.35 / 6.36 | 11.92 / 11.51 | 57.63 / 58.00 | — / — | **否决**（wl3 回退 4–5%） |

**c-band 为什么回退（关键实测）**：
1. **读请求放大 1.25x**：一块只做一行带时，band1 需要 C[128:256] + B[0:128] + B[128:256] = 96 KB，band0 需 64 KB，合计 160 KB/面板（原 128 KB）。wl3 上把 37.7 MB 读放大到 47 MB，直接损失 ~7 µs，再叠加 2. 的损失。
2. **丢掉了跨行带的流水**：v2 在同一个块内先装首半、算 band0、再装后半，后半载入被 band0 计算覆盖；拆成两块后每块都要暴露自己的载入前言（≈0.6–1.2 µs），且两块无法互相覆盖（两块在不同核上同时开始，各自都要等自己的载入）。
3. **波次收益为负**：780m 16→32 块 = 1 波变 2 波（32/28→ceil 2），收益 0；2p7b 32→64 块 = 2 波变 3 波，同样被吃掉。

→ **"面板数不足 → 拆块" 的假设被实测否证**：块数增加带来的读放大与前言暴露，超过并行度收益。

### 3. 未能实施但已排除的方向（含理由）

| 方向 | 排除理由（实测或结构） |
|---|---|
| 2 面板/块（预取下一面板覆盖当前计算） | L0C 需 2×(64+48)=224 KB（≤256 KB，勉强）但 L0A/L0B 需共享 → 只对 wl2（32→16 块，1 波）有预测收益 ≈8.5 µs；对 780m 会把块数降到 8（<28 核）反而更差。需按区分派，收益仅覆盖一个 case，且在本轮预算内未能完成可信实现与验证 → 留作下一轮（见 §6 建议） |
| split-K（跨块按 N 拆分 + 归约） | 需要 fp32 GM 累加或第二遍归约，语义/流量代价高，属设计层改动（见 `perf_feedback.md`） |
| 缩小对角 band 到 32×32 子 tile | 掩码元数不变（`Q·BL/2` 与子 tile 边长无关），只增加 GEMM/store 次数 |

### 4. 本轮新增实证（供 knowledge 回写）

- **O-11（D，负例常数）**：本算子 **G=1 时面板读 = 256 B/行 × 128 行（连续 32 KB）实测 55 GB/s/核**；
  G=8 时（128 B/行，跨步 2048 B）同一块代码实测 85 GB/s/核——后者是邻块共享 2048 B cache line 造成的
  **L2 命中**，不是 DMA 更快。结论：**中等 shape（G=1）不能用大 shape 的"每核带宽"外推**。
- **O-12（P，负例）**：**"面板数 < 核数就拆块"在本算子不成立**：行带拆分使 wl1 6.08→8.86（-46%）、
  wl2 11.66→12.79（-10%）、wl3 55.43→82.16（-48%）。根因是读放大 1.25x + 每块前言暴露 + 波次反而变差。
  混合/混合 Cube-Vector 算子的并行度判定必须同时计入**读放大与前言暴露**，不能只看块数/核数。
- **O-13（D）**：中等 shape 的 block wall ≈ 面板串行链（载入 2.34 + 掩码 2.05 + 写回 2.4，部分重叠 = 6.08），
  内存占空比仅 ~50%；大 shape 由 10.3 波覆盖后占空比 100%。**这是"波次覆盖能力"而非"带宽"的差异。**

---

## 5. Final Summary

最终候选 `final-round2-kept`：**内核体与 round-2 完全一致**（文件头仅加注释）。本轮未找到优于它的区域变体，
因此**不新增 shape 分派**（新增分派只会引入回退风险而无收益）。

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-780m-fp16 | 6.075 | 6.112 | final-round2-kept |
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-2p7b-bf16 | 11.664 | 11.294 | final-round2-kept |
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-grouped-prefill-fp16 | 55.428 | 55.474 | final-round2-kept |

**结论：三个 case 的 final 与 baseline 是同一个内核，差异（+0.6% / −3.2% / +0.1%）在 ±1.5% 单次采集噪声带内
（独立进程 3 采中位，样本见 `profiles/final/`）。即本轮对中等 shape 的净收益为 0，且目标未达成：**

| case | 目标 | 本轮 best | 达成 |
|---|---|---|---|
| mamba2-2p7b | ≤7.0 µs | 11.29 | ✗（相对 round-2 生产 11.808 为 −4.4%，噪声级） |
| mamba2-780m | ≤4.0 µs | 6.11 | ✗ |
| grouped-prefill | ≤56 µs | 55.47 | ✓ 不回退 |
| smoke | 保持 | 走 Stage-3 回落路径 | ✓ 代码未变 |

### 精度回归（容差未改）

| 层 | 结果 | 日志 |
|---|---|---|
| L0 | 9/9，max_diff=0.125 | `logs/final/precision_all.log` |
| L1 | 8/8，max_diff=0.125 | 同上 |
| L2 | 4/4 | 同上 |
| boundary | 10/10 | 同上 |

### 中止条件

`blocked`（本轮范围内）：剩余的候选方向（2 面板/块、split-K）都需要后续预算/设计层改动；
已尝试的 4 个方向全部实测回退或打平。设计层结论见 `perf_feedback.md`。

---

## 6. Skill Retrospective（vp_type + 证据三件套）

| # | vp_type | 结论 | evidence | repro | toolchain_stamp |
|---|---|---|---|---|---|
| 1 | **D** | 中等 shape 的受限量是**波次覆盖能力**不是带宽：同一内核 288 面板 1.38 TB/s（10.3 波）vs 16 面板 0.69 TB/s（0.57 波），内存占空比由"同核相邻面板覆盖"决定 | `profiles/baseline/v0_base_wl{1,2,3}_r0` 的 `aic_time/aiv_time/mte2` 与 total_us | `experiments/bench_one.py` | 0.1.15 / CANN 9.2.1 / a010a959… |
| 2 | **D** | G=1 面板连续读实测 55 GB/s/核；G=8 的 85 GB/s/核来自 L2 命中邻块 cache line，**不可跨 G 外推** | wl1 vs wl3 的 `aic_mte2_time(us)`（2.344 vs 1.549 对同 128 KB） | 同上 | 同上 |
| 3 | **P**（负例） | "面板数 < 核数就拆块增加并行"在本算子**反向**：行带拆分 -10%…-48%。判据须同时计入读放大（1.25x）与每块前言暴露 | `perf_records.jsonl` c-band 三行 vs baseline-round2 三行 | `experiments/_band.py`（拆块版）对照 `perf_opt/SSDChunkCouplingFwdOp.py`（保留版） | 同上 |
| 4 | **R** | 流程建议：Stage 4 分区域调优应先测「同核面板数 / 波次」与「内存占空比」，再决定是否拆块；**面板数 < 核数时优先减少单面板串行链或做跨面板预取，而不是增加块数** | 本日志 §0/§2 | — | — |
| 5 | **R** | 建议下一轮直接实现「2 面板/块 + 跨面板预取」并按区分派（仅 panels ∈ [28,56)），已给出 L0C/L0A 预算核算（L0C 224/256 KB、L0A/L0B 需共享） | §3 表格 | — | — |
