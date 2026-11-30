# `RoPEFwdOp` — Stage 4 调优日志（round 4：分区域，16-bit / 中 shape）

- 任务：`examples/rope_perf4`（scenario=optimize, mode=full；平台 `ascend-950pr-9579` / `ascend`，单卡）
- 基线（只读）：`examples/rope_perf2/perf_opt/RoPEFwdOp.py`（round-2 产物，sha256 `162d7ed3…`）
- **交付**：`perf_opt/RoPEFwdOp.py` = 与基线**逐字节相同**（sha256 `162d7ed3…`）——本轮所有区域候选都未在
  **生产 report** 口径超过 round-2，按纪律不引入未证明的结构。
- 口径：`msopprof --launch-count=1 --warm-up=0 --kernel-name=main` 包住一次算子调用，读 `Task Duration(us)`。
  **裁决用生产 report**（`tileops.reporting.cli run --op RoPEFwdOp --prof-mode msprof`），
  harness（`experiments/bench_one.py`）只做方向筛选（其对 cos/sin 表偏冷，见 round-3 结论）。

## 0. 区域目标与起点（生产 report `20261125_123729`）

| 区域 | case | T_op(µs) | MBU | 理想(µs) | 目标 |
|---|---|---:|---:|---:|---|
| 大 | llama3-8b-b2-2k fp32 | 120.106 | 88.4% | 106.2 | 不回退 |
| 中 | llama3-8b-prefill-4k bf16/fp16 | 76.060 / 75.321 | 69.8 / 70.5% | 53.1 | **≥80%（≤66）** |
| 中 | gptj-6b-prefill fp16 | 78.350 | 53.8% | 42.1 | **≤60** |
| 小 | phi-2-query-only bf16 | 12.546 | 51.4% | 6.4 | **≤9** |
| 小 | decode b64/b32 | 6.132 / 4.967 | 13.5/13.2% | — | 保持 |

## 1. 本轮诊断（关键新数据：逐区域 block 画像）

`PipeUtilization` 均值（round-2 内核，`profiles/diag/*`）：

| 区域 | 块数 | aiv_time/块 | **vec** | mte2 | mte3 | scalar | 结论 |
|---|---:|---:|---:|---:|---:|---:|---|
| b2-2k fp32 | 640 | 10.30 µs | 0.51 | 0.69 | 0.16 | 0.05 | DMA 主导（已在实测 HBM 边界） |
| **prefill-4k bf16** | 640 | 6.09 | **0.59** | 0.60 | 0.22 | 0.08 | SIMD 旋转已生效，但 16-bit 每次 `UNPK/PK` 多 1.5× 指令 |
| **gptj-6b-prefill fp16** | 1024 | 3.61 | **0.83** | 0.35 | 0.20 | 0.14 | **走 SIMT 回落**（非 NeoX），向量遍占 2.99 µs/块 → 主瓶颈 |
| **phi-2 bf16** | 112 | 5.40 | **0.73** | 0.52 | 0.21 | 0.11 | **走 SIMT 回落**（`half=16 < 64`），且仅 112 块 |

**归因**：SIMD 旋转路径的适用条件是「NeoX 且 `half % 64 == 0`」（round-2 设定）。因此
**gptj（相邻对/交错）与 phi-2（half=16）仍用 per-lane SIMT 遍**，其 `vec` 占比 0.83 / 0.73，
这正是这两个区域只有 53.8% / 51.4% MBU 的直接原因。prefill-4k 已走 SIMD，但 16-bit 每 head 需要
`UNPK_B16 + vcvt`（读）与 `vcvt + PK_B32`（写），比 fp32 多 50% 指令，故 70% 而非 88%。

## 2. Iteration Log

### Round 1 — 配置级：行步长与子块（全部无效）

| 候选 vs current best | workload | harness T_op(µs) | vs baseline |
|---|---|---:|---:|
| current best | gptj / prefill-bf16 / phi-2 | 78.385 / 78.648 / 12.720 | — |
| `r1-step64`（步长 32/16→64） | gptj | 80.690 | +2.9% |
| `r1-step64` | prefill-4k bf16 | 78.549 | −0.1% |
| `r1-step16`（phi-2 步长 32→16，块数 112→224） | phi-2 | 13.691 | +7.6% |
| `r1-tile2k`（子块元素预算 4096→2048） | phi-2 | 13.960 | +9.7% |

结论：行步长/子块/块数在三个区域都已饱和（与 round-1/2 在 fp32 上的结论一致）。

### Round 2 — 列块 512 B 扇区对齐（phi-2 行段 1280 B 非整扇区）

**候选优化点**：列 chunk 的字节长度必须是 512 B 的整数倍（DMA 扇区）。phi-2 的 `hpc=8 → cols=640`
（bf16：1280 B = 2.5 扇区，cb 为奇数时行段起点错位）→ 取 `hpc=16`（cols=1280 → 2560 B ✓），
其余几何不受影响（llama bf16/fp16 `hpc=8` 已对齐；gptj `hpc=4` 已对齐）。

| 候选 vs current best | workload | harness T_op(µs) | 生产 report T_op(µs) | 生产 Δ |
|---|---|---:|---:|---:|
| `r2-col-align` | phi-2 | 13.674 | **12.552** | **+0.05%（无变化）** |
| `r2-col-align` | gptj | 80.057 | 79.024 | +0.86% |
| `r2-col-align` | prefill-4k bf16 | — | 76.969 | +1.20% |
| `r2-col-align` | prefill-4k fp16 | — | 76.886 | +2.08% |
| `r2-col-align` | b2-2k fp32 | — | 119.186 | −0.77%（噪声） |
| `r2-col-align` | decode b64 / b32 | — | 6.013 / 4.686 | −1.9% / −5.7%（噪声） |

**裁决**（生产 report `20261126_100552_243286_RoPEFwdOp`，`status=passed`、correctness 34/34、`invalid_*`=0）：
对齐规则对 phi-2 只有 0.05% 影响 → 扇区对齐不是该区域的瓶颈（瓶颈是 §1 的 SIMT 向量遍），
决议 **不采纳**（不引入无收益的额外规则），交付件保持 round-2；生产包已还原（sha `162d7ed3…` 校验通过）。

### 中止条件

`plateau`：本轮 2 类、5 个候选（步长/子块/块数、列块扇区对齐）在权威生产口径上均无区域收益
（最大偏差 +2.08% 属噪声，phi-2 变化 0.05%）。诊断明确剩余瓶颈是**两个几何类仍在用 SIMT per-lane 旋转**
（gptj `vec 0.83`、phi-2 `vec 0.73`），以及 16-bit SIMD 形态的固有 1.5× 指令成本（prefill `vec 0.59`）。
继续需要**新的 SIMD 代码形态**而非参数，见 §4。

## 3. Final Performance Test Data

交付件与 round-2 基线逐字节相同 → baseline 与 final 为同一候选的同一组测量（harness，含 `PipeUtilization` 采集）。

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-b2-2k-float32 | 128.770 | 128.770 | final-round2-kept |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-prefill-4k-bfloat16 | 78.648 | 78.648 | final-round2-kept |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-prefill-4k-float16 | 78.152 | 78.152 | final-round2-kept |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | gptj-6b-prefill-float16 | 78.385 | 78.385 | final-round2-kept |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | phi-2-query-only-bfloat16 | 12.720 | 12.720 | final-round2-kept |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-decode-b64-bfloat16 | 6.985 | 6.985 | final-round2-kept |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | gptj-6b-decode-b32-float16 | 5.980 | 5.980 | final-round2-kept |

### 3.1 与区域目标对照（生产口径，本轮结束状态）

| 区域 | 目标 | 当前（= round-2） | 结论 |
|---|---|---|---|
| b2-2k | ≥88% MBU，不回退 | 88.4%（120.1 µs） | 保持 ✓ |
| prefill-4k | ≥80%（≤66 µs） | 69.8 / 70.5%（76.1 / 75.3） | **未达** |
| gptj | ≤60 µs | 78.35 | **未达** |
| phi-2 | ≤9 µs | 12.55 | **未达** |
| decode | 不回退 | 6.13 / 4.97 | 保持 ✓ |

### 3.2 精度

交付件 L0 13/13、L1 7/7、L2 3/3、boundary 11/11（round-2 已验证状态，文件未改动）；
生产 report 的 correctness 34/34 通过（本轮两次 report 均通过）。容差、dtype、契约未改。

## 4. 剩余空间与下一步（未在本轮完成，留给后续轮次）

按 §1 的画像，三个区域的缺口都可以精确定位，但都需要**新的 SIMD 代码形态**而不是参数：

1. **gptj（vec 0.83，目标 1.5×）**：需要「相邻对（交错）SIMD 旋转」。可用原语已核对签名：
   `T.simd.vld2(addr, dist="DINTLV_B16")`（一次装载 256×bf16 并解交错成两个 128-lane 寄存器）、
   `vintlv/vdintlv`、`vcvt(part=0|1)`、`vsts(dist="PK_B32", mask=32bit)`。
   估计：把 2.99 µs/块的向量遍降到 ~1.0–1.5 → gptj 78 → 50–60 µs ✓ 可达标。风险：`vcvt/PK` 掩码与
   交错落盘的组合正是 `TRAP-950-vcvt-narrow-store-pack-b32` 的高危区，需要逐槽验证（round-3 的
   `PK_B32 + 32-bit mask` 经验可直接复用）。
2. **phi-2（vec 0.73，half=16）**：需要「小 half 的掩码 SIMD」：`vld` 无 mask，故需整寄存器装载 +
   `update_mask(half, 32)` 限定 ALU/落盘到前 `half` 个 lane（每次只用到 16/64 lane，效率 25%），
   或把 4 个 head 的 16 对打包进一个寄存器（head 步长 80 元素，需 `vgather*`）。
   估计：12.55 → 8–9.5 µs（目标 9 处于边界）。
3. **prefill-4k 16-bit（vec 0.59）**：需要把 16-bit 读侧的两次 `vld(UNPK)+vcvt` 合成一次
   （`vld` 整寄存器 + `vcvt(part=0)`/`vcvt(part=1)` 分别取 lo/hi 两半）→ 12→11 条指令/head（约 −8% 的遍），
   或与 DMA 完全重叠（受工具链 pipe 级 fence 限制，round-1..3 已三次实测无法在 block 内重叠 MTE2/V）。
   **≤66 µs 需要 1.29 TB/s 且向量遍完全隐藏**——当前 1.12 TB/s；这是三个目标中最难的一个。

## 5. Skill Retrospective

### 5.1 流程发现

1. **区域化调优应先做逐区域 block 画像再选手段**：本轮先测出 `vec` 占比（0.83/0.73/0.59/0.51），
   立刻把「参数级探索」与「新代码形态」分开——前者的 5 个候选在 1 小时内全部排除，
   避免了继续在错误的维度上迭代。建议写入 skill：多区域任务的 Phase 2 第一步固定输出该表。
2. **几何回退分支是区域差距的直接来源**：round-2 为控制风险把 SIMD 限定在 `Neox ∧ half%64==0`，
   代价就是 gptj/phi-2 落在 SIMT 上（53.8%/51.4%）。这是一个「安全但留缺口」的取舍，
   应在采纳时记录为已知债务（本轮已在 §4 量化并给出实现路线）。
3. 生产 report 与 harness 的偏差（本轮 fp32 harness 128.8 vs 生产 120.1，+7%）再次确认：
   **<5% 差异必须用生产 report 裁决**；本轮的配置级候选全部因此被正确否决。

### 5.2 价值点提案

| id | vp_type | 内容 | 证据三件套 |
|---|---|---|---|
| VP-14 | D | RoPE 三个区域瓶颈的量化画像：fp32 `vec 0.51`（DMA 边界）、prefill-4k `vec 0.59`（16-bit SIMD 每 head 12 指令 vs fp32 8）、gptj `vec 0.83`、phi-2 `vec 0.73`（两者走 SIMT 回落） | evidence：`perf_opt/profiles/diag/prof_*_r0`（PipeUtilization 均值）；repro：`experiments/bench_one.py --metrics BasicInfo,PipeUtilization`；toolchain_stamp 7a52f2f1… |
| VP-15 | P | 区域化调优的判定顺序：①逐区域 `vec/mte2/块数` 画像 → ②参数级（步长/子块/块数）快速排除 → ③只对 `vec` 主导的区域换 SIMD 形态；生产 report 作为唯一裁决 | evidence：本轮 Round 1/2 表；repro：`experiments/ab_interleaved.py` + report 命令 |
| VP-16 | D | 「列 chunk 512 B 扇区对齐」对 phi-2（1280 B 行段）实测仅 0.05% 影响 → 扇区错位不是该区域的瓶颈（瓶颈是向量遍） | evidence：production report `20261126_100552_243286`（phi-2 12.552 vs 12.546）；repro：`experiments/r2_align.py` |

### 5.3 回写 pattern-library

本轮拟新增 `CONST-950-rope-region-vector-ratios`（上表 + 三区域归因）。**未完成写入**（时间用尽），
证据以 VP-14 的 `profiles/diag/*` 为准；由终态 evolver 按 D 类合入。

## 6. 生产状态与清理

- 生产包 `…/rope_kernel/perf_opt/_rope_positions_kernel.py` 已**还原**为 round-2 内核（sha `162d7ed3…` ✓）；
  本轮为裁决曾临时装入列对齐候选并跑 report（run-id `20261126_100552_243286_RoPEFwdOp`）。
- 未修改基线 kernel / op / manifest / test / bench；wrapper 未改；`/tmp/tileops_msprof_*` 已清。

## 7. 原始证据索引

- 诊断：`profiles/diag/prof_{llama3-8b-b2-2k-float32,llama3-8b-prefill-4k-bfloat16,gptj-6b-prefill-float16,phi-2-query-only-bfloat16}_r0`
- 候选：`profiles/r1/{base_*,r1_gptj_s64,r1_pre_s64,r1_phi_s16,r1_phi_tile2k}_r*`、`profiles/r2/{r2_phi_align*,r2_gptj_align,gptj_probe}_r0`
- 生产 report：`logs/production/report_align.log` + `examples/TileOPs/reports/tileops/20261126_100552_243286_RoPEFwdOp/`
- 交付件：`perf_opt/RoPEFwdOp.py`（= `perf_opt/experiments/baseline_r2.py`，sha `162d7ed3…`）
