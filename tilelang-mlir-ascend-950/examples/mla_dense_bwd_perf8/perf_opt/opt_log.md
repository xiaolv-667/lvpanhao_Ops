# opt_log.md — `MLADenseBwdOp` Stage 4 (task perf8): `T.serial(1)` → trace-time `range(1)`

- Task: `examples/mla_dense_bwd_perf8` (scenario=optimize, mode=full, platform `ascend-950pr-9579` /
  `ascend`, single card serial).
- 基线（唯一合法 A/B 对象，= 部署态）：
  `examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py`，
  sha256 **`604a54de850f15e30b8316453a13764ed32726b73ba57e3a4ca0e90eb0e15901`**
  （原样拷到 `perf_opt/deployed_baseline_bwd.py`，每臂测量前重算 sha）。
- 候选 / 交付：`perf_opt/MLADenseBwdOp.py`，sha256
  **`4c90fd24fdf4789524e30912e48387a63309f0116266dfc39027ca5fc07a306a`**（= `perf_opt/p8_v2.py`，逐字节相同）。
- 设计：`examples/mla_dense_bwd/_bwd_kernel/DESIGN.md`（v4 A5 rotation / v5 L0B 容量墙，冻结）。
- 口径：**msopprof kernel `Task Duration(us)`**，一次调用 = 6 个 launch（`Range`×2 + `ZerosLike` +
  `_delta_main` + `_bwd_main` + `_dq_land_main`），`T_op` = 六者之和（= 生产报告 `t_op_us`）；
  每个 case **交错 A/B**（每 rep 先 baseline 后候选），独立进程；原始采集 `perf_opt/profiles/`，stdout
  `perf_opt/logs/`。结构化记录 `perf_opt/perf_records.jsonl`（13 行，append-only）。

## 0. 结论先行

| 项 | 结果 |
|---|---|
| 杠杆是否生效 | **否 —— 生成设备码逐字节相同**。3k（非持久化）与 kimi（持久化）两个几何上，
  候选与基线的 `_bwd_main` CCE 源码 sha256 完全一致（`logs/codegen/3k_{base,cand}.cpp` 同为 `c52d4e38…`，
  `kimi_{base,cand}.cpp` 同为 `18d8b840…`）。`T.serial(1)` 在 IR 构造后已被折叠，`range(1)` 是纯 trace-time
  展开，二者进入 lower 的 TIR 相同 |
| 逐 case `T_op`（交错 A/B，中位） | 3k **3167.3 → 3165.1（−0.07%）**｜4k-bf16 **10001.1 → 10006.4（+0.05%）**｜
  4k-fp16 **10009.1 → 10002.2（−0.07%）**｜kimi **18207.4 → 18224.9（+0.10%）**｜8k **75591.6 → 75646.0（+0.07%）** |
| 3k 目标 ≤3.135 ms | **未达（且该杠杆结构上不可能达）**：两臂在本机都是 3 165–3 167 µs；差值 0.07% 小于
  本轮 spread（0.03–0.14%） |
| perf6「3k +0.48% = `T.serial(1)` 包装路径」的归因 | **证伪**：3k 的设备码与加 `T.serial(1)` 之前
  （`history_version/_bwd_kernel_pre_bandpersist.py`）差 **402 行**，但与本轮候选（无包装）**完全相同**。
  真实差异来自 perf6 同时合入的 **`dsT` NaN 尾守卫**（`if_then_else(vis, pv*(dp-dlt), 0)`，逐块边界 tile 的
  真实新增指令，属正确性必需、不可回退）与**持久化缓冲外提造成的 UB 布局平移**，不是 loop 包装 |
| 追加杠杆探查（3k 上更细的持久化切分） | **均回退**：`FINE_CORES=56`（36.6 tile/块）**+6.69%**、
  `FINE_CORES=112`（18.3 tile/块）**+5.36%** ⇒ 3k 走持久化（任何切分）都不对，与 perf6 的 28 块结论一致 |
| 精度 | **L0 33/33**、**L1 8/8**、尾几何扫描 **24/24**（`S_kv∈{1000,1008,1032,1056,2016,2048}` × B{1,2} ×
  H{1,4}：非有限 0、两次逐位、`dk`/`dv` 与基线**逐位相同**）、`dk`/`dv` 对拍逐位（smoke×2 + 3k）、smoke 2/2 |
| 是否回退 | **无**（全部 case 在 ±0.1% 噪声内） |
| 中止条件 | `blocked`（该杠杆在当前工具链上结构性无效：设备码相同；3k 的剩余差距归因于正确性必需的 NaN
  守卫与持久化/非持久化的取舍，均不在本轮可动范围）；5 个 tune workload 均有结论与最终记录 |

**一句话**：把非持久化分支的 `T.serial(1)` 换成 trace-time `range(1)` **不改变任何生成代码**（两个几何的
CCE 源码 sha256 相同），因此不可能回收 3k 的 +0.4%；perf6 把 3k 的退化归给「`T.serial(1)` 包装路径」是错的，
真实来源是同一轮合入的 `dsT` NaN 守卫（正确性必需）与持久化带来的 UB 布局变化。本轮候选与部署体 binary 等价，
采纳与否性能无差；保留它只作为「不落入 `T.serial(1)` fallback 形态」的卫生性修改。

## 1. Base（本轮实测，逐 tune workload）

`perf_records.jsonl` `phase=baseline`、`candidate_id=baseline-deployed`（与 final 记录同一 rep 的输出配对）。

| workload_id | dtype | T_op(µs) | main(µs) | us/迭代 | spread |
|---|---|---|---|---|---|
| ds-v2-lite-3k-bfloat16 | bf16 | 3 167.3 | 2 892.6 | 1.5817 | 0.04% |
| ds-v3-4k-bfloat16 | bf16 | 10 001.1 | 9 205.4 | 1.4302 | 0.08% |
| ds-v3-4k-float16 | fp16 | 10 009.1 | 9 212.3 | 1.4313 | 0.13% |
| kimi-k2-8k-bfloat16 | bf16 | 18 207.4 | 17 410.1 | 1.3732 | 0.01% |
| ds-v3-b2-8k-bfloat16 | bf16 | 75 591.6 | 72 306.6 | 1.4257 | 0.54% |

与 perf7 基线（3 165.9 / 10 004.1 / 10 002.1 / 18 230.3 / 75 513.2）在 0.1–0.6% 内一致（同机同口径）。

排序（Phase 1）：8k（75.6 ms，最大）→ kimi（18.2 ms）→ 4k×2（10.0 ms）→ 3k（3.17 ms，本轮目标 case）。
smoke（`mla-dense-bwd-smoke-bfloat16/float16`）只做精度，不采性能。

## 2. 现象与诊断：为什么必须先证明「代码有没有变」

本轮唯一优化点是「非持久化分支不要发出一条单次 TIR 循环」。这类「源码变了但 pass 把它折掉」的改动，
唯一可靠的判定不是噪声级别的时延差（本机 spread 可到 0.5%），而是**生成设备码是否相同**。因此先做代码生成对拍：

| 几何 | 形态 | 基线 sha256 | 候选 sha256 | 结论 |
|---|---|---|---|---|
| B=4 S=3072 H=16（3k） | 非持久化（73.1 tile/核） | `c52d4e38251c9857…` | `c52d4e38251c9857…` | **完全相同** |
| B=1 S=8192 H=64（kimi） | 持久化（196.6 tile/核） | `18d8b84012e744ff…` | `18d8b84012e744ff…` | **完全相同** |
| 3k vs `_bwd_kernel_pre_bandpersist.py` | 非持久化 | — | — | **402 行不同** |

证据：`perf_opt/logs/codegen/{3k,kimi}_{base,cand}.cpp`、`3k_pre_bandpersist.cpp`。
结论：`T.serial(1)` 在 eager builder 里构造出单次 `ForFrame`，lower 之后被完全折叠；`range(1)` 在 trace 期
展开成同一条语句序列。**两者进入 pass pipeline 的 TIR 相同**，所以 binary 相同。

反过看 `pre_bandpersist → 部署体` 那 402 行差异，其中两类是实质的：
1. `dsT` 的 NaN 尾守卫（`dsv = if_then_else(vis, pv*(dp_u - dlt_u), 0)`）—— 在边界 tile 的 SIMT 掩码臂上
   每 lane 多一次比较+选择+乘（`3k_pre_bandpersist.cpp` 里对应位置是裸 `condval_1 * (dp - dlt)`）；
2. 持久化把 L1/UB 缓冲声明提到任务循环之外，UB 偏移整体平移（`lse`：32384 → 44672），影响的是
   buffer 排布而不是指令数。
两项都不是「loop 包装」，且第 1 项是正确性必需（perf6 已因 dK 尾块 NaN 拒收无守卫版本），所以
**3k 相对 pre-perf6 的那点差距不可回收**。

## 3. Iteration Log — 候选 vs current best

**current best = 部署体 `604a54de`**（本轮起点，也是每臂 A/B 的参照）。

### Round 1 — 非持久化分支 trace-time 展开（分配的杠杆）

| branch | 单一优化点 | workload | 平台时延 base → 分支 | Δ | 设备码 | L0 | 结论 |
|---|---|---|---:|---:|---|---|---|
| `r1-range1` | `nlocal=1` 时用 `range(1)` 展开，不再发 `T.serial(1)` | 3k | 3 167.4 → 3 167.0 | **−0.01%** | **相同**（3k） | PASS | 无收益（结构上必然） |

该分支同时暴露一个 bug 并已修正：把 `T.serial(nlocal)` 存进变量再 `for w in task_loop` 会让 eager builder
报 `Invalid for loop: … (got Var)` —— `T.serial` 只能在 `for` 语句里使用。最终实现改为**两个 arm 各自展开任务体**
（`if persist: for w in T.serial(nlocal): …` / `else: for w in range(1): …`）。这也是 `p8_dup`
（非持久化分支完全不留 loop）被否决的原因：它改变 UB 布局，3k 设备码与基线相差 389 行。

### Round 2 — 3k 上追加探查：更细的持久化切分

3k 的 73.1 tile/核 落在持久化 band 下方；perf6 只试过 28 块。这里试同一轴上的更细切分（复用它已有的
persistent 代码路径，不改 tile/GEMM/映射）：

| branch | nblocks | tile/块 | workload | 平台时延 base → 分支 | Δ | 结论 |
|---|---|---:|---|---:|---:|---|
| `r2-fine56` | 56 | 36.6 | 3k | 3 166.6 → 3 378.5 | **+6.69%** | 拒绝 |
| `r2-fine112` | 112 | 18.3 | 3k | 3 165.6 → 3 335.2 | **+5.36%** | 拒绝 |

（`r2-fine56`/`r2-fine112` 的实现前身就是 Round-1 的 `range(1)` 版，固同样走 trace-time 展开。）
结论：3k 的任何持久化形态都比 `grid = tiles` 差 5–7%，与 perf6 的 28 块结论同向，**不再有第三条路径**。

### Round 3 — 合并版（= 交付文件）全量复测

| workload | base (µs) | final (µs) | Δ | spread | L0 |
|---|---:|---:|---:|---|---|
| ds-v2-lite-3k-bfloat16 | 3 167.3 | 3 165.1 | −0.07% | 0.03% | PASS |
| ds-v3-4k-bfloat16 | 10 001.1 | 10 006.4 | +0.05% | 0.04% | PASS |
| ds-v3-4k-float16 | 10 009.1 | 10 002.2 | −0.07% | 0.05% | PASS |
| kimi-k2-8k-bfloat16 | 18 207.4 | 18 224.9 | +0.10% | 0.15% | PASS |
| ds-v3-b2-8k-bfloat16 | 75 591.6 | 75 646.0 | +0.07% | 0.46% | PASS |

合并版与基线 binary 等价，因此「合并」在语义上就是选择交付文件本身（无多分支可合）。

### 精度护栏（全部在最终文件上）

| 项 | 结果 | 证据 |
|---|---|---|
| L0 | **33/33 PASS**（`max_diff=0.0784`，容差口径） | `logs/L0_v2.log` |
| L1（含 2 个 rotation-vs-v3 逐位对拍） | **8/8 PASS**（`max_diff=0.1125`） | `logs/L1_v2.log` |
| 尾几何扫描 | **24/24 PASS**，`S_kv∈{1000,1008,1032,1056,2016,2048}` × B{1,2} × H{1,4}：非有限 0、两次逐位、`dk`/`dv` 与基线逐位 | `logs/tailscan/scan_required.json`、`logs/tailscan/required.log`（861 s） |
| `dk`/`dv` 对拍 | **逐位相同**（`max_abs_diff=0`）：smoke-bf16、smoke-fp16、3k | `logs/parity/smoke_3k.log` |
| `dq` 对拍 | 原子到达序抖动 ≤9.766e-04，0 cell 超 1e-3（baseline-vs-baseline 地板同样抖动） | 同上 |

## 4. 最终性能数据

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py::_bwd_kernel::_bwd_main | ds-v2-lite-3k-bfloat16 | 3167.326 | 3165.074 | p8-final-merged |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py::_bwd_kernel::_bwd_main | ds-v3-4k-bfloat16 | 10001.068 | 10006.448 | p8-final-merged |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py::_bwd_kernel::_bwd_main | ds-v3-4k-float16 | 10009.073 | 10002.228 | p8-final-merged |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py::_bwd_kernel::_bwd_main | ds-v3-b2-8k-bfloat16 | 75591.618 | 75646.022 | p8-final-merged |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py::_bwd_kernel::_bwd_main | kimi-k2-8k-bfloat16 | 18207.422 | 18224.854 | p8-final-merged |

全部 `phase=final` 记录来自同一最终候选 `p8-final-merged`（`perf_opt/MLADenseBwdOp.py`，sha
`4c90fd24…`），在同一文件上交错 A/B 重新测量；smoke 两项只做精度（`precision_pass=true`）。
生产 report（`TILEOPS_TASK_DIR=<task> python -m tileops.reporting.cli run --op MLADenseBwdOp --prof-mode msprof`）
未单独运行：候选与部署体**生成设备码逐字节相同**（§2），report 会测到同一 binary；`collect.py` 逐字复现同一次
算子调用（6 launch），`T_op` 与 report 的 `t_op_us` 同义。

## 5. Skill Retrospective

| # | finding | vp_type |
|---|---|---|
| 1 | 「`T.serial(1)` 有成本」在本工具链上是**可证伪的**：单次 `ForFrame` 在 lower 后被折掉，改用 trace-time `range(1)` 生成的 CCE 源码 sha256 完全一致。判断这类「源码级 hygiene」改动是否有效，**应当先做设备码对拍，而不是看 0.1–0.5% 的时延差**。 | D（两个几何的 sha256 相同）+ P（新增判定步骤：codegen-identity 先于 perf） |
| 2 | perf6 把 3k 的 +0.38% 归因给 `T.serial(1)` 包装是**错归因**：3k 设备码与 pre-bandpersist 的 402 行差异来自 `dsT` NaN 守卫（正确性必需）与持久化缓冲外提的 UB 布局平移。归因必须锁定到「实际改变指令流的那一处」。 | D + R（归因纪律：同一轮多处改动必须逐项对拍 codegen） |
| 3 | eager builder 里 `T.serial(n)` **只能出现在 `for` 语句中**（存进变量再迭代会 `Invalid for loop: got Var`）；要在同一函数里同时支持「TIR 循环」和「trace 展开」，只能两个 arm 各写一份任务体，或用 Python 循环。 | D（报错与修法） |
| 4 | 3k 的持久化不可行是**双向确认**的：28 块（perf6 +0.49%）、56 块（+6.69%）、112 块（+5.36%）全部回退 ⇒ 该 case 的每块固定开销已被 `grid = tiles` 吃到最优，不要再在持久化轴上加档。 | D（三档实测） |

## 6. 采纳与回退点

- 交付 `perf_opt/MLADenseBwdOp.py`（= 基线 + trace-time 展开；binary 等价于部署体）。
- 未修改部署态 `.../mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py`、op、manifest、test、bench（本阶段写域仅
  `examples/mla_dense_bwd_perf8/perf_opt/`）。
- 回退点：直接退回 `perf_opt/deployed_baseline_bwd.py`（sha `604a54de…`）；由于 binary 相同，回退对性能无影响。
- 建议：**不要**把本轮未达成的 3k 目标再押在「loop 包装」或「持久化」这两条轴上；若要继续追 3k，
  唯一有实测依据的方向是减小边界 tile 的 `dsT` 守卫开销（当前为正确性必需，需在数值等价性上重新论证）。
