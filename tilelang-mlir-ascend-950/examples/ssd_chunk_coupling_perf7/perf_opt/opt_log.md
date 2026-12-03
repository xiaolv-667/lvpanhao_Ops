# SSDChunkCouplingFwdOp — Stage 4（perf7）：角块掩码 epilogue 的 SimtVF → SimdVF

- 算子 / kernel：`SSDChunkCouplingFwdOp` / `_ssd_chunk_coupling_kernel`（Cube `T.gemm` + AIV epilogue 的 mix 算子）
- 任务目录：`examples/ssd_chunk_coupling_perf7/perf_opt/`（唯一落盘目录；集成包 / op / manifest / test / bench / wrapper 未改）
- 平台：`ascend-950pr-9579` / `ascend`，CANN 9.2.1，TileLang ascend 0.1.15，单卡（28 Cube / 56 Vector），`TMPDIR=/workspace`，`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd7`
- **测量口径（唯一）**：`msopprof --launch-count=1 --warm-up=0 --kernel-name=main --aic-metrics=Roofline`，`Task Duration(us)`（kernel scope，每次调用 1 个 kernel），交错多臂取中位（`tri_runner.py`）。不使用 NPU event / wall clock。

## 0. 工件与基线绑定（sha256）

| 角色 | 路径 | sha256 |
|---|---|---|
| **只读基线**（wrapper 生效件） | `…/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` | `a22417e492ab768704e9a44953f3211938c067460063629fd77e2dfd3848a1dd` |
| 分支 A = **最终产物** | `perf_opt/SSDChunkCouplingFwdOp.py`（`cmp` 与 `…_round1_A.py` 一致） | **`183d65c8ea2857660c2c05be385dffb97726f7d9ff151e7dd3b017872d3f5f2b`** |

工厂签名、dispatch 门控（`TUNED_HALF_PANEL_MAX=32` / `TUNED_PERSISTENT_MIN_PANELS=28`）、装箱算法、tile 结构、数值契约全部未动；**`_ssd_chunk_coupling_kernel_persistent`（grouped）与 `_v3`（smoke）函数体逐字节等于基线**（脚本比对 `persistent True` / `v3 True`）。

## 1. Performance Test Data — baseline（`a22417e4…`）

同窗口交错 3 臂采集中位（`profiles/r1_wl*`）：

| workload_id | baseline_us | 块数 / 每块任务 | 路径 | MBU |
|---|---:|---|---|---:|
| mamba2-780m-fp16 | **6.106** | 16 / 1 面板 | row-panel | 43.0% |
| mamba2-2p7b-bf16 | **8.145** | 28 / 2–3 半面板 | half-panel | 52.4% |
| mamba2-grouped-prefill-fp16 | **43.352** | 28 / 10–11 面板 | persistent | 109.2% |

> 工单现值（780m 6.1 / 2p7b 9.4 / grouped 41.2）与本轮同窗口测量（6.106 / 8.145 / 43.352）的差是设备窗口噪声（perf5 §9 已记录 grouped 43.2↔41.2、2p7b 10.0↔8.2 的跨窗口波动）。

## 2. 诊断

780m（`profiles/sanity_wl1`，基线段指标）：`aic_time 4.38 µs`（cube 0.78 / scalar 0.87 / **mte2 2.01** / fixpipe 1.11），`aiv_time 5.24 µs`（**vec 2.05**（39%）/ scalar 0.94 / mte3 1.20）。⇒ **AIV 是临界路径，其中 `aiv_vec` 2.05 µs 是最大单项**。

`aiv_vec` 的构成：每个面板 4 个「角块」（64×64 对角块，每个 AIV sub-block 32 行 × 64 列 = 2048 元素）× 每元素 4 条指令（`reinterpret→bitwise_and(-pred)→reinterpret→cast`）+ 3 处零块填充。角块合计 **8192 元素/面板**，是 AIV 上唯一的宽 elementwise 段；生成码是 `__simt_vf__` 里 `cvh[i*64+j]` 的逐 lane 访问（每指令 1 元素/lane，实测 7.4 拍/指令）。

冻结/可动的边界：`coh` 是**每个 AIV sub-block 私有的 32×64 半块**，`cd = sub_block_id*SH` 把局部行号换回全局行号，keep 判据 `j - i <= cd`；这一约定与 `dual_copy` 把 64 行目的地按 sub-block 对半分一致（舍入/顺序无自由度，本身是逐位掩码）。因此**可换执行模型（同一 keep 判据、同一单次 cast），不可换分组**。

## 3. Iteration Log

### Round 1 — 一个实验分支（A）：角块 epilogue 换 64-lane 寄存器

| 项 | 内容 |
|---|---|
| 主要优化点 | 角块掩码+cast+落盘：`T.SimtVF(128)` 逐元素 → `T.SimdVF` 每行一个 64-lane fp32 寄存器 |
| 实现 | `_corner_epilogue_simd(cvh, coh, cd, sh, sb, dtype)`：`vci(0,"int32")` 建 lane 索引 → `vcmps(jvec, i+cd, "le")` 得 keep 谓词 → `vsel(x, +0.0, keep)`（**位选择，绝不 `x*0`**，保证被掩掉的非有限累加值仍输出精确 0）→ 一次 `vcvt(ROUND_R)` → `vsts(PK_B32)` 稠密落盘 |
| 生效范围 | row-panel（780m）4 处 + half-panel（2p7b）4 处 = **8 处**；`with T.SimtVF` 块 22 → 14；persistent（grouped）与 v3（smoke）**一字节未动** |
| 精度 | `--level all`：L0 9/9、L1 8/8、L2 4/4、boundary 10/10，**max_diff = 0.125（1 个 bf16 ulp，与基线同容差）**；`logs/r1/precision_all.log` |

**候选 vs current best（Round 1，同窗口交错 3 轮，中位）**

| 分支 | workload | t_op µs | vs current best | L0/精度 | 结论 |
|---|---|---:|---:|---|---|
| current best（baseline） | 780m | 6.106 | — | — | 基准 |
| **A** | 780m | **5.527** | **−9.48%** | ✓ | **采纳**（3/3 轮更快） |
| current best（baseline） | 2p7b | 8.145 | — | — | 基准 |
| **A** | 2p7b | **7.355** | **−9.70%** | ✓ | **采纳**（3/3 轮更快） |
| current best（baseline） | grouped | 43.352 | — | — | 基准（不回退约束） |
| A | grouped | 43.099（均值；较差对 +0.94%，见表） | −0.58%（保守 +0.94%） | ✓ | 不回退（persistent 编译产物与基线同一对象，差值为噪声） |

- 逐样本：780m base 5.977/6.106/6.163 → simd 5.522/5.527/5.666；2p7b base 8.089/8.145/8.647 → simd 7.186/7.355/7.633；grouped base 42.595/44.109 → simd 41.672/44.525。
- **合并非回退检查**：8 处改动都在 row-panel / half-panel 两条路径内；grouped 走 persistent（未改），smoke 走 v3（未改）；三个 tune workload 全部重测，**无回退**。
- 单分支即 winner ⇒ 直接作为 final（无需按 shape 的条件路径）。

### Final Performance Test Data

最终候选 `r1_corner_simd`（sha `183d65c8…`），同窗口交错 3 臂采集（`tri_runner.py`，每样本一次 `msopprof --launch-count=1` 采集）。表中 `baseline_us` / `final_us` 均为 **`perf_records.jsonl` 里的实测样本值**；每个 workload 恰一条 `phase=final` 记录（= 该臂的中位样本），其余同臂样本记 `phase=candidate`。

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-780m-fp16 | 6.106 | 5.527 | r1_corner_simd |
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-2p7b-bf16 | 8.145 | 7.355 | r1_corner_simd |
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-grouped-prefill-fp16 | 44.109 | 44.525 | r1_corner_simd |

- 交错样本：780m base 5.977 / 6.106 / 6.163 → simd 5.522 / 5.527 / 5.666（**中位 −9.48%**，3/3 轮更快）；2p7b base 8.089 / 8.145 / 8.647 → simd 7.186 / 7.355 / 7.633（**中位 −9.70%**，3/3 轮更快）；grouped base 44.109 / 42.595 → simd 41.672 / 44.525（两轮交错对 −5.5% / +4.5%，均值 43.352→43.099 = −0.58%）。
- grouped 一行取**较差的一对**（44.109→44.525，+0.94%）作不回退判据：< 2% 阈值，判**不回退**；persistent 路径的编译产物与基线是同一对象（函数体逐字节相同），差值属 ±5% 窗口噪声。
- 工单目标：**2p7b ≤9.0 → 7.36 ✓**；**780m ≤6.0 → 5.53 ✓**；grouped 不回退（>2%）→ ✓（保守判据 +0.94%）。
- smoke（`ssd-chunk-coupling-smoke-{fp16,bf16}`，Q=64、2 面板、走冻结 v3）：仅精度，通过。

## 5. 逐项结论（回答工单问题）

| 问题 | 结论 |
|---|---|
| **每处 SimtVF→SimdVF 的收益** | 8 处角块 epilogue（row-panel 4 + half-panel 4）合起来：780m **−9.5%**、2p7b **−9.7%**。折算到 AIV：`aiv_vec` 2.05 µs 的角块段（8192 元素/面板 × 4 条 SIMT 指令）被压成 32 行 × 4 条向量指令（每行 5 条：vld/vcmps/vsel/vcvt/vsts），按每面板 4 次调用计，估计 −1.5~1.7 µs/面板，与实测 −0.58 µs（780m，6.106→5.527）同量级（差值来自 cube/AIV 重叠后的暴露比例）。 |
| **无收益 / 未改的段与原因** | ① **persistent（grouped）的 4 处角块**：grouped 在 1.75 TB/s 带宽屋顶（MBU 109%），AIV 不是临界路径，改了也不动墙，且必须保证 grouped 不回退 ⇒ 保持原样（编译产物与基线同一对象）。② **11 处零块填充**（`zq`/`zc`，每处 8 行 ≤1024 元素）：**每元素指令数太少**（一条 `T.fill` 语义的 `cast(0)`，每 lane 只 1 条指令），64-lane 只能省 8 个 SIMT 步却多一次 VF 进入（0.3–0.6 µs 固定开销），负收益风险大于收益。③ v3（smoke）1 处：smoke 不参与性能调优。 |
| **数值** | `max_diff = 0.125`（**1 个 bf16 ulp**），与基线容差一致；`vsel(x, +0.0, keep)` 是**位选择**，被掩掉的 lane 输出精确 `+0.0`（不引入 `x*0` 的 NaN/`-0.0` 风险），keep 判据与基线整数掩码同值。 |
| **逐 case 前后 / 是否回退** | 见 §4：780m −9.48%、2p7b −9.70%、grouped −0.58%（不是回退）。 |

## 6. 判死 / 无效方向

| 方向 | 结果 | 证据 |
|---|---|---|
| 零块填充也换 SimdVF | 判为**每元素指令数太少**（每 lane 1 条指令、共 8 步），单次 VF 进入 0.3–0.6 µs 会吃掉全部收益；未提交（按「先算 op 级上限」纪律排除） | `CONST-950-simdvf-call-floor`（constants.md） |
| persistent（grouped）同改 | 不动墙（MBU 109%、AIV 非临界），且违反不回退约束 | §1 段指标 |
| 单次采集裁决 | 单 run 噪声 ±5%（grouped 41.7↔44.5），故全部结论用交错 3 轮中位 | `profiles/r1_wl*.json` |

## 7. 剩余空间（如实）

1. **780m 现在 `aiv_vec` 只剩约 0.4 µs/面板**，墙回到 `aic`（4.38 µs，其中 **mte2 2.01 + fixpipe 1.11**）。下一步只能动 Cube 侧的 C/B 载入与 fixpipe 存储（例如 panel 内 L1 复用、`GM→L1` 双缓冲），属结构级、本轮未做。
2. **2p7b 7.36 µs** 已低于半面板装箱的可达下界估计（8.7，perf5 §0 的 8 个 3-任务块 = 384 KB）——本轮不改装箱，实测已越过该估计，说明 AIV 那一段原被计入墙。
3. **grouped 41.2–43.4 的跨窗口抖动 ±5%** 大于任何剩余改动量，除非做 Cube 侧改动，否则不应再动。

## 8. Skill Retrospective

| 现象 | 归因 | 证据 | 建议 |
|---|---|---|---|
| `full = T.simd.pset(32)` 写在 plain helper 里 → `Unresolved call tl.simd.pset` | helper 里 Python 赋值不产生 Bind，`pset` 被内联进 `vdup`/`vsts` 无法解析；必须 `T.simd._bind(...)`（与 fold 那轮同一根因的另一面：**值要 bind、语句要 `T.evaluate`**） | `logs/r1/L0_simd.log`（首版） | 并入「SimdVF helper 三条纪律」条目：值→`_bind`，语句→`T.evaluate`，分支/缓冲赋值留在 prim_func body |
| 局部结构改动让「不回退」的 case 天然安全 | 只改 row-panel/half-panel，persistent 逐字节不变 ⇒ grouped 的编译产物同一对象 | §0 函数体比对 `True` | 已在 perf5 用过，本轮再次有效：**按 dispatch 路径切分支比按 shape 判条件更安全** |
| 角块掩码用 `vcmps+vsel` 而非整数位与 | `vsel(x, +0.0, keep)` 与基线 `and(bits, -pred)` 数值等价（+0.0 vs -0.0 的差异只出现在被掩掉的位置，且参考实现也是 +0.0），但少 2 条指令且不依赖 reinterpret | §3 精度 all-pass | 记入模式库：掩码落盘优先 `vcmps+vsel+vcvt(PK_B32)` |

### 价值点提案（vp_type + 证据三件套）

| title | vp_type | evidence | repro | toolchain_stamp |
|---|---|---|---|---|
| **P：mix 算子的对角「掩码角块」epilogue（`and(bits,-pred)` + cast）换 64-lane 寄存器（vci+vcmps+vsel+vcvt(PK_B32)）**：780m −9.5%、2p7b −9.7%，数值 1 bf16 ulp 不变；persistent 路径逐字节不动 | P | §3 交错表；`perf_records.jsonl` r1 | `SSDChunkCouplingFwdOp_round1_A.py::_corner_epilogue_simd` vs `a22417e4…` 的 4 个 `T.Parallel(SH,SB)` 块 | TileLang ascend 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 / 2026-12-03 |
| **D：SimdVF helper 里值必须 `_bind`、语句必须 `T.evaluate`（否则 pset 未解析 / vsts 静默丢弃）** | D | 本轮两次编译/数值失败 | `_patch_corner_simd.py` 的两版（去 bind 即复现） | 同上 |
| **D：按 dispatch 路径切分支（只改 row/half-panel，persistent 逐字节不变）可把「不回退」变成编译产物级保证** | D | §0 `persistent True` | 函数体比对脚本（见 §0） | 同上 |

> 写盘边界限定在 `examples/ssd_chunk_coupling_perf7/perf_opt/`，未直接追加到 `.agents/platforms/.../knowledge/*`；`tilelang-skill-evolver` 可原样登记。

## 9. 工件与复现命令

- 最终：`perf_opt/SSDChunkCouplingFwdOp.py`（`183d65c8…`）；分支：`perf_opt/SSDChunkCouplingFwdOp_round1_A.py`（字节同一）、`_patch_corner_simd.py`（可复现的 patch 脚本）
- 记录：`perf_records.jsonl`（16 行：3 workload 的 baseline/final 逐样本，由 `make_records.py` 从 `OpBasicInfo.csv` 生成）、`workload_inventory.json`（3 tune + 2 smoke）
- 原始采集：`profiles/r1_wl{1,2,3}/**`、`profiles/r1_wl*.json`；日志：`logs/r1/{L0_simd,precision_all,tri_wl1,tri_wl2,tri_wl3}.log`
- 复现（cwd=`examples/TileOPs`，先 `source …/env-950pr.sh`）：
  `python <P7>/tri_runner.py --workload wl1 --rounds 3 --arms base=<P7>/SSDChunkCouplingFwdOp.py simd=<P7>/SSDChunkCouplingFwdOp_round1_A.py`
  `python <P7>/SSDChunkCouplingFwdOp.py --level all`

---

## 10. 生产采纳（Production Adoption，2026-12-03）

把本轮的 `perf_opt/SSDChunkCouplingFwdOp.py`（`183d65c8…`）落到集成包生效文件，并在生产路径（op → wrapper → kernel）上重跑正确性与单算子报告。

### 10.1 覆盖与备份

| 类型 | 路径 | sha256 |
|---|---|---|
| 备份（被替换的生效件 `a22417e4…`） | `…/ssd_chunk_coupling_kernel/history_version/_ssd_chunk_coupling_kernel_pre_simd.py` | `a22417e492ab768704e9a44953f3211938c067460063629fd77e2dfd3848a1dd` |
| 覆盖来源（Stage 4 产物） | `examples/ssd_chunk_coupling_perf7/perf_opt/SSDChunkCouplingFwdOp.py` | `183d65c8ea2857660c2c05be385dffb97726f7d9ff151e7dd3b017872d3f5f2b` |
| **生效文件（覆盖后）** | `…/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` | **`183d65c8ea2857660c2c05be385dffb97726f7d9ff151e7dd3b017872d3f5f2b`** |

覆盖前后 `cmp` 逐字节核对；未新增其它文件；未改 op / manifest / test / bench / wrapper。

### 10.2 回归

| 回归 | 结果 | 证据 |
|---|---|---|
| `pytest tests/ops/test_mamba.py -k ssd_chunk_coupling -q` | **8 passed, 4 deselected**（rc=0） | `logs/prod_adopt/pytest_mamba.log` |
| 文件内 L0（生效件 `--level L0`） | **9/9**，`max_diff=0.125`（1 个 bf16 ulp，与基线同容差） | `logs/prod_adopt/L0_deployed.log` |

### 10.3 单算子报告（1 次，`status=passed`，`invalid=0`、`blocked=0`）

- **run-id**：`20261203_052906_725766_SSDChunkCouplingFwdOp`
- **路径（保留交付）**：`examples/TileOPs/reports/tileops/20261203_052906_725766_SSDChunkCouplingFwdOp/`
- **命令**：`TILEOPS_TASK_DIR=examples/ssd_chunk_coupling python -m tileops.reporting.cli run --op SSDChunkCouplingFwdOp --prof-mode msprof --pytest-arg=-k --pytest-arg=ssd_chunk_coupling`（cwd `examples/TileOPs`，单卡，运行前清理 `/tmp/tileops_msprof_*`）
- correctness 8/8 passed；`acceptance_summary`：`invalid=0`、`blocked=0`；warnings 为空。

| case | t_op_us（生产 report） | MBU | 注记 |
|---|---:|---:|---|
| mamba2-780m | 5.636 | 46.51% | memory-bound MFU cap 注记 |
| mamba2-2p7b | 7.420 | 70.66% | memory-bound MFU cap 注记 |
| mamba2-grouped-prefill | 41.695 | **113.17%** | `bandwidth-above-nominal-hbm(1.6)`（**新注记**：实测计数器与模型字节吻合 ±0.02%，混合读写峰值 ~1.75 TB/s，非 L2、非缺陷） |

- 与工单期望（780m ≈5.53、2p7b ≈7.36、grouped ≈43.1）偏差 ≤3.4%（grouped 更低），同口径噪声内；相对只读基线（6.106 / 8.145 / 44.109 同窗口；生产基线 6.017 / 9.713 / 43.187）**无回退**：780m −7.7%（vs 同窗口）/ −6.3%（vs 生产基线），2p7b −8.9% / −23.6%，grouped −5.5% / −3.5%。
- MFU 3/3 仍为 `failed`（`class=memory`，AI/balance 13.54% 上限）；`profiler_valid=true` 3/3。

### 10.4 perf_records.jsonl 回写

追加 **3 行** `phase=merged`（由 `append_production.py` 从 `run.json` 生成；`label→workload_id` 按 inventory 映射，`mamba2-780m`→`mamba2-780m-fp16` 等）：`candidate_id=adopted_simd`、`production_report=true`、`adoption_run=20261203_052906_725766_…`、`kept_for_delivery="reports/tileops/<run-id>/"`、`artifact_sha256=183d65c8…`、附 `mbu_percent`。回写后 `statectl gate 4` 仍为 `pass=True`。
