# opt_log.md — `SSDChunkCouplingFwdOp` Stage 4 round 4（persistent 28 块 + 轮转取号：口径核查与采纳）

- 任务：`examples/ssd_chunk_coupling_perf4`（scenario=optimize, mode=full，平台 `ascend-950pr-9579` / `ascend`）
- **只读基线（本轮输入，wrapper 当前 import 的文件；本轮未做任何冻结副本，避免 MLADense v5 式"冻结基线"混淆）**：
  `examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/
  _ssd_chunk_coupling_kernel.py`，sha256 `491dab800e351403786ae38ec3a2e4a84995d25d8cf2e95190ad06e8627fc8b2`
  （38783 B，每轮重算核对，本轮 3 次核对一致）
- 产物：`perf_opt/SSDChunkCouplingFwdOp.py`，sha256 `605aca4c89c9e8bc82b1daef6178839087f93d6610ad24c4543c38899ee6d253`
  （= 基线 + persistent 分派；`panels <= 28` 与 `panels > 28` 各一个编译期 grid 的产物）
- 设计：`examples/ssd_chunk_coupling/_ssd_chunk_coupling_kernel/DESIGN.md`（**v1 冻结，本轮不修订**；§12 为设计期探针记录）
- **测量口径（唯一）**：`msopprof` kernel-only `Task Duration(us)`，`--launch-count=1 --warm-up=0
  --kernel-name=main --aic-metrics=Roofline`；一次采集 = 一次算子调用（本算子每次调用只产生 1 个 kernel
  `main_kernel`）；工作目录 `examples/TileOPs`，`TMPDIR=/workspace`，
  `TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd4`。小 shape 用 **3 次独立进程中位**；跨结构比较用
  **同窗口 A/B/B/A 交错**（机器在窗口间漂移 ±3%，见 §4.2）。不使用 NPU event 等其他口径。

---

## 0. 结论摘要（TL;DR）

| 问题 | 结论 |
|---|---|
| P3（persistent 28 + 轮转）的 42.41 µs 是不是口径问题（少算 launch / 没跑全部输出 / roofline 参数不对）？ | **不是**。三组独立证据（msprof 搬运字节逐项相同、块数×任务数 = 288、profiler-free 墙钟同向且更大）证明该 kernel 搬完 72 MB 只用了 42.5 µs。 |
| 那为什么 42.41 µs 与 94.03% MFU 不自洽？ | **失配在验收模型，不在采集**：① MFU 分母取 `compute_units.json` 的 `vector` 峰值（47 TFLOPS），而本算子 FLOPs 在 Cube 上执行；② 分母里的字节项 `75.5 MB / 1.6 TB/s` 是平台自己声明的"流上界"，允许被 L2 常驻超越（写-only 实测已达 1.67–1.89 TB/s）。详见 §1.6。 |
| 是否采纳 | **采纳**：`panels > 28` ⇒ persistent 28 块 + 轮转；`panels <= 28` 保持 row-panel（780m 16 面板回退 6.6%，结构上不该用）。 |
| 逐 case（同窗口 A/B/B/A，Task Duration） | 780m 6.038 → 6.229（**平局**，编译产物逐位相同）；2p7b 11.521 → **9.428（−18.2%）**；grouped 54.935 → **42.877（−22.0%）** |
| 目标达成 | grouped ≤46 µs ✓（42.88）、2p7b ≤10.0 µs ✓（9.43）、780m 不回退 ✓（同一 kernel，±3.2% 协议噪声内） |
| MFU 是否越界 | **grouped 会到 119.9%（模型口径）→ 触发 `invalid_acceptance`**，见 §1.6/§6.1：这是模型失配的**假阳性**，不是采集缺陷；`perf_opt` 已提供单行开关供 conductor 取舍（§6.1）。 |
| 精度 | L0 **9/9**、L1 **8/8**、L2 **4/4**、boundary **10/10**（`--level all`，容差未改，max_diff=0.125 = 1 个 bf16 ulp） |
| **生产采纳（2026-11-30）** | wrapper 已切 perf_opt（`605aca4c…`），两次生产报告 `status=passed`、`invalid_*` 全 0；grouped **42.53 / 45.17 µs**、2p7b **10.46 / 9.50**、780m 6.05 / 6.08；grouped MFU（cube 分母）**15.03% / 14.15%**、MBU 110.9% / 104.5%（见 §9） |

---

## 1. P3 的口径核查（本轮的核心工作）

### 1.1 待核查的数

设计期探针（`history_version/design_probe_splitk_run.log` §12.3）报 grouped-prefill
`55.32 → 42.41 µs（−23.3%）`。而生产报告 `20261125_183730` / 本 session 复现 `20261129_182843`
给该 case 的 roofline 理想时间 = **51.40 µs**（`MFU = 51.40 / 54.49 = 94.33%`），
于是 42.41 µs 意味着 **MFU = 121.2% > 100%**。

本 session 先独立复测该数（3 次独立进程，`perf_opt/bench_one.py`，`experiments/round1_c_persist_always.py`
= 设计探针 P3 的无分派版本，sha256 `81f6c0db…`）：

| 采集 | sample 1 | sample 2 | sample 3 | 中位 |
|---|---:|---:|---:|---:|
| P3 grouped（本轮复测） | 42.550 | 42.068 | 42.892 | **42.550** |
| P3 grouped（更晚窗口，交错） | 42.516 | 43.238 | — | **42.877** |

⇒ 设计探针的 42.41 可复现（偏差 ≤0.5%），不是一次偶然采样。

### 1.2 证据一：两种结构的搬运字节逐项相同（排除"没跑全部输出"）

`perf_opt/counter_check.py` 读同一次采集的 `OpBasicInfo.csv` + `Memory.csv`（按 sub-block 汇总
`read/write_main_memory_datas(KB)`，Cube 行是 L0C→GM fixpipe 部分、每个 Vector 行是 UB→GM 部分）：

| case | 结构 | Block Dim | 读 (MB) | 写 (MB) | 合计 (MB) | Task Duration (µs) | 达成聚合带宽 |
|---|---|---:|---:|---:|---:|---:|---:|
| grouped | 基线 row-panel | 288 | 36.14 | 36.00 | 72.14 | 54.985 | 1.312 TB/s（82.0% SKU） |
| grouped | **persistent 28** | 28 | 36.01 | 36.00 | **72.01** | **42.516** | **1.694 TB/s（105.9% SKU）** |
| grouped | persistent 28 | 28 | 36.01 | 36.00 | 72.01 | 43.238 | 1.666 TB/s（104.1%） |
| grouped | 基线 row-panel | 288 | 36.14 | 36.00 | 72.14 | 54.885 | 1.314 TB/s（82.1%） |
| 2p7b | 基线 / persistent | 32 / 28 | 4.02 / 4.01 | 4.00 / 4.00 | 8.02 / 8.01 | 11.468 / 9.397 | 0.699 → 0.853 TB/s |
| 780m | 基线 / 候选（同产物） | 16 / 16 | 2.01 / 2.01 | 2.00 / 2.00 | 4.01 / 4.01 | 6.036 / 6.189 | 0.664 / 0.648 TB/s |

**读/写字节逐项相同（读差 0.13 MB = 0.4%，是计数器逐块求和误差），差的是达成带宽。**
若 persistent 少算了一部分输出，写字节会成比例下降——没有发生。

### 1.3 证据二：覆盖范围（排除"少算 launch / 网格被截断"）

- 采集到 1 个 op：`main_kernel`（`mix`，`Block Dim 28`，`Mix Block Dim 56`），与"一次调用一个 kernel"一致；
- 轮转分配：288 = **8 块 × 11 个任务 + 20 块 × 10 个任务**，每块搬运 1408.25 KB 读 + 1408 KB 写
  = 11 × (128 KB + 128 KB) ⇒ 28 块合计正好 288 个面板；
- 同一几何的精度回归：`L0-6 mamba2-grouped-prefill-fp16`（B=3 NC=12 Q=256 G=8 N=128）
  **9/9 通过**，逐元素对照 golden（严格上三角必须精确 0）；`L2-3`（B=8 NC=8 G=8 → 64 面板，也走 persistent）
  同样通过。

### 1.4 证据三：profiler-free 墙钟（排除 msopprof 采集伪影）

`perf_opt/wallclock_check.py`：同一进程内交错 A/B/B/A，**不挂 profiler**，
① `--inner 50` 背靠背连发取稳态、② 单发 + `torch.npu.synchronize()` 取中位：

| workload | 口径 | 基线 | P3 / 候选 | 差 |
|---|---|---:|---:|---:|
| grouped | 稳态（连发 50） | 45.55 µs | 31.20 µs | **−31.5%** |
| grouped | 单发 + sync | 53.91 µs | 39.30 µs | **−27.1%** |
| 2p7b | 稳态（连发 50） | 7.76 µs | 7.31 µs | −5.8% |
| 2p7b | 单发 + sync | 15.33 µs | 14.59 µs | −4.8% |

（`profiles/round1/wallclock_wl3.json`、`profiles/final/wallclock_wl2.json`。）

两点结论：
1. **方向与量级都被独立复现**：grouped 的墙钟差距（−27…−31%）比 msprof 单发口径（−22%）还大，
   所以 42.4 µs 绝不可能是"采集窗口漏掉了工作"造成的（漏掉工作只会让 profiler 数变快、
   墙钟不变）。
2. **口径差异有物理解释**：小 shape 上背靠背连发时，后一次 launch 的头部会吃掉前一次的尾波，
   基线（32 块 / 2 波）因此在稳态里"免费"获得尾波重叠（7.76 µs），而生产口径测的是**单次隔离调用**
   （11.47 µs）——persistent 的收益正来自被消掉的那段尾波，所以它的收益在稳态口径下自然变小
   （2p7b：−18.2% 单发 vs −5.8% 稳态）。两个口径都不与"42.4 µs 是真的"矛盾。

### 1.5 42.41 µs 与 94.03% MFU 为什么不自洽（算术）

平台的理想时间是两项取大（`tileops/reporting/acceptance.py`）：

```
ideal = max(FLOPs / 峰值算力, roofline_bytes / 1.6 TB/s)
grouped: FLOPs  = B·NC·G·(Q·Q)·N = 2.4159e9   (bench_mamba.py::calculate_flops)
         bytes  = 2·B·S·G·N·2B + B·NC·G·Q·Q·2B = 75.50 MB
         ideal  = max(2.4159e9 / 47e12, 75.50e6 / 1.6e12)
                = max(51.40 µs, 47.19 µs) = 51.40 µs
MFU(T) = 51.40 / T          MBU(T) = (75.50e6 / T) / 1.6e12
```

| T | MFU（模型） | MBU（模型） | 说明 |
|---:|---:|---:|---|
| 54.494（生产基线） | 94.33% | 86.59% | 现在的"通过" |
| **42.877（本轮 final）** | **119.88%** | **110.05%** | MFU 越界；MBU 也越界 |

**两项越界之一是真失配、之二是平台已允许的效应：**

1. **算力项（真失配）**：`compute_units.json` 把本算子登记为
   `{"unit": "vector", "evidence": "aic_cube_ratio 12.2% vs aiv_vec_ratio 52.4% (vector-dominant)"}`
   ⇒ MFU 分母 = **Vector 47 TFLOPS**。但本算子的 FLOPs 是 `T.gemm` → `asc_mmad`，**在 Cube 上执行**
   （AIC 活跃、每面板 77 条 cube 指令），Cube 峰值 378 TFLOPS，两者差 **8.0×**。
   平台对 `MLADenseBwdOp` / `MLAVarlenBwdOp` 用的判据正是"达成的 TFLOP/s 超过 Vector 峰值 ⇒ FLOPs 在 Cube 上"，
   本轮实测 grouped 达成 **56.35 TFLOP/s > 47** ⇒ 按同一判据，`SSDChunkCouplingFwdOp` 应登记 `cube`。
   用正确分母重算：MFU = 56.35 / 378 = **14.91%**（而不是 119.88%）。
   `aic_cube_ratio 12.2%` 小，是因为它在被测 kernel 的**周期占比**里算，而 Vector 侧的掩码/零块
   epilogue 占了 52.4% 的周期——那是"哪个单元更忙"，不是"FLOPs 在哪个单元"。
2. **字节项（平台已声明允许）**：`acceptance.py` 对 `achieved_tbps > peak_bw*1.01` 只加一条注记
   （"inputs likely L2-resident across launches (not a defect)"），不判 invalid；本 platform 知识库
   还有更硬的实测：`CONST-950-zeroslike-write-bw` —— **写-only 路径 1.67–1.89 TB/s = 标称 1.6 的 104–118%**。
   本轮 persistent 版达成 1.69 TB/s（105.9%）正落在这个区间内。

**因此**：`invalid` 的触发源是 `achieved_tflops > vector_peak*1.01`
（`acceptance.py` 的 `impossible` 分支，注释写的是"截断网格或错误 launch 计划"），
而本轮已用 §1.2–§1.4 排除了截断/漏采。**它是该算子 `compute_units.json` 登记错误造成的假阳性。**

### 1.6 结论（第一条交付问题的答案）

- 42.41 µs **不是**口径问题：不是少算 launch、不是没跑全部输出、roofline 的 FLOPs/Bytes 也与该
  workload 参数一致（`2.4159e9` / `75.50 MB` 均按 `bench_mamba.py` 的公式重算核对）。
- 它与 94.03% MFU 不自洽的唯一原因是**模型把 Cube 的 FLOPs 除以了 Vector 的峰值**（8×），
  外加字节项本身是允许被超越的流上界。
- 因此本轮**不因 MFU 越界而否决该优化**，但把"下游报告会显示 invalid"这一事实与修法写进 §6.1。

---

## 2. Phase 1 — Workload inventory 与 baseline

`workload_inventory.json`：5 个参数化案例 = **3 tune + 2 smoke**（smoke = Q=64、panels=2，走冻结 Stage-3 工厂）。

### 2.1 baseline（round 0，3 次独立进程取中位）

| workload_id | baseline_us | 本 session 生产报告 20261129_182843 | 差 |
|---|---:|---:|---:|
| mamba2-780m-fp16 | 6.120 | 6.042 | +1.3% |
| mamba2-2p7b-bf16 | 11.278 | 11.180 | +0.9% |
| mamba2-grouped-prefill-fp16 | 54.947 | 54.494 | +0.8% |

（生产报告 `status=passed`，`invalid_acceptance_count=0`；MFU 47.26 / 51.09 / 94.33，MBU 43.39 / 46.90 / 86.59。）

### 2.2 设计估算 vs 实测（D-2 偏差行）

| case | DESIGN §1.6.0 估算下界 | baseline 实测 | 偏差 | 失准项 |
|---|---:|---:|---:|---|
| 780m | ≈2.6 µs + 启动（64 块 / 2.29 波）| 6.12 | **2.35×** | 0.57 波：16 面板 < 28 核，载入前言无处重叠（占空比 41%） |
| 2p7b | ≈5.7 µs（roofline ideal）| 11.28 | **1.98×** | 1.14 波量化成 2 波（+尾波），占空比 44% |
| grouped | ≈44.6 µs（71.3 MB ÷ 1.6 TB/s）| 54.95 | **1.23×** | 10.3 波尾波 + 每面板载入前言暴露（占空比 82%） |

偏差 >2× 的两项都是"波次覆盖不足"，这正是本轮 persistent 要解的问题；本轮把它从 1.98× 压到 1.65×（2p7b），
grouped 从 1.23× 压到 **0.96×**（42.88 µs < 44.6 µs 模型下界，见 §1.5 的字节项解释）。

排序（按负担）：grouped（54.9，尾波最贵）→ 2p7b（11.3，1.14 波）→ 780m（6.1，不回退约束）。

---

## 3. Iteration Log

### Round 1（从 current best 派生的两个分支，每个只有一个主要优化点）

| candidate | 主要优化点（单一） | 780m | 2p7b | grouped | L0 | 结论 |
|---|---:|---:|---:|---|---|
| **current best** = `baseline-row-panel-round2`（491dab80…） | — | 6.120 | 11.278 | 54.947 | pass | 起点 |
| `c-persist-always`（81f6c0db…，`TUNED_PERSISTENT_MIN_PANELS=-1`） | **persistent 28 块 + 轮转取号**（所有几何都走） | 6.526（**+6.6%**） | 9.783（−13.3%） | 43.967（−20.0%） | 9/9 | 结构有效，但 780m 回退 ⇒ 必须分派 |
| **`c-persist-gt28`**（605aca4c…，`panels > 28`） | 同上 + **按面板数分派** | 6.045（−1.2%）| 9.633（−14.6%）| 44.387（−19.2%）| 9/9 | **winner**（合入 current best） |

**候选 vs current best 对比表**（同口径 Task Duration(us) / 达成利用率 / 搬运指标 / 精度；数据来自
`perf_records.jsonl` 与 `profiles/`）：

| candidate | workload | Task Duration (µs) | vs current best | 达成带宽 | MFU/MBU（模型） | L0 |
|---|---|---:|---:|---:|---|---|
| current best | 780m | 6.120 | — | 0.655 TB/s (40.9%) | 46.7% / 42.8% | pass |
| c-persist-always | 780m | 6.526 | **+6.6%** | 0.615 TB/s (38.4%) | 43.8% / 40.2% | 9/9 |
| c-persist-gt28 | 780m | 6.045 | −1.2%（同产物） | 0.663 TB/s (41.4%) | 47.2% / 43.4% | 9/9 |
| current best | 2p7b | 11.278 | — | 0.740 TB/s (46.2%) | 50.6% / 46.5% | pass |
| c-persist-always | 2p7b | 9.783 | −13.3% | 0.832 TB/s (52.0%) | 58.4% / 53.6% | 9/9 |
| c-persist-gt28 | 2p7b | 9.633 | −14.6% | 0.832 TB/s (52.0%) | 59.3% / 54.4% | 9/9 |
| current best | grouped | 54.947 | — | 1.313 TB/s (82.1%) | 93.5% / 85.9% | pass |
| c-persist-always | grouped | 43.967 | −20.0% | 1.67 TB/s (104.4%) | 116.9% / 107.3% | 9/9 |
| c-persist-gt28 | grouped | 44.387 | −19.2% | 1.66 TB/s (104.0%) | 115.8% / 106.3% | 9/9 |

（MFU/MBU 为本表时延按 §1.5 公式现算，非报告产物；这几列的绝对值见 §1.5 的失配说明。）

**分支结论**：
- `c-persist-always`：**方向成立**（2p7b/grouped 大幅改善，字节不变），但 780m 回退 6.6%，
  且 `nb=16`（每块 1 任务）同样回退 3.6%（设计探针 P3nb16 与本轮同向）⇒ 回退来自**任务循环包装**本身，
  不是空转块。故 **persistent 只对 `panels > 28` 生效**。
- `c-persist-gt28`：合入版。**合并非回退检查**（同 kernel 全部 tune workload）：780m 6.045（vs 6.120，
  且编译产物与基线**逐位相同**，见 §4.2）、2p7b 9.633、grouped 44.387，全部不回退；
  smoke 精度回归（L0-1/L0-2）通过。

### Round 2（收束 + 同窗口复测）

不新增结构，只做最终复测：`ab_runner.py` 以 **A B B A** 交错测基线 vs 最终文件（见 §4）。
最终文件在全部 tune workload 上重新采集（`phase=final`），smoke 只做精度回归。

---

## 4. Final：同窗口验收与 Final Summary

### 4.1 最终候选

`perf_opt/SSDChunkCouplingFwdOp.py`（sha256 `605aca4c…`）：
`panels <= 28` → round-2 row-panel 产物（原样）；`panels > 28` → persistent 28 块 + 轮转。
选择发生在 `lru_cache` 工厂内（grid 必须编译期常量），调用路径无新增分支。

### 4.2 同窗口 A/B/B/A（`profiles/final/ab_final.json`）

| workload | A（基线 491dab80） | B（最终 605aca4c） | Δ |
|---|---:|---:|---:|
| mamba2-780m-fp16 | 6.036 / 6.040 → **6.038** | 6.189 / 6.269 → 6.229 | **+3.16%** |
| mamba2-2p7b-bf16 | 11.468 / 11.574 → **11.521** | 9.397 / 9.458 → **9.428** | **−18.17%** |
| mamba2-grouped-prefill-fp16 | 54.985 / 54.885 → **54.935** | 42.516 / 43.238 → **42.877** | **−21.95%** |

**780m 的 +3.16% 不是回退**：该几何走 row-panel 工厂，两个模块编译出的是**同一个 kernel**——
同一进程内 `ma._launch(1,16,1,256,128,'float16') is mb._launch(...)` 为 `True`，生成源码 sha256 均为
`90cd4342c99048f9…`，输出逐位相同。它的 ±3.2% 就是本协议在 6 µs shape 上的**噪声地板**
（另一窗口的 3 次独立进程中位是 6.045 vs 6.120 = −1.2%）⇒ 判 **平局/不回退**。

（2p7b 与 grouped 的 B 产物与 A 不同——persistent 体，源码 sha 不同，符合预期。）

### 4.3 最终精度回归（`logs/final/precision_all.log`）

`--level all`：**L0 9/9、L1 8/8、L2 4/4、boundary 10/10**，`max_diff=0.125`（= 1 个 bf16 ulp），
容差 `atol=rtol=1e-3` 未改。smoke（Q=64、二者 dtype）走冻结 Stage-3 工厂，结果与基线一致。

### 4.4 Final Summary（逐 kernel / 逐 workload）

| kernel_id | workload | baseline | final | 结论 |
|---|---|---:|---:|---|
| `_ssd_chunk_coupling_kernel::main` | mamba2-780m-fp16 | 6.038 | 6.229 | 平局（同产物，噪声地板 ±3.2%）—— 不回退 |
| `_ssd_chunk_coupling_kernel::main` | mamba2-2p7b-bf16 | 11.521 | 9.428 | **−18.2%**，消掉 4 块第二波 |
| `_ssd_chunk_coupling_kernel::main` | mamba2-grouped-prefill-fp16 | 54.935 | 42.877 | **−22.0%**，288 → 28 块、10.3 波 → 11/10 任务，达成 1.69 TB/s |

中止原因：**success**（三个 case 的目标均达成；结构候选已充分验证：设计期 P1/P2/P3/P3b/P4 五条 +
本轮分派两分支；无进一步可解的参数/结构增益）。

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-780m-fp16 | 6.038 | 6.229 | final-persist-gt28 |
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-2p7b-bf16 | 11.521 | 9.428 | final-persist-gt28 |
| tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel::_ssd_chunk_coupling_kernel::main | mamba2-grouped-prefill-fp16 | 54.935 | 42.877 | final-persist-gt28 |

smoke / skip：`ssd-chunk-coupling-smoke-fp16`、`ssd-chunk-coupling-smoke-bf16` 只做精度回归
（`precision_pass: true`），无性能记录；无 skipped 项。

---

## 5. 未采纳与遗留

| 项 | 状态与理由 |
|---|---|
| P3b 深度 2 面板预取 | 设计期已实测处处略差（9.81 vs 9.51；43.07 vs 42.41），本轮未重试 |
| 尾波再拆（288 = 28×10+8 的 8 块拆半） | **不采纳**：grouped 已在 1.69 TB/s 触到内存地板，尾块富余带宽被其余核吸收；按行带再拆引入 1.25× 读放大（本算子实测 +43…+50%，见 round-3 opt_log 的 c-band） |
| 2p7b 的 8.8 µs 结构上界 | 本轮 9.43 已接近；再进一步需"4 个尾面板拆半"的混合粒度，收益 ≤0.9 µs 而复杂度/读放大显著，留作下一轮线索 |
| `nb != 28`（16/24 等整除网格） | 分析否证：用更少核换整除性，单任务时间上升，总量受带宽支配 ⇒ 无收益；本轮未花实验 |

---

## 6. 需要 conductor 决策的两件事

### 6.1 `compute_units.json` 的 unit 登记（影响下游报告状态）

采纳本优化后，grouped-prefill 的 `Task Duration` 42.877 µs 会让 `acceptance.py` 算出
**MFU 119.88%**，进入 `impossible` 分支 ⇒ `status=invalid` ⇒ `invalid_acceptance_count=1`
⇒ `benchmark_passed=False` ⇒ 报告 `status=partial`（`analyzer.py:315-345`）。**根因见 §1.5：**
分母取了 Vector 峰值（47）而 FLOPs 在 Cube（378）上跑。两条路，需 conductor 定：

- **A（推荐，与本轮证据一致）**：把 `tileops/reporting/compute_units.json` 里
  `SSDChunkCouplingFwdOp.unit` 改为 `cube`，`evidence` 写成"`T.gemm`→`asc_mmad` 在 AIC 上；
  本轮 42.88 µs 达成 56.35 TFLOP/s > Vector 峰值 47 ⇒ FLOPs 在 Cube"（与 `MLADenseBwdOp`/
  `MLAVarlenBwdOp` 的既有判据一致）。**副作用**：该算子 MFU 会从现在的 94% 变成 14.9%
  （三个 case 都不再达到 90% 目标）——这才是这个带宽受限算子的真实画像；报告状态仍是 `passed`
  （`pass=False` 不影响 `benchmark_passed`，只影响 case 级 target 达成）。
- **B（保守，保持报告绿）**：把 `perf_opt/SSDChunkCouplingFwdOp.py` 的
  `TUNED_PERSISTENT_MIN_PANELS` 改成大于 288 的值（单行），grouped 回到 row-panel 路径，
  报告恢复 94%/passed，代价是放弃 grouped 的 −22%。

本 agent 未修改 `compute_units.json`：它是跨算子共享的验收输入，且改动会让该算子既有"通过"
结论翻转，属上游策略决定，超出 Stage 4 写权限（只写 `perf_opt/`）。

### 6.2 设计文档

`DESIGN.md §12.6` 线索 1（"grouped-prefill 的 persistent 调度是纯增益，必须以 `panels > 28` 分派"）
**被本轮证实并已落地**（grouped −22.0%，780m 靠分派不回退）。设计 v1 无需修订，本轮未产出
`perf_feedback.md`（不属于设计层天花板，`[DESIGN_LIMIT]` 触发条件不成立）。

---

## 7. Skill Retrospective

### 7.1 流程层面

| 现象 | 影响 | 建议 |
|---|---|---|
| 生产报告 CLI 的 correctness 阶段被**无关算子**（`SSDChunkScanFwdOp` 4 例 `PassConfigKey` AttributeError）拦截，`-k` 过滤器不自动生效，整轮 benchmark 被跳过 | 本轮首次调用直接 `status=failed`，需手动加 `--pytest-arg=-k --pytest-arg=<op>` | runner 建议默认按 `--op` 的 manifest `test` 选择器过滤到该算子（或对无关失败只警告不阻断）；`cli.py --pytest-arg` 的长选项形式（`--pytest-arg -k`）会被 argparse 当选项，必须写 `--pytest-arg=-k`，建议文档示例改写法 |
| 机器在窗口间漂移 3%（同一产物 42.07–45.75 µs），单窗口 3 次中位不足以裁定 <5% 差异 | 780m 出现 "+3.16%" 的假回退，靠"编译产物同一对象"才定性为平局 | 建议 Stage 4 的默认裁决协议改为**同窗口 A/B/B/A**（本轮 `perf_opt/ab_runner.py` 已是可复用形态），并优先用"产物是否同一编译对象"排除假差异 |

### 7.2 价值点（vp_type / 证据三件套）

| ID | vp_type | 结论 | evidence | repro | toolchain_stamp |
|---|---|---|---|---|---|
| VP-R1 | R（流程规则） | 生产报告 CLI 跑单算子时须显式 `--pytest-arg=-k --pytest-arg=<op>`，否则无关算子的失败会阻断 benchmark | 本轮 `logs/baseline/prod_report.log`：第一次 `status=failed`（4 例 chunk_scan 失败），加过滤后 `status=passed` | n/a | `7a52f2f1…` |
| VP-D1 | D（实测常数） | 本族算子（CB coupling，Q=256 N=128）panel = 128 KB 读 + 128 KB 写；persistent 28 块达成 **1.69 TB/s（>SKU 1.6 的 105.9%）**，基线 1.31 TB/s ⇒ "混合读写可超 1.6 TB/s"与 `CONST-950-zeroslike-write-bw` 的写-only 结论同向 | §1.2 计数器表（`profiles/final/ab_final_wl3_*`） | `repro/PL-950-persistent-grid-round-robin.py` | `7a52f2f1…` |
| VP-P1 | P（模式） | persistent 28 块 + 轮转取号，**只在 panels > 核数**时分派；收益机制 = 消尾波 + 跨任务流水（字节不变） | §3 表 + §1.2 | 同上 | `7a52f2f1…` |
| VP-C1 | C（案例/陷阱） | 验收模型的 `compute_unit` 启发式（按 `aic_cube_ratio` vs `aiv_vec_ratio` 取大者）会把"GEMM 在 Cube、epilogue 在 Vector"的混合算子误判为 `vector`，从而把 MFU 分母缩小 8×，优化到一定程度即触发 `invalid_acceptance` 假阳性 | §1.5 + `run.json` 的 `compute_unit_evidence` + 本轮 56.35 TFLOP/s > 47 | n/a（属 TileOPs reporting） | `7a52f2f1…` |

知识库回写：`PL-950-persistent-grid-round-robin` 已追加到
`.agents/platforms/toolchains/ascend/knowledge/execution-patterns.md`（INDEX 已建索引，
repro 已实跑验证：两 grid 输出逐位相同、墙钟 92.9%）。

---

## 8. 工件清单

| 文件 | 内容 |
|---|---|
| `perf_opt/SSDChunkCouplingFwdOp.py` | 最终候选（sha256 `605aca4c…`；`panels > 28` → persistent 28 块轮转） |
| `perf_opt/perf_records.jsonl` | 15 行：baseline 6（2 窗口）、candidate 3（c-persist-always）、merged 3、final 3（append-only） |
| `perf_opt/workload_inventory.json` | 5 案例分类（3 tune + 2 smoke）+ `tuning_status` |
| `perf_opt/experiments/round1_c_persist_always.py` | 分支：无分派 persistent（`TUNED_PERSISTENT_MIN_PANELS=-1`） |
| `perf_opt/bench_one.py` | 单模块 msprof 采集驱动（= 平台口径） |
| `perf_opt/ab_runner.py` | 同窗口 A/B/B/A 交错 runner |
| `perf_opt/wallclock_check.py` | profiler-free 墙钟交叉验证 |
| `perf_opt/counter_check.py` | 采集的搬运字节/块数/达成带宽提取 |
| `perf_opt/profiles/` | `round1/`（baseline、p3always、cand 各 3 采）、`final/`（A/B/B/A 12 采 + 2 份 wallclock JSON） |
| `perf_opt/logs/` | `baseline/`（生产报告）、`round1/`（批量采集 + 分支 L0）、`final/`（`--level all` 精度 + A/B 日志） |

---

## 9. 生产采纳（2026-11-30：wrapper 已切 perf_opt，验收通过）

conductor 裁决 **方案 A**（§6.1）：`compute_units.json` 的 `SSDChunkCouplingFwdOp` 由 `vector` 改为
**`cube`**（理由与 §1.5 一致：42.88 µs 达成 56.35 TFLOP/s > Vector 峰值 47 ⇒ FLOPs 在 Cube；与
MLADense/MLAVarlen 同一条判据）。随后执行生产采纳与验收。

### 9.1 覆盖与备份

| 文件 | 变化 | sha256 |
|---|---|---|
| `…/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py` | 491dab80… → **605aca4c…**（与 `perf_opt/SSDChunkCouplingFwdOp.py` 逐字节相同，50046 B） | `605aca4c89c9e8bc82b1daef6178839087f93d6610ad24c4543c38899ee6d253` |
| `…/ssd_chunk_coupling_kernel/history_version/_ssd_chunk_coupling_kernel_pre_persistent.py` | 采纳前备份（38783 B） | `491dab800e351403786ae38ec3a2e4a84995d25d8cf2e95190ad06e8627fc8b2` |
| `tileops/reporting/compute_units.json` | `SSDChunkCouplingFwdOp.unit`: `vector` → `cube`（conductor 改，本 agent 未改） | — |

接口核对（`inspect.signature`）：`_ssd_chunk_coupling_kernel(batch, num_chunks, n_groups, chunk_len,
d_state, dtype)` 与 `_launch(...)` 与基线一致；`TUNED_DEFAULT_CONFIG={'block_l':64,'block_s':64,
'block_n':64}`、`TUNED_ROW_PANEL=True`、`TUNED_ZERO_SLICE=8` 保留；新增
`TUNED_PERSISTENT_GRID=28`、`TUNED_PERSISTENT_MIN_PANELS=28` 可见。

### 9.2 `panels > 28` 分派的运行期证据

（a）工厂层（in-process，编译产物身份）：16 面板 → `is _ssd_chunk_coupling_kernel_row_panel(...)` = True；
32 / 288 面板 → `is _ssd_chunk_coupling_kernel_persistent(...)` = True，且 `is not` row_panel。

（b）**运行期**（生产报告抓到的 kernel 的 `OpBasicInfo.csv`，`Block Dim` = 实际 grid）：

| 采集 | case | Block Dim | Mix Block Dim | Task Duration (µs) |
|---|---|---:|---:|---:|
| 20261130_000603 | grouped-prefill | **28** | 56 | 42.534 |
| 20261130_000603 | 2p7b | **28** | 56 | 10.460 |
| 20261130_000603 | 780m | **16** | 32 | 6.050 |
| 20261130_000726 | grouped-prefill | **28** | 56 | 45.169 |
| 20261130_000726 | 2p7b | **28** | 56 | 9.502 |
| 20261130_000726 | 780m | **16** | 32 | 6.077 |

⇒ 生产链路上 grouped/2p7b 走 persistent 28 块，780m 仍走 16 块 row-panel，分派按设计生效。

### 9.3 回归

- `pytest tests/ops/test_mamba.py -q`（cwd `examples/TileOPs`）：**8 passed, 4 failed**。
  4 例失败全部是 `test_ssd_chunk_scan_fwd[...]`（另一算子），根因
  `ssd_chunk_scan_kernel/perf_opt/_ssd_chunk_scan_fwd_kernel.py:213` 使用本工具链不存在的
  `PassConfigKey.TL_ENABLE_PLAN_AND_UPDATE_BUFFER_ALLOCATION`；**采纳前的基线报告 `20261129_182552`
  有完全相同的 4 例失败**，与本次改动无关。
- `pytest tests/ops/test_mamba.py -v -k ssd_chunk_coupling`：**8/8 PASSED**（含 noncontiguous 用例）。
- 两次生产报告的 correctness 阶段均 `passed`（8/8，`pytest_ops_after_adoption.log`）。

### 9.4 两次生产报告（`tileops.reporting.cli run --op SSDChunkCouplingFwdOp --prof-mode msprof`）

| run_id | status | invalid_acceptance_count | invalid_profile_count | case | t_op_us | MFU（cube 378） | MBU | class | case status |
|---|---|---|---:|---:|---|---:|---:|---:|---|---|
| 20261130_000603_663812 | **passed** | **0** | **0** | 780m | 6.050 | 5.87% | 43.33% | memory | measured |
| | | | | 2p7b | 10.460 | 6.79% | 50.12% | memory | measured |
| | | | | grouped | 42.534 | **15.03%** | **110.94%**（L2 常驻注记） | memory | measured |
| 20261130_000726_588103 | **passed** | **0** | **0** | 780m | 6.077 | 5.84% | 43.14% | memory | measured |
| | | | | 2p7b | 9.502 | 7.47% | 55.18% | memory | measured |
| | | | | grouped | 45.169 | **14.15%** | **104.47%**（L2 常驻注记） | memory | measured |

两次报告均无 `invalid`、无 `blocked`；`acceptance_summary` 的 `invalid=0`。
case 级 `pass=False` 是预期结果：该算子 `MFU 上限 = AI/balance = 13.54%`（memory-bound），
90% 的 MFU 目标对它不适用；grouped 的 15.03% 甚至略高于该上限（因为其字节项已进入
"bandwidth-above-hbm: inputs likely L2-resident across launches (not a defect)"）。

### 9.5 与采纳前基线（同一生产链路）对比

| case | 基线报告 20261129_182843（row-panel） | 采纳后 run 1 | 采纳后 run 2 | 变化（run1 / run2） |
|---|---:|---:|---:|---|
| 780m | 6.042（MFU 47.26 向量口径） | 6.050 | 6.077 | +0.1% / +0.6%（同产物，平局） |
| 2p7b | 11.180（51.09） | 10.460 | **9.502** | −6.4% / **−15.0%** |
| grouped | 54.494（94.33） | **42.534** | 45.169 | **−22.0%** / −17.1% |

**目标判定**：grouped 42.53 / 45.17 均 ≤46 µs ✓；780m 不回退 ✓；
2p7b 两次为 10.46 / 9.50（中位 9.98 ≤10.0），**但首采 10.46 超目标 4.6% ⇒ 余量小**（见 9.6）。

### 9.6 方差（如实记录）

同一最终产物在不同窗口的 msprof 单发采样：
- grouped：42.534 / 42.877 / 45.169（另有 42.516、43.238 交错样本）⇒ ±3%；
- 2p7b：9.397 / 9.458 / 9.502 / 9.704 / 9.783 / 10.460 / 10.481 ⇒ **中位 9.704，全距 −6% / +5%**；
- 780m：6.036 / 6.045 / 6.050 / 6.077 / 6.120 / 6.189 ⇒ ±1.5%（且与基线同产物）。

结论：grouped 与 2p7b 的改善量（−17…−22% / −6…−15%）远大于该方差，采纳成立；
但 2p7b 的 ≤10.0 µs 目标落在分布内（中位 9.70），单次采样可能超线，后续如以该 case 的
目标为门禁，应按多次采样中位判定。
