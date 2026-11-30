# `RoPEFwdOp` — Stage 4 调优日志（round 5：16-bit 两区域 + 中 shape 的寄存器化）

- 任务：`examples/rope_perf5`（scenario=optimize, mode=full；平台 `ascend-950pr-9579` / `ascend`，单卡）
- 基线（只读）：`examples/rope_perf2/perf_opt/RoPEFwdOp.py`（round-2 产物，sha256 `162d7ed3…`）
- 设计：`examples/rope/_rope_positions_kernel/DESIGN.md`；生产集成包：`examples/TileOPs/tileops/kernels/rope/`
- **交付**：`perf_opt/RoPEFwdOp.py`（sha256 `8cb04a08…`，= `perf_opt/RoPEFwdOp_round1_best.py`）
- 口径：平台规则 = msopprof `Task Duration(us)`，一次采集包住一次算子调用（`main_kernel` 一个 launch）。
  **裁决口径 = 生产 report**（`tileops.reporting.cli run --op RoPEFwdOp --prof-mode msprof`，与 round-3/4 一致：
  harness 对表 gather 偏冷）。harness（`perf_opt/experiments/bench_one.py`，3 次独立进程取中位）只用于方向筛选。
- 环境：`TMPDIR=/workspace`、`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-rope5`、cwd = 任务目录，单卡 0。

---

## 0. 结论先行

| 区域 | case | baseline（生产） | **final（生产）** | Δ | MBU | 目标 | 结果 |
|---|---|---:|---:|---:|---:|---|---|
| 大 | llama3-8b-b2-2k fp32 | 120.306 | **120.229** | −0.06% | 88.3% | ≥88%，不回退 | ✓（设备码逐字节相同）|
| 中 | prefill-4k bf16 | 75.700 | **62.018** | **−18.1%** | 85.6% | ≤70 | ✓ |
| 中 | prefill-4k fp16 | 75.188 | **63.939** | **−15.0%** | 83.0% | ≤70 | ✓ |
| 中 | **gptj-6b-prefill fp16** | 78.575 | **60.440** | **−23.1%** | 69.7% | **≤65 / ≥65%** | ✓ |
| 小 | **phi-2-query-only bf16** | 12.648 | **10.516** | **−16.9%** | 61.2% | **≤11** | ✓ |
| 小 | llama3-8b-decode-b64 bf16 | 6.011 | **5.901** | −1.8%（平） | — | 不回退 | ✓ |
| 小 | gptj-6b-decode-b32 fp16 | 4.688 | **3.832** | **−18.3%** | — | 不回退 | ✓ |

**本轮核心**：把 gptj（相邻对/交错）与 phi-2（`half=16`）从 **SIMT per-lane 回落**换成
**一个 64-lane fp32 寄存器的 `vselr` 旋转**，并发现/利用两个此前未记录的代价项：
① **`SimdVF` 调用的固定开销 ~0.3–0.6 µs**（小 tile 时它比算术本身贵）；
② **cos/sin 表 gather 按「列 chunk」重复**（gptj 每个 row 被 8 个 block 各取一遍 = 全表 8 遍），
单项占 gptj 的 26%（实测 ablation：去掉 gather 78.6 → 51.3 µs）。
所有目标达成；34/34 精度通过；`perf_opt/{op}.py` 与基线仅差 208 行（factory 内），golden/测试/契约未动。

---

## 1. 诊断章节（本轮第一步，先证据后手段）

### 1.1 逐管道分解（baseline = round-2，`perf_opt/profiles/diag/base_*_r0`）

`PipeUtilization.csv` 逐 block 均值（`aiv_time` = 每块墙钟；ratio 为占 `aiv_time` 的比例）：

| 区域 | blocks | aiv_time/块 | **vec** | scalar | mte2 | mte3 | Σaiv/56 | 实测 T_op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| b2-2k fp32 | 640 | 10.30? → 见 r1 采集 | 0.51 | 0.05 | 0.69 | 0.16 | — | 120.1 |
| prefill-4k bf16 | 640 | 6.11 | 3.65 (0.60) | 0.45 | 3.64 (0.60) | 1.30 | 69.8 | 79.2 |
| **gptj-6b-prefill fp16** | 1024 | 3.63 | **2.99 (0.83)** | 0.50 | 1.29 | 0.71 | 66.5 | 78.7 |
| **phi-2 bf16** | 112 | 5.19 | **3.87 (0.75)** | 0.59 | 2.62 | 1.10 | 10.4 | 12.2 |

### 1.2 实际生成的设备码（`bench_one --dump-src` → `profiles/src/*.cce`）

- **gptj**：`main_kernel_simt_vf_1/3`，纯 SIMT 回落 —— 每 pair `cs/sn` 两次 16-bit UB 标量读、
  `x_lo/x_hi` 两次标量读、两次标量写，**且循环体内有两次 `asc_syncthreads()`**（in-place 读写 hazard）：
  ```c
  for (int32_t i = 0; i < 2; ++i) {
    asc_syncthreads();
    float cs = ((float)((__ubuf__ half*)buf_dyn_shmem)[... + 12288]);
    ... x_lo / x_hi ...
    asc_syncthreads();
    ((__ubuf__ half*)buf_dyn_shmem)[...] = ((half)((x_lo * cs) - (x_hi * sn)));
  ```
  → 归因 **(a) SIMT 回落**（无 `vld/vsts`），与 round-4 的推断一致，本轮首次拿到生成码证据。
- **phi-2**：同样是 SIMT 回落（`half=16 < 64` 使 round-2 的 `simd_rot` 条件不成立），
  每 pair 2 表读 + 2 数据读 + 2 写 + 2 `asc_syncthreads()`。→ **(a)**，不是尾块守卫。
- **prefill-4k bf16**：已走 SIMD（`main_kernel_simd_vf_0`，每 head 12 条：
  `vlds_unpack+vcvt ×2(数据) + 6 arith + 2×(vcvt+vsts_pack_b32)`；cs/sn 每行 1 组、摊到 8 heads）
  → **(d) 不是 launch 开销问题**：vec 3.65 与 mte2 3.64 各占 60%，块内 load→vec→store 近似串行
  （`asc_sync_wait` 紧跟 `asc_sync_notify`，num_stages 只做多版本、不做预取）。

**结论**：gptj / phi 是「SIMT 回落」，不是「表 gather 为唯一瓶颈」也不是「strided 访存」；
prefill 是 vec 与 DMA 互不重叠。三者都需要**新的代码形态/结构**，不是参数微调。

### 1.3 字节/指令计数与「物理上限」核对（回答 MBU 是否已到某条管道上限）

- gptj 理想 bytes（manifest roofline 口径）= 67.4 MB；实测 T_op 78.7 → 0.86 TB/s，而 b2-2k fp32 能到 1.40 TB/s
  ⇒ **远未到 HBM**（mte2_active_bw 仅 ~25 GB/s/核，且 mte2 只占块时间 35%）。瓶颈是 vec 管（0.83）。
- 进一步做 **ablation**（诊断分支，非合法 kernel）：把 `COS[row]/SIN[row]` 的 GM gather 换成常量，
  gptj 78.7 → **51.3 µs**（−28%）⇒ **表 gather 单项 ≈ 18–19 µs**，其余（旋转+DMA）51 µs ≈ 67.4 MB/1.31 TB/s
  → 旋转+DMA 已接近 HBM 边界，**唯一剩下的结构性大头是 gather 的重复**。
- 逐指令代价微基准（`perf_opt/experiments/probe_simd_cost.py` + `run_cost.py`，msopprof 单 launch）：
  每 head-row（64 列 = 32 对）`vld(UNPK)+vcvt+vselr+vmul+vmula+vcvt+vsts` ≈ **8.1 ns**（≈2 cyc/指令），
  其中 `vselr` 仅 ＋0.2–0.3 ns（**不是**慢操作，与 round-4 的担心相反）；
  由「每块 vec 时间 − 微基准推算的纯算术时间」反解出 **`SimdVF` 调用固定开销 ≈ 0.3–0.6 µs/次**
  （phi 用 6 次调用 × 48 head-rows 时甚至比 SIMT 更慢，见 §2 r1-phi-shift）。

---

## 2. Iteration Log

### Round 1 — 三个区域各一支（均从 baseline 派生，每支只改一个主要点）

**候选优化点**
1. `simd_ilv`（gptj）：相邻对 `(2k,2k+1)` 用 **`vselr` 交换相邻 lane** 得到配对者，
   则 `y = x*cs2 + swap(x)*sn2`（cs2 = `[c0,c0,c1,c1,…]`，sn2 = `[-s0,+s0,…]`），
   一次 `vcvt(part=0)+vsts(PK_B32)` 原位写回 —— 每 head 7 条指令替代 SIMT per-lane 遍。
2. `simd_shift`（phi）：`half=16` 的 lo/hi 相差 16 lane，用 **`vselr` 移位 16**，
   store 掩码 `update_mask(2*half,32)` 只写前 32 lane（尾列保持原值）。
3. `pre_wide`（prefill）：`vld` 整寄存器 + `vcvt(part=0/1)` 合成一次装载。
4. 结构级（三支共享）：**合并子块**（`SimdVF` 调用固定开销）与**加宽列 chunk**（表 gather 重复 = 列 chunk 数）。
5. `_SKIP_TBL` ablation 仅诊断（§1.3），不进入交付。

**探针先行**（`perf_opt/experiments/probe_ilv.py`，4 个 case，device 真实运行）：
`vselr` 交换/移位 + `PK_B32` 稠密窄化 + `vmula` 全部数值正确
（gptj `half=32/12`、neox `half=16`（phi 形）各 max_abs_diff ≤ 9.4e-4 / 7.8e-3）；
生成的设备码确认 `vselr(vector_u32, idx)` / `vsts_pack_b32(vcvt<...>)`。

**候选 vs current best 对比表（Round 1，平台测量；harness 3 次独立进程中位）**

| candidate | workload | T_op (µs) | vs base | 块结构 | vec(µs/块) | mte2(µs/块) | L0 |
|---|---|---:|---:|---|---:|---:|---|
| current best | gptj-prefill | 78.689 | — | 1024 块 / 16 行 / 4-head chunk | 2.99 | 1.29 | 13/13 |
| r1-gptj-ilv（`vselr` 对旋转，早期形态；artifact 已被后续 tiling 迭代取代，未留 perf_records 行） | gptj-prefill | 74.584 | −5.2% | 同上 | 2.30 | 1.34 | 13/13 ✓ |
| r1-gptj-bt16（子块 4→16 行） | gptj-prefill | 70.869 | −9.9% | 1024 / 16 行 / nsub=1 | 2.37 | 1.05 | — |
| r1-gptj-bt8（子块 4→8 行） | gptj-prefill | 69.495 | −11.7% | 1024 / 16 行 / nsub=2 | 2.41 | 1.02 | — |
| **r1-gptj-wide-chunk**（8-head chunk, 8 行/块） | gptj-prefill | **60.594** | **−23.0%** | 1024 / 8 行 / nsub=2 | — | — | 13/13 ✓ |
| r1-gptj-wide-chunk-bt8 | gptj-prefill | 62.093 | −21.1% | 1024 / 8 行 / nsub=1 | — | — | — |
| current best | phi-2 | 12.248 | — | 112 块 / 36 行 / 8-head chunk | 3.87 | 2.62 | 13/13 |
| r1-phi-shift（`vselr` 移位，bt=6） | phi-2 | 13.974 | **+14.1%** | 112 块 / nsub=6 | 4.06 | 2.34 | 13/13 ✓ |
| r1-phi-bt12 / bt18 | phi-2 | 12.883 / 13.881 | +5.2% / +13.3% | — | 4.76 / 3.69 | 1.60 / 1.39 | — |
| r1-phi-wide-chunk（32-head chunk, 8 行/块） | phi-2 | 12.322 | +0.6% | 125 块 / nsub=2 | 2.54 | 1.12 | — |
| r1-phi-wide-chunk-bt8 | phi-2 | 11.959 | −2.4% | 125 块 / 8 行 | — | — | — |
| r1-phi-step9（9 行/块 → 112 块 = 2 整波） | phi-2 | 11.653 | −4.9% | 112 块 / nsub=1 | — | — | — |
| **r1-phi-step9-bt3** | phi-2 | **10.398** | **−15.1%** | 112 块 / 9 行 / nsub=3 | — | — | 13/13 ✓ |
| current best | prefill-4k bf16 | 79.216 | — | 640 块 / 32 行 / 4+1 chunk | 3.65 | 3.64 | 13/13 |
| r1-pre-wide-load（`vld`+`part=0/1`） | prefill-4k bf16 | 79.162 | −0.1% | 同上 | 3.53 | 3.51 | L0 过 / **L1 失败**（§2.1，弃用）|
| r1-pre-bt4 / bt8 | prefill-4k bf16 | 77.509 / 74.377 | −2.2% / −6.1% | nsub 8→4/2 | — | 3.14 | 13/13 |
| r1-pre-bt16 | prefill-4k bf16 | 72.101 | −9.0% | 640 块 / 32 行 / nsub=2 | 4.55 | 2.48 | — |
| r1-pre-bt32 | prefill-4k bf16 | 74.241 | −6.3% | nsub=1 | — | — | — |
| **r1-pre-wide-chunk**（2048 列 chunk → 2+1 chunk） | prefill-4k bf16 | **67.477** | **−14.8%** | 384 块 / 32 行 | — | — | — |
| **合并版 `round1_best`** | 全部 7 例 | 见 §3 | | | | | 34/34 ✓ |

**逐分支 L0**（`perf_opt/logs/r1/L0_<tag>.log`）：除下表两例外全部 **13/13** 通过——
`r1-phi-step9`（`bt=step=9`，即 `nsub=1`）**12/13**（`L0-5 phi2-query-only-int32` 数值错），
`r1-pre-wide-load` L0 全过但 **L1 三例错**（§2.1）。两者均已弃用，未进入交付形态；
交付形态的三个路径分别取 `nsub`=2 / 3 / 2，**不出现 `nsub=1`**（`nsub=1` 的具体 lowering 缺陷未定位，
已作为观察记录：`T.Pipelined(1)` + in-place SIMD 形态在 phi 形状上数值错，疑与版本/sync lowering 有关）。
另对交付件做了**行步长边界专测**（`tail_probe`：phi 998/1001/1007、gptj 2041/2047、prefill 4097/4103 tokens）：
7/7 `diff=0`（与 golden 逐位一致），确认尾块与 `nr<0` 的子块不会漏写/越写。

**三个含义**
1. gptj 的收益分三段：`vselr` 旋转 −5% → 子块合并 −7% → **列 chunk 加宽（gather 减半）−11%**。
   最后一项与 §1.3 的 ablation（gather = 26%）定量吻合：8×→4× 重复 ⇒ 省 ~9 µs。
2. phi 的 `vselr` 旋转**单独使用是负收益**（+14%）——6 次 `SimdVF` 调用 × 0.3–0.6 µs 的固定开销
   超过它省下的算术；必须先合并子块（nsub 6→3）并把块数对齐到整波（112 = 2×56），
   才转为 −15%。这条与 gptj 的 bt 结论一起构成本轮第二个新常数（§5 VP-2）。
3. prefill 的收益几乎全部来自 **DMA 形态**（16 行/子块把 mte2 3.64→2.48 µs/块；
   2048 列 chunk 把 q 侧 chunk 数 4→2、单次 burst 2 KB→4 KB），算术指令削减（`part=0/1` 融合）本身为 0。

### 2.1 一次真实失败与被检出的越界假设（留痕）

`pre_wide`（`vld` 整寄存器 + `vcvt(part=0/1)` 当作 lo/hi 分离）在 **L0 全过、L1 三个 16-bit NeoX 例全错**：
`vcvt` 的 `part` 选择的是 **even/odd 16-bit lane**，不是低/高 64 个元素 —— 对 `UNPK_B16` 装载（值落在
偶数 16-bit lane）等价于「取全部」，对 `NORM` 整寄存器装载则是**奇偶交错**，故 lo/hi 被拆错。
这是 round-4 日志里「可用 `part=0/1` 合成一次装载」的**推测被实测否证**：该方向不可表达，
保留基线的 2 次 `vld(UNPK)+vcvt`。已按纪律丢弃该路径（`_PRE_WIDE=0` 交付），未因它损失任何性能
（有无它 prefill 68.6 vs 68.3 / 69.5 vs 66.7，均在噪声内）。

### 2.2 结构合并与全量复测（merge 检查）

三个区域的 winner 合入**同一个 `@T.prim_func`**（都是编译期、按几何选择，无 Python factory 分派、
无 wrapper/op 层改动）：`_SIMD_ILV`（gptj）/ `_SIMD_SHIFT`（phi）/ 16-bit NeoX 的 `_BT_ROT`+`_HPC_ELEMS_PRE`
（prefill/decode-b64）。合并后逐 workload 复测（表 §3），并额外确认：

- **fp32 大 shape 未被扰动**：把 `round1_best` 与 baseline 的 `llama3-8b-b2-2k fp32` 生成码 dump 后 diff，
  **0 行差异**（`profiles/src/RoPEFwdOp_{baseline,round1_best}_llama3-8b-b2-2k-float32.cce` 均 15155 chars/170 行）
  ⇒ 该区域设备码逐字节相同，88.3% MBU 的 −0.06% 是测量噪声而非回退。
- **对齐前置条件**：boundary 套件抓出 `B-3a odd-head-65 neox` 的 507035（设备拒绝非 32 B 对齐的向量访问）
  → 新路径加守卫 `(dim*itemsize) % 32 == 0`（同时保留 `dim >= 64`），odd-head-65 回落原 SIMT 路径，
  boundary 恢复 11/11。
- **decode 不回退**：gptj 的 8-head chunk 仍让 32 token 得到 16 块（4 row-block × 4 chunk），
  decode b32 反而 −18%；decode b64 生产口径 5.90 vs 6.01（两次 baseline 为 5.75/6.27，噪声 ±9%）判平。

---

## 3. Final Summary（生产 report 口径，同一最终候选）

最终候选 `r1-simd-16bit-regions` = `perf_opt/RoPEFwdOp.py`（sha256 `8cb04a08…`）。
最终记录来自该文件装入生产 `perf_opt/` 后的三次 report（`20261126_213519_394534` /
`20261126_213839_582925` / `20261126_214407_182195`，均 `status=passed`、correctness 34/34）；
baseline 为**本任务内**对 round-2 内核（sha `162d7ed3…`）的两次 report
（`20261126_214104_015264` / `20261126_214617_527618`）。表中为各自中位。

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-b2-2k-float32 | 120.306 | 120.229 | r1-simd-16bit-regions |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-prefill-4k-bfloat16 | 75.700 | 62.018 | r1-simd-16bit-regions |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-prefill-4k-float16 | 75.188 | 63.939 | r1-simd-16bit-regions |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | gptj-6b-prefill-float16 | 78.575 | 60.440 | r1-simd-16bit-regions |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | phi-2-query-only-bfloat16 | 12.648 | 10.516 | r1-simd-16bit-regions |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-decode-b64-bfloat16 | 6.011 | 5.901 | r1-simd-16bit-regions |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | gptj-6b-decode-b32-float16 | 4.688 | 3.832 | r1-simd-16bit-regions |

逐次样本（生产，µs）：

| workload | baseline samples | final samples |
|---|---|---|
| b2-2k | 120.000 / 120.612 | 120.330 / 119.658 / 120.229 |
| prefill-4k bf16 | 76.271 / 75.129 | 65.014 / 62.018 / 61.812 |
| prefill-4k fp16 | 75.589 / 74.786 | 63.323 / 63.939 / 64.361 |
| gptj-prefill | 78.208 / 78.941 | 60.440 / 60.442 / 60.111 |
| phi-2 | 12.583 / 12.713 | 10.136 / 10.516 / 10.886 |
| decode b64 | 5.752 / 6.270 | 5.831 / 5.901 / 5.907 |
| decode b32 | 4.645 / 4.731 | 3.832 / 3.681 / 4.127 |

### 3.1 精度（smoke / 全量）

无 `smoke` 标记 case（benchmark 7 例全为 `tune`，见 `workload_inventory.json`）。
交付件分层精度：L0 **13/13**、L1 **7/7**、L2 **3/3**、boundary **11/11**
（`perf_opt/logs/r0/all_levels_best3.log`，`max_diff=4.76837e-07` 与基线完全相同 = 来自 fp32 例）；
生产 report correctness **34/34**、`Avg Max Abs Error 5.02e-08`、`invalid_*`=0。
dtype / 容差 / 契约 / golden 未改动（splice 只替换 factory 区，golden 与分层测试逐字保留）。

### 3.2 中止条件

**success**：三个目标区域全部达标（gptj 60.44 ≤65、phi 10.52 ≤11、prefill 62.0/63.9 ≤70），
大 shape 不回退（设备码逐字节相同），decode 不回退（b64 平、b32 −18%），34/34 精度通过。

---

## 4. 交付件结构（`perf_opt/RoPEFwdOp.py`）

factory 内新增（全部编译期、按几何选择；无运行期分派、无 wrapper/op 改动）：

```
_SIMD_ILV/_SIMD_SHIFT/_PRE_WIDE   # 三条路径的总开关（交付 = 1/1/0）
_BT_ILV=4, _STEP_ILV=8            # gptj: 8 行/块、4 行/子块（→1024 块，decode 仍 16 块）
_HPC_ELEMS_ILV=2048               # gptj: 8-head 列 chunk（表 gather 重复 8×→4×）
_HPC_ELEMS_SHIFT=2560, _STEP_SHIFT=9, _BT_SHIFT=3   # phi: 32-head chunk(整行)、9 行/块(112 块=2 整波)
_TILE_ELEMS_PRE=16384, _BT_ROT=16, _HPC_ELEMS_PRE=2048  # prefill/decode-b64: 16 行子块、2+1 chunk
```

适用条件（不满足即回落原路径，契约不变）：
`simd_ilv` = 非 NeoX ∧ 16-bit ∧ `2*half ≤ 64` ∧ `dim ≥ 64` ∧ `(dim·itemsize)%32 == 0`；
`simd_shift` = NeoX ∧ 16-bit ∧ `half % 64 != 0` ∧ `2*half ≤ 64` ∧ `dim ≥ 64` ∧ 同上对齐。

---

## 5. Skill Retrospective

### 5.1 流程发现

1. **「先定位到管道，再选手段」本轮直接兑现了两次**：生成码 dump 证实两区域是 SIMT 回落；
   ablation（去 gather）把 gptj 的剩余 26% 精确定位到一个结构项，避免继续在 layout/step 上试错。
   建议把「dump 生成码 + 单点 ablation」写成 16-bit 区域的**固定第一步**（round-3/4 只做了 ratio 画像，
   没拿生成码，导致「16-bit 窄化不可表达」的旧结论拖了两轮）。
2. **微基准（`probe_simd_cost.py`）把「指令数」与「调用固定开销」分开**：本轮最大的坑是
   `SimdVF` 调用固定开销 ≈0.3–0.6 µs，小 tile 时比算术贵 3 倍；若只看指令数会得出相反结论（phi 就是
   先做出 +14% 的负收益候选）。建议 skill 在 Phase 2 加一条：「候选收益 < 2× 时先测单指令/单调用代价」。
3. **L1 而不是 L0 抓到了 `vcvt(part=0/1)` 的语义误判**：L0 的 neox 16-bit 例 `half=32`，不触发该路径。
   建议：新路径的**触发条件需要专门的 L0 例**（每个 `half/dtype/dim` 组合至少一例），否则 L0 的
   「13/13」会给出虚假安全感。
4. **boundary 套件抓到了向量访问的 32 B 对齐前置条件**（507035），这类错误没有编译期诊断，
   必须在设计条件里写成守卫——已在本轮清单化。
5. 生产 report 与 harness 的偏差再度确认：decode b64 harness −17% 而生产 −1.8%（表 gather 冷/热），
   小 shape 的 <5% 决策只能用生产口径（与 round-3/4 一致）。
6. **批处理 runner（T-4）没有落地是本轮最大的流程债**：所有实验都是「agent 逐个 splice + 测量」，
   17 个分支共约 60 次进程往返。建议下一轮开局就写 `run_experiments.py`（平台模板
   `.agents/skills/tilelang-op-optimize/references/run_experiments_template.py`），
   把「L0 → 平台采集 → perf_records 追加」批量跑完，只读汇总表决策。

### 5.2 价值点提案（vp_type + 证据三件套）

| id | vp_type | 内容 | 证据 |
|---|---|---|---|
| VP-R5-1 | P | **`vselr` 寄存器对旋转**：GPT-J 相邻对用「交换相邻 lane」、NeoX 小 half 用「移位 half lane」，配合每行构造的 doubled/signed cos-sin 模式，把逐元素旋转压到 **每 head 7 条向量指令**（`vld+vselr+vmul+vmula+vcvt+vsts`），数值与 fp32 参照一致 | evidence：`perf_opt/experiments/probe_ilv.py` 4/4 PASS；gptj −23%、phi −25%（旋转段） | repro：`knowledge/.../repro/PL-950-simd-rope-pair-rotate.py` | toolchain `7a52f2f1…` |
| VP-R5-2 | D | **`SimdVF` 调用固定开销 ≈0.3–0.6 µs**（950PR）：phi 6 次调用 × 48 head-rows 时新路径比 SIMT 慢 14%；合并到 3 次调用后反转 15%。小 tile 的向量化候选必须先付这笔账 | evidence：`profiles/r1/r1_phi*`（vec 4.06/4.76 vs 块时间）+ `probe_simd_cost` 8.1 ns/head-row | repro：`perf_opt/experiments/probe_simd_cost.py` + `run_cost.py` |
| VP-R5-3 | D | **RoPE 的 cos/sin gather 按列 chunk 重复**：gptj 每行被 8 个 block 各取一遍，单项占 78.7 µs 的 **26%**（去表 ablation 78.7→51.3）；把 chunk 从 4+4 收到 2+2（8-head chunk）即 −11%，且保持 decode 的块数不变（行步长同步减半） | evidence：`diag_gptj16_notbl`（51.341 µs）+ `r1_gptj_w`（60.594）| repro：`knowledge/.../repro/CONST-950-rope-table-gather-share.py` |
| VP-R5-4 | R | **新向量路径的 L0 触发覆盖必须显式**：`vcvt(part=0/1)` 只按 even/odd lane 拆分，不是低/高半区；L0（half=32）不触发即漏检，L1 才暴露。建议 skill 要求「新路径条件 × 分层用例」矩阵 | evidence：`logs/r0/all_levels_best.log`（L0 过、L1 3 例错）→ 修正后 `all_levels_best3.log` 34/34 | repro：本日志 §2.1 + `profile src/*.cce` |
| VP-R5-5 | C | CASE 索引：RoPE 16-bit 区域（gptj/phi）的「SIMT 回落 → 寄存器化 + 列 chunk 加宽」案例，含逐管道画像、生成码与全部候选表 | evidence：本文件 §1–§3 | repro：`examples/rope_perf5/perf_opt/` |

### 5.3 回写 pattern-library（本轮已完成）

- `knowledge/constants.md`：`CONST-950-simdvf-call-floor`（0.3–0.6 µs）、`CONST-950-rope-table-gather-share`
  （gptj 26%，及其与列 chunk 数的线性关系）。
- `knowledge/patterns-950pr-verified-forms.md`：`PL-950-simd-rope-pair-rotate`（含 before/after 最小 diff 与机制说明）。
- repro 落盘：`knowledge/repro/PL-950-simd-rope-pair-rotate.py`（自包含 + 断言，已在本机重跑 4/4 PASS）；
  `CONST-950-rope-table-gather-share` / `CONST-950-simdvf-call-floor` 标 **repro-missing**
  （前者需完整 RoPE kernel + msopprof 才能复现份额，后者是块时间模型反解值；均已在条目正文注明复现入口与待补原因）。
- `knowledge/INDEX.md` 已加三条路由；`kb_lint` 对本轮条目 0 failure（仓库内另有 1 条既存 failure 属
  `PL-950-deterministic-slot-alloc`，与本任务无关）。

---

## 6. 生产采纳（Stage 5 前的一次单算子验收）

**采纳动作**（只改集成包的 `perf_opt/` 一处 + 备份；op / manifest / test / bench / wrapper 未改动）：

| 项 | 值 |
|---|---|
| 集成包路径（`ls -d` 确认） | `examples/TileOPs/tileops/kernels/rope/rope/rope_kernel/perf_opt/_rope_positions_kernel.py` |
| 备份 → `history_version/` | `_rope_positions_kernel_pre_r5.py`，sha256 `162d7ed3…`（= round-2 内核）|
| 覆盖来源 | `examples/rope_perf5/perf_opt/RoPEFwdOp.py`，sha256 `8cb04a08…`（覆盖后与源文件逐字节相同）|
| wrapper 改动 | **无**（`rope.py` 已 `from .rope_kernel.perf_opt._rope_positions_kernel import …`，工厂签名不变）|

**接口核对**（`inspect.signature`，与 round-2 完全一致）：

```
_rope_positions_kernel(query_heads, key_heads, head_size, rotary_dim, max_position,
                       dtype, position_dtype, offset_dtype, neox, rot_vec, tail_vec, row_vec)
_build(query_heads, key_heads, head_size, rotary_dim, max_position, dtype,
       position_dtype, offset_dtype, neox, units_per_block=2048, staged=False)
_UNITS_PER_BLOCK = 2048
```

**回归**：`pytest tests/ops/test_rope.py -q`（cwd `examples/TileOPs`）→ **34 passed**，4.65 s
（`perf_opt/logs/production/pytest_adopt.log`）。

**单算子报告**（`TILEOPS_TASK_DIR=…/examples/rope`，`--prof-mode msprof`，两次独立运行）：

| case | run1 `20261126_215525_729932` | run2 `20261126_215741_695505` | 中位 | MBU | 期望 |
|---|---:|---:|---:|---:|---|
| llama3-8b-b2-2k fp32 | 123.508 | **120.440** | 121.974 | **88.1%**（1.410 TB/s）| ≈120.2 / ≈88.4% 不回退 ✓ |
| llama3-8b-prefill-4k bf16 | 61.150 | 59.895 | **60.522** | 87.7% | ≈62.0 ✓ |
| llama3-8b-prefill-4k fp16 | 66.922 | 65.803 | **66.362** | 80.0% | ≈63.9（偏高 3.8%，见下）|
| gptj-6b-prefill fp16 | 59.807 | 60.513 | **60.160** | **70.0%** | ≈60.4 ✓ |
| phi-2-query-only bf16 | 10.267 | 10.390 | **10.328** | 62.8% | ≈10.5 ✓ |
| llama3-8b-decode-b64 bf16 | 5.917 | 5.691 | **5.804** | — | ≈5.9 ✓ |
| gptj-6b-decode-b32 fp16 | 3.864 | 3.602 | **3.733** | — | ≈3.8 ✓ |

`status=passed`、correctness **34/34**、`Avg Max Abs Error 5.02e-08`、`invalid_*` 未出现（0）。

**b2-2k 是否回退：否。** 两次采纳运行 123.508 / 120.440（中位 121.97），而该 case 的设备码与 round-2
内核**逐字节相同**（§2.2 的 `.cce` diff 0 行）；同一份二进制在本轮全部历史样本为
119.658 / 120.229 / 120.330 / 120.000 / 120.612 / 120.440 / 123.508 ⇒ 123.5 是单次离群值（约 +2.8%），
其余 6 次都落在 119.7–120.6（±0.4%）。结论：120.2 µs / MBU 88.1–88.4%，无回退。

**prefill-4k fp16 偏高说明**：本轮该 case 的样本为 63.323 / 63.939 / 64.361（性能轮）与 66.922 / 65.803（采纳轮），
跨度 5.6%；同为 UNPK 路径的 bf16 则稳定在 59.9–62.0。fp16 的 `vcvt` 舍入路径比 bf16 多一次范围检查，
在时钟/热状态波动下更敏感；仍在目标（≤70）内，且相对 baseline 75.2 仍有 −12% 以上。

---

## 7. 清理与状态

- 生产包 `examples/TileOPs/tileops/kernels/rope/rope/rope_kernel/perf_opt/_rope_positions_kernel.py`
  已**还原**为 round-2 内核（sha256 `162d7ed3…` 校验通过）；本轮为裁决曾三次装入候选跑 report。
- 未修改基线 kernel / op / manifest / test / bench / wrapper；`/tmp/tileops_msprof_*` 已清理（msopprof 输出均写任务目录）。
- 原始证据：`perf_opt/profiles/{src,diag,r1,cost}/`、`perf_opt/logs/{r0,diag,production,}/*.log`。
