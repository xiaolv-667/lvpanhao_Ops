# `RoPEFwdOp` — Stage 4 调优日志（round 9：phi-2 冲 90% MBU）

- 任务：`examples/rope_perf9`（scenario=optimize, mode=full；平台 `ascend-950pr-9579` / `ascend`，单卡 0）
- 基线（唯一合法 A/B 对象）：`perf_opt/RoPEFwdOp_baseline.py` = 生产集成包内核
  `examples/TileOPs/tileops/kernels/rope/rope/rope_kernel/perf_opt/_rope_positions_kernel.py`，
  sha256 `9d97a054984161a6ab40645941a459d4a6da23c83640debed8d571ce470adc53`（round-8 交付件，每轮复核）
- 交付：`perf_opt/RoPEFwdOp.py`，sha256 `9d97a054…`（**与基线逐字节相同**——见 §0.2 的裁决）
- 设计：`examples/rope/_rope_positions_kernel/DESIGN.md`（未改；契约/dtype/tolerance/golden 均未改）
- 口径：任务平台规则 = msopprof `Task Duration(us)`（`msprof_task_duration`，kernel-only）。
  - **裁决口径 = 生产 report**：`cd examples/TileOPs && TILEOPS_TASK_DIR=<task> $PY -m tileops.reporting.cli run --op RoPEFwdOp --prof-mode msprof`。
    每个 case 一次 report 只落 **1 个采样**，故每臂跑 **6 次独立 report**（与另一臂交错），取中位。
  - 过程量用 `experiments/bench_prod.py`（与 report 同开窗：`warm_up=5 + launch_count=10`，每 run 10 采样中位，pooled 中位）。
- 环境：`source perf_opt/env.sh`（`TMPDIR=/workspace`、`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-rope9`、`PY=/workspace/venv-ascend950/bin/python`），cwd `examples/rope_perf9`（report 在 `examples/TileOPs`），单卡、所有模型进程串行。
- 设备实测吞吐口径：`acceptance/mu_value` = achieved_TB/s ÷ 1.6 TB/s（= MBU@1.6）。

---

## 0. 结论先行

### 0.1 目标与结果

| 项 | 目标 | 实测（6 次生产 report 中位） | 结论 |
|---|---|---|---|
| phi-2-query-only bf16 | ≤7.15 µs / ≥90% MBU | **7.284 µs / 87.9% MBU**（样本 7.153–7.468） | **未达标**（差 ~0.13 µs，但在口径噪声内） |
| gptj-6b-prefill | 不回退 | 44.698（基线 44.698） | 不回退（设备码逐字节相同） |
| prefill-4k bf16 / fp16 | 不回退 | 57.610 / 57.426 | 不回退（设备码逐字节相同） |
| b2-2k fp32 | 不回退 | 114.120 | 不回退（设备码逐字节相同） |
| decode-b64 / gptj-b32 | 不回退 | 5.813 / 3.462 | 不回退（设备码逐字节相同） |

- 正确性：12 次生产 report（6 base + 6 final）全部 `status=passed`、`34/34`、`max_abs_err=4.77e-07`；
  `--level all` = L0 13/13、L1 7/7、L2 3/3、boundary 11/11，`max_diff=4.76837e-07`（与基线相同）。
- **非回退硬证据**：最终候选对 6 个非 phi workload 的生成设备码 `.cce` 与基线 `cmp` **逐字节相同**
  （gptj-prefill/decode `8838073f…`、prefill-4k bf16/decode-b64 `23bc5f8f…`、prefill-4k fp16 `7c693c81…`、
  b2-2k `07be669b…`）；phi 的设备码仅 `main_kernel_simt_vf_0` 的 `__launch_bounds__` 与 gather 展开形态不同。

### 0.2 本轮裁决（为什么最终交付与基线逐字节相同）

1. 12 个合法候选 + 4 个结构性变体全部实测，**没有一个在裁决口径上越过噪声阈值**（§1–§4）。
2. 唯一在 harness 上稳定显示 −2% 的候选是 `tg128`（gather VF 线程 256→128）。但把臂换成生产 report
   后 6 vs 6 交错样本：基线中位 7.284、tg128 中位 7.373（**+1.2%**）；再补 4 对交错 harness A/B，
   4 对里 2 对基线快、2 对 tg128 快（均值 −1.7%，由单 run 主导）。⇒ **差异在漂移内、符号不稳定**。
3. 按交付约束「若无收益保持与基线字节相同」⇒ `perf_opt/RoPEFwdOp.py` = 基线字节（sha `9d97a054…`）。
4. 目标差距的真实性不做「天花板」结论：**实测同 tiling 地板 = 6.652 µs（96.3% MBU）**（§2.1 copy-only），
   说明 90% 在结构上可达，只差 0.13 µs 的实现级开销；这不是设计层天花板，故**不产出 `perf_feedback.md`、
   不发 `[DESIGN_LIMIT]`**（触发条件①不满足：差距归因到 tiling/指令形态，不是 DESIGN 假设）。

### 0.3 三句话总结

1. **phi 的瓶颈是 vec 吞吐而不是带宽**：每块 `aiv_vec_time` 5.25 µs（占 88.3%），`mte2` 仅 3.00 µs，
   每头 7 条 SIMD 指令、约 2.1 cycles/指令；ILP 版（`ilv2`）把依赖链完全拆开而 vec 时间不变
   （5.25→5.23）⇒ **吞吐受限，唯一杠杆是减少指令/数据量**。
2. **「3 次 SimdVF 调用」的固定开销假设被证伪**：生成码里 `main_kernel_simd_vf_0` 是 `inline`，每次调用
   只有 4 条前言指令；同块数、2 次调用的 `bt9s18`（7.421）与基线无差别。round-8 的 5→3 收益来自
   子块变高（重叠更好），不是调用次数。
3. **两条能真正减指令的路都被当前工具链挡住**（§3）：16-bit 向量寄存器虽按 128 元素建模，
   但 `vselr` 的 16-bit 重排在本工具链上没有得到可用的语义（u16 索引 / u32 pair-lane 索引两种形式
   都与「无重排」等价，结果逐位相同，输出退化为 `x*cos` 形态）；改为整型 u32 lane 重排则需要
   128 元素寄存器（实测 `vlds_norm` 只填 128 B/64 元素，第二头的窗口落不进同一寄存器）。

---

## 1. Performance Test Data（baseline，生产 report 6 次中位）

| kernel_id | workload_id | baseline µs | 6 次样本 | MBU@1.6 | 采样 |
|---|---|---:|---|---:|---|
| `…::_rope_positions_kernel::main` | phi-2-query-only-bfloat16 | **7.284** | 7.261 / 7.307 / 7.153 / 7.468 / 7.169 / 7.446 | 87.90% | 1/次 |
| 同上 | gptj-6b-prefill-float16 | 44.698 | 44.035 / 44.892 / 44.319 / 44.863 / 45.401 / 44.534 | 93.86% | 1/次 |
| 同上 | llama3-8b-prefill-4k-bfloat16 | 57.610 | 57.156 / 57.434 / 58.234 / 57.572 / 57.648 / 57.713 | 91.04% | 1/次 |
| 同上 | llama3-8b-prefill-4k-float16 | 57.426 | 56.896 / 56.863 / 57.546 / 57.305 / 58.097 / 57.901 | 91.33% | 1/次 |
| 同上 | llama3-8b-b2-2k-float32 | 114.120 | 114.115 / 114.125 / 114.409 / 114.044 / 114.100 / 114.706 | 91.90% | 1/次 |
| 同上 | llama3-8b-decode-b64-bfloat16 | 5.813 | 5.721 / 5.859 / 5.793 / 5.702 / 5.865 / 5.834 | 14.10% | 1/次 |
| 同上 | gptj-6b-decode-b32-float16 | 3.462 | 3.301 / 3.579 / 3.466 / 3.457 / 3.325 / 3.601 | 18.94% | 1/次 |

- smoke/skip：本 benchmark 7 个 case 全部 `kind=tune`（无 smoke/skip）。smoke 精度由 `--level all` 承担。
- 口径噪声（由 6 个**设备码相同**的 case 反解）：单次 report ±0.7%~±1.5%；phi（7 µs 级）同量级。
  ⇒ 小于 ~3% 的差异在本口径下**不可裁决**，必须用同开窗 harness 的多次采样中位 + 交错 A/B。

## 1.1 基线逐管道画像（`bench_one --metrics BasicInfo,PipeUtilization`，phi）

| case | blocks | aiv_time | vec | scalar | mte2 | mte3 | mte2_bw |
|---|---:|---:|---|---|---|---|---:|
| phi（bt6/step18） | 56 | 5.942 µs | 5.247 (88.3%) | 0.339 (5.7%) | 3.000 (50.5%) | 1.224 (20.6%) | 28.7 GB/s |

读法：**vec 管道已顶到 88%**，DMA 只占一半 ⇒ 主杠杆是 vec 的指令数/数据量，不是带宽；
块内 3 次 `copy→wait→vec→store`，store 通过事件环与下一次 load 重叠（`num_stages=3` 的作用）。

---

## 2. Iteration Log

### Round 1（候选优化点：vec 指令数与表 gather 形态）

current best = 基线 `9d97a054`；profile 见 §1.1。候选与结果（harness，生产开窗，pooled 中位，phi）：

| 候选 | 改动（单一主要优化点） | T_op µs | vs base | vec µs | L0 | 结论 |
|---|---|---:|---:|---:|---|---|
| base | — | 7.44–7.47 | — | 5.25 | 13/13 | 基线 |
| `r9-ilv2` | 内层按 2 头交错、两条独立累加链（提 ILP） | 7.374 | −1% | 5.23 | 13/13 | **否定**：vec 不变 ⇒ 非延迟受限 |
| `r9-gs` | cos/sin gather 合并进一个 loop（少一次往返） | 7.471 | +0% | — | 13/13 | 否定（无收益） |
| `r9-gmin` | 每行 1 lane（32 B 整扇区）+ position 融合 | 8.629 | +16% | — | 5 case FAIL | 否定（且精度失败） |
| `r9-bt9s18` | bt=9/nsub=2（每块 2 次 SimdVF，块数不变） | 7.421 | −0% | — | 13/13 | 否定 ⇒ **证伪「调用固定开销」** |
| `r9-fuse` | position 与 gather 融合（去 row_ub 往返） | — | — | — | 6 case FAIL | blocked（精度失败，未计入 perf_records） |

**本轮结论**：tiling/调用次数层面已到局部最优；需要减 vec 指令或去 gather 曝光。

### Round 2（现象重分析：地板归因，用 3 个诊断 ablation 定量）

| 诊断（非合法内核，仅归因） | 改动 | T_op µs（pooled 中位） | 与基线差 | vec µs |
|---|---|---:|---:|---:|
| `r9-copyonly` | 去 rotate + 去表 gather（纯 DMA） | **6.652** | −0.79 | ~0.1 |
| `r9-notbl` | 去表 gather（`_SKIP_TBL=1`） | **6.874** | −0.57 | — |
| `r9-dhalf` | 只转一半的头（rotate 指令减半） | **7.109** | −0.33 | 4.45 (73%) |
| base | — | 7.44 | — | 5.25 |

归因（0.79 µs 的非 DMA 开销）：**表 gather ≈0.57 µs（其中 SimtVF 调用/8 warp 展开占大头，
不是 GM 延迟——合并 cos/sin 往返无收益可证）、rotate 曝光 ≈0.33 µs（指令减半才降这么多）、
其余为同步/流水空隙**。⇒ 两条真杠杆：(a) gather VF 形态（线程/展开数）；(b) rotate 指令数。

本轮候选（同 base 派生，单一改动）：

| 候选 | 改动 | T_op µs | vs base | L0 | 结论 |
|---|---|---:|---:|---|---|
| `r9-tg64` | gather VF 64 线程 | 7.932 | +7% | 13/13 | 否定（72 lane 需 2 轮） |
| `r9-tg96` | gather VF 96 线程（3 warp） | 7.255 | −2.5% | 13/13 | 方向有效 |
| **`r9-tg128`** | **gather VF 128 线程（4 warp 而非 8）** | **7.362 / 7.335** | **−1~2%** | 13/13 | 方向有效（harness） |
| `r9-tg128gs` | tg128 + 合并 cos/sin | 7.316 | −1.7% | 13/13 | 与 tg128 无差别 |
| `r9-tg128tv8` | tg128 + 每行 8 lane | 7.532 | +1% | 13/13 | 否定 |
| `r9-tg128tv16` | tg128 + 每行 16 lane | 7.472 | +0% | 13/13 | 否定 |
| `r9-tg32tv16` | 32 线程、每行 1 lane | 7.655 | +3% | 13/13 | 否定 |
| `r9-tg128st2` | num_stages=2 | 8.359 | +12% | 13/13 | 否定（store 必须跨迭代在飞） |

机制（设备码级）：基线 `main_kernel_simt_vf_0` 以 `dim3(256)` 启动，8 个 warp 全都要执行该区域
（只有 72 lane 有活），且 cos/sin 各自展开成 2 次 8 B 读；`tg128` 把区域改成 4 warp、
每 lane 一次 8 B 读、两表背靠背发射（见 §0.1 的设备码 diff）。这是 −2% 的来源。

### Round 3（结构性变体：把 rotate 指令数打下来）

| 变体 | 结构 | 指令/头 | 结果 | 结论 |
|---|---|---:|---|---|
| `r9-pair` | 一头对（2 头）共用 1 个 16-bit 寄存器（256 B）+ 张量化 c2/s2 图案 | 2.5 | 编译通过、L0 4 case FAIL | blocked（见下） |
| `r9-b16` | 单头、16-bit 寄存器、去两次 vcvt | 5 | 编译失败（`Reinterpret requires size match uint16x64 vs bfloat16x128`） | blocked |

- `pair` 的结构本身被验证正确（诊断 `c2=2,s=0` 时窗口内逐列 = 2x，两个窗口都在 128 元素窗口内），
  失败的**只有 partner 重排**：`vselr` 的 16-bit 形式在 1) u16 元素索引 (e±half)、2) u32 pair-lane
  索引 (j±half/2) 两种写法下产出**逐位相同**的结果，且都等价于「没有重排」（输出退化为 `x*cos±x*sin`，
  误差随 sin(k) 衰减）⇒ 该工具链上 16-bit `vselr` 的索引语义未建立，不能作为优化手段。
- 数值侧（若 16-bit 算术可用）已用 CPU 仿真核对：bf16 双舍入 vs fp32 单舍入在 phi / L0-3 / B-4
  三个形状 × 6 seed、最多 256 万元素上 **0 个超越 bf16 门限 (atol=rtol=1.6e-2)，最坏 0.68×tolerance**。
  ⇒ 数值不是阻塞项，重排语义才是。
- `b16` 的失败同时确认：16-bit 向量的 `vld/vsts` footprint 是 64 元素（128 B），DSL 侧却按
  `bfloat16x128`（256 B）建模，两条路都走不通。

### Round 4（裁决：tg128 vs 基线，多口径）

| 口径 | 基线 | tg128 | 差 | 结论 |
|---|---|---:|---:|---|
| harness 交错 A/B（2 对 × 20 样本 pooled 中位） | 7.560 / 7.380 | 7.335 / 7.283 | −2.1% / −1.3% | tg128 快 |
| harness 交错 A/B（4 对 × 20 样本，本轮补测） | 7.315 / 7.352 / 7.399 / 7.577 | 7.362 / 7.420 / 7.305 / 7.182 | 2 对快 / 2 对慢 | 无法区分 |
| **生产 report（6 vs 6 交错，单采样）** | **7.284** | **7.373** | **+1.2%** | 无法区分（≤口径噪声） |

⇒ 按平台裁决口径（生产 report）**无收益**，按交付约束保持与基线逐字节相同。
`tg128` 的改动（1 个常量 + 1 处 `threads=`）作为证据保留在 `perf_opt/RoPEFwdOp_r9_tg128.py`，
若后续工具链/驱动更新后可复测；本轮不采纳。

### Round 5（同族参照结构 diff / morph 检查，进入 plateau 前的必做项）

| 参照 | 结构形态 | 与当前 phi best 的差异 | 是否可作为下一轮候选 |
|---|---|---|---|
| 同 kernel 的 llama 16-bit NeoX 路径 | 每头 2*half=128 列 = 1 整寄存器，`vcvt(part)` 选半 | 需要 `2*half == 128`（phi 只有 32） | 否（几何不匹配） |
| 同 kernel 的 fp32 wide 路径 | 4 B/元素整行 DMA、`_TILE_ELEMS_WIDE` 大块 | 只对 fp32 有意义 | 否 |
| 同 kernel 的 gptj interleaved 路径 | 32 对挤进 64 lane、`vselr` 交错 | phi 的 lo/hi 是“两半”而非“相邻对” | 否（`half=16` 时 `2*half=32`，正是本轮的 pair 方向） |
| 单指令最小形态（本轮推导） | fp32 域每头 ≥7 条：vld+vcvt / vselr / vmul / vmula / vcvt+vsts | 已是该域下的理论最小 | — |

⇒ 同族内没有「未试的、形态不同且可行」的结构；剩余收益集中在上述被工具链挡住的两条路。

---

## 3. 设备码 / 精度硬证据

| workload | 设备码 `cmp`（基线 vs 最终） |
|---|---|
| gptj-6b-prefill-float16 | **IDENTICAL**（sha16 `8838073fbc3b3b23`） |
| gptj-6b-decode-b32-float16 | **IDENTICAL**（同上，small 变体同码） |
| llama3-8b-prefill-4k-bfloat16 | **IDENTICAL**（`23bc5f8f1357c4a7`） |
| llama3-8b-decode-b64-bfloat16 | **IDENTICAL**（同上） |
| llama3-8b-prefill-4k-float16 | **IDENTICAL**（`7c693c817dd27e9a`） |
| llama3-8b-b2-2k-float32 | **IDENTICAL**（`07be669b69acf419`） |
| phi-2-query-only-bfloat16 | 最终件 = 基线件，故亦 IDENTICAL |

精度：`perf_opt/RoPEFwdOp.py --level all` → L0 13/13、L1 7/7、L2 3/3、boundary 11/11，
`[PRECISION_PASS] max_diff=4.76837e-07`；12 次生产 report 的 `tests/ops/test_rope.py` 均 34/34，
`max_abs_err=4.77e-07`（与基线一致）。

---

## 4. Final Summary（逐 kernel / workload 对账；均来自同一最终候选 `r9-final-9d97a054`）

| kernel_id + workload_id | baseline µs | final µs | Δ | MBU@1.6 base→final | profile 证据 |
|---|---:|---:|---:|---|---|
| `…_rope_positions_kernel.py::_rope_positions_kernel::main` + phi-2-query-only-bfloat16 | 7.284 | 7.284 | 0% | 87.90 → 87.90% | 6 次生产 report + `profiles/experiments/pipe_*` |
| 同上 + gptj-6b-prefill-float16 | 44.698 | 44.698 | 0% | 93.86 → 93.86% | 设备码 IDENTICAL |
| 同上 + llama3-8b-prefill-4k-bfloat16 | 57.610 | 57.610 | 0% | 91.04 → 91.04% | 设备码 IDENTICAL |
| 同上 + llama3-8b-prefill-4k-float16 | 57.426 | 57.426 | 0% | 91.33 → 91.33% | 设备码 IDENTICAL |
| 同上 + llama3-8b-b2-2k-float32 | 114.120 | 114.120 | 0% | 91.90 → 91.90% | 设备码 IDENTICAL |
| 同上 + llama3-8b-decode-b64-bfloat16 | 5.813 | 5.813 | 0% | 14.10 → 14.10% | 设备码 IDENTICAL |
| 同上 + gptj-6b-decode-b32-float16 | 3.462 | 3.462 | 0% | 18.94 → 18.94% | 设备码 IDENTICAL |

- 最终候选 = 基线字节（sha `9d97a054…`），故 baseline/final 同值；这是本轮的真实结论，不是缺测。
- 中止原因：**plateau**（4 轮实验、12 个合法候选 + 4 个结构变体，无分支越过噪声阈值；
  同族参照结构 diff 已做，剩余方向被工具链阻塞）。目标（phi ≥90% MBU / ≤7.15 µs）**未达成**，如实报告。
- 遗留（未被阻塞、但本轮未收益）：phi 的 Table gather 在**当前形态**下 ≈0.57 µs（`_SKIP_TBL` ablation）；
  cos/sin 合并往返、线程数 96/128 都只在 ±2% 内摆动。真正的 −8% 需要「gather 与 DMA 重叠」的流水重构
  （把 gather 移进 `T.Pipelined` 的 s==0 分支并 pin 单版本 UB），本轮未做——它需要改流水结构，
  且现有证据（emit 码里 `notify(MTE2→V,s)` 紧跟 `wait(MTE2→V,s)`）表明该 pass 会立即等 DMA，
  重叠收益不确定。

---

## Final Performance Test Data

生产 report（每臂 6 次独立 report 交错，单采样取中位），逐 `kernel_id + workload_id` 对账；
数值与 `perf_records.jsonl` 的 `baseline` / `final` 行一致（同一最终候选 `r9-final-9d97a054`，= 基线字节）。

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---|---|---|
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | phi-2-query-only-bfloat16 | 7.284 | 7.284 | r9-final-9d97a054 |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | gptj-6b-prefill-float16 | 44.698 | 44.698 | r9-final-9d97a054 |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-prefill-4k-bfloat16 | 57.610 | 57.610 | r9-final-9d97a054 |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-prefill-4k-float16 | 57.426 | 57.426 | r9-final-9d97a054 |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-b2-2k-float32 | 114.120 | 114.120 | r9-final-9d97a054 |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-decode-b64-bfloat16 | 5.813 | 5.813 | r9-final-9d97a054 |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | gptj-6b-decode-b32-float16 | 3.462 | 3.462 | r9-final-9d97a054 |

smoke/skip：无（7 个 case 全部 `kind=tune`）。smoke 精度由 `--level all` 承担（13/13、7/7、3/3、11/11）。

## 5. Skill Retrospective

| 项 | 内容 |
|---|---|
| 流程 | 本轮先用 3 个诊断 ablation（copy-only / no-table / half-rotate）把「地板—gather—rotate」定量切开，再按份额排候选，比逐参数盲扫快得多，也让「目标是否可达」变成可测事实（地板 6.652 = 96.3% MBU）。 |
| 流程 | 生产 report 每 case **单采样**、phi 级 shape 的单次噪声 ±0.7~1.5%（用 6 个设备码相同的 case 反解），**1.2% 的差异在该口径下不可裁决**；本轮 6 vs 6 交错仍给出与 harness 相反的符号。建议：小 shape 的裁决要么提高 report 采样数，要么明确「以 harness 同开窗交错 A/B 为准」。 |
| 诊断 | `aiv_vec_ratio` 只能说明「vec 是绑定点」，不能说明是吞吐还是延迟；用 ILP 变体（vec 不变）+ 半 rotate 变体（vec 4.45）才能定性为**吞吐受限**。 |
| 陷阱 | Toolchain：16-bit 向量寄存器在 DSL 侧按 `bfloat16x128`（256 B）建模，但 `vld/vsts` 实际 footprint 是 64 元素（128 B），且 `vselr` 的 16-bit 索引语义未建立（u16 元素索引与 u32 pair-lane 索引产出逐位相同，等价于无重排）。任何「16-bit 双头/去 vcvt」方案在当前组合下不可用。 |
| 陷阱 | TileLang 的 JIT 磁盘缓存会让「改了索引常量」的变体复用旧二进制；同一 shape 的对照实验务必用不同 `TILELANG_CACHE_DIR` 或校验 emit 码，否则会得出「两个不同索引语义结果相同」的错误结论（本轮据此多花了两次迭代）。 |

## 6. Value Point Proposals

| ID | vp_type | 结论 | evidence | repro |
|---|---|---|---|---|
| VP-R9-1 | D | **phi-2 同 tiling 的纯 DMA 地板 = 6.652 µs（96.3% MBU）**；gather ≈0.57 µs、rotate 曝光 ≈0.33 µs，合计 0.79 µs 即当前 7.44 与地板之差。 | §2.1 三组 ablation；`profiles/prod/r9_{copyonly,notbl,dhalf}_phi_r*` | `repro-missing`（需完整 rope kernel） |
| VP-R9-2 | P | **小 tile 的 vec 管道是吞吐受限，不是延迟受限**：完全交错的 2 头独立链让 `aiv_vec_time` 5.25→5.23 µs 而 wall 不动；只有减指令（half-rotate: vec 4.45）才降 wall（−0.33）。 | `r9-ilv2` / `r9-dhalf` 行 + `pipe.py` 输出 | `repro-missing` |
| VP-R9-3 | P（反向） | **「每块 SimdVF 调用次数」不是成本项**：同块数下 3 次→2 次（bt9s18）无收益，生成码里 VF 函数是 `inline`、前言仅 4 条指令。round-8 的 5→3 收益来自子块变高带来的重叠。 | `r9-bt9s18` 行；§0.3 | `repro-missing` |
| VP-R9-4 | D | **gather VF 的线程数直接决定 warp 展开成本**：phi 的 gather 只用 72 lane，`threads=256` 时 8 个 warp 全跑该区域；改成 128 后 emit 码为 4 warp + 每 lane 一次 8 B 读，harness 稳定 −2%（但生产 report 单采样无法裁决）。 | `r9-tg128` / `r9-tg96` / `r9-tg64` 行；§2 设备码 diff | `repro-missing` |
| VP-R9-5 | R | 生产 report 每 case 单采样时，7 µs 级 shape 的噪声 ≈±1.5%，与「差 0.15–0.2 µs（2%）」同量级；小 shape 的 <3% 差异必须用同开窗 harness 交错多次采样中位裁决，且要报出两种口径的符号。 | §1 噪声反解、§4 三口径表 | 流程建议，无代码 |
| VP-R9-6 | D | **能力边界（toolchain）**：`vselr` 无 bf16 256 B 重载；`reinterpret` 要求 bit 宽一致（`uint16x64` vs `bfloat16x128` 会被拒）；16-bit `vlds_norm/vsts_norm` 实际搬 64 元素（128 B）。⇒ 16-bit 双头/去 vcvt 的重排方案在本组合不可实现。 | `r9-pair` / `r9-b16` 的编译日志与诊断输出；§2.3 | `repro: perf_opt/experiments/mkpair.py`、`mkb16.py`（生成器保留） |

---

## 7. 交付与环境

- `perf_opt/RoPEFwdOp.py`（sha `9d97a054…`，= 基线字节）；`perf_opt/RoPEFwdOp_baseline.py`（只读 A/B 对象）
- 实验分支：`perf_opt/RoPEFwdOp_r9_*.py`（ilv2 / gs / gmin / fuse / bt9s18 / bt18s18 / tg64 / tg96 / tg128 /
  tg128gs / tg128tv8 / tg128tv16 / tg32tv16 / tg128st2 / dhalf / notbl / copyonly / diag / pair / b16）
- 数据：`perf_opt/perf_records.jsonl`（26 行：baseline 7 + candidate 12 + final 7）、`perf_opt/workload_inventory.json`
- 原始采集：`perf_opt/profiles/prod/`（harness）、`perf_opt/profiles/experiments/`（pipe/ablation）、
  `perf_opt/profiles/src/`（设备码）、`examples/TileOPs/reports/tileops/` 的 12 个 `*_RoPEFwdOp` report 目录
- 过程日志：`perf_opt/logs/l0/`、`perf_opt/logs/report/`（base_run1..3、final_run1..3、ab_base/final1..3）
- 集成包内核已复核还原到基线 sha `9d97a054…`（report 期间临时换入最终件，跑完 `cp` 回滚并校验）；
  `/tmp/tileops_msprof_*` 已清理。
