# MLADenseBwdOp — Stage 4 残差收尾调优日志（mlad5：块尾 AIV epilogue SIMD 化）

> **⚠ 修正（round 2，2026-11-30）：本文件第 0 节记录的 round-1 winner（SIMD 块尾 cast，sha `83f4be75…`）
> 因 `dk` 尾块 NaN 已回滚，生产体恢复为 `51dc0e81…`（`history_version/_bwd_kernel_pre_simdtail.py`）。
> 第 0 节「已采纳 / dk 逐位不变」的结论仅对生产几何成立，对尾几何不成立，结论作废。
> 事故、生成码取证、带守卫重做与最终决定见文末「## 7. round-2 事故」；最终性能以第 7.5 节为准。**

- 算子：`MLADenseBwdOp`（dense BSHD MLA prefill backward；一次调用 = `Range`×2 + `ZerosLike` +
  `_delta_main` + `_bwd_main` + `_dq_land_main`，共 6 个 launch）。
- 基线（**部署体，唯一合法 A/B 对象**）：`tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py`
  （sha256 `51dc0e816642334376c170bfc075e6260fbaf4696c058ca018ab7b6fff054977`，= 生产已采纳的 A5 旋转 + SIMD epilogue 版）。
  另一轮 +28.7% 报成 −4% 的事故即因拿冻结旧版 `history_version/_bwd_kernel_baseline_v4_pre_v5.py` 当 baseline，本日志全程以
  sha `51dc0e81…` 为准，同 session 交错 A/B、两边 sha 落盘。
- 设计：`mla_dense_bwd_kernel/_bwd_kernel_DESIGN.md`（v4 A5 rotation + v5 记 L0B 容量墙）。
- 平台：`ascend-950pr-9579` / `ascend`，单卡（cube 28 / vector 56，UB 248 KB，L1 512 KB，L0A/B 64 KB，L0C 256 KB）；
  tilelang 0.1.15 / CANN 9.2.1 / compiler 12.3.0。
- 测量口径：**msopprof `Task Duration(us)`**，一次调用一个采集窗口；`T_op` = 窗口内 6 个 launch 之和（与生产报告 `t_op_us` 同口径）。
  采集器 `perf_opt/collect.py`，比对脚本 `verify_parity.py`，记录 `append_records_median.py`（多次取中位）。
  原始采集 `perf_opt/profiles/`，stdout `perf_opt/logs/`。8k ≥3 次交错取中位（跨进程 ±1% 观测），<2% 判平局。
- 本轮任务（用户给定）：8k 实现残差收尾——实测 ~1.39 µs/迭代 vs AIC 字节账地板 1.317 µs/迭代，差 5.8%（0.076 µs/迭代）。
  目标 8k ≤71.0 ms（−4%）/ MFU ≥53.4% / cube ≥0.585；kimi/4k/3k 不回退（≤2%）。硬约束：`dk/dv` 逐位、`dq` 同量级抖动；
  L0 映射、tile（BM=64/BN=96）、A5 旋转、SIMD epilogue 不动；L0 33/33、L1 8/8。

## 0. 结论先行

0.076 µs/迭代的残差**不是每迭代身体的效率问题**，而是**每块固定开销**在 8k（64.3 迭代/块）上的分摊。
逐块回归 `块时长 = 1.2651·n_it + 6.78 µs`（4k，5504 块，残差 std 0.278 µs）⇒ 每块固定开销 **X = 6.78 µs**，每迭代斜率
**1.265 µs**（已低于字节账"地板" 1.317——因为 B 操作数 mte2 与 cube 并行重叠）。**网格级负载均衡已近乎完美（current-order
makespan 9482 vs 理想 9476 ⇒ 0.06%）**，重排/换 grid 无收益。

X 中最大、且可模板级削减的一项是**块尾 AIV epilogue（`dk/dv` 的 cast + GM 写回）**：SIMT 版占 **2.23 µs/块**。
本轮把它改成与 epilogue fast 臂同款的 SIMD 窄化链（`vmuls → vcvt(part=0) → vsts(PK_B32)`），**2.23 → ~0.67 µs/块**，
`dk/dv` 逐位不变。全 case 收益：8k **−1.32% T_op**（74.41→73.43 ms）、4k-bf16 −2.89%、4k-fp16 −2.83%、kimi −1.66%、3k −3.82%；
**无回退**。8k 目标（−4% / MFU 53.4% / cube 0.585）未完全达到：最终 MFU 51.66%、cube 0.535。剩余残差是 key-stationary、
一块一 key-tile、lag-1 调度固有的 per-block init/ramp/drain/dispatch，需跨 key-tile 流水（persistent）或放开 GEMM 形态才可再压，
超出"残差收尾、不动 tile 与 GEMM 形态"的范围（见 §2.4 的定量方向）。

## 1. Baseline（逐 tune workload）

`mlad5` 起点 = 部署体 `perf_opt/_bwd_kernel.py`（sha `51dc0e81…`）。T_op 取中位（8k 3 次交错；4k-bf16 2 次；其余 1 次）。

| workload_id | dtype | T_op(us) | _bwd_main(us) | us/迭代 | MFU | cube | mte1 | mte2 | fixpipe |
|---|---|---|---|---|---|---|---|---|---|
| ds-v3-b2-8k-bfloat16 | bf16 | 74412.7 | 71087.8 | 1.4017 | 50.98% | 0.535 | 0.508 | 0.559 | 0.487 |
| ds-v3-4k-bfloat16 | bf16 | 10421.2 | 9604.6 | 1.4922 | 45.51% | 0.504 | 0.481 | 0.513 | 0.450 |
| ds-v3-4k-float16 | fp16 | 10418.0 | 9603.1 | 1.4920 | 45.52% | 0.504 | 0.481 | 0.513 | 0.451 |
| kimi-k2-8k-bfloat16 | bf16 | 18225.7 | 17413.4 | 1.3734 | 52.03% | 0.541 | 0.515 | 0.531 | 0.477 |
| ds-v2-lite-3k-bfloat16 | bf16 | 3135.0 | 2856.9 | 1.5624 | 42.55% | 0.490 | 0.468 | 0.504 | 0.441 |

（MFU 分母用平台 cube bf16 峰值 378 TFLOP/s，flops 取 manifest roofline 公式；8k 生产报告 51.28% @ 73971.9 µs 与本处 50.98%
差 0.3pp 属 run-to-run，本机略慢。四管道为 `aic_*_ratio` 采样块均值。）

## 2. 残差拆分（先诊断，给数）

### 2.1 方法

`PipeUtilization` 的 `_bwd_main` 每块行给出 `aiv_time(us)`（= 块墙钟时长，AIV 几乎全程驻留）与 `aic_cube/mte1/mte2/fixpipe_time`。
把 4k（B1 S4096 H128，5504 块，`n_it=64−⌊1.5·kn⌋`）逐块时长对 `n_it` 线性回归；并做三支测量探针（`_probe_*`，仅诊断、不交付）
隔离各固定项。

### 2.2 逐块时长回归（4k）

```
块时长 = 1.2651 · n_it + 6.7809   (残差 std 0.278 µs, 5504 块)
```
逐 `n_it` 均值（节选，证明线性、无折点）：

| n_it | blocks | mean_dur | aic_cube | mte2 | fixpipe | dur−cube |
|---|---|---|---|---|---|---|
| 1 | 128 | 7.63 | 0.76 | 1.31 | 0.92 | 6.87 |
| 16 | 128 | 27.00 | 12.10 | 12.17 | 10.78 | 14.90 |
| 32 | 128 | 45.02 | 23.45 | 22.87 | 20.82 | 21.57 |
| 64 | 128 | 87.81 | 48.41 | 49.21 | 42.67 | 39.40 |

⇒ 每块固定 X≈6.8 µs；每迭代斜率 1.265 µs（< 字节账地板 1.317，因 mte2 与 cube 重叠）。**8k 的 64.3 迭代/块把 X 摊成
0.105 µs/迭代**，再扣掉每迭代身体相对"串行地板"的重叠盈余 ~0.03，即得观测残差 0.076 µs/迭代。

### 2.3 固定项拆分（4k 探针，Δmain ÷ 196.6 块/核）

| 残差项 | µs/块 | 探针/证据 | µs/迭代 @8k (÷64.3) | 模板级可消除？ |
|---|---|---|---|---|
| 块首 `k/v/kT` 常驻装载 | **0.82** | `_probe_pinit`（删 3 个装载，mmad/gm2l1 不变） | 0.013 | 部分（kT 已与 F/GA 队列重叠，见 §2.4） |
| 末迭代 drain（最后一个 GB 无 EP 可重叠） | **0.91** | `_probe_pdrain`（删块尾 drain，dk/dv 累加仍活） | 0.014 | 否（lag-1 固有） |
| 块尾 `dk/dv` cast+GM 写回 | **2.23 → 0.67** | `_probe_ptail`（删 SIMT cast+store，keep dual_copy）+ `r1-simdtail` | 0.035→0.010 | **是——本轮已做** |
| 块尾 `dk_c/dv_c` L0C→UB dual_copy（122 880 B） | ~0.84 | 解析：fixpipe active_bw ≈146 GB/s | 0.013 | 否（L0C 不可直写 bf16 GM） |
| `dq` 原子（`set_atomic`+L0C→GM） | **0.03** | `_probe_pnoatomic`（去 set_atomic，保留 copy） | 0.0005 | 否（跨块累加必须，且已可忽略） |
| 首迭代 ramp + 块调度 + 管线等待 | ~1.95 | 回归截距扣除上列；kernel 级 gap 1.35%（9604.6 vs Σ/28 9476） | 0.030 | 否（一块一 tile 的固有 ramp/dispatch） |
| **合计 X** | **6.78** | | **0.105** | 本轮削掉 1.56（tail），余 ~5.2 |

对用户四个诊断点的直接回答：
1. **首/末迭代**：drain 0.91 + ramp ~0.7 ≈ 1.6 µs/块 ÷64.3 = 0.025 µs/迭代 ≈ **1.8%**——**核实并在量级上确认设计自述的 ~1.7%**，但它只是残差的 ~24%。
2. **`asc_sync_wait`**：生成码静态 85 个 `asc_sync_wait/notify` 对（v5 计数 101）。逐条分析后判定：循环体的 wait 全是 AIC↔AIV 的
   RAW/WAR 握手（GA 的 dual_copy→EP；EP 的 dual_copy→GB；GB 的 qT/doT 装载），去掉即破坏正确性；`set_atomic` 已紧贴 dq copy，
   `P_noatomic` 实测仅省 0.03 µs/块 ⇒ **推迟/合并 set_atomic 是无效方向**；合并两个 `dual_copy` 需改 UB 布局（st/dp 与 p16/dsT
   分属 L0C→UB 与 UB→L1 两条路径），改动大且无量化收益。**登记为负向结论（family_no_gain：wait 精简）**。
3. **块级开销**：fill 首装 0.82 + 块尾 2.23（已降至 0.67）+ dq 原子 0.03（dense 的 dq 原子占比 <0.5%，可忽略）。
4. **ramp/drain 的 grid 分摊**：用逐块时长做贪心 list-scheduling（模拟 Ascend 动态派发）：current-order makespan 9482 vs
   理想 Σ/28 = 9476（**仅 0.06% 失衡**），全局 LPT/ tile-major 重排同样 9479–9480。**⇒ 重排/换更小 grid 无收益**，3k 的
   高 per-block 占比只能靠削 X（正是本轮 tail SIMD 让 3k 拿到 −3.82%），不是换 grid。

### 2.4 剩余残差归因（8k 的 4% 为何未达）

最终 X≈5.2 µs/块（tail 降后）在 8k 摊成 ~0.081 µs/迭代 = 5.8% 的实现开销，仍是残差主体。要在 8k 再拿 ~2.7pp（到 −4%）
需再削 ~1.7 µs/块，而剩余可削项全部是**结构固有**：
- 块首 0.82、drain 0.91、L0C→UB dual_copy 0.84、ramp/dispatch ~2.6——均属"一块一 key-tile、lag-1、key 常驻"形态的固定成本，
  只能靠**跨 key-tile 流水（persistent/multi-tile，让 tile t 的 tail 与 tile t+1 的 init 重叠）**摊薄；该改法会改变"每块任务集合"，超出残差收尾范围。
- 另一条更大的方向：**消除 per-iter 冗余的 `qT/doT` GM 装载**。字节账里 `q+do+qT+doT+kT = 118 784 B/迭代`，其中 qT(24 576)+doT(16 384)
  = **40 960 B/迭代 ⇒ 0.144 µs/迭代（≈10%）**。理论上 dK/dV 可直接复用非转置 `q/do`（lag 版本已有 `q_s0/q_s1`、`do_s0/do_s1`）配
  `transpose_B=False`，省掉 qT/doT 的装载与存放。但这会改动 GEMM 的 transpose 形态（用户硬约束"GEMM 形态不动"），且 L0B 的
  nz 朝向需重验，**本轮不做**，作为设计层候选登记（未实证，故不产出 `perf_feedback.md`：结构性收益 ~10% 远小于 [DESIGN_LIMIT] 的 2x 门槛，
  且未与设计假设矛盾，仅为残差进一步压缩的方向）。

## 3. Iteration Log

### Round 1 — 候选 `r1-simdtail`（块尾 SIMD cast）

**现象**（baseline 最新 profile）：块尾 `dk/dv` cast+GM 写回占 2.23 µs/块，是 X 中最大单点；纯 SIMT `T.Parallel` 两次循环
（48×192 + 48×128 元素），并由 `with T.SimtVF` 的进入/退出同步在块末形成一段无法与 AIC 重叠的 AIV 串行尾巴。

**候选优化点**：把该 cast 改成 epilogue fast 臂已验证的 SIMD 窄化链：每个 64-lane fp32 寄存器为一行的 chunk
（`dim_qk/BM=3`、`dim_v/BM=2` 均整除），`vmuls(tail_u, scale) → vcvt(part=0,sat=False) → vsts(out, PK_B32, mask=pset(32))`；
`dk` 的 `*scale` 为纯 fp32 乘（与标量 `x*scale` 逐位同），cast 走与 epilogue 相同的硬件窄化。仅此一处主改动。

**对比表（候选 vs current best，Task Duration(us) 口径）**：

| workload_id | current best T_op | 候选 T_op | Δ | current best main | 候选 main | L0 | dk/dv 逐位 |
|---|---|---|---|---|---|---|---|
| ds-v3-b2-8k-bfloat16 | 74412.7 | **73426.8** | **−1.32%** | 71087.8 | 70103.1 | PASS | 是 |
| ds-v3-4k-bfloat16 | 10421.2 | **10119.6** | **−2.89%** | 9604.6 | 9300.7 | PASS | 是 |
| ds-v3-4k-float16 | 10418.0 | **10123.4** | **−2.83%** | 9603.1 | 9307.0 | PASS | 是 |
| kimi-k2-8k-bfloat16 | 18225.7 | **17922.8** | **−1.66%** | 17413.4 | 17110.2 | PASS | 是 |
| ds-v2-lite-3k-bfloat16 | 3135.0 | **3015.4** | **−3.82%** | 2856.9 | 2738.2 | PASS | 是 |

**8k 交错 A/B（各 3 run，跨进程）**：
- baseline main：70971.5 / 71242.5 / 71087.8 → 中位 71087.8；T_op 74296.2 / 74567.1 / 74412.7 → 中位 74412.7
- 候选 main：70103.1 / 70219.1 / 69971.3 → 中位 70103.1；T_op 73426.8 / 73538.3 / 73294.5 → 中位 73426.8
- 两组区间不重叠（候选 max 73538 < baseline min 74296），增益真实、跨进程 spread <1.1%（> 2% 平局阈，判定有效）。

**精度**：`verify_parity.py` 对 baseline 逐位比较：4k-bf16 / 4k-fp16 / 8k-b2 / smoke-bf16 / smoke-fp16 五 case **dk、dv 全部逐位
相同**（max_abs_diff=0），dq 仅 store-atomic 到达序抖动（max_abs_diff ≤ 9.766e-4，cells_over_tol=0，且 baseline 自比也非逐位）。
**L0 33/33 PASS**（`logs/l0/cand_L0.log`），**L1 8/8 PASS**（`logs/l1/final_L1.log`）。

**winner/rollback**：候选在全部 5 个 tune workload 均提升、无回退、逐位达标 ⇒ **采纳为 current best**，收束为 `perf_opt/MLADenseBwdOp.py`
（与候选字节相同，sha256 `83f4be757e013b6fe9d36e82f027bb34020990a278aff45cb4e675720673480d`）。
（其余方向——wait 精简、drain 批量化、4-tile 展开、grid 重排——见 §2.3/§2.4，均为 `config_no_gain`/`family_no_gain`，不上分支。）

**中止条件**：`plateau`——剩余候选均属结构固有限制（§2.4），继续模板级微调无 >2% 空间。

## 4. Final Summary

### Final Performance Test Data

最终文件 `perf_opt/MLADenseBwdOp.py`（sha256 `83f4be757e013b6fe9d36e82f027bb34020990a278aff45cb4e675720673480d`），
全部时延来自同一最终候选 `final-simdtail` 的 `perf_records.jsonl` 记录（T_op，msoprof Task Duration 中位）。

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---|---|---|
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-b2-8k-bfloat16 | 74412.718 | 73426.813 | final-simdtail |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-4k-bfloat16 | 10421.171 | 10119.578 | final-simdtail |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-4k-float16 | 10418.026 | 10123.362 | final-simdtail |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | kimi-k2-8k-bfloat16 | 18225.726 | 17922.770 | final-simdtail |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v2-lite-3k-bfloat16 | 3134.996 | 3015.374 | final-simdtail |

### 4.2 逐 case 前后（T_op / main / us迭代 / MFU / 四管道）

| case | T_op b→f | main b→f | us/it b→f | MFU b→f | cube b→f | mte1 | mte2 | fixpipe |
|---|---|---|---|---|---|---|---|---|
| ds-v3-b2-8k | 74412.7→73426.8 (−1.32%) | 71087.8→70103.1 (−1.39%) | 1.4017→1.3823 | 50.98→51.66% | 0.535→0.535 | 0.508/0.507 | 0.559/0.558 | 0.487/0.487 |
| ds-v3-4k-bf16 | 10421.2→10119.6 (−2.89%) | 9604.6→9300.7 (−3.16%) | 1.4922→1.4450 | 45.51→46.86% | 0.504→0.504 | 0.481/0.480 | 0.513/0.511 | 0.450/0.450 |
| ds-v3-4k-fp16 | 10418.0→10123.4 (−2.83%) | 9603.1→9307.0 (−3.08%) | 1.4920→1.4460 | 45.52→46.85% | 0.504→0.503 | 0.481/0.479 | 0.513/0.511 | 0.451/0.450 |
| kimi-k2-8k | 18225.7→17922.8 (−1.66%) | 17413.4→17110.2 (−1.74%) | 1.3734→1.3495 | 52.03→52.91% | 0.541→0.540 | 0.515/0.514 | 0.531/0.530 | 0.477/0.477 |
| ds-v2-lite-3k | 3135.0→3015.4 (−3.82%) | 2856.9→2738.2 (−4.16%) | 1.5624→1.4975 | 42.55→44.24% | 0.490→0.490 | 0.468/0.468 | 0.504/0.503 | 0.441/0.442 |

AIC 四管道 ratio 基本不变是预期的：被削的是 **AIV** 的 cast+store（块尾），AIC 忙时/采样块不变，时长下降对 AIC ratio 无影响。

### 4.3 结论与偏差

- **达到**：kimi/4k/3k 全部不回退且提升（−1.66%…−3.82%）。`dk/dv` 全 case 逐位、`dq` 同量级抖动；L0 33/33、L1 8/8。
- **未达到**：8k 目标 ≤71.0 ms / MFU ≥53.4% / cube ≥0.585。实际 T_op 73.43 ms（−1.32%）、MFU 51.66%、cube 0.535。
  残差定量归因见 §2——剩余 ~5.2 µs/块的固定开销是"一块一 key-tile + lag-1 + key 常驻"形态的固有成本；要跨过 −4% 需
  persistent/跨 tile 流水（改任务集合，越界）或消除 qT/doT 冗余装载（改 GEMM transpose 形态，越界）。
- **中止原因**：`plateau`（剩余候选均为结构固有，无 >2% 模板级空间）。

### 4.4 smoke/skip

| workload | 结论 |
|---|---|
| mla-dense-bwd-smoke-bfloat16 | 精度仅回归：dk/dv 逐位、dq 1.526e-05（0 超容差）—— PASS |
| mla-dense-bwd-smoke-float16 | 精度仅回归：dk/dv 逐位、dq 6.104e-05（0 超容差）—— PASS |
| skipped | 无（本算子 benchmark 无 skip 案例） |

## 5. Skill Retrospective

**流程问题**
1. baseline 身份事故反复：本轮严格以 sha `51dc0e81…` 为准并全程落 sha，但 `perf_opt/__init__.py` 文档仍写 md5 `dbc75010`（旧 v4），
   与实际部署体（v4+SIMD）不一致，易误导下一轮拿错 baseline。建议 Stage 4 结束时把部署体 sha 写进 `perf_opt/__init__.py` 并在
   `opt_log` 顶部固定"baseline sha"字段。
2. 残差"地板"口径需先证伪：任务给的 1.317 µs/迭代是"串行相加"的偏保守地板；实测每迭代斜率 1.265 已低于它，真正残差全在 per-block。
   建议 Stage 4 第一步做逐块时长回归（`aiv_time` vs `n_it`），把残差先分解成"斜率/截距"，否则会在每迭代身体上空转。
3. 负载均衡常被误判为残差源：贪心 list-scheduling 复算即可 5 分钟否定"重排 grid"方向（本轮 0.06%）。

**Value point proposals**
- **P (`vp_type=P`) 块尾 epilogue SIMD 窄化（慢→快关键代码）**：`evidence`=8k main 71087.8→70103.1（−1.39%）、tail 2.23→0.67 µs/块、
  dk/dv 逐位；`toolchain_stamp`=CANN9.2.1/tilelang0.1.15/compiler12.3.0；
  `repro`=`tilelang-ascend/knowledge/patterns/repro/` 待补最小 diff（`vmuls→vcvt(part=0,sat=False)→vsts(PK_B32,mask=pset(32),extent=BM)` 对照
  SIMT `T.Parallel cast`，sentinel 断言稠密 + 逐位断言）。回写位置：本日志 §3 + `perf_opt/MLADenseBwdOp.py`。
- **D (`vp_type=D`) 逐块时长回归=残差分解法**：`evidence`=4k `dur=1.2651·n_it+6.7809`（残差 std 0.278）、探针 init 0.82/drain 0.91/tail 2.23/atomic 0.03 µs/块、
  负载均衡 0.06%；`toolchain_stamp` 同上；`repro`=`collect.py`（`PipeUtilization` 逐块 CSV + 回归/贪心调度脚本）待补。
  回写位置：§2。
- **R (`vp_type=R`) Stage 4 残差收尾前置"斜率/截距"分解门槛**：进入残差调优前必须先用逐块时长回归把残差拆成"每迭代斜率"与"每块截距"，
  再决定优化方向；避免在"每迭代身体"上与已重叠的地板空转（本轮教训）。`evidence`=本轮 §2；`repro`=n/a（流程建议）。
- **C (`vp_type=C`) 案例索引**：`MLADenseBwdOp` 块尾 AIV cast+store 是 key-stationary lag-1 dense bwd 的最大可削固定项（约占 X 的 33%），
  SIMD 窄化可稳拿 ~1.3–3.8%；同族 `_dq_land_kernel` 的 `vcvt+vsts PK_B32` 是同一硬件路径。`evidence`=本轮全表。

（`perf_feedback.md` 未产出：本轮非"设计层 2x 天花板"、亦未与设计假设矛盾，仅参数/模板级残差收尾，不满足 [DESIGN_LIMIT] 双门槛。）

## 生产采纳与验收（merged，2026-11-30）

**采纳动作**（只动 `perf_opt/_bwd_kernel.py` + 备份，集成包无其它新增）
- 备份：`.../mla_dense_bwd_kernel/history_version/_bwd_kernel_pre_simdtail.py` ← 原 `perf_opt/_bwd_kernel.py`
  sha256 `51dc0e816642334376c170bfc075e6260fbaf4696c058ca018ab7b6fff054977`（= 基线，未改）。
- 覆盖：`perf_opt/_bwd_kernel.py` ← `examples/mla_dense_bwd_perf5/perf_opt/MLADenseBwdOp.py`
  → **sha256 `83f4be757e013b6fe9d36e82f027bb34020990a278aff45cb4e675720673480d`**（与交付件字节相同）。
- `inspect.signature(_bwd_kernel)`：9 个位置参数顺序 = `batch, heads, dim_qk, dim_v, dense_seqlen_q,
  dense_seqlen_kv, is_causal, scale, dtype`；随后 `a2_fast=True`、`n_versions=2` —— 与源工厂契约一致。✅
- wrapper（`mla_dense_bwd.py`）的 baseline/perf_opt 切换块已指向 `perf_opt._bwd_kernel`，本次覆盖即生效，**wrapper/op/manifest/test/bench 均未改**。

**回归（cwd `examples/TileOPs`）**：`pytest tests/ops/test_mla_dense_bwd.py -q` → **10 passed**（154 s）。

**单算子报告（`tileops.reporting.cli run --op MLADenseBwdOp --prof-mode msprof`，2 次）**
- run-id：`20261130_033306_088810_MLADenseBwdOp`、`20261130_033716_295528_MLADenseBwdOp`
- 两次均 `status=passed`、`invalid=0`、`profiler_valid=True`、`invalid_reason=null`。
- 逐 case（两次取中位；`t_op_us` = 6 launch 之和，MFU 取报告 `acceptance.value`（t_op 口径），cube 取该次报告自带
  `_bwd_main_kernel/PipeUtilization` 的 `aic_cube_ratio` 均值）：

| case | dtype | t_op_us | MFU | cube | bwd_main | delta | dq_land | ZerosLike |
|---|---|---|---|---|---|---|---|---|
| ds-v3-b2-8k | bf16 | 72983.4 | 51.98% | 0.534 | 69703.8 | 716.3 | 1602.6 | 956.1 |
| ds-v3-4k | bf16 | 10101.9 | 46.95% | 0.503 | 9304.2 | 186.1 | 400.5 | 206.5 |
| ds-v3-4k | fp16 | 10106.2 | 46.93% | 0.503 | 9306.4 | 187.1 | 400.1 | 208.8 |
| kimi-k2-8k | bf16 | 17912.5 | 52.94% | 0.540 | 17111.9 | 187.6 | 402.3 | 206.2 |
| ds-v2-lite-3k | bf16 | 3014.2 | 44.26% | 0.490 | 2740.0 | 71.8 | 150.3 | 47.5 |

（报告实测峰值 370.5 TF/s，`acceptance.value_measured` 更高 1.05pp：8k 53.04%。`acceptance` 的 90% 目标为占位阈值，
5 case 均 `failed` 但 `status` 仍 `passed`、`invalid=0`——与本轮验收要求一致，非性能回退。）

**对期望值**：8k ≈73.4 ms → 实测 **72.98 ms**（略优，跨进程 ±3% 内）、MFU ≈51.7% → 51.98%；4k ≈10.12 → **10.10**；
3k ≈3.02 → **3.014**；kimi ≈17.92 → **17.91**。**无回退**（相对采纳前各 case 持平或更优）。

**git 状态**：集成包 `perf_opt/` 仅 `_bwd_kernel.py` 为本轮改动（另 `_dq_land_kernel.py` 为本轮前既有改动，未触碰）；
新增仅 `history_version/_bwd_kernel_pre_simdtail.py` 一个备份文件。

---

## 7. round-2 事故：SIMD 块尾在尾块产生 `dk` NaN（回滚 + 带守卫重做）

### 7.1 事实与复现（先回滚，再讨论优化）

round-1 采纳的 SIMD 块尾 cast（`perf_opt/_bwd_kernel.py` sha `83f4be75…`）在**尾几何**上让 `dk` 出现
**非确定 NaN**；`dv`/`dq` 干净，内块（非最后一个 key tile）与回滚版逐位相同。复现（`probe_nan_tail.py`，
`logs/nanfix/simdtail_repro.log`）：

```
[probe]simdtail  B=1 S_q=1008 S_kv=1008 H=1 causal=1 | nonfinite dk=9216 dv=0 dq=0 | runs SAME
         dk bad rows n=48 tiles={10: (960, 1007)} | vs-ref dk=ulp=inf dv=SAME dq=SAME
```

坏区就是**网格里最后一个 key tile**（tile 10 = kv 960..1055，有效 960..1007）的全部 48 行 × 192 列 = 9216 个 cell。
三个不同 seed（`seed` 1/2/3）坏 cell 数完全相同 ⇒ **与输入数据无关**；同进程两次运行逐位相同（`runs SAME`），
跨进程/跨几何位置不同 ⇒ 上一个采纳轮里"生产 10/10 + 门禁全过"没抓到它（生产 3k/4k/8k/kimi 恰好干净）。

**坏值不是算术 NaN，而是同一 bit pattern 的残留字**：坏区 9216 个 cell 只有 **1 种**取值 `0x7fff`
（`u = dk[...].view(int16)`，唯一模式计数 = 1）= bf16 截断的 fp32 `0x7fffffff`；相邻正常 tile 的 `dk`
是正常数值。⇒ `out_k` 侧拿到的是**未初始化的 fp32 暂存**，不是 `exp/mul` 算出来的 NaN。

### 7.2 回滚与验证（gate a）

1. `perf_opt/_bwd_kernel.py` 恢复为 `history_version/_bwd_kernel_pre_simdtail.py`
   （sha `51dc0e81…`；本轮改动前的 SIMD 块尾快照另存 `history_version/_bwd_kernel_simdtail_83f4be75.py`）。
   任务侧同源副本 `perf_opt/MLADenseBwdOp.py` 同步回滚（同一 sha）。
2. 复现几何 `S=1008, B=1, H=1`：`nonfinite dk=0 dv=0 dq=0`，两个进程独立运行 `crc` 相同、同进程两次逐位相同
   （`logs/nanfix/rollback_s1008.log`）。
3. 回滚版在 12 个几何上与**自身**逐位相同；与回滚版对拍时，SIMD 版所有"干净"几何 `dk/dv` **逐位相同**、
   `dq` 只有 atomic 到达序抖动（rel ≤ 1.4e-8）⇒ 差异被完整归因到 SIMD 块尾这一处。

### 7.3 根因取证（生成码，不是手算）

用 `get_kernel_source()` 在**同一几何**（`S=1008`）导出三个版本的 CCE（`profiles/nanfix/{pre,simd,guard}_1008.cce`）：

* **(1) "extent 用了整块常量而实际 n 更小 ⇒ 越界" 这个假设被生成码否证。** SIMD 块尾是**行内**的，行数是常量 48，
  没有运行期行数参与：

  ```
  for (_i = 0; _i < 48; ++_i) {                        // 常量 48 = _HN，不是运行期 n
    for (_c = 0; _c < 3; ++_c)                          // 192 / _BM(64) = 3 个 chunk
      vsts_pack_b32(vcvt( vmuls( vlds_norm<float>(&buf[(_i*192 + _c*64)]), scale ) ),
                    &buf_bf16[(_i*192 + _c*64) + 30720], 0, _m32t);   // out_k 行内 3×64 = 192 列
    for (_c = 0; _c < 2; ++_c)                          // 128 / 64 = 2
      vsts_pack_b32(vcvt( vlds_norm<float>(&buf[(_i*128 + _c*64) + 9216]) ),
                    &buf_bf16[(_i*128 + _c*64) + 52224], 0, _m32t);
  }
  ```

  与它同一条语句里的**写回**才是带运行期行数的（`min(48, max(S_kv - sid*48 - n0, 0)) * 384`），块尾 cast 本身
  没有任何越界量；`dv` 用**同形指令**（2 chunk）且逐位正确，也印证了这一点。
* **(2) 唯一真实的码级差异是 UB 分配计划平移 +24,576 B**：`out_v` 从 byte 79,872 → 104,448，`st_u1/dp_u1` 改放到
  79,872..104,448，`lse_u/dlt_u` 129,536 → 154,112。语句、语句顺序、同步计数（85 notify / 85 wait）与**全部
  intra-core event id 完全一致**（逐条比对 `asc_sync_intra_arrive/wait`）。容量仍远低于 UB 253,952 B（≈155 KB）。
* **(3) 带守卫实验反证"cast 是凶手"**：把最后一个 key tile 整块回落到原 SIMT cast 后，生成码确实是

  ```
  if (block_idx < 10)  _bwd_main_kernel_simd_vf_2(buf);     // 内块：SIMD
  if (block_idx == 10) asc_vf_call<_bwd_main_kernel_simt_vf_2>(dim3(128), buf);  // 末块：原 SIMT
  ```

  而结果**仍是**同样的 `0x7fff` 坏区、且 `dk` 的 crc 与**未加守卫**的 SIMD 版**完全相同**（S=1008 seed1：
  `crc dk=515bd424`，`logs/nanfix/guard_1008.log`）⇒ 垃圾值在 cast 执行**之前**就已经在 `tail_u`/`dk_c` 里了，
  块尾 cast 只是把它如实窄化。

**结论**：这是 SIMD 块尾指令序列**间接**引入的（它改变了 UB 分配计划），在特定 `S` 下让**最后一个 key block** 的
dK 暂存拿到 `0x7fffffff` 残留（planner/调度层缺陷），**不是** `vcvt/vsts` 的 extent 语义错误，也不可能用
"尾块回落 SIMT" 这类源码守卫消除（上面 (3) 已实测）。逐条排除记录：`extent` 假设（否证）、`vcvt/vsts` 越界（否证，
`dv` 同形且正确）、事件 id/同步缺失（否证，逐条一致）、UB 容量溢出（否证，≈155 KB < 248 KB）。

### 7.4 带守卫重做（gate a/b）

守卫版本 `perf_opt/_bwd_kernel_simdtail_guarded.py`（sha `47a34b63…`，**未进集成包**）：
`if n0 + _BN < seq_kv: SIMD else: 原 SIMT`（比"整块"更严：**严格内部块**才走 SIMD，因为实测末块即使是**整块**也不安全：
`S_kv=1056=11*96` 失败、`S_kv=2016=21*96` 干净）。

* (a) `S=1008 B=1 H=1`：**仍有 9216 个非有限 cell**（crc 与未守卫版相同）⇒ **gate a 不通过**。
* (b) 守卫版未再跑尾块扫描（(a) 已失败）；扫描本身在**回滚版**上全绿（下表），证明扫描口径有效。

| `S_kv` (B=1,H=1,causal) | SIMD 版 dk 非有限 cell | 与回滚版对拍 | 备注 |
|---|---:|---|---|
| 992 | 0 | dk/dv SAME, dq SAME | |
| 1000 | 7680 (40×192) | dk ulp=inf | |
| 1008 | 9216 (48×192) | dk ulp=inf | 复现几何；H=2、H=4 同样 9216 |
| 1016 / 1024 | — / 0 | — / SAME | 1024 干净 |
| 1032 | 13824 (72×192) | dk ulp=inf | |
| 1040 | 15360 (80×192) | dk ulp=inf | |
| 1056 | 18432 (96×192) | dk ulp=inf | **末块是整块，仍失败** |
| 2016 | 0 | dk/dv SAME | 末块整块，干净 |
| 2048 / 2080 | 0 | dk/dv SAME, dq rel≤1.2e-8 | |
| 3072/4096/8192（生产） | 0（历史实测 + 本轮 2 次生产报告 10/10） | — | 生产几何恰好干净 |

### 7.5 候选 vs current best 对比表（同口径：生产报告 `t_op_us`，2 次取中位）

| candidate | sha | 8k T_op | 4k-bf16 | 4k-fp16 | kimi-8k | 3k | 8k cube / MFU | L0/pytest | 结论 |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| **rollback（current best = final）** | `51dc0e81` | **74215.3** | **10411.3** | **10410.0** | **18218.4** | **3132.9** | 0.5349 / 51.11% | 10/10 + L0 全绿 | **保留** |
| r1-simdtail（被拒） | `83f4be75` | 72983.4 | 10101.9 | 10106.2 | 17912.5 | 3014.2 | 0.5347 / 51.98% | 生产 10/10，**尾几何 NaN** | 回滚 |
| r1-simdtail + 守卫 | `47a34b63` | 未测（gate a 失败） | — | — | — | — | — | **S=1008 dk 9216 NaN** | 放弃 |

回滚的代价（同 harness，round-1 已采纳行 vs 本轮 2 次报告）：8k **+1.69%**、4k-bf16 **+3.06%**、4k-fp16 **+3.01%**、
kimi **+1.71%**、3k **+3.94%**（即 round-1 声称的收益全部退还）。

### 7.6 最终决定

**保留回滚版（sha `51dc0e81…`），不采纳 SIMD 块尾，也不采纳任何带守卫的变体。** 理由：（i）(a)(b) 两个正确性门槛
在带守卫版本上就不通过，第 3 步（2 次生产报告 + 4 case 精度 + L0/L1 + 不比回滚差）没有资格进入；（ii）守卫本身
已被实验证明无效（7.3(3)），继续加条件只是把未定位的 planner 缺陷藏到更多几何之外；收益 1.7–3.9% 不值得为
"静默 `dk` NaN（只污染权重梯度、生产几何还测不到）"冒险。

回滚版的健康度（本轮实测）：2 次生产报告 `status=passed`、correctness **10/10**、5 个 case 各 5 个 op 全部捕获
（`captured_op_count=5`、`sample_count=6`，无 invalid）；`_bwd_kernel.py --level L0` 全绿（`logs/nanfix/rollback_L0.log`）。

### 7.7 记录（append-only）

* `perf_records.jsonl` 新增 5 行 `round=2, candidate_id=rollback_p0_nan, parent_id=final-simdtail, phase=merged`
  （artifact `MLADenseBwdOp.py` = `_bwd_kernel.py`，sha `51dc0e81`；`duration_us` 为两次生产报告 `t_op_us` 中位）；
  本轮 round-1 的 `final-simdtail` 行保留不改（历史事实）。
* `workload_inventory.json`：5 个 tune workload 的 `tuning_status` 由 `winner_merged` 改为 **`merge_blocked`** 并在
  `reason` 写明事故与回滚；2 个 smoke 记 `precision_pass=true`。
* 证据：`profiles/nanfix/{pre,simd,guard,simd_2016}_1008/2016.cce`（生成码）、`logs/nanfix/*.log`（探针与 L0）、
  探针 `perf_opt/probe_nan_tail.py`、记录脚本 `perf_opt/append_rollback.py`。

### 7.8 复盘（value points）

* **D（实测数据）**：SIMD 块尾的失败集合 = 末 key block；坏值 = 单一 `0x7fff`（fp32 `0x7fffffff`）残留；与 seed 无关；
  末块是整块也会失败（1056）；带守卫仍复现且 crc 与未守卫版相同。→ 证据三件套：`logs/nanfix/{sweep1,sweep2,guard_1008}.log`
  + `profiles/nanfix/*.cce`。
* **P（门禁方法）**：**任何"只改尾块/边界路径"的优化，必须先过"尾几何扫描"再进生产报告**。扫描口径：`S_kv` 取块大小
  整数倍 ±{8,16,32,64}、`B=H=1` 与 `B=1,H=4` 两档、每几何 2 个 seed，检查 `dk/dv` 非有限 cell + 与上一版逐位对拍。
  本轮 12 个几何里生产 4 个 case 全绿而尾几何 7 个失败——**生产几何全绿不能替代尾几何扫描**。
* **R（流程规则）**：Stage 4 的"生产 10/10 + report passed"不能作为尾路径正确性的充分证据；`dk` 类输出要用
  "非有限 cell 计数"独立断言（`max_diff`/`allclose` 在全 NaN 行上仍可能被均值掩盖）。
* **C（案例索引）**：MLA-dense-bwd / SIMD 块尾 0x7fff NaN —— 生成码逐条否证 extent/越界/同步假设的取证模板。
