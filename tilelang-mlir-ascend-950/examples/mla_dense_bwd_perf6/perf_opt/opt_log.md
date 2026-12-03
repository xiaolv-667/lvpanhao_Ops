# MLADenseBwdOp — Stage 4 task perf6：持久化 grid + 轮转取号（移植 SharedExpert R6）

- 算子：`MLADenseBwdOp`（dense BSHD MLA prefill backward；一次调用 = `Range`×2 + `ZerosLike` +
  `_delta_main` + `_bwd_main` + `_dq_land_main`，共 6 个 launch）。
- 基线（唯一合法 A/B 对象）：`tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py`，
  sha256 **`51dc0e816642334376c170bfc075e6260fbaf4696c058ca018ab7b6fff054977`**（回滚后的 A5 旋转 + SIMD
  P/dS epilogue 版；**不是** `83f4be75…`，那个的 dk 尾块 NaN 已拒收）。每次 A/B 前重算 sha 并落盘。
- 设计：`mla_dense_bwd_kernel/_bwd_kernel_DESIGN.md`（v4 A5 rotation / v5 L0B 容量墙）。
- 平台：`ascend-950pr-9579`（cube 28 / vector 56，UB 253 952 / L1 524 288 / L0C 262 144 / L0A 64 Ki / L0B 64 KiB）、
  tilelang 0.1.15 / CANN 9.2.1 / compiler 12.3.0，单卡。
- 测量口径：**msopprof `Task Duration(us)`**，一次调用一个采集窗口；`T_op` = 窗口内 6 个 launch 之和
  （与生产报告 `t_op_us` 同口径），`main` = `_bwd_main_kernel`。8k/4k/3k 均 **3 次跨进程交错 A/B 取中位**
  （`ab_bench.py`：每 rep 先 base 后 cand，spread 全部 ≤0.6%）。原始采集 `perf_opt/profiles/`，
  stdout `perf_opt/logs/`。阈值：<1.5% 判平局（本任务 brief），<3% 为 skill 噪声阈值。
- 任务目标（用户给定）：**8k ≤72.5 ms（−2.5%）、MFU ≥52.4%**；kimi/4k/3k 不回退（≤1.5%）。
  硬约束：`dk/dv` 与基线逐位相同、尾几何扫描先于性能采集、L0 33/33、L1 8/8、tile / GEMM 形态 / L0 映射不动。

## 0. 结论先行

| 项 | 结果 |
|---|---|
| 逐 case `T_op` | 8k **74383.0 → 74350.2（−0.04%）**｜4k-bf16 **10431.0 → 9962.6（−4.49%）**｜4k-fp16 **10426.8 → 9963.0（−4.45%）**｜kimi-8k **18228.7 → 18115.0（−0.62%）**｜3k **3138.0 → 3149.9（+0.38%）** |
| 8k 目标 ≤72.5 ms | **未达**：最终 74.35 ms（目标差 −2.5%）；MFU 51.00 → 51.02%（目标 52.4% 未达） |
| 持久化在 8k 是否有效 | **无效（+1.09% 回退）**：无条件 28 块版 8k 75328.1 µs；因此最终版用**实测 band 门控**在 8k 关闭持久化（关闭后 8k = 基线 ±0.04%） |
| 每块固定开销 `c` | 4k：**6.79 → 4.21 µs/块任务**（逐块回归；wall 差分复算 2.38 µs/任务）；kimi 5.17；3k 4.63；**8k 反向 7.67（回退）** |
| 块/核 数 | 8k 22 016 tile / 28 核 = 786.3；4k & kimi 196.6；3k 73.1；持久化时每块走 196.6 / 786.3 个 tile |
| 尾几何扫描 | **216/216 cell PASS**（24 个 S_kv × B{1,2} × H{1,128} × 2 seed = 192，加 H=4 的 24 个补点）：非有限 cell 0、两次运行逐位一致、`dk/dv` 与基线**逐位相同（ULP 0）** |
| `dk/dv` 逐位 | **是**：5 个生产 workload + 非因果 + 2 个 smoke，`dk/dv` max_abs_diff = 0，`dq` 仅 atomic 到达序抖动（≤9.77e-4，0 cell 超容差） |
| 是否回退 | 4k/kimi 提升；8k −0.04%（平局）；**3k +0.38%**（在允许的 1.5% 内，但非零，来源是 `T.serial(1)` 包装路径，见 §5.3） |
| 中止条件 | 8k 记 `plateau`（两个持久化变体均回退：28 块 +1.09%、111 块四波 +4.48%；`c` 的第一性归因已闭合到 AIC-MTE2 装载效率，剩余方向——key 双缓冲预取需 2× 任务体复制、GEMM 形态冻结——不在本轮约束内）；其余 workload 记 `success`。所有 tune workload 均有结论、最终全量复测完成 |

**一句话**：持久化 grid 在 4k/kimi（196 tile/核）上把每块固定开销从 6.8 µs 压到 4.2–5.2 µs，换来 −4.5%/−0.6%；
在 8k（786 tile/核）上 AIC 的 MTE2 装载时间反而 +9.4%、整核 −1.1%，是**实测回退**，所以最终产物按实测 band
（128–200 tile/核）门控，8k 走原 `grid = tiles` 路径，目标未达成。

## 1. Baseline（本次实测，逐 tune workload）

`perf_records.jsonl` 的 `phase=baseline`（`candidate_id=baseline-prod-a5-simd`），3 次交错中位。

| workload_id | dtype | T_op(us) | main(us) | us/迭代 | MFU | cube | mte1 | mte2 | fixpipe | tile/核 |
|---|---|---|---|---|---|---|---|---|---|---|
| ds-v3-b2-8k-bfloat16 | bf16 | 74383.0 | 71062.1 | 1.4012 | 51.00% | 0.5351 | 0.5078 | 0.5585 | 0.4871 | 786.3 |
| ds-v3-4k-bfloat16 | bf16 | 10431.0 | 9608.8 | 1.4928 | 45.47% | 0.5042 | 0.4806 | 0.5129 | 0.4505 | 196.6 |
| ds-v3-4k-float16 | fp16 | 10426.8 | 9607.6 | 1.4927 | 45.48% | 0.5042 | 0.4805 | 0.5128 | 0.4505 | 196.6 |
| kimi-k2-8k-bfloat16 | bf16 | 18228.7 | 17414.7 | 1.3735 | 52.02% | 0.5406 | 0.5145 | 0.5310 | 0.4773 | 196.6 |
| ds-v2-lite-3k-bfloat16 | bf16 | 3138.0 | 2858.6 | 1.5633 | 42.51% | 0.4898 | 0.4674 | 0.5026 | 0.4412 | 73.1 |

与用户给的生产值（8k 74 315 / kimi 18 217 / 4k 10 412 / 3k 3 133 µs）在 0.1–0.2% 内一致（同机同口径复现）。
MFU 分母：平台 cube bf16 峰值 378 TFLOP/s，flops 取 manifest `MLADenseBwdOp.roofline`。

## 2. 残差账复核（先诊断）

用 `block_regress.py` 读 `PipeUtilization` 的逐块 `aiv_time(us)`，对 4k（5504 块，`n_it = 64 − ⌊96kn/64⌋`）回归：

```
baseline: 块时长 = 1.2652 · n_it + 6.7904   (残差 std 0.278 µs, 5504 块)
```

与上轮实测 `1.2651·n_it + 6.78` 完全一致 ⇒ 本轮的残差账（X = 6.78 µs/块，其中块首装载 0.82、drain 0.91、
块尾 L0C→UB dual_copy 0.84、dq 原子 0.03、ramp+dispatch+管线等待 ~1.95–2.6）可直接引用。
持久化要打的就是最后那一项（每块一次 → 每 196.6 块一次）。

## 3. Tail-geometry 扫描（强制门，先于任何性能采集）

上一轮 SIMD 块尾的事故（`dk` 在最后一个 key 块上整片 bf16 `0x7fff`，只在部分 `S_kv` 出现、与数据无关）
说明"生产 shape 通过"不能替代尾几何扫描。本轮先用 `tail_scan.py` 扫完再采集：

| 维度 | 取值 |
|---|---|
| `S_kv` | `96k ± {8,16,32,64}`，k = 1（小）/ 8（中）/ 86（大）⇒ 24 个 `S_kv`：32…160、704…832、8192…8320 |
| `B` / `H` / seed | B∈{1,2} × H∈{1,128} × 2 seed（192 cell）；H=4 另在每 k 的 `96k−8`、`96k+32` 上补 24 cell |
| 断言 | ① 非有限 cell = 0；② 候选两次运行 `dk/dv` **逐位**一致；③ 候选 vs 基线 `dk/dv` **逐位**（ULP ≤ 1 门槛，实测 0） |

结果：**216/216 PASS**（`logs/tailscan/scan_h1128.json` 192 cell，`logs/tailscan/scan_h4.json` 24 cell；
`scan_h1128.log` / `scan_h4.log`；总 6213 s）。

- 每个 cell 都是"候选 ×2 + 基线 ×1"同一输入的三次 launch，`dq_gap` 最大 1.22e-04（atomic 到达序，0 超容差）。
- 输入用真实量级的合成统计（`lse ≈ log(visible)`、`delta ~ N(0, D_v)`）：A/B 两侧吃同一份输入，而这类失败
  是几何驱动的、与数据无关；生产 shape 的 `verify_parity.py` 用的是真实统计。
- **覆盖差异（如实记录）**：`H=4` 没有做满 24 个 `S_kv`，只做了 6 个（每个 k 的 `96k−8`/`96k+32`），
  理由是每个 `(S_kv,B,H)` 都是一次独立 JIT 编译（~25 s/几何），满网格 144 个几何 ≈ 2 h；`H=4` 在结构上
  被 `H=1`（grid < 28…86）与 `H=128`（grid 最大 22 016）两端夹住，`S_kv` 扫（上轮真正出问题的那一维）是完整的。
- 该扫描是在**无条件持久化版 c1** 上跑的：c1 的持久化路径覆盖了全部 grid 取值（1…22 016 tile），
  是最终产物（只在 128–200 tile/核 打开持久化）的**超集**，因此对其持久化代码路径同样有效；
  最终产物里 8k/3k 走的 `grid = tiles` 路径由 §5.3 的 L0/L1/parity 覆盖。

## 4. Iteration Log

### Round 1 — 分支 `r1-persist-all`（无条件持久化 28 块，c1）

**现象**（baseline 最新 profile）：逐块回归把残差全部归到截距 `c = 6.79 µs`；8k 每核 786 个 tile，
`c` 摊成 0.105 µs/迭代（≈7.5% 实现开销），其中 ramp+dispatch+管线等待 ~1.95–2.6 µs/块是唯一未动过的一项。
SharedExpert 的实测（`c` 降 45–100%）说明"块级不变量提到任务循环外 + 轮转取号"能吃掉这一项。

**候选优化点（单一）**：`grid = tiles` → `grid = 28`，`pid = bid + w*28` 轮转；L1/L0/UB 缓冲与 `sid` 留在任务
循环外；每任务重算 `n0`/`loop_st`/`n_it`/drain 奇偶（A5 旋转的每块起点不变）。
`dk/dv` 写回语义、`dq` 原子、五条 GEMM 形态、tile 全部不动。

**对比表（候选 vs current best = baseline；平台时延口径，3 次交错中位）**

| workload_id | tile/核 | current best T_op | 候选 T_op | Δ | current best main | 候选 main | cube | mte1 | mte2 | fixpipe | L0 | dk/dv |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ds-v3-b2-8k-bfloat16 | 786.3 | 74383.0 | 75328.1 | **+1.09%** | 71062.1 | 72006.7 | 0.5351→0.5585 | 0.5078→0.5197 | 0.5585→**0.6512** | 0.4871→0.5190 | PASS | 逐位 |
| ds-v3-4k-bfloat16 | 196.6 | 10431.0 | **9961.7** | **−4.49%** | 9608.8 | 9141.7 | 0.5042→0.5373 | 0.4806→0.5085 | 0.5129→0.5503 | 0.4505→0.4797 | PASS | 逐位 |
| ds-v3-4k-float16 | 196.6 | 10426.8 | **9959.3** | **−4.45%** | 9607.6 | 9141.0 | 0.5042→0.5373 | 0.4805→0.5085 | 0.5128→0.5502 | 0.4505→0.4798 | PASS | 逐位 |
| kimi-k2-8k-bfloat16 | 196.6 | 18228.7 | **18122.5** | **−0.62%** | 17414.7 | 17311.8 | 0.5406→0.5679 | 0.5145→0.5351 | 0.5310→0.5703 | 0.4773→0.4999 | PASS | 逐位 |
| ds-v2-lite-3k-bfloat16 | 73.1 | 3138.0 | 3152.5 | **+0.49%** | 2858.6 | 2874.9 | 0.4898→0.5226 | 0.4674→0.4915 | 0.5026→0.5613 | 0.4412→0.4701 | PASS | 逐位 |

**逐块回归（c1 的 28 个块，`dur = a·N + c_block`，`N` = 该块所有任务的 `n_it` 之和）**

| case | 拟合 | 每任务固定开销 | 每核任务数 | 块时长 max/mean |
|---|---|---|---|---|
| 4k-bf16 | 1.2794·N + 828.23（resid 28.9 µs） | **4.21 µs**（基线 6.79 ⇒ −38%） | 196.6 | 1.008 |
| kimi-8k | 1.2520·N + 1015.27（resid 70.3） | 5.17 µs（−24%） | 196.6 | 1.025 |
| 3k | 1.2624·N + 338.81（resid 8.6） | 4.63 µs（−32%） | 73.1 | 1.086 |
| 8k | 1.2352·N + 6032.87（resid 196.2） | **7.67 µs（+13%）** | 786.3 | 1.011 |

**为什么 8k 反向**（本轮定位，全部来自同一次采集）：

- 逐管道每核累计时间：cube **38 359 µs 两侧完全相同**（FLOPs 未变、MAD 效率未变），AIV 总时长反而从
  70 197 → 68 679 µs（−2.2%），唯一上升的是 **AIC 的 MTE2（GM→L1 装载）40 868 → 44 718 µs（+9.4%）**，
  `aic_mte2_active_bw` 100.7 → 88.3 GB/s。字节账没变（每任务 key 三装 98 304 B + 每迭代 q/qT/do/doT
  81 920 B），所以是**装载效率**（L2 命中/突发）下降，不是搬运量增加。
- 4k 同一指标只 +1.8%、kimi +2.9%、3k +6.3% ⇒ 与"每块走过的 tile 数"（786）同向，与 `S_kv` 无关
  （kimi 也是 S=8192，196.6 tile/核，只有 +2.9% 且净收益 −0.62%）。
- 负载均衡可以排除：28 个块的 max/mean = 1.011，块间不均衡只有 1.1%（理想 Σ/28 与最慢块差 0.8%）。

**winner/rollback**：4k/kimi 采纳，8k/3k **不采纳** ⇒ 该分支不能作为最终产物（8k 回退 +1.09% 违反约束）。

### Round 1b — 分支 `r1c2-bounded-waves`（持久化 + 每块 ≤200 tile，8k 变 111 块 4 波）

**候选优化点（单一）**：假设 8k 的病是"单块活得太久（786 tile / 69 ms）导致块间漂移、共享 q/do 的 L2 窗口丢失"，
则把每块任务数限制到 200（8k ⇒ 111 块，4 波动态派发），4k/kimi/3k（196.6/73.1 tile/核）不变。

**对比表（8k，3 次交错中位）**

| workload_id | current best T_op | 候选 T_op | Δ | main | mte2 | L0 |
|---|---|---|---|---|---|---|
| ds-v3-b2-8k-bfloat16 | 74383.0 | 77731.4 | **+4.48%** | 74408.2 | 0.6886 | 未跑（性能即否决） |

（该分支的测量证据在 `profiles/r1c2_8k/` 与 `logs/r1c2/ab.log`；因为它在性能上即被否决、未跑 L0，而 `perf_records.jsonl` 的 schema 要求每条记录 `l0_pass=true`，所以本分支不写 perf_records 行，只在本文与原始采集中留证。）

⇒ **假说被否决**：把长块切短只会把 ramp/dispatch 重新按块付（多 83 个块 ≈ +2.7 ms），说明 8k 的
MTE2 效率损失不是"块太长"造成的，而更可能是 28 个常驻块在 786 任务尺度上**失去了动态派发带来的
块间错峰**（每个核各自的取数窗口不再被其他块填充）。分支 rollback。

### Round 2 — 收束分支 `final-banded-persist`（实测 band 门控）

**候选优化点（单一）**：把 c1 的持久化限制在实测有效的区间——`tiles per core ∈ [128, 200]`——
其余几何（8k 786.3、3k 73.1）保持 `grid = tiles`。这是**编译期常量判断**（`grid` 在
`_bwd_kernel` 里就是 Python 整数），不引入任何运行时/工厂/op 层分派；`@T.prim_func` 仍是同一份代码。

**对比表（最终产物 vs baseline，3 次交错中位）**

| workload_id | tile/核 | 持久化 | baseline T_op | 最终 T_op | Δ | baseline main | 最终 main | cube | mte1 | mte2 | fixpipe | L0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ds-v3-b2-8k-bfloat16 | 786.3 | 否 | 74383.0 | 74350.2 | −0.04% | 71062.1 | 71025.2 | 0.5351→0.5347 | 0.5078→0.5075 | 0.5585→0.5587 | 0.4871→0.4876 | PASS |
| ds-v3-4k-bfloat16 | 196.6 | 是 | 10431.0 | **9962.6** | **−4.49%** | 9608.8 | 9139.9 | 0.5042→0.5374 | 0.4806→0.5086 | 0.5129→0.5504 | 0.4505→0.4798 | PASS |
| ds-v3-4k-float16 | 196.6 | 是 | 10426.8 | **9963.0** | **−4.45%** | 9607.6 | 9144.1 | 0.5042→0.5369 | 0.4805→0.5081 | 0.5128→0.5502 | 0.4505→0.4794 | PASS |
| kimi-k2-8k-bfloat16 | 196.6 | 是 | 18228.7 | **18115.0** | **−0.62%** | 17414.7 | 17302.4 | 0.5406→0.5678 | 0.5145→0.5355 | 0.5310→0.5682 | 0.4773→0.4999 | PASS |
| ds-v2-lite-3k-bfloat16 | 73.1 | 否 | 3138.0 | 3149.9 | +0.38% | 2858.6 | 2871.4 | 0.4898→0.4870 | 0.4674→0.4647 | 0.5026→0.5006 | 0.4412→0.4363 | PASS |

- 8k 与 3k 走的是"非持久化"路径；8k 与基线差 −0.04%（跨进程 spread 0.57/0.41%，判平局），
  证明 `T.serial(1)` 包装在 8k 上不产生可测成本。3k 的 +0.38% 见 §5.3。
- 4k/kimi 的最终数值与 c1 分支一致（±0.02%），说明 band 门控没有改变持久化路径的生成代码。
- 每任务固定开销（wall 差分，Δmain/28/每核任务数）：4k **−2.38 µs**、kimi −0.58 µs、8k −0.04 µs、3k +0.16 µs。

**winner/rollback**：`final-banded-persist` 采纳为最终产物（sha256
`dbcbe8b9a1453c360788b36f18ff8fe6de43614f4f7287372e138b5bed1a41bb`，与 `MLADenseBwdOp_round1_c3.py` 同字节）。

## 5. Final Summary

### Final Performance Test Data

最终文件 `perf_opt/MLADenseBwdOp.py`（sha256 `dbcbe8b9a1453c360788b36f18ff8fe6de43614f4f7287372e138b5bed1a41bb`）。
下表全部时延来自同一最终候选（`candidate_id=final-banded-persist`，`phase=final`，3 次交错中位）。

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---|---|---|
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-b2-8k-bfloat16 | 74383.018 | 74350.230 | final-banded-persist |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-4k-bfloat16 | 10431.003 | 9962.568 | final-banded-persist |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-4k-float16 | 10426.760 | 9962.973 | final-banded-persist |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | kimi-k2-8k-bfloat16 | 18228.689 | 18114.957 | final-banded-persist |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v2-lite-3k-bfloat16 | 3138.011 | 3149.942 | final-banded-persist |

### 5.2 逐 case 前后（T_op / main / us迭代 / MFU / 四管道 / 每块开销）

| case | T_op b→f | main b→f | us/it b→f | MFU b→f | cube | mte1 | mte2 | fixpipe | 每块固定开销 |
|---|---|---|---|---|---|---|---|---|---|
| ds-v3-b2-8k | 74383.0→74350.2 (−0.04%) | 71062.1→71025.2 | 1.4012→1.4005 | 51.00→51.02% | 0.5351/0.5347 | 0.5078/0.5075 | 0.5585/0.5587 | 0.4871/0.4876 | 不变（路径未变） |
| ds-v3-4k-bf16 | 10431.0→9962.6 (**−4.49%**) | 9608.8→9139.9 | 1.4928→1.4200 | 45.47→47.60% | 0.5042/0.5374 | 0.4806/0.5086 | 0.5129/0.5504 | 0.4505/0.4798 | 6.79→4.21 µs/任务（−38%） |
| ds-v3-4k-fp16 | 10426.8→9963.0 (**−4.45%**) | 9607.6→9144.1 | 1.4927→1.4207 | 45.48→47.60% | 0.5042/0.5369 | 0.4805/0.5081 | 0.5128/0.5502 | 0.4505/0.4794 | 同上（同一生成码） |
| kimi-k2-8k | 18228.7→18115.0 (**−0.62%**) | 17414.7→17302.4 | 1.3735→1.3647 | 52.02→52.35% | 0.5406/0.5678 | 0.5145/0.5355 | 0.5310/0.5682 | 0.4773/0.4999 | 6.79→5.17 µs/任务（−24%） |
| ds-v2-lite-3k | 3138.0→3149.9 (+0.38%) | 2858.6→2871.4 | 1.5633→1.5703 | 42.51→42.35% | 0.4898/0.4870 | 0.4674/0.4647 | 0.5026/0.5006 | 0.4412/0.4363 | 路径未变（+0.16 µs 为包装路径噪声） |

`us/迭代 = main×28/迭代数`；四管道为 `aic_*_ratio` 的采样块均值。持久化 case 的 cube/mte1/mte2/fixpipe
一律上升是**预期**：被削掉的是块间 idle，四条管道的 busy 占比随之上升；8k 的 mte2 上升 +9.3pp 则是**病态**
（装载效率下降），已在 Round 1 中量化并据此关闭该路径。

### 5.3 结论与偏差

- **达到**：4k-bf16 −4.49%、4k-fp16 −4.45%、kimi-8k −0.62%；8k 平局（−0.04%）；`dk/dv` 全 case 逐位、`dq` 同量级抖动。
- **未达到**：8k ≤72.5 ms / MFU ≥52.4%。最终 74.35 ms / MFU 51.02%。实测结论是：**这个残差项在 8k 上不是
  可摊薄成本，而是动态派发被关掉后的净损失**（MTE2 效率 −12%），与 SharedExpert 的结构差异（无 A5 旋转、
  无 drain、无 dq 原子、单 kernel 内 block 数少）正好相反 —— 任务 brief 预计的"更保守"在这个形状上变成了回退。
- **3k +0.38%**：3k 不走持久化（73.1 tile/核 < 128），但最终文件把任务体包在 `T.serial(1)` 里（`persist=False`
  时 `nlocal=1`、`pid=bid`，语义与生成码相同），实测稳定慢 0.38%（spread 0.11%，非噪声；8k 同路径为 −0.04%）。
  在用户给定的 1.5% 允许范围内，但如实记为回退；若下一轮要求 3k 逐位零变化，应把非持久化分支展开成
  字面基线体（两套 prim_func 代码），代价是代码重复。
- **band 是实测值不是物理常数**：128–200 tile/核 这两个端点是"点估计"，196.6 两侧最近的反例是 73.1 与 786.3；
  下一轮应先用 `PipeTimeline` 定位 8k MTE2 效率损失的机制（块间错峰 / L2 窗口），再决定是否保留 band。
- 中止条件：所有 tune workload 均有结论、最终全量复测完成；8k 判 `plateau`（见上），8k 性能目标未达成，按"按实测报告"如实交付。

### 5.4 smoke/skip

| workload | 结论 |
|---|---|
| mla-dense-bwd-smoke-bfloat16 | 精度回归：`dk/dv` 逐位、`dq` 6.104e-05（0 超容差）PASS；L0-1 覆盖 |
| mla-dense-bwd-smoke-float16 | 精度回归：`dk/dv` 逐位、`dq` 6.104e-05（0 超容差）PASS；L0-2 覆盖 |
| skipped | 无（该算子 benchmark 无 skip 案例） |

### 5.5 精度门（最终文件）

| 门 | 结果 | 证据 |
|---|---|---|
| L0 | **33/33 PASS**，max_diff 0.078373（与基线同值） | `logs/final_l0/L0.log` |
| L1 | **8/8 PASS**（L1-7/L1-8 的 v3 逐位 oracle 因 `history_version/_bwd_kernel_impl_s3_v4_attempt1.py` 未随包发布而 skip，与基线同） | `logs/final_l1/L1.log` |
| parity（生产 5 case + 非因果 + 2 smoke） | `dk/dv` **逐位相同（max_abs_diff = 0）**，`dq` ≤9.77e-4 且 0 cell 超容差 | `logs/final_l1/parity_*.log` |
| 尾几何扫描 | 216/216 PASS | `logs/tailscan/` |

## 6. Skill Retrospective

**流程问题**

1. **"每块固定开销"可以是负资产**：上轮把 6.78 µs/块判为"可摊薄的 ramp/dispatch"，本轮实测显示其中一部分在
   多块共享同一核时**本来就被其他块的执行填满了**（动态派发天然错峰）。摊薄它要求"少块长活"，反而把错峰关掉。
   建议 pattern-library 的 persistent-grid 条目加一条**前置判据**：先测"每核块数 × c / 总时长"**并**测
   `aic_mte2_active_bw` 在多块共享下的变化，再决定是否移植；SharedExpert 的成功（单 GEMM、无原子、无旋转）
   不能外推到多 GEMM + 原子 + lag-1 旋转的 kernel。
2. **尾几何扫描的编译预算必须先算**：每个 `(S_kv,B,H)` 都是一次 JIT（~25 s），满网格 144 几何 ≈ 2 h。
   建议 skill 的 Phase 2 前置门给出"几何数 × 编译时间"预算公式与降采样模板（本轮最终用 H∈{1,128} 满扫
   + H=4 补点，实测 6 213 s）。
3. **`for x in x` 的自伤**：扫描脚本第一版把循环变量与列表同名，第二轮外层迭代即崩（`TypeError`），
   白等 10 min。建议 runner 模板统一用 `for _b in ...` 的显式别名。

**价值点提案**

| vp | vp_type | 内容 | 证据 |
|---|---|---|---|
| BP_persist_gate_by_measured_band | P | 持久化 grid 的移植用**实测 band**（每核 tile 数）门控，而不是无条件打开；band 两端各取一个反例即可定界 | 4k/kimi 196.6 tile/核 −4.5%/−0.6%；3k 73.1 +0.4%；8k 786.3 +1.1%（`perf_records.jsonl` round1/final） |
| CONST-950-persist-mte2-regress | D | 28 常驻块 + 786 tile/核 时 AIC MTE2 累计时间 +9.4%（40.9→44.7 ms/核）、active_bw 100.7→88.3 GB/s，cube 累计时间不变（38.36 ms 两侧相同）⇒ 少块长活损失的是装载错峰，不是算力 | 同一次采集的 `PipeUtilization`：`profiles/round1/ds-v3-b2-8k-bfloat16/{base,cand}_r0` |
| BP_block_fixed_cost_regress | P | 用逐块 `aiv_time` 对"该块任务 `n_it` 之和"回归来判定持久化是否真的摊薄了固定开销（28 点回归，截距在 x 变化 <2% 时病态，需同时用 wall 差分复核） | `block_regress.py`：c1 4k 4.21/kimi 5.17/8k 7.67 µs/任务 vs 基线 6.79 |

## 7. 生产采纳（production adoption，2026-11-30）

**改动范围**：只覆盖集成包里的 `perf_opt/_bwd_kernel.py`（+ 备份），集成包无新增文件、wrapper / op / manifest /
test / bench 均未动。wrapper 的 baseline/perf_opt 切换块本来就指向 `perf_opt/`
（`mla_dense_bwd.py:91-93`，自 A5 轮起激活），因此覆盖即生效。

| 步骤 | 结果 |
|---|---|
| 备份 | `history_version/_bwd_kernel_pre_bandpersist.py`，sha256 `51dc0e816642334376c170bfc075e6260fbaf4696c058ca018ab7b6fff054977` |
| 覆盖 | `perf_opt/_bwd_kernel.py` ← `mla_dense_bwd_perf6/perf_opt/MLADenseBwdOp.py`，sha256 **`dbcbe8b9a1453c360788b36f18ff8fe6de43614f4f7287372e138b5bed1a41bb`** |
| 活动路径核对 | `MLADenseBwdKernel` 只 import 一次；`_bwd_kernel.__module__ = ...mla_dense_bwd_kernel.perf_opt._bwd_kernel`，文件 sha = `dbcbe8b9…`，与 perf6 产物同一对象 |
| `inspect.signature` | `(batch, heads, dim_qk, dim_v, dense_seqlen_q, dense_seqlen_kv, is_causal, scale, dtype, a2_fast=True, n_versions=2)`；默认 `a2_fast=True`、`n_versions=2`；band 常量 28 / 128 / 200 |
| pytest | `tests/ops/test_mla_dense_bwd.py -q` → **10 passed**（336.67 s，含首编） |
| 尾几何扫描 | **48/48 cell PASS**（1 314 s，`logs/prod_scan/scan_prod.json`）：`S_kv ∈ {1000,1008,1032,1056,2016,2048}` × B{1,2} × H{1,4} × 2 seed；每 cell ① 非有限 cell=0 ② 候选两次运行 `dk/dv` 逐位一致 ③ 与备份体（`51dc0e81`）`dk/dv` 逐位一致；`dq_gap ≤ 3.05e-05`。这 24 个几何的 tiles/core 都 < 128（11…176 tile ⇒ 0.4…6.3/核），因此走的是**非持久化**路径——正是上一轮 NaN 所在的路径 |

### 7.1 单算子报告（2 次）

```
TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/mla_dense_bwd TMPDIR=/workspace \
  /workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op MLADenseBwdOp --prof-mode msprof
run 1: 20261130_111010_388612_MLADenseBwdOp   status=passed  10/10 correctness  invalid=0 blocked=0  MFU 42.37..52.32%
run 2: 20261130_111249_271148_MLADenseBwdOp   status=passed  10/10 correctness  invalid=0 blocked=0  MFU 42.38..52.31%
```

两次 run 的逐 case（下表 `t_op`/MFU 取 2 次中位，管道取 run1 采集的 `PipeUtilization` 均值）：

| workload | t_op(µs) 两次 | main(µs) | MFU | cube | mte1 | mte2 | fixpipe | us/迭代 |
|---|---|---|---|---|---|---|---|---|
| ds-v3-4k-bfloat16 | 9940.5 / 9946.7 → **9943.6** | 9144.0 | 47.69% | 0.5371 | 0.5086 | 0.5502 | 0.4797 | 1.4206 |
| ds-v3-4k-float16 | 9945.5 / 9943.6 → **9944.6** | 9143.1 | 47.69% | 0.5372 | 0.5086 | 0.5502 | 0.4798 | 1.4205 |
| ds-v3-b2-8k-bfloat16 | 74301.1 / 74223.1 → **74262.1** | 70985.5 | 51.08% | 0.5346 | 0.5072 | 0.5585 | 0.4864 | 1.3997 |
| kimi-k2-8k-bfloat16 | 18126.5 / 18130.5 → **18128.5** | 17327.8 | 52.31% | 0.5679 | 0.5362 | 0.5641 | 0.4999 | 1.3667 |
| ds-v2-lite-3k-bfloat16 | 3148.0 / 3147.7 → **3147.8** | 2872.1 | 42.38% | 0.4871 | 0.4649 | 0.5000 | 0.4363 | 1.5707 |

逐 case launch 分解（`_bwd_main` 之外，run1 单次窗口）：

| workload | Range | ZerosLike | `_bwd_main` | `_delta_main` | `_dq_land_main` |
|---|---|---|---|---|---|
| 4k-bf16 | 4.7 | 206.5 | 9141.5 | 187.1 | 400.8 |
| 4k-fp16 | 5.1 | 210.3 | 9142.7 | 186.8 | 400.6 |
| 8k | 4.8 | 953.6 | 71027.0 | 713.6 | 1602.2 |
| kimi-8k | 5.0 | 206.8 | 17326.6 | 186.3 | 401.9 |
| 3k | 4.9 | 47.5 | 2872.0 | 73.1 | 150.5 |

### 7.2 生产前后（同一条报告链路，采纳前 run `20261130_045333_549207_MLADenseBwdOp`）

| workload | 采纳前 t_op / MFU | 采纳后 t_op / MFU | Δt_op | ΔMFU |
|---|---|---|---|---|
| ds-v3-4k-bfloat16 | 10412.5 / 45.55% | **9943.6 / 47.69%** | **−4.50%** | +2.14 pp |
| ds-v3-4k-float16 | 10409.4 / 45.56% | **9944.6 / 47.69%** | **−4.47%** | +2.13 pp |
| ds-v3-b2-8k-bfloat16 | 74315.1 / 51.04% | 74262.1 / 51.08% | −0.07% | +0.04 pp |
| kimi-k2-8k-bfloat16 | 18217.1 / 52.06% | **18128.5 / 52.31%** | **−0.49%** | +0.25 pp |
| ds-v2-lite-3k-bfloat16 | 3132.9 / 42.58% | 3147.8 / 42.38% | **+0.48%** | −0.20 pp |

- 与 perf6 交错 A/B 的结论一致（4k −4.49%/−4.45%、kimi −0.62%、8k −0.04%、3k +0.38%）；生产链路上 4k 与 kimi 略好、
  3k 略差（+0.48% vs +0.38%），差值在报告链路的 run-to-run 内。
- **回退**：3k **+0.48%**（在用户 1.5% 允许范围内，但为真实回退，来源是本轮引入的 `T.serial(1)` 非持久化包装路径，
  不是持久化本身——3k 的 73.1 tile/核在 band 外）；8k −0.07%（平局）。其余三个 workload 提升。
- 生产验收结论：`status=passed`、correctness 10/10、`invalid=0`、`blocked=0` 两次均成立；`failed=5` 仅是
  平台 90% MFU 目标线（该算子物理上不可达），与无效/回退无关。

**遗留（与 §5.3 同）**：3k 的 +0.48% 若要清零，需把非持久化分支展开成字面基线体（两套 `@T.prim_func` 代码）；
8k 目标（≤72.5 ms）仍未达，方向是 key/v/kT 双缓冲预取（需 2× 任务体复制）或放开 GEMM 形态。
