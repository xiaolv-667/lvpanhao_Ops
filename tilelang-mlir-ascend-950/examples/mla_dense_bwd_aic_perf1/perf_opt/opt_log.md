# MLADenseBwdOp — Stage 4 调优日志（aic_perf1：AIC 的 `copy ↔ mad` 重叠）

- 算子：`MLADenseBwdOp`（dense BSHD MLA prefill backward；一次调用 = `Range`×2 + `ZerosLike` +
  `_delta_main` + `_bwd_main` + `_dq_land_main`，共 6 个 launch）
- 起点（只读基线）：`examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py`
  （sha256 `cc5e7db1…` = 生产已采纳的 SIMD-epilogue 版，task perf4 的 winner；本目录只读副本
  `perf_opt/MLADenseBwdOp_baseline_prod.py`，同 sha）
- 设计：`examples/mla_dense_bwd/_bwd_kernel/DESIGN.md`（v4 / A5 rotation；§1.6.4 F 已给出
  `T_AIC ≥ MTE1 + mad = 0.680 + 0.769 = 1.449 µs` 的管道级下界与 §9.1 风险 3 的 L0B 容量结论）
- 平台：`ascend-950pr-9579` / `ascend`，单卡（cube 28 / vector 56，UB 248 KB，L1 512 KB，L2 128 MB）；
  tilelang 0.1.15 / CANN 9.2.1
- 测量口径：**msopprof `Task Duration(us)`**，一次调用一个采集窗口；`T_op` = 该窗口内全部 6 个 launch 之和
  （与生产报告 `t_op_us` 同口径）。采集器 `perf_opt/collect.py`（窗口外 warm 编译 + `window_ok` 逐次校验），
  批量 runner `perf_opt/run_bench.py --repeat N`（中位；8k/4k/3k 均 ≥3 次独立进程）。原始采集
  `perf_opt/profiles/`，stdout `perf_opt/logs/`。
- 本轮任务（用户给定）：把 `_bwd_main` 的 AIC `cube` 占比从 0.537（8k）提到 ≥0.58（8k T_op ≤72 ms、
  4k ≤10.5 ms、3k ≤3.2 ms、kimi 同比例、其余不回退），手段限定在「L1 预取深度 / `copy→mad` 就近重叠 /
  fixpipe 时序 / L0C 使用率 / AIV 反哺」五个方向。
- 硬契约：`dk/dv` 与当前生产**逐位相同**（B=2/S=8192 与 S=4096 各一次）；`dq` 只要求「与 baseline 同量级抖动」
  （原子到达序抖动，生产自身 run-to-run 不逐位）；L0 33/33、L1 8/8；4-D 视图 / per-request 写回 / grid 断言不变。

## 0. 结论先行（一句话）

**拿到 −4.15%（8k 77.29→74.09 ms）/ −6.32%（kimi）/ −5.82%（4k）/ −5.91%（3k），`dk/dv` 五个 case 全逐位，
但 0.58 的 cube 目标没有达到（8k 0.563）**：本轮用三个消融探针把 AIC 时间线定量拆开，证明剩下的
「cube + MTE1 相加」不是我漏掉的调度问题，而是 **L0A/L0B 单版本（93.75% 占用）** 的结构后果——
每迭代 217,088 B 的 L1→L0 搬运里，**118,784 B 是 5 个 GEMM 的 B 操作数**，它们与 mad 之间是硬 RAW/WAR，
而 L0B 只剩 4 KiB 使任何双缓冲都不可行（§3.5 给出逐项字节账与实测下界 1.317 µs/迭代，实测 1.393 µs/迭代，
即 **距本结构地板 5.8%**）。达成的部分来自「把唯一一个生产者与迭代无关的操作数（`kT`）的搬运从
`b_hi` 组的尾部挪到 `s` MAD 的窗口里」。

## 1. 起点与归因（Phase 0/1）

### 1.1 起点性能（`phase=baseline`，3 次独立进程中位，spread ≤0.10%）

| workload | B/S/H | blocks | iterations | T_op (µs) | main (µs) | us/it | cube | mte1 | mte2 | fixpipe | aiv_vec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ds-v3-b2-8k-bf16 | 2/8192/128 | 22 016 | 1 420 032 | **77 293.7** | 73 953.3 | 1.4581 | 0.537 | 0.501 | 0.486 | 0.400 | 0.253 |
| kimi-k2-8k-bf16 | 1/8192/64 | 5 504 | 355 008 | **19 466.9** | 18 642.8 | 1.4705 | 0.531 | 0.505 | 0.439 | 0.378 | 0.250 |
| ds-v3-4k-bf16 | 1/4096/128 | 5 504 | 180 224 | **11 075.0** | 10 244.2 | 1.5921 | 0.505 | 0.479 | 0.432 | 0.364 | 0.283 |
| ds-v3-4k-fp16 | 1/4096/128 | 5 504 | 180 224 | **11 075.3** | 10 247.8 | 1.5922 | 0.505 | 0.479 | 0.432 | 0.364 | 0.283 |
| ds-v2-lite-3k-bf16 | 4/3072/16 | 2 048 | 51 200 | **3 344.5** | 3 055.5 | 1.6703 | 0.489 | 0.465 | 0.420 | 0.356 | 0.301 |

与生产报告 `20261126_182101`（77 265.0 / 19 455.4 / 11 053.1 / 11 055.8 / 3 349.0）偏差 ≤0.15%，
同口径自校验通过。AIC 四管道之和 1.93–1.98，即管道之间只重叠掉约 26%；`aic_mte1_active_bw` 284 GB/s、
`aic_fixpipe_active_bw` 172 GB/s、`aic_mte2_active_bw` 118 GB/s。

**排序**：先 8k（负担最大、cube 最高、且是硬契约的 B=2 case），再 kimi（同规模、无回退守卫），
再 4k 两 dtype，最后 3k。smoke 只做精度。

### 1.2 三个消融探针（attribution only，数值无效，不进 `perf_records.jsonl`）

为了不靠直觉选方向，先把 AIC 时间线按「可疑项」逐条删掉测一次（8k，1 次采集；8k 的 spread 0.04%，
消融差异远大于噪声）：

| 探针 | 改动 | T_op (µs) | Δ | 判读 |
|---|---|---:|---:|---|
| p1 `l2rows` | `q/dout/lse/delta` 的 4 条加载固定读第 0 行（L2 常驻，段数不变） | 78 665.0 | **+1.8%** | **HBM 延迟/带宽不是墙**：命中 L2 无收益 ⇒ 方向 1「L1 预取深度」的第一种成因排除 |
| p2 `nokt` | 删掉 `T.copy(kT_s, b_hi)`（每迭代 36 864 B，`kT` 与迭代无关） | **71 664.8** | **−7.3%** | 一条 L1→L0 拷贝占全算子 7.3% ⇒ MTE1 **在关键路径上且逐字节计价** |
| p3 `noatomic` | `dq_c→dq_acc` 去掉 store-atomic add（改普通 store） | 77 216.2 | −0.1% | dQ 的原子写回不是成本（与 DESIGN §9.1 风险 4 的担心相反）；方向 3「fixpipe 拆分」的收益上限很低 |

⇒ 方向 2（`copy→mad` 重叠）确认是唯一有量级的方向，且**锚点是 `kT` 这一条**。

## 2. Performance Test Data（baseline）

见 §1.1 表（`phase=baseline`，5 条 `perf_records.jsonl` 行，`candidate_id=baseline-prod-cc5e7db1`）。
smoke（`mla-dense-bwd-smoke-bfloat16/float16`）只做精度回归（§4）；无 skipped 案例。

## 3. Iteration Log

### 3.1 Round 1 — 同一个 base 派生 6 支（每支只改一个主要点）

| 分支 | 唯一改动 | 8k T_op | 4k T_op | 3k T_op | 结论 |
|---|---|---:|---:|---:|---|
| **a `dqfirst`** | `_gradients` 里三个 GEMM 的顺序改为 **dQ→dK→dV**（纯顺序） | **74 131.0** | **10 451.5** | **3 151.1** | **winner**（−4.1% / −5.6% / −5.8%） |
| b `pipe` | a + 把 `a_p←pT`、`a_t←dsT`、`b_hi←kT` 全部提前进 `_scores` 的 MAD 窗口（61 440 B） | 75 081.2 | 10 654.2 | — | **回退 +1.4%**：窗口预算只有 ~51 KB（`s` MAD 0.18 µs × 284 GB/s），塞 61 440 B 反而把 `dP` 的 A 操作数推迟 |
| c `stc2` | a + `st_c` 加第二份 L0C（24 576 B，L0C 40 960 B 空闲） | 74 027.8 | — | — | +0.06%（噪声）⇒ fixpipe 的 L0C WAR 链不是约束 |
| c' `atonly` | a + 只把 `a_t←dsT`（12 288 B）提前 | 74 543.5 | — | — | 回退 +0.6% ⇒ 连 12 KB 都塞不进窗口 |
| d `prefetch` | a + 把 `q_s/do_s/lse/delta` 的加载整个提前半个 body（2 版本即可，无需第三版本） | 74 065.7 | 10 455.8 | — | ±0.01% ⇒ 方向 1 的第二种成因（**提前量**）也排除：`F(k)→GA(k)` 不是墙 |
| e `bal` | a + grid 解码改 key-tile-major（按 profile 复算，静态 `bid%28` 派发下 3k 的 core 间工作量差 9.27%） | 74 070.2 | — | **4 940.3** | **大幅回退**（3k +57%）：并发 CTA 从「同一 (b,h) 的相邻 kn」变成 28 个不同 (b,h)，q/dout 的 L2 共享消失 ⇒ 方向 1 的第三种成因（L1/L2 命中）同样排除，并**证实当前 h-major 解码是必需的** |
| **f `kthoist`** | a + 只把 `kT→b_hi` 挪进 `_scores` 的 `s` MAD 窗口（36 864 B，恰好塞进 51 KB 窗口） | **73 988.7** | **10 429.7** | **3 146.5** | 再 −0.2%，**并入 final** |

**候选 vs current best 对比表（Round 1，平台 Task Duration(us)，8k / 4k / 3k）**

| candidate | workload | T_op (µs) | vs current best | us/it | cube | mte1 | mte2 | fixpipe | L0 / 逐位 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| baseline（current best） | ds-v3-b2-8k | 77 293.7 | — | 1.4581 | 0.537 | 0.501 | 0.486 | 0.400 | L0 33/33；= 生产 |
| a dqfirst | ds-v3-b2-8k | 74 131.0 | **−4.09%** | 1.3971 | **0.562** | 0.486 | 0.598 | 0.518 | dk/dv **逐位**；dq 0 越界 |
| b pipe | ds-v3-b2-8k | 75 081.2 | +1.36%（vs a） | 1.4146 | 0.554 | 0.511 | 0.589 | 0.510 | 逐位 |
| c stc2 | ds-v3-b2-8k | 74 027.8 | −0.06% | 1.3938 | — | — | — | — | 未改数值路径 |
| c' atonly | ds-v3-b2-8k | 74 543.5 | +0.60% | 1.4040 | — | — | — | — | 未改数值路径 |
| d prefetch | ds-v3-b2-8k | 74 065.7 | −0.01% | 1.3947 | — | — | — | — | 逐位 |
| e bal | ds-v3-b2-8k | 74 070.2 | −0.01% | — | — | — | — | — | 未改数值路径 |
| **f kthoist（final）** | ds-v3-b2-8k | **73 988.7** | **−4.16%** | 1.3932 | **0.563** | 0.531 | 0.599 | 0.518 | dk/dv **逐位** |
| a dqfirst | ds-v3-4k-bf16 | 10 451.5 | **−5.63%** | 1.4950 | **0.538** | 0.459 | 0.542 | 0.476 | dk/dv **逐位** |
| d prefetch | ds-v3-4k-bf16 | 10 455.8 | −5.59% | 1.4958 | — | — | — | — | 逐位 |
| **f kthoist（final）** | ds-v3-4k-bf16 | **10 429.7** | **−5.83%** | 1.4918 | **0.540** | 0.511 | 0.542 | 0.477 | 逐位 |
| a dqfirst | ds-v2-lite-3k | 3 151.1 | **−5.78%** | 1.5661 | **0.522** | 0.446 | 0.528 | 0.465 | L0 33/33（3k 走 L0 形状集） |
| e bal | ds-v2-lite-3k | 4 940.3 | +56.8% | 2.5432 | — | — | — | — | 未改数值路径 |
| **f kthoist（final）** | ds-v2-lite-3k | **3 146.5** | **−5.92%** | 1.5636 | **0.523** | 0.497 | 0.529 | 0.466 | L0 33/33 |

### 3.2 为什么「顺序」本身能拿到 4%

`_gradients` 原来把 dQ 放在三组的最后（`dV→dK→dQ`），而 dQ 的 B 操作数是 `kT`——**唯一一个生产者与
迭代无关（block 常驻 L1）的操作数**，也是三组里最大的一条（36 864 B）。放在最后时它是 `b_hi` 链的
第 3 条搬运，前面两条（`doT` 16 384 B、`qT` 24 576 B）已经把它能用的窗口吃干；挪到最前面后它落在
**上一个 body 的 `dV` MAD（`b_hi` 的最后读者）与本次 `s` MAD 之间**，那一段有 0.18 µs 的空档。
p2 的 −7.3% 是这条搬运的全部成本，其中 3.2 个百分点被顺序消掉，0.2 个百分点被 f 的二次提前消掉，
剩下的 ~3.9 个百分点是 36 864 B 在 284 GB/s 下的**固有传输时间**，除非不再搬它（需要 36 864 B 的
L0B 常驻空间，见 §3.5）。

### 3.3 依赖距离表（brief 要求：逐方向给出「依赖距离 + 实测」）

「距离」= 搬运的消费者（mad）与它的数据生产者之间隔了几个 GEMM 步 / 几个 body。

| 操作数搬运 | 字节/迭代 | 数据生产者（L1 侧） | 消费者 | 距离 | L1 版本数 | 实测（本轮） |
|---|---:|---|---|---|---|---|
| `kT_s → b_hi` | 36 864 | **block prologue（与迭代无关）** | dQ（本 body 第 1 组） | ∞（复用距离最大） | 1（常驻 L1） | **−7.3%（整条删掉）→ 顺序提前回收 3.2%** |
| `q_s → b_lo` | 24 576 | `F(k)`（**同一 body**，早 2 条搬运算） | `s` | 0 body | 2 | 提前半个 body（d）±0.01% ⇒ 无收益 |
| `do_s → b_lo` | 16 384 | `F(k)` 同 body | `dP` | 0 body | 2 | 同上 |
| `k_s → a_k` | 36 864 | block prologue | `s` | 1 block | 1 | body 头部暴露 61 440 B 的一半 |
| `v_s → a_k[0:96,0:128]` | 24 576 | block prologue | `dP` | 1 block | 1（与 `k`/`dsT` 共享 `a_k`） | WAR 于 `s` MAD，**结构上不可隐藏**（§3.5） |
| `pT_s(v) → a_p` | 12 288 | `EP(k-1)`（**上一个 body**） | `dV` | 1 body | 2 | 提前（b/c'）**回退** 0.6–1.4% |
| `dsT_s(v) → a_t` | 12 288 | `EP(k-1)` | dQ | 1 body | 2 | 同上 |
| `dsT_s(v) → a_k` | 12 288 | `EP(k-1)` | dK | 1 body | 2 | WAR 于 `dP` MAD |
| `qT_s(v) → b_hi` | 24 576 | `F(k)` 同 body（转置加载） | dK（**下一个 body**） | 1 body | 2 | 顺序里排第 2 |
| `doT_s(v) → b_hi` | 16 384 | `F(k)` 同 body（转置加载） | `dV`（下一个 body） | 1 body | 2 | 顺序里排第 3（最小者在尾） |

**结论**：L1 侧的「距离」全都 ≥0 body，L1 又是双版本，所以**预取深度不是约束**（d/e/p1 三支实测一致）；
约束全部落在 **L0 侧的单版本**上（`a_k` 被 `s`/`dP`/`dK` 三用，`b_hi` 被 dQ/dK/dV 三用）。

### 3.4 Round 2 — winner 合并与全量复测

f（= a 的顺序 + `kT` 提前）直接就是合并版：它在同一个 `@T.prim_func` 内、无新的 Python 分派、
无 shape 条件路径、`drain` 分支只是补一条等价的 `T.copy(kT_s, b_hi)`（因为 `_gradients` 不再搬它）。
合并后对全部 5 个 tune workload 复测（`phase=final`，3 次独立进程中位）+ smoke 精度，见 §5。
`banking`：本轮只有 2 个 valid 且有效的分支（a、f），b/c/c'/d/e 都是 `config_no_gain` 或回退，
按纪律保留日志、不进 final。

### 3.5 达不成 cube 0.58 的定量原因（§6 详列）

`_bwd_main` 每迭代的 AIC 时间线在本结构下是 **`cube + MTE1(B 操作数) + 不可隐藏的 A 操作数`**：

```
cube(5 个 mad)                         = 0.769–0.784 µs   (实测 aic_cube_ratio 0.563 × 1.393)
5 个 B 操作数搬运 (q,do,kT,qT,doT)     = 118 784 B / 284 GB/s = 0.418 µs   ← 与 mad 硬 RAW/WAR
不可隐藏的 A 操作数 (a_k←v, a_k←dsT)    =  36 864 B / 284 GB/s = 0.130 µs   ← WAR 于紧邻的 mad
--------------------------------------------------------------
地板                                    = 1.317 µs/迭代
实测                                    = 1.393 µs/迭代（距地板 5.8%）
```

要把 B 操作数的搬运藏起来，必须让「第 i 个 GEMM 的 B 搬运」与「第 i-1 个 mad」并行，即 **L0B 双缓冲**：
最大的 B 块是 `kT` 的 36 864 B，`2 × 36 864 = 73 728 B > 65 536 B`（L0B 现在只剩 4 096 B）。
L0A 同理（`a_k` 36 864 B，三用）。唯一能省掉 `kT` 搬运的办法是让它常驻 L0B，同样需要 36 864 B。
所以 cube 占比的上界是 `0.784 / 1.317 = 0.595`（8k 按 `74.09 × 1.317/1.395` ≈ **70.0 ms**）——
**目标 0.58（72 ms）落在地板上方 2.6% 处**，即要求把「地板 + 全部调度残差」压到 2.6% 以内，
而本轮残差是 5.8%（1.393 vs 1.317）。这是 DESIGN §1.6.4 F 的 `MTE1 + mad` 下界（1.449 µs ⇒ cube ≤0.531）的
**实测收紧版**（1.317 µs ⇒ cube ≤0.595）：设计把 MTE1 全额加到 mad 上，实测有 0.132 µs 的 MTE1
被 `s` MAD 的窗口吃掉，所以本轮的 0.563 已经**高于设计的下界推论**，不构成「设计假设被推翻」。

## 4. 精度回归

| 检查 | 命令（cwd `examples/TileOPs`） | 结果 |
|---|---|---|
| L0（33 例：request 隔离、atomic 契约、`a2_fast=False` arm 等价、rotation drain `n_it=1/2/3`、B=2 4-D） | `python perf_opt/MLADenseBwdOp.py --level L0` | **33/33 PASS**，max_diff 0.078373（306.9 s），`logs/L0/L0_final.log` |
| 逐位 + 容差（4k-bf16，硬契约） | `verify_parity.py --case ds-v3-4k-bfloat16 --cand perf_opt/MLADenseBwdOp.py` | dk/dv **bitwise yes**（0.0）；dq max_abs 4.883e-04，**0** 越界（baseline 自比 6 194 越界） |
| 逐位 + 容差（4k-fp16） | 同上 `ds-v3-4k-float16` | dk/dv **bitwise yes**（0.0）；dq 1.221e-04，0 越界（自比 29 275 越界） |
| **逐位（B=2/S=8192，硬契约）** | 同上 `ds-v3-b2-8k-bfloat16` | dk/dv **bitwise yes**（0.0）；dq 9.766e-04，**0** 越界（自比 38 482 越界） |
| 逐位（kimi 8k） | 同上 `kimi-k2-8k-bfloat16` | dk/dv **bitwise yes**（0.0）；dq 9.766e-04，0 越界（自比 9 432 越界） |
| 逐位（smoke bf16 / fp16） | 同上两个 smoke case | bf16：dk/dv/dq **全逐位**；fp16：dk/dv 逐位、dq 2.384e-07 / 0 越界 |
| L1（8 例） | `python perf_opt/MLADenseBwdOp.py --level L1` | **8/8 PASS**，max_diff 0.112534（72.4 s），`logs/L1/L1_final.log` |
| L0（round-1 winner 前身 a） | `python perf_opt/MLADenseBwdOp_round1_a_dqfirst.py --level L0` | **33/33 PASS**，max_diff 0.078373（`logs/L0/L0_r1a_dqfirst.log`） |

日志：`logs/precision/parity_final_all.log`（6 个 case 一次跑完，全部 `[PARITY_PASS]`）。

`dq` 的残差与 `baseline vs baseline` 的 run-to-run 底噪同量级或更小（越界 0 vs 数千），来源是
store-atomic 到达序；本轮改的就是 GEMM 发射顺序，`dq` 的分块归属与 K 归约顺序都没变。

## 5. Final Summary

### 5.1 最终版本

`perf_opt/MLADenseBwdOp.py`（= f，`r2-final-aic-order`），sha256
`51dc0e816642334376c170bfc075e6260fbaf4696c058ca018ab7b6fff054977`。与基线（`cc5e7db1…`）的**唯一**
差别：`_gradients` 的 3 个 GEMM 组顺序改为 **dQ→dK→dV**，且 `kT_s→b_hi` 的搬运从该组尾部移到
`_scores` 的 `s` MAD 窗口（`_scores` 多收 `kT_s`/`b_hi` 两个参数）；tiling、调度（A5 旋转）、
L1/L0 分配、epilogue、辅助 launch 一律未动，`drain` 只是补一条等价搬运。

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-b2-8k-bfloat16 | 77293.68 | 74088.4 | r2-final-aic-order |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | kimi-k2-8k-bfloat16 | 19466.929 | 18235.7 | r2-final-aic-order |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-4k-bfloat16 | 11075.04 | 10431.2 | r2-final-aic-order |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-4k-float16 | 11075.317 | 10429.7 | r2-final-aic-order |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v2-lite-3k-bfloat16 | 3344.499 | 3146.7 | r2-final-aic-order |

### 5.2 明细（Δ / us/it / cube / 目标）

| workload | Δ | MFU b→f | us/it b→f | cube b→f | mte1 b→f | mte2 b→f | fixpipe b→f | 目标 | 达成 |
|---|---:|---|---|---|---|---|---|---|---|
| ds-v3-b2-8k-bfloat16 | −4.15% | 49.10→**51.20%** | 1.4581→1.3950 | 0.537→0.563 | 0.501→0.531 | 0.486→0.599 | 0.400→0.518 | ≤72 ms / cube 0.58 | **✗ 74.09 ms / 0.563** |
| kimi-k2-8k-bfloat16 | −6.32% | 48.74→**51.99%** | 1.4705→1.3729 | 0.531→0.569 | 0.505→0.540 | 0.439→0.555 | 0.378→0.499 | 同比例 | ✓（优于 8k） |
| ds-v3-4k-bfloat16 | −5.82% | 42.91→**45.47%** | 1.5921→1.4916 | 0.505→0.539 | 0.479→0.511 | 0.432→0.542 | 0.364→0.477 | ≤10.5 ms | ✓ 10.43 ms |
| ds-v3-4k-float16 | −5.83% | 42.90→**45.47%** | 1.5922→1.4915 | 0.505→0.539 | 0.479→0.511 | 0.432→0.542 | 0.364→0.477 | ≤10.5 ms | ✓ 10.43 ms |
| ds-v2-lite-3k-bfloat16 | −5.92% | 39.83→**42.39%** | 1.6703→1.5627 | 0.489→0.523 | 0.465→0.497 | 0.420→0.529 | 0.356→0.466 | ≤3.2 ms | ✓ 3.15 ms |

MFU 一列由生产报告 `20261126_182101` 的 MFU 按 `1/T_op` 折算（FLOPs 与形状绑定，t_op 口径一致）；
`mte1/mte2/fixpipe` 的**占比上升**不是变慢：分母（AIC 时间）小了、且 dQ 组前置把三条搬运挪到了
`mte1` 的不同位置，绝对值见 `perf_records.jsonl` 的 `pipe` 字段。

3 次重复 spread：0.22% / 0.04% / 0.05% / 0.04% / 0.14%（全部远小于 2% 判平阈值）。
**3/5 达成，2 个未达：8k 的 72 ms（差 2.9%）与 cube 0.58（实得 0.563，结构地板 0.595）**——
两者的定量原因见 §3.5 / §6，不是参数没调够，而是 L0B/L0A 单版本。

## 6. 与 DESIGN 的关系、以及 0.58 的缺口还剩多少

| 判据 | DESIGN 的说法 | 本轮实测 |
|---|---|---|
| AIC 时间线下界 | §1.6.4 F：`T_AIC ≥ MTE1 + mad = 0.680 + 0.769 = 1.449 µs`（⇒ cube ≤0.531、8k ≥73.2 ms） | 1.393 µs（cube 0.563）⇒ **比设计下界好 4.0%**：`s` MAD 的窗口能吃下 0.132 µs 的 MTE1 |
| L0B 容量 | §9.1 风险 3：L0B 余 4 KiB，无法双缓冲，`2×(24 576+384·Nk) ≤ 65 536` 仅 `Nk ≤21` | 一致；本轮把可搬的最优一条（`kT`）重排后，剩下的 B 搬运字节无解 |
| 备选 `block_n=80`（MTE1 −10.4%） | §9.1 风险 3 的回退 | **不采纳**：会改累加边界 ⇒ `dk/dv` 破逐位（硬契约），且 brief 明确禁止 |
| 80% MFU | §1.6.4 F：当前串行结构不可达（条件清单第 4 条 `MTE1 ≤0.20 µs`） | 确认不可达：B 搬运 0.418 µs 是载荷本身，`MTE1 ≤0.20` 需要 L0B 双缓冲 |
| `dQ` 原子写 | §9.1 风险 4：若 L2 不驻留会退化成 HBM 瓶颈 | p3 实测原子写回成本 ~0 ⇒ 风险未实现 |

`[DESIGN_LIMIT]` 判定：**不产出 `perf_feedback.md`**。触发条件 ②（结构性加速估计 >2x 或实测与设计假设
直接矛盾）不成立：本结构的剩余理论加速是 `1.393 / 0.784 = 1.78x`（< 2x），且实测与 DESIGN §1.6.4 F
的 `MTE1 + mad` 结论**同向且更优**（1.393 vs 1.449），没有推翻任何设计假设；0.58 的缺口（0.563→0.58，
即 −2.9% 时间）落在「L0 双缓冲」这一个已被 DESIGN §9.1 风险 3 登记过的结构约束后面。

## 7. Skill Retrospective

| area | issue | evidence | 建议 |
|---|---|---|---|
| 消融先行 | 本轮先做 3 个「删掉一个可疑项」探针（p1/p2/p3），用 6 次采集把 5 个候选方向砍到 1 个（`kT`），随后 6 个分支的平均信息量远高于前几轮的「凭 profile 占比猜」 | §1.2 表；p1 +1.8% 直接否掉「L1 预取/HBM 延迟」整类 | 每轮诊断的第一个动作固定为「对最大 2–3 个管道各做一个删除探针」，再排候选（`vp_type=P`） |
| 管道占比 ≠ 关键路径 | 基线 `mte2 0.486 / fixpipe 0.400` 看起来都很大，实测两者都不是墙（p1/p3/c），而 `mte1` 的 36 864 B 才是 | §1.2、§3.1 c/c' | 「占比」必须配合一次「删掉它」的实测才能升级为「瓶颈」；`_active_bw` 只用于换算时间，不用于判断因果 |
| 单版本 L0 的量化地板 | 用「B 操作数逐条求和」把地板算成 1.317 µs（实测 1.393，差 5.8%），比设计文档的 `MTE1+mad` 口径更紧 | §3.5 | 对「显式 L0 + 多 GEMM 共享 L0 缓冲」的算子，先在设计期算 `Σ B 操作数字节 / mte1_active_bw + cube`，它就是调度能拿到的地板（`vp_type=D`，含 repro） |
| 顺序即优化 | 纯顺序改动（dQ 组前置）拿到 4.1%，成本为零、风险为零（数值路径完全不变） | §3.1/§3.2 | 「与迭代无关的操作数」应优先排在 `copy` 队列的**头部**（它的 WAR 前驱早已完成）；这类改动的性价比最高（`vp_type=P`） |
| 手工重排的窗口预算 | 把 3 条独立搬运塞进一个 0.18 µs 的 MAD 窗口会让该 GEMM 的后续操作数延后，净效果为负（b/c'） | §3.1 b：+1.4% | 手工流水化时按 `窗口 µs × 实测 active_bw` 算预算，一次只塞 ≤1 条，且塞之前先测单条（f 只塞 36 864 B 就是正收益） |
| 负载均衡不能拿 L2 换 | profile 复算显示静态 `bid%28` 派发下 3k 的 core 间工作量差 9.27%，但改 key-tile-major 后 3k 慢 57% | §3.1 e | 「按工作量重排 grid」前必须先算并发 CTA 的 (b,h) 分散度对 L2 复用面的影响；本算子的 h-major 解码是负载均衡的既定价（`vp_type=D`） |
| 精度契约的可复现性 | 本轮分支全部用 `verify_parity.py` 的单 case 逐位筛选（3 分钟），只有进 final 的两个候选才跑 L0（5 分钟） | §3.1/§4 | 明确「逐位契约算子」的两级精度门：分支级 = 单 case 逐位；候选级 = L0 全量 |

### 7.1 Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp |
|---|---|---|---|---|
| **显式 L0 + 多 GEMM 共享 L0 缓冲的算子的 AIC 地板 = `cube + Σ(B 操作数字节)/mte1_active_bw + 不可隐藏的 A 字节/带宽`**（本算子 1.317 µs vs 实测 1.393，设计文档口径 1.449 偏保守 10%） | D | §3.5；`perf_records.jsonl` final 行 + `profiles/final/*` | `run_bench.py --impl perf_opt/MLADenseBwdOp.py --cases all --repeat 3` | tilelang 0.1.15 / CANN 9.2.1 / 950PR |
| **单条 L1→L0 拷贝的成本 = 它的字节数 / `aic_mte1_active_bw`，且完全暴露**：删掉 `kT` 一条 36 864 B（占 217 088 B 的 17%）实测 −7.3% | D | §1.2 p2（77 293.7→71 664.8） | `collect.py --impl probe_p2_nokt.py --case ds-v3-b2-8k-bfloat16` | 同上 |
| **「与迭代无关的操作数」应排在 copy 队列头部**：`dQ` 组前置（纯顺序）8k −4.1% / 4k −5.6% / 3k −5.8%，数值路径零改动 | P | §3.1 a、§3.2 | `perf_opt/MLADenseBwdOp_round1_a_dqfirst.py`（vs `MLADenseBwdOp_baseline_prod.py` 的 diff 只有 GEMM 顺序） | 同上 |
| **手工 copy 提前的窗口预算 = `mad µs × active_bw`**：0.18 µs 窗口塞 61 440 B 回退 1.4%、塞 12 288 B 回退 0.6%、塞 36 864 B 正收益 0.2% | P | §3.1 b/c'/f | 同上两个分支文件 | 同上 |
| **AIC `mte2` / `fixpipe` 占比高 ≠ 瓶颈**：p1（L2 常驻）+1.8%、p3（去原子）+0.1%，而 `mte1` 的 −7.3% | D（陷阱） | §1.2 | `probe_p1_l2rows.py` / `probe_p3_noatomic.py` | 同上 |
| **静态 `bid%28` 派发下「按工作量重排 grid」会打掉 q/dout 的 L2 共享**：3k 9.27% 的 core 间差换 57% 变慢 | D（陷阱） | §3.1 e（3 151→4 940） | `perf_opt/MLADenseBwdOp_round1_e_bal.py --cases ds-v2-lite-3k-bfloat16` | 同上 |
| **dQ 的 store-atomic fp32 写回在本算子形状下几乎免费**（<0.2%），推翻「原子写是 dQ 的主要成本」的直觉 | D（推翻） | §1.2 p3 | `probe_p3_noatomic.py` | 同上 |

## 8. 记录与清理

- `perf_records.jsonl`：baseline 5 行（`round=0`）+ round1 候选 a/f 共 8 行 + final 5 行，全部平台采集、
  append-only，未改写任何既有行。
- 分支/探针文件：`MLADenseBwdOp_round1_a_dqfirst.py`（winner 前身）、`_round1_b_pipe.py`、`_round1_c_stc2.py`、
  `_round1_c_atonly.py`、`_round1_d_prefetch.py`、`_round1_e_bal.py`、`_round1_e_balall.py`、
  `_round1_f_kthoist.py`（= final），探针 `probe_p1_l2rows.py` / `probe_p2_nokt.py` / `probe_p3_noatomic.py`。
- 设备码证据：`logs/round0/src_base.txt`（基线 AIC body：`asc_copy_l12l0b` → `sync_notify/sync_wait` → `asc_mmad`
  的严格交替）。
- **原始采集裁剪**：每个 (tag, case) 的解析结果 `profiles/<tag>/<case>.json`（含逐 launch `Task Duration(us)`
  与全部 `pipe` 指标）全部保留（105 个）；逐 rep 的 OPPROF 原始 dump 体积过大（8.9 GB），除
  `round0/baseline`、`final`、`round1/a_full`、`probe/p2_nokt` 的 **8k r0** 各留一份外已删除
  （`perf_records.jsonl` 的 `msprof_raw_path` 因此只对这几条指向现存 dump，其余指向的目录已裁剪，
  同目录的 `<case>.json` 是等价证据）。
- `/tmp/tileops_msprof_*` 已清理；未触碰 `/workspace/TileOps-ascend950`；未改动基线 kernel/op/manifest/test/bench，
  生产集成包 `…/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py`（sha256 `cc5e7db1…`）未动。

## 9. brief 里点名、但本轮未采纳/未走通的方向（逐条给结论与依据）

| 方向 | 结论 | 依据 |
|---|---|---|
| 1 L1 预取深度（给部分缓冲第 3 版本 / 退单版本换 `k/v` 三版本） | **否**：`q_s/do_s` 的实际提前量对结果无影响（d：±0.01%），HBM 延迟也不是约束（p1：+1.8%）。`k/v/kT` 是 **block 常驻**（每 block 只搬一次），本来就没有「迭代级预取深度」问题 | §1.2 p1、§3.1 d、§3.3 依赖距离表 |
| 2 `copy → mad` 就近重叠 | **部分采纳（+4.15%）**：把 dQ 组前置、并把 `kT`（唯一生产者与迭代无关的 36 864 B）挪进 `s` MAD 窗口。再往前一步（b/c' 把 3 条独立搬运塞进同一窗口）全部回退，窗口预算 ≈ `0.18 µs × 284 GB/s = 51 KB` | §3.1 a/b/c'/f、§3.2 |
| 2' 让 `GA(k+1)` 也提前 | **否**：`F(k+1)` 提前半个 body 已实测（d）无收益；`GA(k+1)` 的 A/B 操作数在 L0 里与 `GB(k)` 同槽（`a_k`/`b_hi`），提前不了 | §3.3 |
| 3 fixpipe（`dual_copy` 拆两半错开 / 与 mad 的时序） | **否**：`st_c` 加第二份 L0C（c，解掉 fixpipe 的 WAR 链）±0.06%；去掉 dQ 原子写（p3）−0.1% ⇒ fixpipe 本来就被藏在 `cube+mte1` 后面，不是独立成本。`unit_flag_ctrl=3`（mad↔fixpipe 流水）**未尝试**：仓内无任何用例、且 flag 不匹配会挂死，风险 > 上限（fixpipe 已不在关键路径） | §3.1 c、§1.2 p3 |
| 3' `dq` 的 K 拆分（2×48，让半个 `kT` 与半个 dQ mad 重叠） | **不可行**：L0 操作数区域必须「从 0 开始且紧凑」，K=48 的两半需要两套 `a_t`/`b_hi` 缓冲，合计 12 288+36 864 B，而 L0A 只剩 4 096、L0B 只剩 4 096 | gemm_op.py 文档 + §3.5 |
| 4 L0C 使用率 84.4% / `Nk=96` | **不动**：`Nk` 由累加边界（`_BN=96`）决定，改它必然改 `dk/dv` 的逐位；本轮只在空闲的 40 960 B 里加了一份 `st_c`（无效，已回退） | §3.1 c |
| 5 AIV 反哺 | **否**：AIV 侧 `vec 0.265 / mte2 0.097 / mte3 0.106`，余量确实大，但可搬的只有「`qT/doT` 的转置加载」——而 MTE2 已被证明不在关键路径（p1）；把 AIC 的 `mad`/`fixpipe` 搬到 AIV 在架构上不可行（L0/L0C 是 Cube 私有）。3k 的 `bal` 分支还从反面证明：AIV/AIC 的负载均衡不能靠打散 L2 复用面来换 | §1.2 p1、§3.1 e |
| 6 改 tile/shape | **不采纳**：brief 明确禁止（会改累加顺序）。DESIGN §9.1 的备选 `block_n=80`（MTE1 −10.4%）同样属于这一类，会让 `dk/dv` 失去逐位 | §6 |

**`dk/dv` 逐位结论**：本轮所有分支（含被否掉的 b/c/c'/d/e）都是**操作数装载顺序/位置的改动**，
没有一条改动 GEMM 的操作数集合、分块或 K 归约顺序，因此**没有任何分支出现 `dk/dv` 差异**——
5 个 case（4k-bf16 / 4k-fp16 / b2-8k / kimi / smoke×2）在最终文件上 dk/dv 均为 `bitwise yes, max_abs_diff 0.0`。
`dq` 的抖动与生产自身 run-to-run 同量级（越界 0 vs 自比 6 194 / 38 482 / 9 432 / 29 275）。

## 10. 生产采纳（Stage 5 交接，2026-11-27）

### 10.1 覆盖与备份

| 项 | 路径 | sha256 |
|---|---|---|
| 集成包（采纳前，备份） | `…/mla_dense_bwd_kernel/history_version/_bwd_kernel_pre_aic_order.py` | `cc5e7db19bc4b6f53b79326f80100bef43174c70802a455c1abfd789c73977f8` |
| 集成包（采纳后，生效） | `…/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py` | **`51dc0e816642334376c170bfc075e6260fbaf4696c058ca018ab7b6fff054977`** |
| 本轮交付源 | `examples/mla_dense_bwd_aic_perf1/perf_opt/MLADenseBwdOp.py` | `51dc0e81…`（与生效文件**逐字节相同**，脚本断言过） |

只改了 `perf_opt/_bwd_kernel.py` 这一处 + 备份；op / manifest / test / bench / wrapper 未动
（wrapper 的 `from .mla_dense_bwd_kernel.perf_opt._bwd_kernel import _bwd_kernel` 切换块本来就是
perf_opt 分支，无需翻转）。`_delta_kernel.py`（`c5d68c5b…`）/ `_dq_land_kernel.py`（`cfa2cd35…`）未动。

### 10.2 派发与签名核对（cwd `examples/TileOPs`）

```
wrapper module : tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd.py
dispatch target: tileops.kernels.attention.mla_dense_bwd.mla_dense_bwd_kernel.perf_opt._bwd_kernel
resolved file  : tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py
installed sha  : 51dc0e816642334376c170bfc075e6260fbaf4696c058ca018ab7b6fff054977
factory sig    : (batch, heads, dim_qk, dim_v, dense_seqlen_q, dense_seqlen_kv, is_causal, scale, dtype,
                  a2_fast=True, n_versions=2)
wrapper call   : _bwd_kernel(batch, heads, dim_qk, dim_v, seqlen_q, seqlen_kv, is_causal, self.scale,
                             self.dtype_str)      # 9 个位置参数
sig.bind(9 positional) -> OK      defaults = {a2_fast: True, n_versions: 2}
```

派发确实落在 perf_opt 模块，签名与 wrapper 调用点一致，`a2_fast=True` 是生效路径。

### 10.3 回归

| 检查 | 命令（cwd `examples/TileOPs`） | 结果 |
|---|---|---|
| 单算子测试 | `pytest tests/ops/test_mla_dense_bwd.py -q` | **10 passed**（194.75 s，0 failed），`logs/production/pytest_mla_dense_bwd.log` |

### 10.4 单算子报告

`TILEOPS_TASK_DIR=…/examples/mla_dense_bwd TMPDIR=/workspace python -m tileops.reporting.cli run --op
MLADenseBwdOp --prof-mode msprof` → **run-id `20261127_103123_687414_MLADenseBwdOp`**，`status=passed`，
正确性 10/10、Avg Max Abs Error 1.32e-02，性能 5/5 采集。
`invalid_acceptance_count=0`、`invalid_profile_count=0`、`profiler_fallback_count=0`、
`kernel_filter_fallback_count=0`、`benchmark_failed=0` ⇒ **invalid_\* 全 0**。
日志 `logs/production/report_run.log`；原始采集
`examples/TileOPs/reports/tileops/20261127_103123_687414_MLADenseBwdOp/artifacts/msprof/`。

**逐 case：T_op / 逐 launch 分解 / MFU / AIC 四管道**

| case | T_op (µs) | `_bwd_main` | `_delta` | `_dq_land` | ZerosLike | Range×2 | MFU | cube | mte1 | mte2 | fixpipe | scalar |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ds-v3-4k-bf16 | **10 415.5** | 9 603.7 | 186.1 | 400.6 | 220.0 | 5.1 | 45.5%（cube 46.5%） | **0.539** | 0.511 | 0.543 | 0.477 | 0.063 |
| ds-v3-4k-fp16 | **10 421.4** | 9 607.4 | 187.1 | 400.9 | 221.4 | 4.7 | 45.5%（cube 46.4%） | **0.539** | 0.511 | 0.542 | 0.477 | 0.063 |
| ds-v3-b2-8k-bf16 | **73 928.0** | 70 641.5 | 714.2 | 1 601.4 | 966.7 | 4.1 | **51.3%**（cube 52.4%） | **0.562** | 0.531 | 0.598 | 0.517 | 0.062 |
| kimi-k2-8k-bf16 | **18 225.2** | 17 413.7 | 187.2 | 402.6 | 217.3 | 4.5 | **52.0%**（cube 53.1%） | **0.569** | 0.540 | 0.555 | 0.499 | 0.062 |
| ds-v2-lite-3k-bf16 | **3 145.5** | 2 859.4 | 71.7 | 151.0 | 58.9 | 4.4 | 42.4%（cube 43.3%） | **0.523** | 0.497 | 0.529 | 0.466 | 0.064 |

（四管道为 `sum(pipe time)/sum(aic_time)`，由报告自带的 `PipeUtilization` 原始 CSV 复算；
`Achieved` 194.0 / 196.7 / 172.1 / 172.0 / 160.3 TFLOP/s。）

### 10.5 与上一份生产报告（`20261126_182101_207362`，同管线同 shape）对比

| case | 采纳前 T_op (µs) | 采纳后 T_op (µs) | Δ T_op | Δ `_bwd_main` | MFU b→a | cube b→a |
|---|---:|---:|---:|---:|---|---|
| ds-v3-4k-bfloat16 | 11 053.1 | **10 415.5** | **−5.77%** | −6.24% | 42.9→45.5% | 0.505→0.539 |
| ds-v3-4k-float16 | 11 055.8 | **10 421.4** | −5.74% | −6.22% | 42.9→45.5% | 0.505→0.539 |
| ds-v3-b2-8k-bfloat16 | 77 265.0 | **73 928.0** | **−4.32%** | −4.51% | 49.1→**51.3%** | 0.537→**0.562** |
| kimi-k2-8k-bfloat16 | 19 455.4 | **18 225.2** | **−6.32%** | −6.61% | 48.7→**52.0%** | 0.531→**0.569** |
| ds-v2-lite-3k-bfloat16 | 3 349.0 | **3 145.5** | −6.08% | −6.43% | 39.8→42.4% | 0.488→0.523 |

辅助 launch 的变化全部在噪声内（`_delta` −0.9…+0.2%、`_dq_land` −0.4…−0.1%、`ZerosLike` +0.3…+1.4%，
3k 的 `ZerosLike` −9.5% 是 59 µs 小 launch 的已知抖动）⇒ 收益全部来自 `_bwd_main`，与调优环境
（74 088.4 / 18 235.7 / 10 431.2 / 10 429.7 / 3 146.7）在 0.3% 内一致，**生产安装行为与调优环境等价**。

**无回退**：5 个 case 全部改善（最小 −4.32%，最大 −6.32%），AIC cube 占比全面上升
（+0.034…+0.038），AIV 侧不变（`aiv_vec` 0.265/0.268/0.302/0.303/0.322）。

**关于 acceptance 列**：报告按算子类别（compute）的 acceptance 目标是 **MFU 90%**，本算子 0/5 未达；
采纳前那份报告同样是 **0/5 FAIL**（best 49.1%）⇒ 这是**目标分类问题**（dense MLA backward 不可能逼近
dense GEMM 峰值的 90%），不是本轮引入的回退。实际 MFU 从 49.1% 升到 51.3%（8k）。同时报告
`blocked_notes` 仍提示 `report-underreports: use t_op_us`（表里 `Latency (us)` 列取的是单条 `Range`
样本），本节的 T_op 一律用 `t_op_us`。

### 10.6 记录

`perf_records.jsonl` 追加 5 行 `phase=merged`、`candidate_id=prod-aic-order-51dc0e81`
（`round=3`，`parent_id=r2-final-aic-order`，`msprof_raw_path` 指向生产报告的 artifact 目录）；
append-only，未改写既有 18 行（现共 23 行）。gate 4 复跑仍 `pass=true, failures=[]`。

### 10.7 回退方法

```
cp …/mla_dense_bwd_kernel/history_version/_bwd_kernel_pre_aic_order.py \
   …/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py     # sha256 恢复为 cc5e7db1…（perf4 的 SIMD-epilogue 版）
```
