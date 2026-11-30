# MLAVarlenBwdOp — Stage 4 依赖归因诊断（AIC 64% 空闲）

- 任务目录 `examples/mla_varlen_bwd_perf6`；部署体基线 `examples/TileOPs/tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py`，sha256 **`53967036…`**（2026-11-26 生产体 `20261126_202658_105653`，A5 轮转 + V=3 三半体 + SIMD epilogue）。所有探针都是该文件的**副本 + 断言式文本补丁**，部署文件未改。
- 测量口径：任务平台 `msopprof` **kernel `Task Duration(us)`**，`T_op` = 一次调用全部 launch 求和（`ZerosLike` + `_delta_main` + N×`_bwd_main` + `_dq_land_main`），与生产 `t_op_us` 同口径。单卡串行，`TMPDIR=/workspace`，`/tmp/tileops_msprof_*` 已清理。
- 平台 `ascend-950pr-9579`：cube 28 / vector 56，UB 253 952 B，L1 524 288 B，L0C 262 144 B，L0A 65 536 B，L0B 65 536 B；tilelang 0.1.15 / CANN 9.2.1（stamp `7a52f2f1…`）。
- 基线自校验：本 session 实测 mixed `384 191.6 µs`、8x4k-bf16 `132 781.6 µs`、8x4k-fp16 `132 907.6 µs`、kimi `137 298.4 µs`，与用户给的生产值 384 707 / 132 052 / 132 244 / 137 447 在 0.2–1.0% 内一致。

## 0. 结论先行

**64% 的 AIC 空闲不是等 AIV/EP。** 消融 + `PipeTimeline` 两条证据一致指向：

| 归因桶（mixed，基线 main 377 727 µs，非 cube 242 581 µs） | 实测削减 | 占非 cube 空闲 | 占总 wall |
|---|---:|---:|---:|
| **`dq` store-atomic**（p3 删原子写） | **81 542 µs** | **33.6%** | **21.2%** |
| 等 AIV / EP（p1 删整段 `_epilogue`） | 3 076 µs | 1.3% | 0.8% |
| 等 fixpipe（p2 删 L0C→UB `dual_copy`） | 325 µs | 0.1% | 0.1% |
| 统计量/尾 store/交互（p6−p3 扣除 p1/p2） | 4 122 µs | 1.7% | 1.1% |
| **残余 operand-movement 地板**（p6 的非 cube 时间：填充 + L1→L0） | 142 060 µs | **58.6%** | 37.6% |
| 未归因/交互（cube-time 记账差） | 11 456 µs | 4.7% | 3.0% |
| **合计** | 242 581 µs | 100% | 64.2% |

- **等 AIV（EP）≈ 1.3%**，不是 64%。A5 轮转实际上**已经把 EP 盖住了**：删掉 EP 只快 0.8–1.3%；`PipeTimeline` 里 AIC gap 被 AIV 结束的只占 1.0%。作为反证，把 V=3 退回 V=1（同迭代 `GB`，无轮转）**慢 16.0%（mixed）/ 8.1%（8x4k）**——2/3-tile 展开没有引入额外屏障，反而消掉了一条串行链。
- **最大单项是 `dq` 原子写**：删掉后 mixed `−21.2%`、8x4k `−27.0%`、kimi `−38.4%`，cube share `0.358→0.498 / 0.329→0.468 / 0.306→0.492`。它不是"原子指令本身"的固定开销，而是**每 key block 一次、共 43–171 次的 fp32 GM read-modify-write**（mixed 约 370 GB 原子流量，≈ 58× dq 输出大小）。把原子从 L0C→GM 改成 L0C→UB→AIV MTE3（完整候选 c1）只拿到 `−0.9% / −1.4%`：**搬走 AIC fixpipe 不解决问题，GM 原子流量才是墙**。
- **第二大项是残余 operand-movement 地板**：只保留 5 个 GEMM + 操作数搬运（p6）时 mixed main 仍有 **288 661 µs**，其中 cube busy 146 621 µs（≈ 用户给的 138 ms，差 6%），**2.0× 的差是 L0A/L0B 单版本导致的 L1→L0 串行**（timeline 里 76.4% 的 AIC gap 由 MTE1 事件结束）。这不是"填充字节"（此前已证伪），是 **L0 操作数单缓冲**。
- **cube-only 地板实测**：8x4k main **81 774 µs**（cube busy 40 421 µs，2.02×）；mixed main **288 661 µs**（cube busy 146 621 µs，1.97×）。**138 ms 是 cube busy 时间，不是可达 wall 地板**；当前结构的 wall 地板是 288.7 ms。
- **最值得动的一项**：`dq` 原子累加。完整删除的实测上界 mixed `1.27×` / 8x4k `1.39×` / kimi `1.65×`；但它受 key-stationary 算法 + `_BN=96`（L0C/L0B 预算）约束，**不是参数级可解**，本轮没有找到既保精度又能拿到 >3% 的实现（c1 仅 0.9–1.4%，低于噪声门槛）。若把 L0 单缓冲也一并重设计，p6 实测给出 `377.7 → 146.6 ms`（2.58×）的结构性上界，但需要改 tiling/缓冲预算。

## 1. 消融阶梯（每档单独跑，gpu 单卡串行）

所有探针的完整 diff 由 `probes/make_probes.py` 生成（补丁锚点计数断言，失败即拒绝），源文件在 `probes/`：

| 探针 | 改法 | 诊断用途 | 数值是否故意破坏 |
|---|---|---|---|
| `p1_no_ep` | 删 3 处 `_epilogue(...)` 调用（AIV EP + UB→L1 store），保留末尾 dk/dv store | 量化 AIV 前置依赖 | 是（pT/dsT 变 stale） |
| `p2_no_fixpipe` | 删 `_scores` 里 `dual_copy(st_c→st_u)` / `dual_copy(dpt_c→dp_u)` | 量化 L0C→UB fixpipe 前置 | 是（st_u/dp_u stale） |
| `p3_no_atomic` | 删 `set_atomic` + `T.copy(dq_c→dq_acc)` + `set_atomic_none` | 量化 dq 原子开销 | 是（dq_acc 不再写） |
| `p4_no_dv` | 只删 dV 的 `T.gemm`，操作数 copy 保留 | 量化单 GEMM 的 cube 线性度 | 是（dv 不再累加） |
| `p5_v1` | 循环改为单半体 `F→GA→EP→GB`，无展开、无滞后、无 drain | 量化 2/3-tile 展开是否引入屏障 | **否**（语义等价调度） |
| `p6_gemm_only` | 只保留 `_fill` + `_scores`/`_gradients` 的 5 个 GEMM；删 EP、fixpipe、原子、统计量、dk/dv 尾 store | cube-only 地板 | 是（只测 GEMM） |

复现命令（cwd `examples/TileOPs`，`source examples/mla_varlen_bwd_perf6/perf_opt/env.sh`）：

```
python ../mla_varlen_bwd_perf6/perf_opt/collect.py \
  --impl ../mla_varlen_bwd_perf6/perf_opt/probes/p3_no_atomic.py \
  --case ds-v3-mixed-bfloat16 --metrics pipe \
  --out ../mla_varlen_bwd_perf6/perf_opt/profiles/p3_no_atomic/ds-v3-mixed-bfloat16
```

原始采集在 `profiles/{tag}/{case}/`（仅保留 `OpBasicInfo*.csv` 与 `PipeUtilization*.csv`），stdout 在 `logs/{tag}_{case}.out`。

### 1.1 8x4k bf16（`_bwd_main` main，µs；cube/mte1/mte2/fix 为 share）

| tag | main | Δmain | cube | mte1 | mte2 | fix | aiv_vec |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 126 217.6 | — | 0.3286 | 0.2766 | 0.9058 | 0.4011 | 0.2052 |
| p1_no_ep | 124 782.0 | −1.14% | 0.3326 | 0.2785 | 0.9245 | 0.4175 | 0.0273 |
| p2_no_fixpipe | 125 012.9 | −0.96% | 0.3321 | 0.2898 | 0.9213 | 0.3564 | 0.2081 |
| **p3_no_atomic** | **90 375.5** | **−28.40%** | **0.4684** | 0.4111 | 0.5544 | 0.1152 | 0.2770 |
| p4_no_dv | 124 835.4 | −1.10% | 0.2809 | 0.2840 | 0.9225 | 0.4163 | 0.2073 |
| p5_v1 | 136 987.7 | +8.53% | 0.3023 | 0.2742 | 0.7606 | 0.2348 | 0.1773 |
| **p6_gemm_only** | **81 774.1** | **−35.21%** | **0.4945** | 0.4110 | 0.5979 | 0.0000 | — |
| c1_ub_atomic | 124 382.5 | −1.45% | 0.2909 | 0.2454 | 0.7894 | 0.1275 | 0.2098 |

### 1.2 mixed bf16（`_bwd_main` main，µs）

| tag | main | Δmain | cube | mte1 | mte2 | fix | aiv_vec |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 377 727.2 | — | 0.3578 | 0.3033 | 0.9422 | 0.4610 | 0.1695 |
| p1_no_ep | 374 651.7 | −0.81% | 0.3615 | 0.3023 | 0.9488 | 0.4770 | 0.0117 |
| p2_no_fixpipe | 377 402.3 | −0.09% | 0.3597 | 0.3144 | 0.9452 | 0.4155 | 0.1740 |
| **p3_no_atomic** | **296 185.5** | **−21.58%** | **0.4982** | 0.4392 | 0.6008 | 0.1178 | 0.2286 |
| p4_no_dv | 369 747.4 | −2.11% | 0.3069 | 0.3109 | 0.9633 | 0.4795 | 0.1719 |
| p5_v1 | 439 316.3 | +16.31% | 0.3208 | 0.2865 | 0.7669 | 0.2614 | 0.1465 |
| **p6_gemm_only** | **288 660.5** | **−23.57%** | **0.5079** | 0.4239 | 0.6237 | 0.0000 | — |
| c1_ub_atomic | 374 230.5 | −0.93% | 0.3654 | 0.3112 | 0.9197 | 0.1567 | 0.1715 |

### 1.3 kimi-k2-4x8k bf16（交叉验证）

| tag | main | Δmain | cube | mte1 | mte2 | fix | aiv_vec |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 133 971.5 | — | 0.3056 | 0.2567 | 0.9589 | 0.4856 | 0.1577 |
| **p3_no_atomic** | **81 195.6** | **−39.40%** | **0.4917** | 0.4338 | 0.5956 | 0.1172 | 0.2385 |

**p4 的线性度**：删 dV 使 8x4k cube share `0.3286→0.2809`（cube 时间 `41.5→35.0 ms`，−15.6%），但 wall 只 `−1.10%` mixed `−2.11%`。即 **cube 不是临界路径**，删掉的 GEMM 时间本来就被空闲吸收了；5 个 GEMM 的 cube 占比可按 `st 25% / dpt 19% / dv 19% / dk 25% / dq 12%` 近似（由 trace 的 `0.254/0.196/0.196/0.254/0.254 µs` 与 shape 反推）。所以"再优化 GEMM"不会缩短 wall。

## 2. 时间线（msprof `PipeTimeline`，per-block/per-pipe）

采集：`msopprof --aic-metrics=PipeTimeline --launch-count=1 --launch-skip-before-match=2`，捕获 8x4k 的**一个 `_bwd_main` launch**（11 168 blocks）。原始 trace：
`profiles/timeline/base_8x4k/OPPROF_20261130012557_NOTCFDTVHRFBMQUG/trace.json`（127 MB，975 731 events）。

- profiler 只给了 **core4.cubecore** 一条 AIC 时间线（`PipeTimeline` 在 device 上按单 AIC 采样），AIV 为全部 28 核。
- core4：span 18 402 µs，CUBE busy **8 230 µs（44.8%）**，gap **10 153 µs（55.2%）**，34 089 个 CUBE 事件。core4 比调用均值 0.329 更忙；绝对值有偏，但 gap 的**构成**在 core4 内部是自洽的。
- **gap 的终结者**（每个 gap 取在下一个 CUBE 开始前 30 ns 内结束的事件）：

| gap 终结 pipe | 时间 (µs) | 占 gap | 占 span | 事件数 | 平均 gap |
|---|---:|---:|---:|---:|---:|
| **MTE1（L1→L0 操作数）** | **7 761** | **76.4%** | **42.2%** | 14 892 | 0.521 µs |
| 无事件（issue/依赖/flag） | 1 419 | 14.0% | 7.7% | 12 638 | 0.112 µs |
| FIXP（L0C→UB / 原子） | 714 | 7.0% | 3.9% | 4 847 | 0.147 µs |
| SCALAR | 143 | 1.4% | 0.8% | 715 | 0.200 µs |
| **AIV（VECTOR/MTE3/MTE2）** | **106** | **1.0%** | **0.6%** | 925 | 0.115 µs |
| MTE2（GM→L1） | 10 | 0.1% | 0.1% | 72 | 0.133 µs |

**关键读数 1：AIC gap 的 76.4% 由 MTE1（L1→L0 copy）结束，只有 1.0% 由 AIV 结束。** AIV 在 AIC 的 gap 里占比可以忽略；EP 被 A5 轮转盖住了。MTE2 直接结束 gap 只 0.1%——填充是异步预取的，**不是直接阻塞**；这与"字节减半无效"的旧结论一致。

**关键读数 2：FIXP 里有一类长事件。** core4 的 FIXP 事件 17 920 个，其中 **4 287 个 >0.5 µs，合计 4 663 µs = span 的 25.4%**；其余是 ~0.09 µs 的 `st_c/dpt_c→UB` 短 copy。长 FIXP 就是 `dq` 原子：它占住 fixpipe 队列，把后面的短 copy（cube 需要的 `st/dpt→UB`）推迟，进而推迟 EP→GB 和下一轮 MTE1。**这解释了为什么 gap 终结者统计只给 FIXP 7%，但删掉原子却快 21–39%**：原子是根因，MTE1/FIXP 的 gap 是下游表现。

### 2.1 一个典型迭代（core4，ts 1004.70–1007.24 µs）

5 个 GEMM 按 `st → dpt → dv → dk → dq`（CUBE 时长 0.254 / 0.196 / 0.196 / 0.254 / 0.254 µs）：

| t (µs) | pipe | dur (µs) | 归属 |
|---:|---|---:|---|
| 1004.622 | MTE1 | 0.073 | `k_s→a_k` / `q_s→b_lo`（st 操作数） |
| **1004.701** | **CUBE** | **0.254** | **mad(GA.st)** |
| 1004.932 | FIXP + MTE1 | 0.088 + 0.113 | 上一轮 fixpipe 尾 + `v_s→a_k` / `do_s→b_lo` |
| **1005.053** | **CUBE** | **0.196** | **mad(GA.dpt)** |
| 1005.226 | FIXP + MTE1 | 0.088 + 0.084 | `dual_copy(st_c/dpt_c→UB)` + 下一 GEMM 操作数 |
| **1005.318** | **CUBE** | **0.196** | **mad(GB.dv)** |
| 1005.492 | MTE1 | 0.138 | `dsT_p→a_k` / `qT_p→b_hi`（dk 操作数） |
| **1005.604** | **CUBE** | **0.254** | **mad(GB.dk)** |
| 1005.836 | MTE1 | 0.196 | `dsT_p→a_t`（转置）/ `kT_s→b_hi`（dq 操作数） |
| **1005.944** | **CUBE** | **0.254** | **mad(GB.dq)** |
| **1006.175** | **FIXP** | **1.064** | **`dq` store-atomic（长 FIXP，根因）** |
| 1006.344 | MTE1 | 0.073 | 下一轮 st 操作数（被原子推迟） |
| **1006.423** | **CUBE** | **0.254** | **mad(GA.st, k+1)** |

- 该窗口 5 个 GEMM 的 CUBE busy = 1.154 µs；实际迭代 wall ≈ 1.97 µs；gap ≈ 0.82 µs。
- 每个 GEMM 前的 gap 都对应一条 L1→L0 操作数 copy（MTE1），与上表 76.4% 一致。
- 原子 FIXP 与下一轮 GEMM **在时间上重叠**（fixpipe 与 cube 是不同 pipe），但它把后续短 FIXP/MTE1 推迟，最终体现为下一轮的 MTE1 gap；所以"删 EP/fixpipe 单点"看不到收益，只有删原子才释放整条链。
- **EP 不在 AIC 时间线上**：EP 是 AIV 的 `VECTOR`/`MTE3` 事件；在这段 AIC 窗口里，AIV 事件与 AIC gap 重叠的时间占比 1.0%，A5 的 `GB(k−1)` 已把它盖住。

## 3. 完整候选尝试：c1_ub_atomic（保精度，实测失败）

动机：p3 证明删原子能到 cube 0.47–0.50。最直接的安全改法是把 `dq` 从 `L0C→GM` 改成 `L0C→UB`（fixpipe）再由 AIV 的 MTE3 做 GM 原子，让 AIC 立刻释放 `dq_c`。实现见 `probes/c1_ub_atomic.py`（`make_candidates.py` 生成）：

```
T.dual_copy(dq_c, dq_u)                 # L0C -> UB, 每个 AIV 32 行
T.set_atomic("add", "float32")
T.copy(dq_u, dq_acc[qoff + sid*32 : ..., h, :])   # AIV MTE3
T.set_atomic_none()
```

- 精度：`verify_parity.py` 在 `q=kv=[512] H=2` 上 **`dk/dv` 逐位、`dq` 逐位**（`PARITY_PASS`）。
- 性能：mixed main `377 727→374 230`（**−0.93%**），8x4k `126 218→124 383`（**−1.45%**）；cube `0.358→0.365 / 0.329→0.291`，fixpipe `0.461→0.157 / 0.401→0.128`。
- 结论：**搬走 AIC fixpipe 只值 1%，因为 GM 原子 RMW 流量没变。** c1 低于 3% 噪声门槛，不作为 winner。

## 4. 必须回答的三个问题

### Q1：64% 的 AIC 空闲里，各占多少？

以 mixed 的 242 581 µs 非 cube 时间为分母（8x4k / kimi 为交叉验证）：

| 责任 | mixed | 8x4k | kimi |
|---|---:|---:|---:|
| 等 AIV / EP | **1.3%**（3.1 ms） | 1.7% | 未单测（p1 同结构，预期 <2%） |
| 等 fixpipe（短 copy） | **0.1%**（0.3 ms） | 1.4% | 未单测 |
| 等 mte1/mte2（残余 operand floor） | **58.6%**（142.1 ms） | 48.8% | 未做 p6（p3 后剩余 43.3%） |
| 等原子 / L0C 复用 | **33.6%**（81.5 ms） | **42.3%** | **56.7%** |
| 统计量/尾 store/交互 | 1.7% | 7.0% | 未分解 |
| 未归因/记账差 | 4.7% | −1.2% | 未分解 |

- **等 AIV 只有 ~1%，不是 64%。**
- `dq` 原子是最大单项：mixed 33.6%、8x4k 42.3%、kimi 56.7% 的非 cube 空闲。
- 第二大是 MTE1/L0 单缓冲造成的 operand floor：mixed 58.6%、8x4k 48.8%。

### Q2：如果 gap 是"等 EP"，为什么 A5 没盖住？是 RAW 还是 2-tile 屏障？

**A5 已经盖住了；不存在"等 EP"的 gap。** 证据：
1. p1 删 EP 只快 0.8–1.3%，cube 只 +0.4–1.4%。
2. `PipeTimeline` 里 AIC gap 由 AIV 结束的只 1.0%。
3. **反证 V=1**：把 `T.serial` 退回单半体（无展开、无滞后、`GB` 紧跟 `EP`）后，mixed **慢 16.0%**、8x4k **慢 8.1%**，fixpipe share 从 0.461 降到 0.261、mte2 从 0.942 降到 0.767。⇒ 2/3-tile 展开**没有**在 tile 边界插屏障；它消掉的是 `EP(k)→GB(k)` 的 RAW 串行链。若 A5 真被屏障破坏，V=1 应该更快，实测相反。
4. 仍存在的 gap 不是 `EP→GB` RAW，而是 **`dq` 原子 → 下一轮 MTE1** 的下游链，以及 **L0 单版本**的 `L1→L0` 操作数链。

### Q3：按消融结果，最值得动的那一项？

**`dq` store-atomic（key-stationary 的每 key block 一次 fp32 原子累加）。**

- **实测收益上界（完整删除）**：mixed `−21.2%`（1.27×）、8x4k `−27.0%`（1.39×）、kimi `−38.4%`（1.65×）；cube `0.358→0.498 / 0.329→0.468 / 0.306→0.492`。
- **为什么 c1 只拿到 1%**：原子流量 = `iterations × 64×192×4 B`。mixed 3 770 496 iter × 49 152 B = **185 GB 写 + 185 GB RMW 读**；是 dq 输出（3.2 GB）的 ~58×。这是 GM/L2 带宽+延迟，不是 AIC fixpipe 占用。把原子搬到 AIV 不减少流量。
- **代价/约束**：`_BN=96` 由 L0C（221 184 B，84.4%）与 L0B（61 440 B，93.75%，剩 4 KiB）锁死；`_BN=128` 需要 L0C 278 528 B（106%）且 L0B 73 728 B（112%），不可行；`_BN=112` 的半 tile 56 不是 16 的倍数（nd2nz 约束）。所以**减少原子次数不是参数级可解**，需要 Stage 1 重新设计 dq 累加（更大的 key 块 / 两遍 dq / 不同分解）。
- **第二项（结构性）**：p6 的 mixed main 288 661 µs 中 cube busy 146 621 µs，**2.0× 的差**是 L1→L0 单版本。timeline 76.4% gap 由 MTE1 结束。要拿这部分，需要 L0A/L0B 双缓冲或更小 tile 重设计，也是 Stage 1 级。

## 5. 建议（按性价比）

| 优先级 | 动作 | 预期 | 代价 | 本轮结论 |
|---|---|---|---|---|
| **P0** | 设计层重审 `dq` 累加（减少每 key block 的原子次数 / 换分解） | 1.27–1.65×（完整删原子的实测上界） | 需 Stage 1 设计修订；可能增加 score 重算或 scratch 流量 | 本轮无保精度实现 >3%；c1 仅 0.9–1.4% |
| **P1** | 设计层重审 L0A/L0B 单版本（双缓冲 / 更小 tile） | p6 实测上界 2.58×（377.7→146.6 ms），但需 operand 全重叠 | 容量墙：L0B 只剩 4 KiB；`_BN` 降档会损 GEMM 效率 | 未做本轮实验；p6 已量化地板 |
| P2 | 继续削 EP/fixpipe/统计量 | <2% | 低 | 不建议 |
| P2 | V=1 / 去掉展开 | **负收益**（+8–16%） | 低 | 不做 |
| P3 | 减少填充字节 | ≈0（已二次证伪） | — | 不做 |

## 6. 硬约束与清理

- 部署文件 `examples/TileOPs/.../perf_opt/_bwd_kernel.py` **未改**；基线 sha 在每次探针生成时校验 `53967036…`。
- 所有探针跑在 `perf_opt/probes/` 的副本上；p1/p2/p3/p4/p6 的数值**故意破坏**，仅用于消融；p5 语义等价但仅用于调度消融。
- c1 在同一进程内与 baseline 交替跑过 parity（`dk/dv` 逐位、`dq` 逐位）；未做 full L0，因为它低于 3% 门槛、不作为 winner。
- 单卡串行；`TMPDIR=/workspace`；`/tmp/tileops_msprof_*` 已清理；profiles 只保留 `OpBasicInfo`/`PipeUtilization` 与 baseline trace，dump/DeviceProf/visualize 已删。

## 7. 原始数据索引

| 项 | 路径 |
|---|---|
| 基线（4 workload） | `profiles/base/{ds-v3-mixed-bfloat16,ds-v3-8x4k-bfloat16,ds-v3-8x4k-float16,kimi-k2-4x8k-bfloat16}/` |
| 消融（8x4k/mixed） | `profiles/{p1_no_ep,p2_no_fixpipe,p3_no_atomic,p4_no_dv,p5_v1,p6_gemm_only}/{case}/` |
| kimi p3 | `profiles/p3_no_atomic/kimi-k2-4x8k-bfloat16/` |
| c1 完整候选 | `profiles/c1_ub_atomic/{ds-v3-mixed-bfloat16,ds-v3-8x4k-bfloat16}/` |
| final（byte-identical 生产） | `profiles/final/{case}/` |
| PipeTimeline raw trace | `profiles/timeline/base_8x4k/OPPROF_20261130012557_NOTCFDTVHRFBMQUG/trace.json` |
| 典型迭代窗口 | `profiles/timeline/window_core4_1004us.json` |
| stdout 日志 | `logs/{tag}_{case}.out` |
