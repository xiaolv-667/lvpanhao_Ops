# MLADenseBwdOp — Stage 4 task perf9 (P0-b 机制诊断 / P0-a Nk=128 原型 / P1 / P2)

任务：`examples/mla_dense_bwd_perf9`，scenario=optimize，project=mla_dense_bwd，
op=MLADenseBwdOp，hardware=ascend-950pr-9579，toolchain=ascend。
测量口径：msopprof `Task Duration(us)`，一次算子调用 = 6 个 launch（Range×2、ZerosLike、
`_delta_main`、`_bwd_main`、`_dq_land_main`），`T_op` = 全部 launch 之和（= 生产 report 的
`t_op_us`）。所有 A/B 都是同一进程外的独立采集、交错 base→cand。

**基线（唯一合法 A/B 对象）**：部署体
`examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py`
sha256 `604a54de850f15e30b8316453a13764ed32726b73ba57e3a4ca0e90eb0e15901`
（本任务逐次核对：`deployed_baseline_bwd.py` = `MLADenseBwdOp.py` = 该 sha）。
未使用 `history_version/*` 作为基线（历史 +28.7% 误判的根因）。

---

## 0. 结论摘要

| 项 | 结论 |
|---|---|
| **P0-b**（8k 持久化 MTE2 机制） | **不是块序言、不是 I-cache、同步只占 ≈14%**；是 **L2 复用窗口**：字节数与 DMA 指令数逐位相同（−0.00% / −0.38%），但 L2 快类命中从 97.73% 掉到 93.07%（victim 1.38→4.47%、**far-hit 0→1.11%**），AIC MTE2 达成带宽 103.8→94.4 GB/s，每核 MTE2 +4.05 ms（+9.9%）。HBM 字节只 +0.43%，只解释 4% 的差额。 |
| **P0-a**（Nk=128 最小原型） | **能编译、能跑、精度全过（L0 33/33、L1 8/8），但 8k 实测 +11.13%** ⇒ 拒绝。`_BN 96→128` 不是参数改动：L0A/L0B/L0C 三级全部溢出（81 920 / 73 728 / 278 528 B），能装下的唯一形态要 **st/dP 共用 L0C 累加器 + dV 走 a_k + dQ 拆两段 K=64 + 尾块单块 fp32 暂存**，这些强制复用把 AIC 流水串行化（`aic_cube_share` 0.5584→0.4833，非 cube 忙时 38.6→70.1 µs/块）。 |
| **P1**（块尾 SIMD + 清零判别） | **未执行**（预算/时钟判断，见 §5，量化理由：上限 +1.3% < 216 cell 尾扫 103 min + 本机 8k A/B spread 0.46–0.54%，且该量级必须走 ab_test 协议）。 |
| **P2**（块首 k/v/kT 预取） | **未执行**（同上；需 2× 任务体复制，判据 ≥0.5% 与 P1 同级）。 |
| 交付 | `perf_opt/MLADenseBwdOp.py` = 部署体副本（sha `604a54de…`，本轮无候选被采纳），未翻转 wrapper。 |

---

## 1. Baseline（本次实测，逐 tune workload）

`perf_records.jsonl` 的 `phase=baseline`（`candidate_id=p9-baseline-deployed`，单次采集；
与 perf8 同口径实测值 10 006 / 10 002 / 18 225 / 3 165 / 75 592 在 0.1–0.4% 内一致）。

| workload_id | dtype | T_op(us) | main(us) | us/迭代 | cube | mte1 | mte2 | fixpipe | aiv-vec |
|---|---|---:|---:|---:|---|---|---|---|---|
| ds-v3-b2-8k-bfloat16 | bf16 | **75 916.8** | 72 638.5 | 1.4323 | 0.5584 | 0.5268 | **0.5934** | 0.5129 | 0.2685 |
| ds-v3-4k-bfloat16 | bf16 | 10 016.5 | 9 217.7 | 1.4321 | 0.5337 | 0.5051 | 0.5469 | 0.4767 | 0.3355 |
| ds-v3-4k-float16 | fp16 | 10 014.3 | 9 216.1 | 1.4318 | 0.5337 | 0.5050 | 0.5475 | 0.4768 | 0.3355 |
| kimi-k2-8k-bfloat16 | bf16 | 18 224.4 | 17 430.3 | 1.3748 | 0.5650 | 0.5321 | 0.5725 | 0.4958 | 0.2844 |
| ds-v2-lite-3k-bfloat16 | bf16 | 3 165.3 | 2 890.9 | 1.5810 | 0.5163 | 0.4905 | 0.5208 | 0.4609 | 0.3307 |

8k 的 6 个 launch 拆分（同一次采集）：`_bwd_main` 72 638.5（95.7%）、`_dq_land` 1 602.7、
`ZerosLike` 955.0、`_delta` 716.6、`Range×2` 4.0。

与 owner 给的 8k **74 440.7 µs** 相比本次高 +2.0%（perf8 同机实测 75 592，perf6 74 383）：
**本机跨会话有 0.2–2% 的机器态漂移**，所以本报告一切结论只用**同一次会话内的交错 A/B**，
不与历史绝对值互比。

smoke（`mla-dense-bwd-smoke-bfloat16/float16`）只做精度（见 §6），不采性能。

排序（Phase 1）：8k（75.9 ms，最大且 MTE2 最满）→ kimi（18.2）→ 4k×2（10.0）→ 3k（3.17）。

---

## 2. P0-b：8k「28 块持久化」vs「grid=tiles」的 MTE2 机制诊断（不改 kernel）

### 2.1 采集

| 臂 | 文件 | 采集 | 原始证据 |
|---|---|---|---|
| grid=tiles（786.3 tile/核） | `deployed_baseline_bwd.py` | `collect.py --metrics full`（PipeUtilization/Memory/L2Cache）+ `PipeTimeline` | `profiles/p0b/base8k_full/`、`profiles/diag/p0b_base8k_tl/`（50.8 MB） |
| 28 块持久化（轮转取号） | `p9_round1_persistall.py`（= perf6 `c1` 形态，band 全开，仅诊断、不采纳） | 同上 | `profiles/p0b/persist8k_full/`、`profiles/diag/p0b_persist8k_tl/` |

墙钟：75 916.8 → **76 611.7 µs（+0.92%）**，`main` 72 638.5 → 73 330.6，`us/迭代`
1.4323 → 1.4459。复现了 perf6 的 +1.09% 与本轮 owner 记的 +0.92~1.09% 区间。

### 2.2 量化账（`p0b_account.py`，逐块 CSV 求和；28 核）

| 指标 | grid=tiles | 28 块持久化 | Δ |
|---|---:|---:|---:|
| `GM_to_L1_datas`（总装载字节） | 115 705 216 KB | 115 699 726 KB | **−0.005%** |
| `aic_mte2_instructions` | 11 668 480 | 11 624 504 | −0.38% |
| **`aic_mte2_time` / 核** | **40 760.0 µs** | **44 812.2 µs** | **+9.94%** |
| MTE2 达成带宽 / 核 | 103.8 GB/s | 94.4 GB/s | −9.1% |
| 每次迭代 MTE2 / 核 | 0.8037 µs | 0.8836 µs | +9.9% |
| 每迭代字节（全部核） | 83 436 B | 83 436 B | 0 |
| `aic_cube_time` / 核 | 38 359.3 µs | 38 359.3 µs | **0.00%** |
| `aic_scalar_time` / 核 | 4 267.5 µs | 4 840.6 µs | +13.4%（+0.57 ms） |
| `aiv_time` / 核 | 141 312 µs | 137 751 µs | −2.5% |
| `read_main_memory_datas`（HBM 读） | 118 502 714 KB | 119 016 646 KB | +0.43%（+18.4 MB/核） |
| L2 读请求总数 | 925 641 728 | 925 597 780 | −0.005% |
| ├ close-hit 占比 | **97.73%** | **93.07%** | **−4.66 pp** |
| ├ victim 占比 | 1.38% | 4.47% | +3.09 pp |
| ├ far-hit 占比 | 0.00% | **1.11%** | +1.11 pp |
| └ miss 占比（close+far） | 0.89% | 1.35% | +0.46 pp |
| `aic_icache_miss_rate` | 0.0 | 0.0 | 0 |
| `aic_mte1_time` / 核 | 36 188 µs | 35 652 µs | −1.5% |
| `aic_fixpipe_time` / 核 | 35 234 µs | 35 545 µs | +0.9% |

### 2.3 四个假说的裁决（逐条给出量化证据）

1. **块序言变大 ⇒ 否（方向都反）**。
   每 tile 的块首装载是 `k`+`v`+`kT` = 98 304 B，两侧**逐字节相同**（`GM_to_L1` −0.005%），
   DMA 指令数 −0.38%；而且持久化把块首装载次数从 786 次/核降到 **1 次/核**。
   全类上界：块首装载占 8k MTE2 字节的 `22 016 × 98 304 / 118.5 GB = **1.83%**`，
   即使整类归零也不可能解释 +9.9%（且符号相反）。
2. **I-cache ⇒ 否**。两臂 `aic_icache_miss_rate = 0.0`；生成码同源，只多一条任务循环回边
   （循环体内联，`get_kernel_source` 行数两侧一致，仅 `nlocal` 绑定不同）。
3. **同步 ⇒ 次要（≈14%）**。AIC scalar 忙时 +0.57 ms/核 = MTE2 增量（4.05 ms）的 **14.1%**，
   而且 scalar 不是 MTE2 管道；AIV 总忙时反而 −2.5%（跨任务重叠确实生效了）。
   若同步是主因，MTE2 的*忙时*不该上升（同步制造的是空隙，不是让管道更忙）。
4. **L1/L2 复用窗口 ⇒ 是（≈86%）**。这是唯一符号/量级都对得上的项：字节与指令数完全不变，
   而 **L2 读的“快类”占比掉 4.66 pp**，37.6M 次读从 close-hit 迁到 victim/far-hit/miss
   （victim ×3.2、far-hit 从 3 次到 10.3M 次），HBM 字节只 +0.43%。同一采集里
   `aic_mte2_time` +9.9% 与 `aic_mte2_active_bw` 103.8→94.4 GB/s 是同一件事的两面：
   **每字节的 DMA 代价**变贵，不是搬得更多。

**机制（可检验的因果链，与“与 tile/核 数同向、与 S_kv 无关”一致）**：
`grid=tiles` 时硬件按 pid 顺序把**相邻 28 个 tile** 同时派发（同一 head、n0 相邻），
这 28 个块的 q/do 行窗口彼此重叠（块 n0 从 `1.5·n0` 行起往后续读），L2 里同一批 q/do 行被
28 个块反复命中；持久化后每个核固定走自己的 `bid + 28w` 同余类，而**每个 tile 的迭代数随 n0
变化**（`n_it = 128 − n0/64`），跑过若干 tile 后 28 个核的 m0 相位彼此漂移，同时在飞的 28 个
q/do 窗口散到整个 S_q 区间，行在别的核复用前就被替换（victim +3.09 pp、far-hit 1.11%）。
漂移是**每 tile 累积**的 ⇒ 与“每块走过的 tile 数”同向（786 最坏、196 只 +1.8–2.9%、73 最轻），
与 `S_kv` 无关；每 tile 的固定开销 6.79 µs 在 4k（32 次迭代/tile）占比大，摊薄收益盖过这项损失
（4k −4.49%），8k（64 次迭代/tile）则亏。**这就是 perf6 的 band 门控（128–200 tile/核）的物理依据。**

**量化闭环**：MTE2 +4.05 ms/核（40.76 → 44.81 ms，vs cube 38.36 ⇒ MTE2 由第二名变成第一名管道）；
其中 HBM 字节增量只值 0.18 ms（4%），剩下 3.87 ms 全是达成带宽 −9.1%；
墙钟只涨 0.695 ms（+0.92%）——因为 MTE2 与 cube 的重叠吸收了它的约 80%，只有越过 cube 之后
的那一段暴露成墙钟。**结论：块序言与 I-cache 与本次回退无关；同步贡献 ≤10%；主因是持久化
轮转取号（stride = 28）打散了 L2 的 q/do 复用窗口。**

> 说明（工具能力）：本工具链的 `--aic-metrics=PipeTimeline` 只产出 `dump/DeviceProf*.bin`
> （base 50.8 MB / persist 0.1 MB），该 build 不落 `PipeTimeline*.csv`，因此本节的时间结构用
> **同一次采集的逐块 `PipeUtilization` 行**（22 016 / 28 行）反解，而不是 bin 的时间线。
> 逐块回归：`aic_cube_time = 0.7564 µs × n_it + 0.0`（截距≈0，纯按迭代计费）、
> `aic_mte2_time` 的逐块截距为负（−4.8 µs/tile，长 tile 的每迭代更便宜 = 复用更好），
> 进一步说明“序言”这一项在 8k 不是成本主体。

---

## 3. P0-a：Nk=128 最小原型（结构改动，未采纳）

### 3.1 预算账（`_BN 96→128` 的真实含义）

`_BN=128` 时五条 GEMM 形态**照抄**装不进任何一级 L0：

| 级 | BN=96（部署体） | BN=128 照抄形态 | 容量 | 结论 |
|---|---:|---:|---:|---|
| L0A | `a_k 36 864 + a_p 12 288 + a_t 12 288 = 61 440` | `49 152 + 16 384 + 16 384 = **81 920**` | 65 536 | 溢出 16 384 |
| L0B | `b_lo 24 576 + b_hi 36 864 = 61 440` | `24 576 + 49 152 = **73 728**` | 65 536 | 溢出 8 192 |
| L0C | `st 24 576 + dpt 24 576 + dq 49 152 + dk 73 728 + dv 49 152 = 221 184` | `32 768+32 768+49 152+98 304+65 536 = **278 528**` | 262 144 | 溢出 16 384 |

顺带定出这条形态的边界：**BN=96 就是五条形态能装进 L0A 的最大值**（BN=104 时
`a_k 39 936 + 2×13 312 = 66 560 > 65 536`），所以 96 不是随手选的，128 必须重排。

### 3.2 派生出的最小可编译形态（`perf_opt/p9_round2_bn128.py`，只读派生、不碰部署体）

1. **L0C**：`st_c`/`dpt_c` 共用一个 `(128,64)` fp32 累加器（DESIGN §15.4 的预算即按此算）：
   `32 768 + dq 49 152 + dk 98 304 + dv 65 536 = 245 760 B`（93.75%，设计红线 240 KiB）。
2. **L0A**：`a_p` 与 `a_t` 不能共用（layout 由 `transpose_A` 决定，实测
   `Get different layout for a_pt`），改让 **pT 复用 `a_k`**（同为 K-major A 操作数，
   dsT 的读者是上一条 dK MAD）：`a_k 49 152 + a_t 16 384 = 65 536`（100%）。
3. **L0B**：`b_hi` 收到 `(192,64)`，**dQ 的 K=128 拆成两段 K=64**（各配一个 kT 半块
   24 576 B）：`b_lo 24 576 + b_hi 24 576 = 49 152`（75%）。L0 操作数必须零原点，
   所以 `a_t` 也做成 `(64,64)` 每段载入一次（`Split/non-zero-origin L0 tiles are not supported`）。
4. **UB**：块尾 fp32 暂存从两块（`tail_u 49 152 + tailv_u 32 768`）改为**一块**
   `(64,192)`（dV 重暂存到它的前 128 列）。照抄时 `dyn_ubuf_bytes=239 104` 直接
   `EE1017 dynamicShareMemSize is invalid`（UB 物理 205 824 B 装得下，但调度器 per-scope
   预算 104 960 B 不够 ⇒ 加 `T.annotate_unlimit_memory("shared")`）；L0C→UB 的 copy
   两个轴都要求零原点，所以**不能靠切块**，只能共用暂存。
5. 其余（五条 GEMM 的数学、A5 旋转、dq 原子、dk/dv 写回、tile 形状语义）一字未改。

### 3.3 精度（全过）

| 门 | 结果 | 证据 |
|---|---|---|
| L0 | **33/33 PASS**，`max_diff=0.078373`（与部署体同量级 0.0784） | `logs/L0/bn128_L0.log` |
| L1 | **8/8 PASS**，`max_diff=0.112534` | `logs/L1/bn128_L1.log` |
| smoke | `B=1 S=512 H=8` bf16 `max_diff=6.47e-2`、非有限 0 | 同上 |
| 216 尾扫 / parity | **未跑**：8k A/B 已否决该分支（见 3.4），按“任一 case 回退 >1.5% 即回滚该分支”不进入长门 | — |

### 3.4 性能（8k，交错 A/B，每 rep 先 base 后 cand）

| workload | current best T_op | 候选 T_op | Δ | main | cube-share | mte1-share | mte2-share | fix-share | L0 |
|---|---:|---:|---:|---:|---|---|---|---|---|
| ds-v3-b2-8k-bfloat16 | 75 452.2 | **83 851.3** | **+11.13%** | 72 173.8 → 80 571.0 | 0.5583→0.4833 | 0.5270→0.3685 | 0.5934→0.3881 | 0.5142→0.3524 | PASS |

原始证据：`profiles/p0a_8k_r1/`（`ab_summary.json`、base_r0/cand_r0 全套 CSV）。
只跑 1 rep 即裁决的理由：目标要求 8k ≥ **−5%**，实测 **+11.13%**，是噪声带（0.46–0.54%）的 20 倍，
剩余 3 个 case 的回退无法改变结论，故不再消耗 4k/kimi/3k 的采集预算。

**为什么结构上没赚到（逐管道账）**：cube 时间**完全按工作量线性**（每块 48.79→65.55 µs = ×1.333，
与 128/96 吻合，`0.7564 µs/迭代` 不变），MTE1/MTE2/fixpipe 的*单位工作量*代价还都下降了
（per-block 46.05→49.98、51.86→52.65、44.94→47.80，而同块工作量 ×1.333）；
真正变差的是**重叠**：每块 AIC 总时 87.39→135.6 µs（×1.55），非 cube 忙时 38.6→70.1 µs（+81%），
`aic_cube_share` 0.5583→0.4833。也就是说，为了塞进 L0 而强制的三处复用
（st/dP 共累加器 ⇒ fixpipe→MAD 依赖；dV 走 a_k ⇒ dK→dV 的 WAR；dQ 两段 ⇒ a_t/b_hi 的两次
载入+WAR）把 AIC 的流水打断了，吃掉了 25% 迭代数本该带来的全部收益。
⇒ **Nk=128 想成立必须保留五条原始 GEMM 形态，而那要求 L0C 再多 32 768 B（st/dpt 各一份）
与 L0A/L0B 各多 16 384/8 192 B；这不是 tiling 参数问题，是 L0 容量墙。** 方向在本任务关闭。

---

## 4. Iteration Log（每轮含「候选 vs current best」对比表）

**current best = 部署体 `604a54de…`（本轮无候选被采纳，故全程不变）**

### Round 0 — Baseline 采集（5 个 tune workload，见 §1）

### Round 1 — 分支 `p9-persistall-diag`（P0-b 诊断，单一优化点：grid→28 块持久化）

| workload | current best T_op | 分支 T_op | Δ | mte2-share | MTE2/核 | L2 close-hit | HBM 读 | L0 | 结论 |
|---|---:|---:|---:|---|---:|---|---|---|---|
| ds-v3-b2-8k-bfloat16 | 75 916.8 | 76 611.7 | **+0.92%** | 0.5934→**0.6506** | +9.9% | 97.73→93.07% | +0.43% | PASS | 诊断用，**不采纳**（回退 >0.5% 且机制已定性） |

`config_no_gain/family_no_gain` 范围：本分支是“持久化轴在 786 tile/核 的 config”，
perf6 已给出 73/196/786 三点的全轴结论（+0.49% / −4.49% / +1.09%），本轮不复测其他点。

### Round 2 — 分支 `p9-bn128-proto`（P0-a，单一优化点：Nk 96→128 + 装进 L0 的必要重排）

| workload | current best T_op | 分支 T_op | Δ | cube-share | mte1 | mte2 | fixpipe | L0 | 结论 |
|---|---:|---:|---:|---|---|---|---|---|---|
| ds-v3-b2-8k-bfloat16 | 75 452.2 | 83 851.3 | **+11.13%** | 0.5583→0.4833 | 0.5270→0.3685 | 0.5934→0.3881 | 0.5142→0.3524 | PASS(33/33) | **拒绝并回滚** |

### Round 3 — 最终文件全量复测（= 部署体，逐字节相同）

| workload | base (µs) | final (µs) | Δ | L0 |
|---|---:|---:|---:|---|
| ds-v3-b2-8k-bfloat16 | 75 916.8 | 75 916.8 | 0.00%（同一文件） | PASS |
| ds-v3-4k-bfloat16 | 10 016.5 | 10 016.5 | 0.00% | PASS |
| ds-v3-4k-float16 | 10 014.3 | 10 014.3 | 0.00% | PASS |
| kimi-k2-8k-bfloat16 | 18 224.4 | 18 224.4 | 0.00% | PASS |
| ds-v2-lite-3k-bfloat16 | 3 165.3 | 3 165.3 | 0.00% | PASS |

合并/非回退检查：本轮没有可合并的 winner（两个分支都被实测否决），最终产物就是部署体本身，
因此“合并非回退”成立且 binary 等价；smoke 精度见 §6。

**中止条件**：`blocked`（参数/tiling 无剩余候选；两个结构方向都被实测否决：
持久化轴 perf6 三档 + 本轮 8k 机制闭合；Nk 轴 L0 容量墙 + 唯一可编译形态实测 +11.13%），
且达到 `max_stage4_experiments` 的投入判断（12 个实验预算内用了 2 个结构分支 + 2 个诊断采集）。

---

## 5. P1 / P2 未执行的量化理由

- **P1（块尾 SIMD cast + 显式清零判别）**：上限按 owner 记 +1.3%（8k），本机 8k 交错 A/B 的
  spread 是 0.46–0.54%，即效应量 ≈ 2.4× spread，必须走 `ab_test.py` 的多 run 协议；
  而采纳前置条件是 **216 cell 尾扫**（perf6 同扫实测 6 213 s ≈ 103 min）——本轮剩余预算
  让“诊断 + 两个结构方向 + 全量交付/gate”优先。清零判别器（清零 `tail_u` 后坏值变 0 ⇒
  未初始化读可修；仍 `0x7fff` ⇒ buffer 别名、停止）本身很便宜，但它只在**已经做了 SIMD 尾部**的
  候选上才有意义，故与 P1 一起推迟。
- **P2（块首 k/v/kT 预取）**：需要 2× 任务体复制（`_fill` 与 GB 的版本名要再展开一套），
  判据只有 ≥0.5%，同样落在噪声带内；且 §2 已证明 8k 的瓶颈是 **q/do 的 L2 复用窗口**
  而不是块首装载（块首只占 1.83% MTE2 字节），预取块首对 8k 无收益预期。
- **顺序约束（本轮实测的流程坑）**：`perf_records.jsonl` 是 append-only 且 gate 4 要求每个 tune
  workload **恰有一条** final 记录，因此 final 记录一旦写下就**锁定了候选**——之后即便 P1/P2 做出
  正收益也无法再采纳（再加 final 行会触发“必须恰有一条 final”/“final 来自多个候选”）。所以
  “时间允许的后补优化”必须在写 final 记录**之前**完成，final 采集应是本阶段最后一步设备工作。
  本轮在 8k A/B 已否决 P0-a 之后即写了 final 记录（当时判断 P1/P2 不进预算），事后确认这使
  P1/P2 从“可做”变为“不可采纳”，如实记录为流程问题（见 §7 第 5 条）。
- 这两项在 `workload_inventory.json` 的 `tuning_status` 里如实记 `no_gain`/未执行，不冒充已调优。

---

## 6. Final Summary

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py::_bwd_kernel::_bwd_main | ds-v3-b2-8k-bfloat16 | 75916.789 | 75916.789 | p9-final-merged |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py::_bwd_kernel::_bwd_main | ds-v3-4k-bfloat16 | 10016.465 | 10016.465 | p9-final-merged |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py::_bwd_kernel::_bwd_main | ds-v3-4k-float16 | 10014.289 | 10014.289 | p9-final-merged |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py::_bwd_kernel::_bwd_main | kimi-k2-8k-bfloat16 | 18224.410 | 18224.410 | p9-final-merged |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py::_bwd_kernel::_bwd_main | ds-v2-lite-3k-bfloat16 | 3165.309 | 3165.309 | p9-final-merged |

全部 `phase=final` 记录来自同一最终候选 `p9-final-merged`（`perf_opt/MLADenseBwdOp.py`，
sha `604a54de…`，与部署体逐字节相同）；因为本轮没有候选被采纳，同一文件的一次采集同时
充当该 workload 的 baseline 与 final 记录（`perf_records.jsonl` 两行同 `duration_us`，
`note` 里注明）。smoke 两项只做精度：`MLADenseBwdOp.py --level L0` 覆盖
`L0-1 bf16-manifest-smoke` / `L0-2 fp16-manifest-smoke` → **33/33 PASS**（§6.1）。
skip：无（7 个 workload 全部参与：5 tune + 2 smoke）。

### 6.1 最终文件精度

| 项 | 结果 | 证据 |
|---|---|---|
| L0（含两个 manifest smoke 几何 L0-1/L0-2） | **33/33 PASS**，`max_diff=0.078373`（550.5 s） | `logs/final/L0_final.log` |
| L1 | **8/8 PASS**，`max_diff=0.112534`（141.7 s） | `logs/final/L1_final.log` |
| P0-a 候选自身的 L0/L1 | 33/33、8/8 PASS（同一 harness） | `logs/L0/bn128_L0.log`、`logs/L1/bn128_L1.log` |
| smoke 两项 | `precision_pass=true`（L0-1/L0-2 即 manifest smoke 几何） | 同上 |

### 6.2 交付与不变量

- `perf_opt/MLADenseBwdOp.py` = 部署体副本，sha256 `604a54de850f15e30b8316453a13764ed32726b73ba57e3a4ca0e90eb0e15901`。
- **未修改**部署态 `.../mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py`、op、manifest、test、bench、wrapper；
  本阶段写域只有 `examples/mla_dense_bwd_perf9/perf_opt/`。wrapper 的 baseline/perf_opt 切换块未翻转。
- 回退点：`perf_opt/deployed_baseline_bwd.py`（同 sha）。

---

## 7. Skill Retrospective

| # | finding | vp_type |
|---|---|---|
| 1 | **持久化 grid 的负面边界要用“L2 读类占比”判，不是字节数**：8k 786 tile/核 时字节/指令完全不变，`aic_mte2_time` +9.9%，唯一变的是 L2 close-hit 97.73→93.07%、far-hit 0→1.11%、victim ×3.2。判据：`aic_mte2_active_bw` 掉 >5% 且 `GM_to_L1` 不变 ⇒ 复用窗口丢失，属持久化轮转的 stride 效应（与 tile/核 同向、与 S_kv 无关）。evidence: §2.2 表；repro: 本任务 `p0b_account.py` + `p9_round1_persistall.py`（repro-missing：尚未最小化到单 GEMM 形态）；toolchain_stamp `7a52f2f1…`。 | D（实测常数/机制）+ P（判据） |
| 2 | **`_BN` 不是自由参数，L0A 决定它的上界**：本算子五条 GEMM 形态下 BN=96 → L0A 61 440/65 536，BN=104 → 66 560 已溢出 ⇒ 96 是最大值。要往上走只能重排，而重排的代价必须逐管道核账（本轮：cube 线性、单位工作量代价全降、但 `cube_share` 0.558→0.483、非 cube 忙时 +81% ⇒ +11.1%）。 | D + P（“先算 L0A/L0B/L0C 三级再谈 tiling”） |
| 3 | 工具链事实：`--aic-metrics=PipeTimeline` 在本 build **不落 CSV**（只有 `dump/DeviceProf*.bin`，base 8k 50.8 MB / 28 块 0.1 MB），时间结构要用逐块 `PipeUtilization` 行反解；`T.annotate_unlimit_memory("shared")` 能让 Z3 调度器越过 per-scope 预算（104 960 B），但 **launch 期还有一道 `dyn_ubuf` 上限**（239 104 B 被 CANN 以 EE1017 拒），只能靠减缓冲解决，且 L0C→UB copy 两轴都必须零原点（不能切块）。 | D（能力缺口候选：见 §7.1） |
| 5 | **final 记录写入顺序是硬约束**：append-only + “恰一条 final/单一候选” ⇒ final 采集必须是本阶段最后的设备工作；先写 final 再用剩余时间试 P1/P2，会让后补优化**结构上无法采纳**（本轮 P1/P2 因此止步，尽管时钟还剩）。下轮纪律：先把所有候选分支跑到结论，再写 final。 | R（流程，需人工审批） |
| 4 | 8k 的 216 cell 尾扫成本（103 min）与 P1 的 +1.3% 上限不匹配 ⇒ 这类“小步快扫”的采纳流程应允许**先按 ab_test 协议裁决性能、再用缩小但按风险定向的尾扫**（只扫 `S_kv ∈ 96k ± {8,16,32,64}` 的尾块 × 2 dtype）。本任务没做，只记录建议。 | R（流程，需人工审批） |

### 7.1 capability_gap / pattern-library 回写

- 已回写 pattern-library：见 `.agents/platforms/toolchains/ascend/knowledge/execution-patterns.md`
  新增 `CONST-950-persistent-l2-window-loss`（D 类，含本任务实测表与工具链戳），并在
  `PL-950-persistent-gemm-tile-loop` 末尾追加“perf9 边界补记”（tiles/核 ≥ ~400 时先测
  `aic_mte2_active_bw` 再决定是否启用）。
- 已回写 traps：`.agents/platforms/toolchains/ascend/knowledge/traps-950pr-execution.md`
  新增 `TRAP-950-l0-region-zero-origin`（L0 操作数与 L0C→UB copy 的零原点/单 layout 约束）。
- 已回写 capability-gaps：`.agents/platforms/toolchains/ascend/knowledge/capability-gaps.md`
  新增 `CG-950-pipetimeline-no-csv`（`--aic-metrics=PipeTimeline` 只落二进制 dump，不落 CSV，
  按 AGENTS.md「发现即登记」的要求在发现阶段登记，含绕法与边界）。
- repro：两条都标 `repro-missing`（候选文件 `p9_round2_bn128.py` / `p9_round1_persistall.py`
  是完整可复现体，但尚未裁成最小 repro 脚本），待下一轮蒸馏补。

### 7.2 value point proposals

| id | vp_type | 内容 | 证据 |
|---|---|---|---|
| `BP_persist_gate_l2_window` | P | 持久化 grid 移植前先测 `GM_to_L1` 字节 × `aic_mte2_active_bw`：字节不变而 active_bw 掉 >5% ⇒ 不要开（与 tile/核 数同向） | 本任务 §2；perf6 band 门控的成功侧（4k −4.49%）是同一条判据的正面 |
| `CONST-950-persistent-l2-window-loss` | D | 786 tile/核：close-hit −4.66 pp、far-hit 0→1.11%、mte2 +9.9%、墙钟 +0.92% | `profiles/p0b/{base,persist}8k_full` |
| `BP_nk_l0_three_level_audit` | P | 改 `_BN` 前把 L0A/L0B/L0C 三级都算一遍；任一级的“装进去”方案若要求共用累加器/别名 A 操作数，先估 `cube_share` 损失再决定是否值得做 | 本任务 §3.1/§3.4 |
| `CONST-950-bn96-is-l0a-max` | D | 本形态 BN 上界 = 96（L0A 61 440/65 536；104 时 66 560 溢出） | §3.1 |
