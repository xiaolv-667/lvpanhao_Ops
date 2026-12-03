# Ascend950PR_9579 实测代价常数（Stage 4 回填）

条目按 [knowledge-entry-schema.md](../../../../skills/_shared/standards/knowledge-entry-schema.md) 登记；
本文件只记**真机实测**常数，不引用型号 INI 的频率字段换算值。

---
id: CONST-950-gemm-mte2-burst
kind: constant
status: verified
origin_task: shared_expert_mlp-SharedExpertMLPFwdOp-20261124T132107Z (Stage 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-24
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-gemm-l1-fill.py
---

# bf16 L1 操作数 GEMM 的 MTE2 有效带宽取决于每行 DMA 段长度

被测算子：`C = A[m,k] @ B[n,k]^T`，A/B 均按 `(rows, k)` 存放，`transpose_B=True` 的
L1 操作数路径（`ascend_gemm_l1` 模板 + `T.Pipelined` 多版本 L1），fp32 L0C 累加，
`m=512, n=36864, k=7168, bf16`，`block_m=256, block_n=256, num_stages=3`。

| block_k | 每行 DMA 段 | `aic_mte2_active_bw` | gate/up 时延 |
|---:|---:|---:|---:|
| 64 | 128 B | 70 GB/s/core | 1201.6 µs |
| 128 | 256 B | 101–105 GB/s/core | 811.8 µs |
| 256 | 512 B | — | 818.9 µs（`num_stages=2`，L1 恰好 512 KiB） |

- 聚合口径：28 Cube 核 × 101–105 GB/s ≈ **2.7–2.9 TB/s** 的 L2→L1 填充带宽（MTE2 满载时）。
- 对照常数：HBM 有效带宽 **1.42–1.48 TB/s**（`kimi-k2-t1`：权重 792 MB / 535.9 µs = 1.48 TB/s，
  权重只读一遍、无复用）。
- 对照常数：bf16 Cube 有效峰值 **356–359 TF/s**（256×256 tile、k=18432 的 down GEMM，
  `aic_cube_ratio=0.978` × 367.6 µs = 358 µs，而 378 TF/s 的名义下界是 357 µs）。

边界：结论限于 bf16/fp16 L1 操作数 NT GEMM + 本工具链的 `ascend_gemm_l1` 模板；`block_k=256`
只测到「不比 128 快」，未验证更大 K 块（L1 预算不允许 `block_k ≥ 192` 配 `num_stages ≥ 3`）。
`aic_mte2_active_bw` 是 PipeUtilization CSV 的逐 block 字段，本表取其块间均值。

---

id: CONST-950-kernel-launch-floor-48blk
kind: constant
status: verified
origin_task: engram_gate_conv-engram_gate_conv-20261124T171256Z (Stage 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-24
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/TRAP-950-rowload-dma-chain.py
provenance: 溯源见 origin_task；`engram_gate_conv_perf/perf_opt/opt_log.md` §1.3/§2/§4，
  `perf_opt/experiments/floor_probe.py` kind=0，原始采集 `perf_opt/profiles/floor/*`
apis: [T.Kernel, T.copy]
dtype: [bfloat16]
---

# 小算子 launch 地板：48 块一维 grid ≈ 2.7–2.8 µs（Task Duration 口径）

单 launch、`T.Kernel(48)`、d=768、bf16，每块只做 1 条行装载 + 2 条行落盘：msopprof
`Task Duration(us)` = **2.72 / 2.75 / 2.83 µs**（三次独立采集，另一次 3.44 µs 为同分布上沿）。
这既是该几何的**地板**，也是「多一次 launch 的代价」：两段 launch 的结构天然多付 ≈2.7 µs。

用途：判「两段 launch 备选是否可能胜出」。本算子的设计层不确定常数①（DESIGN 假设 2–5 µs）由此锚定为
2.7 µs，两段结构因此在 `train-s96` 上实测 9.99 µs vs 单 launch 8.46 µs（+18%），备选被否。

边界：地板随 grid 与 dtype 变化未系统扫描；`grid=1` 的同一探针给出 5.7–6.0 µs（与 grid=48 反向），
说明 1-D grid 的调度形态在极小 grid 下另有开销，**不要**用 grid=1 的 kernel 测地板。
口径是同任务平台的 kernel-only Task Duration，不是端到端时延，也不是 NPU event。

---

id: CONST-950-launch-floor-grid-sweep
kind: constant
status: verified
origin_task: engram_decode-engram_decode-20261124T171256Z (Stage 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-24
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/CONST-950-launch-floor-grid-sweep.py
provenance: 溯源见 origin_task；`engram_decode_perf/perf_opt/opt_log.md` §2.2/§2.3/§5.3，
  `perf_opt/experiments/probe_floor.py`，原始采集 `perf_opt/profiles/floor/*`、
  `perf_opt/profiles/probe/*`
apis: [T.Kernel, T.copy]
dtype: [float16, bfloat16]
---

# launch 地板随 grid 的补扫（4/8/16 块）+ 两段 launch 算子地板 + mix 提升代价

补齐 `CONST-950-kernel-launch-floor-48blk`（grid=48）在**小 grid** 上的空白：同形态最小 kernel
（每块 1 条行装载 + 1 条行落盘，行宽 512 fp16，无其他工作），msopprof `Task Duration(us)`：

| grid | 2026-11-24 三采中位 | 2026-11-25 复跑（repro） |
|---:|---:|---:|
| 4 | **2.690** | 2.711 |
| 8 | **2.961** | 2.766 |
| 16 | **2.894** | 2.770 |

- **grid 4–48 的地板都在 2.7–3.0 µs 区间**（grid=1 例外，见上一条边界），因此
  **两次 launch 的算子结构性地板 = 5.4–5.9 µs**。解码类小算子的 T_op 若已进入 8–9 µs 区间，
  地板项通常占 65–70%，此时「再多一个 pass / 再省一条 DMA」的量级只有 0.1–0.5 µs。
- **mix(AIC+AIV) 提升代价 ≈ 0.49 µs**（同几何、同 grid）：同一 project kernel 去掉全部 AIV 代码后
  serving-b4 由 4.878 → 4.199 µs；把 AIV 侧缩成 1 条 1 行 copy（字节量降到 1/16）仍要 4.693 µs。
  即「只要块内存在 AIV 工作」就付 ≈0.49 µs 固定代价，其后的 AIV 字节按 ≈1.2 µs/MB（聚合）计。
  该值仅在本条目的矩阵形状（16 块 × `block_n=64` × `block_k=256`）下实测。

边界：fp16/bf16、1 维 grid、单波；不同 occupancy 与多波形态未扫。口径是 kernel-only
Task Duration，不是端到端时延、也不是 NPU event。

---
id: CONST-950-atomic-tier-cost
kind: constant
status: verified
origin_task: moe_permute_align-moe_permute_align-20261124T171256Z (Stage 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-25
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/CONST-950-atomic-tier-cost.py
provenance: 溯源见 origin_task；`examples/moe_permute_align_perf/perf_opt/opt_log.md` §2（机制探针）、
  `perf_opt/logs/probe/mechanisms2.log`、原始采集 `perf_opt/profiles/r0_base/msprof/*` 与
  `perf_opt/probes/probe_mechanisms.py`
apis: [T.atomic_add, T.SimtVF, T.Parallel]
dtype: [int32]
---

# 逐 lane 原子/散写的层级代价（GM 原子 ≈1465 cyc vs UB 原子 ≈5 cyc/路由）

同一几何（numel=32768 条路由、56 核 × 128 SIMT lane、每 lane 5 条路由，int32），
`msprof` kernel `Task Duration(us)`：

| 探针（单机制单 launch） | `Task Duration` | 每路由代价（增量） |
|---|---:|---:|
| `contiguous`：每路由写自己下标 | 2.21 | 基线 |
| `scattered`：每路由写在 32768 长数组中打散的地址 | **6.70** | **+14 cyc** |
| `ub_atomic`：每路由对 **UB** 游标 `atomic_add(+1, prev)` + 连续写 | **4.05** | **+5 cyc** |
| `gm_atomic`：每路由对 **GM** 游标 `atomic_add(+1, prev)` + 打散写（= 计数器 bump 分配器） | **586.03** | **≈+1465 cyc** |
| `hist_compare`：直方图「每 token × E 个 lane 比较累加」 | 29.08 | 每 element-iter ≈82 cyc |
| `hist_atomic`：直方图「每路由一次 UB 原子自增」 | **3.79** | O(numel) |

结论与判据：

1. **同一条算法，原子所在层级决定 150×**：`gm_atomic` 586.03 vs `ub_atomic` 4.05。GM 原子在
   SIMT 逐 lane 形态下被串行化（每 lane 一次往返、无流水），UB 原子近乎免费。
   ⇒ 任何「每元素一次 GM 原子」的分配器/计数器（bump allocator、直方图、去重标记）在 950PR 上
   都是每元素 ~0.9 µs 量级，必须先换算再选结构。
2. **逐 lane 数据相关 GM *写* 很便宜**（+14 cyc/路由）：散射写本身不是瓶颈，别为了「避免散写」去
   做 UB 暂存（实测 UB 暂存 + 整块 DMA 出 = 15.54 µs，比直写 GM 的 6.70 µs 更慢）。
3. **直方图优先用「每路由一次 UB 原子」**，而不是「expert 维 lane 比较累加」：29.08 → 3.79 µs。
   8 条独立累加链的展开只能到 11.57 µs（2.5×），仍劣于原子形态。

边界：int32、1 维 grid、`T.SimtVF(threads=128)`、单波 56 块；未测 fp32 原子、Cube 侧原子、
`T.Parallel` 宽度 32/64 的形态，也未测跨核争用（本组测量每核写自己的缓冲，无跨核热点）。
口径是 kernel-only `Task Duration`，不是端到端时延、也不是 NPU event。

---
id: CONST-950-cube-queryloop-stages3-knee
kind: constant
status: verified
origin_task: mla_varlen_bwd-MLAVarlenBwdOp-20261125T063532Z (Stage 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-25
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro-missing
provenance: 溯源见 origin_task；`examples/mla_varlen_bwd_perf/perf_opt/opt_log.md` §2.1（候选 vs
  current best 表）、`perf_records.jsonl`（r1-c3 / r1-c4 / r1-c7 行）、原始采集
  `perf_opt/profiles/round1/*_c3.json`、`perf_opt/profiles/round2/*_c4,c7.json`；
  待补 repro：把 MLA bwd 主 pass 裁成 1 tile（5 GEMM + 2 段向量 epilogue + 1 次原子 store、
  `q_s/do_s` 单版本、L0 单版本），扫 `num_stages` 2/3/4 报每迭代单价。
apis: [T.Pipelined, T.gemm, T.alloc_l1, T.alloc_l0a, T.alloc_l0b, T.alloc_l0c, T.dual_copy]
dtype: [bfloat16, float16]
---

# Cube「5 GEMM + 向量 epilogue + 原子 store」查询块循环的 `num_stages` 拐点是 3

被测算子：MLA packed prefill backward 主 pass（key-stationary，`block_n=96` key 行 × `block_m=64`
查询行，5 个显式 L0 GEMM，L0A/L0B/L0C 均单版本，UB 半区 `dual_copy`，每迭代 1 次 `dq` store-atomic），
每迭代：`mte2` 填充 q/do → `mte1` 装 L0 → `mad` ×5 → `fixpipe`(L0C→UB) → AIV epilogue →
UB→L1 → `mte1` → `mad`。平台 kernel `Task Duration(us)`，`T_op` = 一次调用全部 launch 求和：

| `num_stages` | ds-v3-8x4k bf16 `T_op` | ds-v3-mixed bf16 `T_op` | 每迭代（8x4k / mixed） |
|---:|---:|---:|---|
| 1 | （未测，L1 单版本等价形态） | — | — |
| 2（原设计） | 203 983.0 µs | 689 184.2 µs | 3.83 / 5.07 µs |
| **3（拐点）** | **168 556.1 µs（−17.4%）** | **563 712.1 µs（−18.2%）** | **3.14 / 4.14 µs** |
| 4 | 172 179.4 µs（−15.6%） | 574 108.5 µs（−16.7%） | 3.22 / 4.22 µs |
| 5（配自然 (K,N) 操作数） | 176 003.8 µs（−13.7%） | 593 154.5 µs（−13.9%） | 3.29 / 4.36 µs |

机制（同一次采集的 sum 口径 share × 每迭代时间）：

| 变体 | mad | mte1 | mte2 | fixpipe | scalar | 管道和 vs 迭代墙钟 |
|---|---:|---:|---:|---:|---:|---|
| stages=2 | 0.80 | 0.73 | 1.18 | 0.62 | 0.11 | 3.44 vs 3.83（无重叠） |
| stages=3 | 0.80 | 0.68 | 1.70 | 0.56 | 0.13 | **3.87 vs 3.14（出现重叠）** |
| stages=4 | 0.80 | 0.64 | 1.54 | 0.56 | 0.13 | 3.67 vs 3.22 |
| stages=5 | 0.80 | 0.66 | 1.27 | 0.58 | 0.10 | 3.41 vs 3.29 |

判据：**AIC 五管道忙时之和首次超过迭代墙钟 = 真实跨迭代重叠开始**（stages=3）。更深（4/5）
反而回退，同时 `aic_mte2_share` 回落（54% → 47.9% → 38.7%），即 L1 版本数上升后预取深度不再转化为
重叠。所以「加大 num_stages」不是单调收益，须以「管道和 > 墙钟」为该结构的判据。

边界：结论限于该结构族（单版本 L0 + 单版本 UB 半区 + 每迭代 1 个查询块填充的本工具链 Cube 混合体）
与 96×64 tile；L1 预算 524 288 B 下 stages≤5 可编译。未测「L0 双版本 + 更深 stages」的组合
（L0B 在本 tile 下只剩 4 KiB，装不下第二份）。

---
id: CONST-950-packed-unitprice-vs-request-length
kind: constant
status: verified
origin_task: mla_varlen_bwd-MLAVarlenBwdOp-20261125T063532Z (Stage 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-25
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro-missing
provenance: 溯源见 origin_task；`examples/mla_varlen_bwd_perf/perf_opt/opt_log.md` §2.1/§2.2/§2.3、
  `perf_opt/profiles/probe-6x5376`, `probe-1x16384`, `probe-1x16384-H16`（同构对照，实现 = Stage 3 基线
  与 stages=3 两版），逐块 `aic_time` / `L2Cache*.csv` 汇总；待补 repro：把主 pass 裁到固定 2 个 tile
  （一个 len=4096、一个 len=16384），同一次 capture 输出每迭代单价，证明该常数随 request 长度分层。
apis: [T.copy, T.Pipelined, T.Kernel]
dtype: [bfloat16]
---

# packed 变长注意力的每迭代单价随 request 长度分层（len≤5376 ≈3.1 µs vs len=16384 ≈4.3 µs）

同一 tile（`block_n=96`/`block_m=64`）、同一 pipeline 设置、**同构（所有 request 等长）**对照，
每迭代单价 = `main_us × 28 / iterations`（iterations 按 key-stationary 因果循环公式复算）：

| 同构 case | iterations | `T_op`（stages=2） | µs/iter | `T_op`（stages=3） | µs/iter |
|---|---:|---:|---:|---:|---:|
| 6×5376（与 mixed 同 token 数） | 1 849 344 | 259 517.2 µs | 3.830 | 211 799.9 µs | **3.108** |
| 8×4096 | 1 441 792 | 203 983.0 µs | 3.832 | 168 556.1 µs | **3.144** |
| 1×16384（单长请求） | 2 818 048 | 529 639.6 µs | **5.230** | 432 500.6 µs | **4.264** |
| 1×16384, H=16（footprint ÷8） | 352 256 | 64 603.8 µs | 5.105 | — | — |
| ds-v3-mixed（16384 主导） | 3 770 496 | 689 184.2 µs | 5.069 | 563 712.1 µs | 4.138 |

同时测到的排除项（同一份采集）：

1. **不是异质性/长尾**：逐核累计 `Σ aic_time` 的 max/mean = 1.004（8x4k）/ 1.007（mixed）/
   1.006（kimi）⇒ 硬件动态派发把每核工作量抹平到 0.7% 内；等长 6×5376 与混合 mixed 的差
   完全由长度解释。
2. **不是 L2 footprint**：H 降 8× 不变快（5.105 vs 5.230）；L2 读命中率 8x4k 64.4% /
   mixed 59.4% / 6×5376 61.7% / 1×16384 54.9%，无量级差（`L2Cache*.csv` 逐 cube 行均值）。
3. **不是填充字节/描述符数**：把每迭代 GM 填充从 82 432 B / 4 条（q,qT,do,doT）降到
   40 960 B / 2 条（自然 (K,N) 操作数，dk/dv 逐位不变）后，`aic_mte2` 忙时 1.176 → 1.164 µs/迭代
   （−1%），`aic_mte2_active_bw` 反而 79.3 → 45.2 GB/s ⇒ 该 pipe 在本平台是**往返延迟受限**。

推论（供设计期 roofline 用）：把单价当常数（如 2.97–3.19 µs/迭代）线性投影变长 workload 会低估
长请求主导的 case（本例 ds-v3-mixed 实测 689 ms vs 投影 400–430 ms，1.60–1.72×）；
按长度分层的单价才可用于投影。

边界：限于本结构族（key-stationary、每迭代装 1 个 64 行查询块、L1 单/双版本）与 bf16、H≤128、
单卡 28 cube 核；未测 len>16384（manifest 上限）、未测「一次装多个查询块」的填充粒度。

---
id: CONST-950-grid-tail-wave
kind: constant
status: verified
origin_task: shared_expert_mlp-SharedExpertMLPFwdOp-20261125 (Stage 4 round 2)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-25
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-silu-sfu-epilogue.py
---

# 28 Cube 核上的尾波代价：块数不是 28 的整数倍时约 +6%

同一 fused gate/up kernel（m=512, k=7168, bf16, block 256×128×128, ns=3），只改 S 以改变块数：

| S | 块数 | 波次 | 每 tile 时延 |
|---:|---:|---:|---:|
| 14336 | 224 | 8.00 | 5.36 µs |
| 16128 | 252 | 9.00 | 5.35 µs |
| 18432 | 288 | 10.29 | **5.67 µs（+6.0%）** |

- 块数 = `ceil(m/bm) × ceil(S/bn)`；硬件按块动态派发，==整数波时无尾波损失，
  非整数波时 makespan 由「最忙的核」决定（288 = 28×10 + 8 → 8 个核做 11 块）。
- tile 必须是 16 的倍数，因此对 S=18432、bm=256、bn=128 无法把块数调成 28 的倍数
  （需要 `18432/bn ≡ 0 (mod 14)`，无 16 倍数解）。
- 消除手段（未在本任务实施）：尾波 split-K（多一次 fp32 部分和往返，约 +105 µs，净负）、
  persistent grid + 核内动态均衡、或把尾波 tile 拆成更细的 N 块单独 launch。
  本轮只记录代价常数，不作可用性结论。

---
id: CONST-950-gemm-per-tile-floor
kind: constant
status: verified
origin_task: shared_expert_mlp-SharedExpertMLPFwdOp-20261126T105015Z (Stage 4, M-region round)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-26
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/CONST-950-gemm-per-tile-floor.py
apis: [T.Pipelined, T.gemm, T.alloc_l1, T.alloc_l0c]
dtype: [bfloat16]
---

# 每个输出 tile 的固定开销 ≈ 3.3 µs（与 K 步数无关，也不随 block 派发摊薄）

被测算子：bf16 NT GEMM（`transpose_B=True`，`ascend_gemm_l1` 模板），
`m=4096, n=7168, tile 256×256×128, num_stages=3`，448 块 = **16.00 波**（28 Cube 核，无尾波）。

| k | K 步数 | 实测 | 由 `T = 16 波 ×(steps·s + c)` 反解 |
|---:|---:|---:|---:|
| 1024 | 8 | 210.4 µs | c = 3.23 µs（s = 1.256 µs） |
| 2048 | 16 | 369.4 µs | c = 3.25 µs |
| 4096 | 32 | 692.8 µs | c = 3.57 µs |

- `c` 与 K 步数**无关**（3.2–3.6 µs），与 `CONST-950-kernel-launch-floor-48blk` 的
  2.7–3.0 µs「块生命周期地板」同量级，另加 fixpipe 排空。
- **不可摊薄**：让一个 block 串行做 2 个相邻 N tile（`nsub=2`，块数 448→224）实测
  **368.0 vs 368.9 µs（无变化）**；`num_stages=2`（prologue 减半）368.3–370.0 vs 369.4（无变化）。
  → 该开销按「(tile, K 循环)」计，**不按 block 派发计**，也不能靠缩短 prologue 消除。
- 推论（可直接用于 roofline 修正）：短 K 的 prefill 会被它主导——
  `ds-v3-t4096` 的 down（16 波）≈ 53 µs、gate/up（10 波）≈ 51 µs 属于结构性下限。

边界：结论限于 bf16、256×256×128 / ns=3、448 块 = 整数波的形态；其它 tile/波次未扫。
口径是 msopprof `Task Duration(us)`（repro 用 wall clock，kernel 时长 ≥210 µs 时偏差 <1%）。

---
id: CONST-950-simdvf-call-floor
kind: constant
status: verified
origin_task: rope-RoPEFwdOp-20261126T203314Z
toolchain: TileLang ascend 0.1.15; CANN 9.2.1; 2026-11-26
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro-missing
apis: [T.SimdVF, T.simd.vld, T.simd.vsts, T.simd.vselr]
dtype: [float16, bfloat16]
---

# `T.SimdVF` 调用的固定开销 ≈ 0.3–0.6 µs（小 tile 时比算术本身贵）

RoPE 的 16-bit 区域把逐元素旋转换成寄存器形式（见 `PL-950-simd-rope-pair-rotate`）后出现一个哑元：
每 head-row（64 列 = 32 对）的 `vld+vcvt+vselr+vmul+vmula+vcvt+vsts` 实测 **8.1 ns**（≈2 cyc/指令，
`perf_opt/experiments/probe_simd_cost.py` 单 launch 微基准），但整块 vec 时间远高于「head-row 数 × 8.1 ns」。
用「每块 vec 时间 − 纯算术时间」按调用次数反解，得到每次 `SimdVF` 调用 **0.3–0.6 µs**：

| 区域 | 每块调用数 | head-row/调用 | 实测 vec | 纯算术推算 | 反解固定开销 |
|---|---:|---:|---:|---:|---:|
| phi-2 (`half=16`, bt=6) | 6 | 48 | 4.06 µs | 0.39 µs | ≈0.61 µs |
| phi-2 (bt=12) | 3 | 96 | 4.76 µs | 0.78 µs | ≈1.3 µs（含块结构变化） |
| gptj (`half=32`, bt=4) | 4 | 16 | 2.30 µs | 0.52 µs | ≈0.45 µs |
| llama prefill (`half=64`, bt=4) | 8 | 32 | 3.60 µs | 2.1 µs | ≈0.19 µs |

- 直接后果：phi-2 的寄存器旋转**单独使用是负收益**（12.25 → 13.97 µs，+14%），把子块 6→3（`bt` 6→12/3）
  后才变成 −15%。小 tile 的向量化候选必须先把「调用次数」压下来再比算术。
- 同一机制解释了 prefill 的子块合并收益：`bt` 4→16（`nsub` 8→2）使 16-bit NeoX 从 79.2 → 72.1 µs，
  其中一半来自 `SimdVF` 调用次数减半、一半来自 16 行 DMA 的 mte2 改善（3.64 → 2.48 µs/块）。

边界：反解值由「块时间模型」得到，不是直接计数器；口径为 msopprof `Task Duration(us)`。
不同 `SimdVF` 体内的寄存器数量会影响该常数（未逐形态扫描）。
repro 缺失：该常数需要一次「单调用指令代价」计时（同任务 `perf_opt/experiments/probe_simd_cost.py`
+ `run_cost.py` 的 A/B ablation），尚未最小化到知识域；`repro/PL-950-simd-rope-pair-rotate.py`
证明的是同一条指令链的数值正确性。

---
id: CONST-950-rope-table-gather-share
kind: constant
status: verified
origin_task: rope-RoPEFwdOp-20261126T203314Z
toolchain: TileLang ascend 0.1.15; CANN 9.2.1; 2026-11-26
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro-missing
apis: [T.SimtVF, T.Parallel, T.vectorized]
dtype: [float16, bfloat16]
---

# RoPE 的 cos/sin 表 gather 按「列 chunk」重复：gptj 单项占 26%

RoPE 按 (row block, column chunk) 组织 grid，每个 block 都要按行号把 cos/sin 行取进 UB。
表行由 `positions` 决定（数据相关行地址），所以只能走 lane 级 GM 读（每 lane 8 B = 4 个 fp16，
`CONST-950-simt-lane-vec-8b`），无法用描述符化 DMA。代价因此 **按 (行, 列 chunk) 计**：

| 形态 | 每行表读数 | gptj-6b-prefill 实测 |
|---|---:|---:|
| 4+4 列 chunk（round-2/4 形态） | 8 组 × 128 B | 78.7 µs（诊断：去掉 gather 后 **51.3 µs**） |
| 2+2 列 chunk（8 head/chunk，行步长同步减半） | 4 组 × 128 B | **60.6 µs** |
| 1+1 列 chunk | 2 组 | 未测（decode 会掉到 4 块，见下） |

- **gather 单项 = 78.7 − 51.3 = 18–19 µs（26%）**（ablation：把 `COS[row]/SIN[row]` 换成常量，
  非合法 kernel，仅定位）。去掉它之后 gptj 只剩 51.3 µs = 67.4 MB / 1.31 TB/s，即已到 HBM 边界。
- 加宽 chunk 是唯一不改语义的削减手段：**每行只被更少的 block 读一遍**。加宽时必须同比例缩小
  行步长（`step`），才能同时保持「每块字节数」与「块数」——否则 decode 会因块数不足而回退
  （32 token 需要 ≥16 块；1+1 chunk 只剩 4 块）。
- 该常数与 vector 形态无关：它也适用于仍走 SIMT 的区域（phi-2 的 4 个 chunk 同理）。

边界：数字来自 gptj-6b-prefill fp16（2048 token、16+16 head、dim 256、rotary 64、表 2048×32）。
repro 缺失：需要完整 RoPE kernel + msopprof 才能复现该份额，最小化未完成；
复现入口是同任务 `examples/rope_perf5/perf_opt/experiments/factory_r1.py` 的 `_SKIP_TBL` ablation
与 `bench_one.py --metrics BasicInfo,PipeUtilization`。

---
id: CONST-950-rope-stream-floor
kind: constant
status: verified
origin_task: rope-RoPEFwdOp-20261127T032454Z (Stage 4 round 6)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-27
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-rope-whole-row-chunk.py
apis: [T.copy, T.Pipelined]
dtype: [float32, float16, bfloat16]
---

# RoPE 形态（读一写一、行跨度 4–16 KB）的流式地板与 MBU 上限

探针：同 shape / 同 tiling 的纯 `T.copy` GM→UB→GM（无表 gather、无算术），
msopprof `--launch-count=10 --warm-up=5` 取中位（与生产 report 同协议）。

| 形态 | 行宽 | tiling | 字节 | T_floor | 有效带宽 | MBU 上限 = BW/1.6 |
|---|---|---:|---:|---:|---:|---:|
| llama3-8b-b2-2k fp32（q 4096×4096 + k 4096×1024）| 16 KB | chunk 1024, bt4, nsub8, 3 ver | 167.8 MB | 112.43 µs | 1.492 TB/s | 93.3% |
| 同上 | 16 KB | chunk 2048 | 167.8 MB | 111.54 µs | 1.504 TB/s | 94.0% |
| 同上 | 16 KB | chunk 4096（整行，连续 tile）| 167.8 MB | 112.26 µs | 1.494 TB/s | 93.4% |
| llama3-8b-prefill-4k 16-bit（4096×4096 + 4096×1024）| 8 KB | chunk 4096, bt8, nsub2 | 84.0 MB | 56.48 / 56.34 µs | 1.485 / 1.489 TB/s | 92.8 / 93.1% |
| gptj-6b-prefill 16-bit（2048×4096 + 2048×4096）| 8 KB | chunk 4096, bt2, nsub2 | 67.1 MB | 49.07 µs | 1.368 TB/s | 85.5% |

- 与同族历史常数一致：纯读 1.53 TB/s、读写平衡 1.512 TB/s（`_dq_land`，12 KB run）。
  本表是 16 KB 行跨度的 fp32 / 8 KB 行跨度的 16-bit，因此略低（1.49）。
- **判据用途**：给定 ideal bytes 与目标 MBU，可先算 T_target 是否 > T_floor。b2-2k 的 90%（118.0 µs）
  > 112.3 µs ⇒ 物理可达；gptj 的 90%（46.8 µs）< 49.07 µs ⇒ **该形态不可达**（先算再动手）。
- 反直觉点：纯拷贝下单条 burst 从 4 KB 变 16 KB 几乎不提速（1.492 vs 1.494）——**run 长度在 ≥4 KB 后已饱和**，
  RoPE 的整行收益来自「表 gather 随列 chunk 数线性」（见 `CONST-950-rope-table-gather-share-r6`）。

边界：单卡 950PR、bf16/fp16/fp32、行宽 8–16 KB、列宽 1024–4096 元素；更窄的行（<2 KB）会落回 dq_land 的
「run 长度敏感」区（768 B→12 KB 有 +4.4%）。

---
id: CONST-950-rope-table-gather-share-r6
kind: constant
status: verified
origin_task: rope-RoPEFwdOp-20261127T032454Z (Stage 4 round 6)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-27
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-rope-whole-row-chunk.py
apis: [T.SimtVF, T.Parallel, T.vectorized]
dtype: [float32, float16, bfloat16]
---

# RoPE 表 gather 的字节份额 = f(列 chunk 数)：fp32 b2-2k 7.2%，gptj 16.7%

表行由 `positions` 决定（数据相关行地址）⇒ 只能 lane 级 GM 读，代价按「(行, 列 chunk)」计；
`Memory.csv` 的 `read_main_memory_datas` 减 `GM_to_UB_datas` 就是表读字节。

| 形态 | 列 chunk | 表读/launch | payload | 份额 | 去表 ablation |
|---|---|---:|---:|---:|---:|
| b2-2k fp32（q 32 head + k 8 head，dim 128）| 4+1（8 head/chunk = 4 KB）| 10.1 MB | 160 MB | 6.3% | 121.30 → **112.57 µs（−7.2%）** |
| 同上（整行 chunk）| 1+1 | **4.1 MB** | 160 MB | 2.6% | — |
| gptj-6b-prefill fp16（16+16 head，dim 256）| 2+2（8 head = 4 KB）| — | 67.1 MB | — | 60.97 → **50.79 µs（−16.7%）** |

- 字节差（10.1→4.1 MB）只解释一半收益，另一半来自表读的**指令/延迟**：它由一个独立 SIMT VF 承担，
  每 lane 16 B（4 个 fp32），且与旋转有数据依赖（cs/sn 先进 UB）。
- **反例（负向常数）**：把 gather 的每 lane 宽度从 16 B 提到 32 B（`_TAB_VEC` 4→8，fp32）
  反而 **+10.1%**（121.3 → 133.5 µs）：gather 的合并/槽位比 lane 宽度更敏感，别加宽。
- 期望值模型：`表字节 ≈ nblocks × step × half × itemsize × 2`，`nblocks = ceildiv(tokens, step) × (nch_q + nch_k)`，
  因此**列 chunk 数是乘性因子**；把 chunk 加到整行是唯一不改语义的削减手段（需同比例缩小 step 以保块数）。

边界：gptj 数字来自 round-6 当前形态（chunk 2048、行步长 8），与 `CONST-950-rope-table-gather-share`
（round-5，78.7/51.3 的早期形态）同源不同 tiling，引用时注意形态。

---
id: CONST-950-rope-r7-tiling-and-mbu
kind: constant
status: verified
origin_task: rope-RoPEFwdOp-20261127T062711Z (Stage 4 round 7)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-27
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/TRAP-950-row-step-ne-bt-times-nsub.py
apis: [T.Kernel, T.Pipelined, T.SimdVF]
dtype: [float32, float16, bfloat16]
---

# RoPE round-7 逐形态 tiling 与块内管道（950PR，生产 report 口径）

生产 report（`tileops.reporting.cli run --op RoPEFwdOp --prof-mode msprof`，每 case 1 采样 ⇒ 每臂 2 次独立 report 取中位）：

| 形态 | 生效 tiling | 块数 | T_op | 有效 TB/s | MBU@1.6 | 块内 vec / mte2 / mte3 | DMA 占空 |
|---|---|---:|---:|---:|---:|---|---:|
| llama3-8b-prefill-4k bf16 | bt8·nsub3（step 24）| 342 | 57.70 µs | 1.455 | **90.9%** | 5.91 (0.785) / 4.24 (0.535) / 1.58 (0.200) | 73.5% |
| 同上 fp16 | 同上 | 342 | 58.03 | 1.446 | 90.4% | — | — |
| gptj-6b-prefill fp16 | bt2·nsub3（step 6）| 684 | 51.49 | 1.304 | 81.5% | 2.76 (0.785) / 1.91 (0.551) / 0.48 (0.142) | 69.3% |
| phi-2 q-only bf16 | bt4·nsub5（step 20）| **50**（0.89 波）| 8.21 | 1.249 | 78.0% | 4.06 (0.590) / 3.65 (0.521) / 1.18 (0.171) | 69.2% |
| llama3-8b-b2-2k fp32 | 与 round-6 相同（bt4·step32·stages3）| 256 | 114.54 | 1.465 | 91.6% | —（设备码逐字节相同）| — |
| llama3-8b-decode-b64 bf16 | 跟 prefill 共享 step 24 | 6 | 6.54 | 0.201 | 12.5% | — | — |
| gptj-6b-decode-b32 fp16 | 跟 gptj 共享 step 6 | 12 | 3.69 | 0.285 | 17.8% | — | — |

- 每 head-row 指令数（`.cce` 实测）：16-bit NeoX = **12**（2×(vlds_unpack+vcvt) + 2×(vmul+vmula) + 2×(vcvt+vsts_pack_b32)；
  显式 fma 与 `vsub(vmul,vmul)` **生成同一设备码**，CCE 侧 `-ffp-contract=on` 已收缩）；交错对 / small-half = **6**。
- 16-bit 路径是 **vec 主导**（0.785–0.79），fp32 b2-2k 是 mte2/mte3 主导。
- 单向取舍常数：16-bit NeoX 的 `_STEP_PRE` 24 → prefill 90.9% / decode-b64 6.54；`_STEP_PRE` 16 → 86.8% / 5.78
  （动态 `tokens` 一个二进制无法分派，块数由「最小 tokens 用例」与「主用例」互相拉扯）。
- 波量化：块数 ≤ ~120 的小 shape，把块数压到 **≤1 波**（phi 112 → 50 块）比把块做宽更有效（−13%）。

---
id: CONST-950-zeroslike-write-bw
kind: constant
status: verified
origin_task: mla_dense_bwd-MLADenseBwdOp-20261127T081604Z (Stage 4, aux launch region)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-27
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro-missing
provenance: examples/mla_dense_bwd_aux_perf1/perf_opt/opt_log.md §1.1（msopprof Task Duration，3 次独立进程中位，spread ≤0.28%）
---

# `torch.zeros`（`ZerosLike`）写-only 有效带宽：1.67–1.89 TB/s（≥400 MB），2.61 TB/s（<1.2×L2）

`MLA-dense-bwd` 的 fp32 `dq_acc = torch.zeros(B, S_q, H, D_qk, float32)`，`ZerosLike` 单项：

| case | `dq_acc` 字节 | Task Duration | 有效带宽 |
|---|---:|---:|---:|
| ds-v3-b2-8k（B2 S8192 H128 D192）| 1 610.6 MB | 967.0 µs | **1.67 TB/s** |
| kimi-k2-8k（B1 S8192 H64 D192）| 402.7 MB | 217.1 µs | **1.85 TB/s** |
| ds-v3-4k（B1 S4096 H128 D192）| 402.7 MB | 219.0 / 213.3 µs（bf16/fp16 case）| **1.84 / 1.89 TB/s** |
| ds-v2-lite-3k（B4 S3072 H16 D192）| 151.0 MB | 57.9 µs | **2.61 TB/s** |

- 与标称 HBM 峰值 1.6 TB/s 的关系：1.67–1.89 TB/s 是**写-only**路径（无读方向），已 ≥ 标称峰值的 104–118%
  ⇒ 大于 L2 的 `dq_acc` 上，`ZerosLike` **已在写地板，无法再快**。
- **更正**：此前条目（VP-2026-0173 / VP-2026-0181 的引用值）记作 "ZerosLike 2.7 TB/s"。该数字只在小缓冲
  成立——ds-v2-lite-3k 的 151.0 MB 仅 1.18× L2(128 MB)，大部分写命中 L2，实测 2.61 TB/s；1.6 GB 的 8k
  只有 1.67 TB/s。**引用 ZerosLike 带宽必须带 shape/字节数**，否则会把写地板误当成 2.7 TB/s 的余量。
- repro 待补说明：被测对象是 op 级调用序列（`ZerosLike` 由 wrapper 的 `torch.zeros` 产生），本任务的度量脚本
  `perf_opt/collect.py` + `run_bench.py` 已给出逐 launch 的 Task Duration；独立 memset 探针待同族任务最小化。
- 用途：判断"要不要花力气消掉一次清零"时，先用本表算出它已在地板（例：8k 的 967 µs 是 1.61 GB 的
  不可压缩写），再决定是否投入"语义消除"（跨 CTA 顺序 / 改契约），而不是继续找更快的 memset。

### 修正附录：CONST-950-gemm-per-tile-floor（2026-11-30，task shared_expert_mlp_...20261130T060342Z Stage 4 round 4）

**原文的"不可通过 tiling 消除 / 不可摊薄"被证伪，保留原文作 provenance。** `c` 不可用 *tile 形状*
消除（这部分原文正确），但**可以用「持久化 task 循环」摊薄**：`grid = 28` + 轮转取号 + buffer 在
task 循环之外，让 tile n+1 的首次填充/首次 GEMM 与 tile n 的排空重叠。

| 量 | 原文结论 | 更正后（实测） |
|---|---|---|
| down 256×256（16 step/tile，448 tile） | `c ≈ 3.3 µs`，nsub=2/4 无效 | `c: 2.95 → 1.62 µs`（−45%），launch 369.2 → 347.6 µs |
| fused gate/up 256×128（56 step/tile，256 tile） | — | `c: 2.90 → ≈0`，launch 738.4 → 704.0 µs |
| 原 nsub 结论 | "该开销按 (tile, K 循环) 计，不按 block 派发计" | **判据是每 block 的任务数**：nsub 只有 4 个 tile/block（3 个可重叠边界）→ −2.7%；14–16 个 tile/block → −4.6~5.9% |

存活硬上限（未被推翻的部分）：`c` 仍是 **per (tile, K 循环)** 的、与 `k` 无关的常数；
`num_stages` 不改它；`tiles <= 核数` 时持久化恒回退；L0C 累加器排空的残值（down 1.62 µs/tile）
在当前工具链无解——`dual_copy` 不支持 L0C(fp32)→UB(bf16) 转换、fp32 暂存又超 UB
（见 [GAP-950-dualcopy-l0c-cast](capability-gaps.md)）。

- 详细数据与逐 launch 分解：`examples/shared_expert_mlp_perf4/perf_opt/opt_log.md` §4.1；
  profiles `profiles/{r0-baseline,r1-persist,final-r6}/ds-v3-t4096/summary.json`。
- 形态条目：[PL-950-persistent-gemm-tile-loop](execution-patterns.md)；
  repro：[repro/PL-950-persistent-gemm-tile-loop.py](repro/PL-950-persistent-gemm-tile-loop.py)（已跑）。
- 工具链戳：`7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa`；
  硬件 `ascend-950pr-9579`。工具链变更后需重验。
