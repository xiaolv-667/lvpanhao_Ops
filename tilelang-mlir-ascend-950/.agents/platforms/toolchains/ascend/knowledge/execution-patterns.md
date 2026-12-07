---
id: PL-950-mixed-epilogue
kind: pattern
status: verified
origin_task: 20261119-ascend950-knowledge-extended
toolchain: TileLang ascend 0.1.15; CANN 9.2.0 SDK / 9.1.0 simulator; 2026-11-19
toolchain_stamp: fad39935f627e0ea6f2dca0d681f3682cf53972ef4bb0d74193fc820c1362d3d
toolchain_id: ascend
hardware_id: ascend-950dt-9582
repro: repro/PL-950-mixed-epilogue.py
---

# Cube GEMM 与 Vector ReLU 的混合 kernel

FP16/BF16 输入 A=(16,32)、B=(32,16)，FP32 输出 C=(16,16)。Cube 完成 GEMM；同一个 kernel 内通过 dual_copy 将 FP32 L0C 的 (16,16) tile 分给两个 AIV 的 (8,16) UB，SIMT 完成 ReLU，再通过 dual_copy 写回完整输出。

两项通过，参考为 (A.float() @ B.float()).relu()，atol=rtol=1e-4，随机种子 4。代码采用默认自动调度，没有手写跨核 flag。

此用例确认 M 方向双 AIV 分片、同 dtype L0C→UB 和 UB→GM 拼接在该形状下的正确性。FP32 在 L0C→UB 路径中保持不变；不把它推广为该路径可同时转换 dtype，也不推广到 N 分片、任意尾块或多阶段混合流水。

补充边界（2026-11-23 实测，见 TRAP-950-l0c2ub-single-aiv）：本用例走的是 `dual_copy` 2:1 分片；整 tile 的 plain `T.copy`(L0C→UB) 在同一混合结构下只写一个 AIV 的 UB（`dual_dst_mode=0`），因此「L0C→UB 可用」的适用形态是 `dual_copy` 2:1，而不是任意整 tile copy。

适用环境与启动方法见 [核验来源](../references/evidence.md)。此条目的正确性结论限定于所列用例，不包含真机性能。

---
id: PL-950-manual-sync
kind: pattern
status: verified
origin_task: 20261119-ascend950-knowledge-extended
toolchain: TileLang ascend 0.1.15; CANN 9.2.0 SDK / 9.1.0 simulator; 2026-11-19
toolchain_stamp: fad39935f627e0ea6f2dca0d681f3682cf53972ef4bb0d74193fc820c1362d3d
toolchain_id: ascend
hardware_id: ascend-950dt-9582
repro: repro/PL-950-manual-sync.py
---

# 关闭自动调度后的单 tile Cube 管线同步

输入为 FP16 A=(16,32)、B=(32,16)，FP32 输出。compile 显式设置 tl.enable_auto_schedule=False，计算位于 T.Cube 区域。

本例在两次 GM→L1 搬运后设置并等待 MTE2_MTE1；L1→L0A/B 后设置并等待 MTE1_M；GEMM 后设置并等待 M_FIX；L0C→GM 后执行 PIPE_ALL 屏障。三个事件分别使用其事件命名空间中的 ID 0，不据此推断总可用事件数。

一次完整正确性检查通过，随机种子 5，参考为量化输入转 FP32 的矩阵乘，atol=rtol=1e-4。实际脚本包含所述配置与每个 set/wait 配对。

这是单核、单 tile、无缓冲复用循环的配对示例。没有证明跨核 flag 的使用方法，也没有认证加入循环后的写后读/读后写依赖或并发流水。

适用环境与启动方法见 [核验来源](../references/evidence.md)。此条目的正确性结论限定于所列用例，不包含真机性能。

---
id: PL-950-atomic-splitk
kind: pattern
status: verified
origin_task: 20261119-ascend950-knowledge-extended
toolchain: TileLang ascend 0.1.15; CANN 9.2.0 SDK / 9.1.0 simulator; 2026-11-19
toolchain_stamp: fad39935f627e0ea6f2dca0d681f3682cf53972ef4bb0d74193fc820c1362d3d
toolchain_id: ascend
hardware_id: ascend-950dt-9582
repro: repro/PL-950-atomic-splitk.py
---

# 两个 Cube 核的 split-K 原子累加

A=(16,64)、B=(64,16)，两个核各处理 K=32，分别在 FP32 L0C 中生成部分和。写回同一 GM 输出前设置 set_atomic("add","float32")，写回后调用 set_atomic_none()。FP16/BF16 输入各一项。

调用者先分配全零 FP32 输出，再将它作为普通输入输出参数传给 kernel；kernel 不使用 out_idx 自动分配未初始化输出。两项以 atol=rtol=1e-4 对照完整矩阵乘，随机种子 6。

这是通过原子写回完成的单次 kernel 跨核求和，不是全局 barrier 示例。结果在 kernel 完成并返回主机后检查；不保证同一 kernel 内某个消费者可以在两个核写完前读取最终值。每次独立调用前需要满足输出初始化契约。本例不评估原子争用、可重复性或性能。

适用环境与启动方法见 [核验来源](../references/evidence.md)。此条目的正确性结论限定于所列用例，不包含真机性能。

---
id: PL-950-deterministic-slot-alloc
kind: pattern
status: verified
origin_task: moe_permute_align-moe_permute_align-20261124T171256Z (Stage 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-25
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-deterministic-slot-alloc.py
provenance: 溯源见 origin_task；`examples/moe_permute_align_perf/perf_opt/opt_log.md` §3/§5、
  `perf_opt/moe_permute_align.py`（最终实现）、原始采集 `perf_opt/profiles/r{0_base,3_final}/msprof/*`
apis: [T.atomic_add, T.SimtVF, T.Parallel, T.copy]
dtype: [int32]
---

# 计数散射的槽位改为「可推导 + 片上游标」：替换每元素一次 GM 原子

**慢 → 快的关键代码更改**（计数排序 / bump allocator 类，slot allocator）：

```python
# before: 每路由一次 GM 原子（GM 游标 = cumsum[e]），586.0 us @ 32768 路由 / 56 核
with T.Kernel(nblocks) as bid, T.SimtVF(threads=128):
    for i in T.serial(ept):
        for j in T.Parallel(128):
            idx = (bid * ept + i) * 128 + j
            eid = flat[T.min(idx, numel - 1)]
            if idx < numel:
                slot = T.atomic_add(cumsum[eid], T.int32(1), return_prev=True)
                sorted_token_ids[slot] = idx

# after: 槽位由「上游已有的每核直方图 + 本核排他偏移」推导，原子只落在 UB（7.2 us）
#   上游（直方图 launch）产出 partial[core, e]；本 launch 每核把
#   cursor[e] = cumsum[e] + Σ_{r < core} partial[r, e] 搬进 UB 后自增
with T.Kernel(g) as a, T.SimtVF(threads=128):
    s_cur = T.alloc_shared((e_pad,), "int32")
    eid = T.alloc_local([1], "int32")
    slot = T.alloc_local([1], "int32")
    for k in T.serial(e_pad // 128):                     # cursor row -> UB
        for j in T.Parallel(128):
            s_cur[k * 128 + j] = cursor[a, k * 128 + j]
    for r in T.serial(rounds):                           # 本核的路由切片
        for j in T.Parallel(128):
            idx = a * tpc + r * 128 + j
            if r * 128 + j < tpc and idx < numel:
                eid[0] = flat[idx]
                if eid[0] < E:                           # 显式上界（cumsum 有 E+1 元）
                    slot[0] = T.atomic_add(s_cur[eid[0]], T.int32(1), return_prev=True)
                    sorted_token_ids[slot[0]] = idx
```

**机制归因**：`atomic_add` 落在 GM 时是逐 lane 串行往返（约 1465 cyc/元素，
`CONST-950-atomic-tier-cost`），落 UB 时约 5 cyc；而逐 lane 的**数据相关 GM 写**只要 14 cyc。
所以「分配槽位」这个动作必须搬下 GM：每个核的排他起点由上游直方图的一次 exclusive 前缀给出
（`cumsum[e] + Σ_{r<core} partial[r,e]`，整数加法可结合 ⇒ 各核冗余重算仍逐位相同），核内再用 UB
游标分配子区间。槽位互异且都落在 expert 的补齐区间内，**expert 内顺序仍是自由项**（op 契约明示）。

**不要**为躲避散写而先写 UB 再整块 DMA 出：实测 15.54 us vs 直写 GM 6.70 us（UB 窗口 + 一次
228 KB 的 UB→GM 回写反而更贵）。

适用前提与边界：映射必须是「每元素一次落位」的计数散射（MoE permute-align、分组 GEMM 的索引
准备、bucket/radix 的一趟落桶）；需要上游已有（或可廉价算出）每核 × 每桶的计数矩阵。若消费方要求
元素顺序严格等于索引升序，则本形态只保证「多重集相同」，需另加一趟排序。
int32、1 维 grid、`T.SimtVF(threads=128)` 下实测；未测 Cube 侧、未测跨核 flag 的变体。
口径是 kernel-only `Task Duration`（逐 launch），不是端到端时延。

---
id: PL-950-silu-sfu-epilogue
kind: pattern
status: verified
origin_task: shared_expert_mlp-SharedExpertMLPFwdOp-20261125 (Stage 4 round 2)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-25
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-silu-sfu-epilogue.py
---

# 混合 Cube+Vector 的 epilogue 里，超越函数必须显式选 SFU

`T.simd.vexp` / `T.simd.vdiv` 的 `precision=None` 跟随 pass config
`tl.enable_fast_math`，而它**默认关闭** → 默认走精确 0-ulp 序列
（`vdiv_0ulp_ftz_true` / 精确 `vexp`）。在纯 Vector kernel 里这通常被访存掩盖；但在
**混合 kernel 的 epilogue**（AIV 串在 AIC 的 K 循环之后，同块内不重叠）里它是纯串行代价。

实测（`silu(gate)*up` 融进 gate/up GEMM 的 epilogue，m=512, S=18432, k=7168, bf16,
block 256×128×128, ns=3, 28 Cube 核）：

| epilogue 数值路径 | gate/up kernel | 说明 |
|---|---:|---|
| 精确 `vexp` + 0-ulp `vdiv` | 842.7–844.8 µs | Stage 3/4 的默认形态 |
| `precision="ftz_true"`（裸 SFU） | **815.6–816.2 µs（−3.2~−3.4%）** | 输出 ≤1 个 bf16 ulp，端到端 NSE 不变（2.75e-06） |

配套结论：
- 只对**混合结构**值得做。独立的 `silu_mul` kernel（纯 Vector，56.6 MB 访存）改 SFU 后
  3.85 → 3.70 µs，在噪声内 —— 它本来就是带宽受限。
- 同一 epilogue 上再加 2 路 chunk 展开（ILP）或 `num_stages=4` 都没有额外收益
  （816.4 / 815.7 µs），说明 SFU 之后 epilogue 已不是瓶颈。
- 精度边界：SFU 版相对精确序列是「≤1 ulp(fp32)」，在 bf16/fp16 输出网格上表现为 ≤1 ulp；
  若算子契约要求逐位可复现（0 ulp）则不能替换，需按算子容差判定。

边界：结论限于 bf16/fp16、`T.SimdVF` 显式 SIMD 链、本工具链；`tl.enable_fast_math` 全局开启
的效果（会影响 kernel 内所有超越函数）未单独测。

---
id: PL-950-persistent-grid-round-robin
kind: pattern
status: verified
origin_task: ssd_chunk_coupling-SSDChunkCouplingFwdOp-20261129T182208Z (Stage 4 round 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-29
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-persistent-grid-round-robin.py
---

# 独立输出面板轴上的 persistent 28 块网格 + 轮转取号（只在 panels > 核数 时分派）

当算子的并行轴是**互相独立的输出面板**（每面板一份完整的 C/B 载入 + 一次 GEMM + 一次写回），
且 `panels > #Cube 核` 时，`grid = panels`（一块一面板）会把 makespan 量化到整波：
`panels = k*28 + r` ⇒ 最后 `r` 块独占一波、其余核空转，且每块都要付一次载入前言。
改成 `grid = 28`（每核一块）+ **轮转取号** `pid = bid + w*28`（`w = 0..nlocal-1`，
`nlocal = ceildiv(panels - bid, 28)` 并夹到 0）后：

- 尾波消失（最后 `r` 个任务落在前 `r` 块的第二个任务里，与其它块的下一个任务并行）；
- 每块的任务体不变，但 **buffer 声明在任务循环之外**，于是第 n+1 个面板的 C/B 载入与
  第 n 个面板的 epilogue 写回在同一个块内重叠（跨任务软件流水）。

实测（`_ssd_chunk_coupling_kernel`，`tril(C @ B^T)`，Q=256/N=128，fp16/bf16，
msopprof `Task Duration`，单次算子调用 = 一次采集，A/B/B/A 同窗口）：

| 用例 | panels | 基线块数/波次 | persistent | Task Duration | L2 搬运 |
|---|---:|---|---|---:|---|
| mamba2-2p7b bf16 | 32 = 28+4 | 32 / 2 波 | 28 块，4 块跑 2 个任务 | 11.52 → **9.43 µs（−18.2%）** | 8.02 → 8.01 MB（相同） |
| grouped-prefill fp16 | 288 = 28×10+8 | 288 / 10.3 波 | 28 块，8 块跑 11 个、20 块跑 10 个 | 54.94 → **42.88 µs（−22.0%）** | 72.14 → 72.01 MB（相同） |
| mamba2-780m fp16 | 16 < 28 | 16 / 0.57 波 | 28 块（16 块跑 1 个、12 块空转） | 6.04 → **6.53 µs（+6.6%，回退）** | 4.01 MB |

**分派准则（本条的边界就是这条规则）**：`panels > #cores` 才用 persistent。
`panels <= #cores` 时没有"第二个任务"可调度，任务循环 + 动态 `pid` 解码是纯开销：
上表 780m（16 面板）回退 6.6%，同一实现在 `nb=16`（每块 1 个任务）也回退 3.6%
⇒ 回退来自**循环包装本身**，不是空转块。故生产实现在 `lru_cache` 工厂内按
`panels > 28` 选择两个编译期常量 grid 的产物（grid 必须是编译期常量，选择在
per-shape 编译时完成一次，调用路径零成本）。

配套实测结论：
- **收益机制是"消尾波 + 跨任务流水"，不是多搬运**：两结构的 main-memory 字节数逐项相同
  （msprof `Memory.csv`：读 36.01 vs 36.14 MB、写 36.00 vs 36.00 MB），差异全在达成带宽
  （1.31 → 1.69 TB/s）。任何"persistent 少跑了数据"的猜测可据此排除。
- **panel 数不是 28 整数倍也不值得再拆**：grouped 288 = 28×10+8 的最忙核做 11 个任务
  （理论 −6.5%），但该 kernel 在 1.69 TB/s 已到内存地板，尾块的富余带宽被其余核吸收；
  把 8 个尾面板按行带再拆会引入 1.25× 读放大（本算子实测 +43~+50%，见 opt_log P4/c-band）。
- `panels` 很小时（本例 16）persistent 恒回退，不要用"固定块数 = 核数"作为统一策略。
- 与 roofline 验收模型的关系：grouped 从 54.94 → 42.88 µs 后，`acceptance.py` 用
  `compute_units.json` 的 `vector` 峰值（47 TFLOPS）当 MFU 分母会算出 119.9% > 100%
  ⇒ 触发 `invalid_acceptance`（详见 origin_task 的 `perf_opt/opt_log.md` §1）。根因是
  该算子的 FLOPs 在 Cube 上执行、denominator 却取 Vector 峰值，不是采集缺陷；字节侧
  110% 属平台已声明的 L2 常驻上界（写-only 路径实测 1.67–1.89 TB/s，见
  CONST-950-zeroslike-write-bw）。**看 persistent 的收益时以 `Task Duration` 与搬运字节为准，
  不要用该 MFU 的绝对值。**

复现：`repro/PL-950-persistent-grid-round-robin.py` 把结构缩到「一个面板 = 一个 128×128
tile、K=64、fp16、panels=32」的最小形态，两种 grid 的输出**逐位相同**（max|Δ| = 0），
并打印墙钟比（实测 92.9%，该缩例只剩消尾波、无跨任务流水可叠）。

---
id: PL-950-persistent-gemm-tile-loop
kind: pattern
status: verified
origin_task: shared_expert_mlp-SharedExpertMLPFwdOp-20261130T060342Z (Stage 4 round 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-30
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-persistent-gemm-tile-loop.py
apis: [T.Kernel, T.Pipelined, T.gemm, T.alloc_l1, T.alloc_l0c, T.annotate_buffer_versions]
---

# dense GEMM 的 tile 循环改用 28 块持久化 + 轮转取号（消每 tile 固定开销）

`grid = tiles` 时每个输出 tile 自成一个 block，于是「K 循环前言 + L0C 累加器 fixpipe 排空」这笔
固定开销 `c`（`CONST-950-gemm-per-tile-floor`，本机 ~2.9 µs/tile）**每个 tile 都要付一次**；波与波
之间还要付一次派发间隙。改成 `grid = #Cube 核数`、block `bid` 走 `pid = bid + w*cores`
（`w = 0 .. nlocal-1`，`nlocal = ceildiv(tiles - bid, cores)`），且 **L1/L0C/epilogue buffer 全部声明
在 task 循环之外**，则 tile n+1 的首次填充与首次 GEMM 可以和 tile n 的排空重叠 —— `c` 变成
**每 block 一次**而不是每 tile 一次。

实测（`shared_expert_mlp` prefill，msopprof `Task Duration`，T_op = 全部 launch 之和）：

| launch | tiles / 波次 | 每 block 时长 base → persist | `c` base → persist | 单 launch |
|---|---|---:|---:|---:|
| down 256×256×128, k=2048（16 step） | 448 = 16.00 波 → 28 块 × 16 task | 23.08 → 21.72 µs | 2.95 → **1.62 µs（−45%）** | 369.20 → **347.60**（−5.9%） |
| fused gate/up 256×128, k=7168（56 step） | 256 = 9.14 波 → 28 块 × 9–10 task | 73.84 → 70.40 µs | 2.90 → **≈0（−100%）** | 738.35 → **704.05**（−4.6%） |
| 整算子 ds-v3-t4096 | 2 launch | — | — | 1107.55 → **1051.64（−5.05%）** |
| kimi-k2-t512（288 tile = 10.29 波） | 2 launch | — | — | 1176.20 → **1136.92（−3.34%）** |

输出**逐位相同**（`max|Δ| = 0`，5 个 workload、`resolved_config` 逐键相同），因为只改「哪个 block 算哪个
tile」。

## 与 nsub 的区别（为什么 nsub 只 −2.7%）

`nsub`（一个 block 用 `T.serial` 串行做 `nsub` 个相邻 N tile，buffer 同样在循环外）**结构上等价**，但
同族实测只有 −2.7%（down 372.7 → 362.7 µs）：它把 block 数从 448 减到 112，每个 block 只有 4 个
tile ⇒ 只有 3 个边界可以重叠，而且 `grid` 随 tile 数变化、波间派发间隙仍在。本模式把 block 固定在
核数、把每个 block 的任务数拉到 `tiles/cores`（本例 16 / 9–10），重叠边界 15 / 8–9 个。**判据是
"每 block 的任务数"而不是"是否连续做了多个 tile"**。

## 分派边界

- `tiles <= cores` 不启用（`PL-950-persistent-grid-round-robin` 已实测回退 +6.6%：没有第二个任务，
  任务循环 + 动态 `pid` 解码是纯开销）。本任务把它做成编译期常量选择（`tiles > 28` 才编持久形态），
  decode 区域（16 / 20 / 28 tile）因此**完全不受影响**。
- `split_k > 1` 不启用（split 的 fp32 部分和路径已有自己的 block 语义）。
- 收益来源是"每 tile 固定开销摊薄 + 消波间派发"，**不是少搬数据**：单 launch 的 `mte2_ratio` 从
  0.685 → 0.827（down）、0.880 → 0.960（gate/up），字节数不变。

复现：`repro/PL-950-persistent-gemm-tile-loop.py`（112 tile = 4 波、k=1024 的 256×256 GEMM 最小形态，
两形态逐位相同，实测 58.7 → 54.0 µs，ratio 0.919，断言 `< 1.0`）。

**perf9 边界补记（2026-12-07，mla_dense_bwd-MLADenseBwdOp-20261207T025656Z）**：本模式的判据
"tiles > cores" 在 **tile/核 数很大（≥ ~400）** 时不够——那时持久化的轮转 stride 会打散 L2 的
重复装载窗口，AIC MTE2 达成带宽掉 9%（字节完全不变），见 `CONST-950-persistent-l2-window-loss`
（同机 8k 786.3 tile/核 实测 +0.92%）。启用前除 `tiles > cores` 外，再测一对指标：
`GM_to_L1_datas` 不变而 `aic_mte2_active_bw` 掉 >5% ⇒ 不开。

---
id: CONST-950-persistent-l2-window-loss
kind: constant
status: verified
origin_task: mla_dense_bwd-MLADenseBwdOp-20261207T025656Z (Stage 4 perf9, P0-b)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-12-07
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro-missing
dtype: [bfloat16]
---

# 持久化轮转取号在 tile/核 数很大时丢 L2 复用窗口（MTE2 达成带宽 −9%，字节不变）

`grid = #Cube 核数` + `pid = bid + w*cores` 的持久化在 tile/核 数很大时会**反向**，而且回退
**不出现在搬运字节上**。mla_dense_bwd 的 `_bwd_main`（5 GEMM、每迭代 81 920 B 的 q/qT/do/doT
重复装载、L2 放大 43×），8k（B=2,S=8192,H=128，22 016 tile / 28 核 = **786.3 tile/核**）实测：

| 指标 | grid=tiles | 28 块持久化 | Δ |
|---|---:|---:|---:|
| `Task Duration`（T_op，6 launch 之和） | 75 916.8 µs | 76 611.7 µs | **+0.92%** |
| `GM_to_L1_datas` / `aic_mte2_instructions` | — | — | **−0.005% / −0.38%** |
| `aic_mte2_time` / 核 | 40 760.0 µs | 44 812.2 µs | **+9.94%** |
| `aic_mte2_active_bw` / 核 | 103.8 GB/s | 94.4 GB/s | −9.1% |
| `aic_cube_time` / 核 | 38 359 µs | 38 359 µs | 0.00% |
| L2 读 close-hit 占比 | 97.73% | 93.07% | **−4.66 pp** |
| L2 读 far-hit / victim 占比 | 0.00% / 1.38% | **1.11%** / 4.47% | +1.11 / +3.09 pp |
| `read_main_memory_datas`（HBM 读） | — | — | +0.43% |
| `aic_icache_miss_rate` | 0.0 | 0.0 | 0 |

机制：`grid=tiles` 由硬件按 pid 顺序把相邻 28 个 tile 同时派发（同一 head、n0 相邻），28 个块的
q/do 行窗口互相重叠，L2 行被反复命中；持久化后每核固定走 `bid + 28w` 同余类，而每个 tile 的迭代
数随 n0 变化（`n_it = 128 − n0/64`），若干 tile 后 28 核的 m0 相位彼此漂移，同时在飞的 q/do 窗口
散到整个 S_q ⇒ 行在别的核复用前被替换。漂移按 tile 累积 ⇒ **与每块 tile 数同向、与 S_kv 无关**；
每 tile 固定开销占比大的几何（4k，32 迭代/tile）摊薄收益仍能盖过它（−4.49%）。

判据（先测再开）：`GM_to_L1` 字节不变而 `aic_mte2_active_bw` 掉 >5% ⇒ 不要在该几何开持久化；
tiles/核 ≥ ~400 时先把这一对指标测出来。工具提示：本 build 的 `--aic-metrics=PipeTimeline`
只落 `dump/DeviceProf*.bin`（不落 CSV），时间结构用逐块 `PipeUtilization` 行反解。

口径注：`aic_mte2_time` 采 `p0b_account.py` 逐块求和的 per-core 口径（40 760.0 → 44 812.2 µs，
+4.05 ms = MTE2 由第二名管道升为第一名）；本条首次回写时的 40 868 → 44 918 未能在任务工件中复现，
两组比值同为 +9.9%，一律以可追溯口径为准。

复现缺口（溯源：本任务工作区，允许失效）：完整可复现体 = 持久化臂 kernel（`p9_round1_persistall.py`，
band 全开的 28 块轮转形态）+ 逐块账脚本（`p0b_account.py`，读两臂 `collect.py` 采集目录出上表），
两者都在本任务 `perf_opt/` 下；尚未裁成知识域最小 repro，故 front-matter 标 `repro-missing`。
