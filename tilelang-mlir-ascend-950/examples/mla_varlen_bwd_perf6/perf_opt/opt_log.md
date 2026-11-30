# MLAVarlenBwdOp — Stage 4（task perf6：AIC 64% 空闲的依赖归因）

- 任务目录 `examples/mla_varlen_bwd_perf6`；基线 = 部署体 `examples/TileOPs/tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py`（sha256 **`53967036…`**，生产 run `20261126_202658_105653`）。部署文件未改；最终 `perf_opt/MLAVarlenBwdOp.py` 是其**逐字节副本**。
- 设计 `examples/mla_varlen_bwd/_bwd_kernel/DESIGN.md`（v5）；平台 `ascend-950pr-9579`，cube 28 / vector 56，UB 253 952 / L1 524 288 / L0C 262 144 / L0A 65 536 / L0B 65 536 B；tilelang 0.1.15 / CANN 9.2.1。
- 口径：`msopprof` kernel `Task Duration(us)`，`T_op` = 一次调用全部 launch 求和；单卡串行；`TMPDIR=/workspace`。
- **本轮不是参数调优，是诊断**。完整依赖归因表、消融清单、`PipeTimeline` 时间线和三个必答问题见 **`perf_opt/diagnosis.md`**；结构化测量见 `perf_records.jsonl`；设计层反馈见 `perf_feedback.md`。

## 0. 结论先行

| 项 | 结果 |
|---|---|
| 64% AIC 空闲的主因 | **`dq` store-atomic**：mixed 33.6% / 8x4k 42.3% / kimi 56.7% 的非 cube 空闲；删原子后 main `−21.2% / −27.0% / −38.4%`，cube `0.358→0.498 / 0.329→0.468 / 0.306→0.492` |
| 等 AIV / EP | **1.0–1.3%**（p1 −0.8/−1.1%；timeline AIV gap 1.0%）——A5 已盖住 |
| 等 fixpipe（短 copy） | 0.1–1.4%（p2） |
| 等 mte1/mte2（残余 operand floor） | **58.6% / 48.8%** 非 cube 空闲；p6 地板 mixed 288 661 µs、8x4k 81 774 µs |
| 2/3-tile 展开是否引入屏障 | **否**；V=1 反而慢 16.0% / 8.5%，fixpipe share 0.461→0.261 |
| cube-only 地板 | mixed main **288 661 µs**（cube busy 146 621 µs，1.97×）；8x4k **81 774 µs**（cube busy 40 421 µs，2.02×）；138 ms 是 cube busy，不是可达 wall |
| 最值得动 | `dq` 原子累加（完整删除 1.27–1.65×）；但受 key-stationary + `_BN=96` 约束，属设计层，非参数级 |
| 本轮 winner | 无；c1（UB-staged atomic）保精度但只 −0.9%/−1.5%，低于 3% 噪声门槛 ⇒ **final = 生产基线** |

## 1. Performance Test Data

每个 tune workload 的基线；原始采集 `profiles/base/<case>/`，stdout `logs/base_<case>.out`。

| kernel_id | workload_id | candidate_id | target_kernel_name | captured_op_name | task_duration_us | profile_status | raw_profile_dir |
|---|---|---|---|---:|---|---|---|
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-mixed-bfloat16 | baseline-prod | _bwd_main_kernel | _bwd_main_kernel | 384 191.6 | valid | `profiles/base/ds-v3-mixed-bfloat16` |
| 同上 | ds-v3-8x4k-bfloat16 | baseline-prod | _bwd_main_kernel | _bwd_main_kernel | 132 781.6 | valid | `profiles/base/ds-v3-8x4k-bfloat16` |
| 同上 | ds-v3-8x4k-float16 | baseline-prod | _bwd_main_kernel | _bwd_main_kernel | 132 907.6 | valid | `profiles/base/ds-v3-8x4k-float16` |
| 同上 | kimi-k2-4x8k-bfloat16 | baseline-prod | _bwd_main_kernel | _bwd_main_kernel | 137 298.4 | valid | `profiles/base/kimi-k2-4x8k-bfloat16` |

- smoke（`mla-varlen-bwd-smoke-{bf16,fp16}`）只做精度回归，不采性能、不选 winner；`skipped` 为空。
- 基线自校验：与用户给的生产值 384 707 / 132 052 / 132 244 / 137 447 在 0.2–1.0% 内一致。
- 设计估算 vs 实测：DESIGN §1.6.0 的 138 ms cube 地板（3.82e13 FLOPs / 378 TFLOP/s）与本轮 p6 cube busy 146.6 ms 相差 6%；**但 p6 wall 是 288.7 ms（1.97×）**——差额是 L0 单版本 operand movement，不是填充字节（旧轮已证伪）。

## 2. Iteration Log

### Round 1 — 诊断型消融（6 个独立分支 + 1 个完整候选）

每个分支都从同一个 current best（部署体 `53967036`）派生，只改一个主要点；探针副本由 `probes/make_probes.py` 生成，diff 即全部增量。

**候选 vs current best 对比表（mixed bf16，平台 `_bwd_main` main；L0 列：p1–p4/p6 为故意破坏的诊断探针，p5 语义等价但未跑 full L0，c1 跑过 parity）**

| candidate | 现象/优化点 | main (µs) | Δ | cube | mte1 | mte2 | fixpipe | aiv_vec | L0 / parity | 判定 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **current best**（base） | 部署体 | 377 727.2 | — | 0.3578 | 0.3033 | 0.9422 | 0.4610 | 0.1695 | 生产 L0 29/29、L1 8/8 | — |
| p1_no_ep | 删 AIV EP | 374 651.7 | −0.81% | 0.3615 | 0.3023 | 0.9488 | 0.4770 | 0.0117 | 诊断（故意破坏） | no_gain |
| p2_no_fixpipe | 删 L0C→UB fixpipe | 377 402.3 | −0.09% | 0.3597 | 0.3144 | 0.9452 | 0.4155 | 0.1740 | 诊断（故意破坏） | no_gain |
| **p3_no_atomic** | 删 dq 原子 | **296 185.5** | **−21.58%** | **0.4982** | 0.4392 | 0.6008 | 0.1178 | 0.2286 | 诊断（故意破坏） | **根因证据** |
| p4_no_dv | 删 dV GEMM | 369 747.4 | −2.11% | 0.3069 | 0.3109 | 0.9633 | 0.4795 | 0.1719 | 诊断（故意破坏） | no_gain（cube 非临界） |
| p5_v1 | V=1，无展开 | 439 316.3 | **+16.31%** | 0.3208 | 0.2865 | 0.7669 | 0.2614 | 0.1465 | 语义等价调度（未跑 full L0） | rollback（负收益） |
| **p6_gemm_only** | 只留 5 GEMM | **288 660.5** | **−23.57%** | **0.5079** | 0.4239 | 0.6237 | 0.0000 | — | 诊断（只测 GEMM） | **地板** |
| c1_ub_atomic | 原子搬 UB→AIV MTE3 | 374 230.5 | −0.93% | 0.3654 | 0.3112 | 0.9197 | 0.1567 | 0.1715 | **parity PASS**（dk/dv/dq 逐位，512×2） | no_gain（<3%） |

8x4k 交叉验证（同向）：p3 `126 217.6→90 375.5`（**−28.40%**，cube 0.3286→0.4684）；p6 `→81 774.1`（cube 0.4945）；p5 `→136 987.7`（**+8.53%**）；c1 `→124 382.5`（−1.45%）。kimi：p3 `133 971.5→81 195.6`（**−39.40%**，cube 0.3056→0.4917）。

**时间线**（`PipeTimeline`，8x4k 一个 launch，core4）：AIC span 18 402 µs，CUBE busy 8 230 µs（44.8%），gap 10 153 µs；gap 终结者 MTE1 **76.4%**、AIV **1.0%**、FIXP 7.0%、MTE2 0.1%。FIXP 中 4 287 个 >0.5 µs 的长事件合计 4 663 µs = span 的 **25.4%**，就是 dq 原子。原始 trace `profiles/timeline/base_8x4k/OPPROF_20261130012557_NOTCFDTVHRFBMQUG/trace.json`。

**本轮结论**：
- 64% 空闲的**最大单项是 dq 原子（mixed 33.6% 非 cube 空闲，8x4k 42.3%，kimi 56.7%）**；等 AIV 只有 1.0–1.3%，等 fixpipe 0.1–1.4%；剩余 58.6%/48.8% 是 L0 单版本 operand floor。
- 2/3-tile 展开没有插入屏障；V=1 反而慢 8–16%，A5 旋转有效，不回退。
- 完整候选 c1 证明"把原子搬离 AIC fixpipe"只值 1%，原子成本在 GM RMW 流量；要回收需 Stage 1 重新设计 dq 累加。
- 无 valid 分支 >3% ⇒ current best 保持部署体；`tuning_status=no_gain`。

### Round 2 — 不继续参数迭代

- 剩余最大杠杆（dq 原子、L0 双缓冲）都被 L0C/L0B 容量锁死（L0C 221 184/262 144 = 84.4%；L0B 61 440/65 536 = 93.75%，剩 4 KiB；`_BN=128` 需 L0C 106%、L0B 112%；`_BN=112` 半 tile 56 非 16 倍数）。参数级候选已穷尽，进入 `perf_feedback.md` 受控反馈。

## 3. Final Summary

### 3.1 最终版本

`perf_opt/MLAVarlenBwdOp.py`，sha256 **`539670365a2081ee1f50ab37a907e344fae95dbd2701753e68efcb3a7417a6b9`**，与部署体逐字节相同（`cmp` 通过）。本轮没有 valid 候选超过 3% 噪声门槛；c1 保精度但只有 0.9–1.5%，不采纳。

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-mixed-bfloat16 | 384191.6 | 384376.6 | final-prod |
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-8x4k-bfloat16 | 132781.6 | 133067.1 | final-prod |
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-8x4k-float16 | 132907.6 | 132921.3 | final-prod |
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | kimi-k2-4x8k-bfloat16 | 137298.4 | 137272.1 | final-prod |

final 与 baseline 的 0.0–0.2% 差是 run-to-run 抖动；`perf_records.jsonl` 的 `phase=final` 记录均来自 `MLAVarlenBwdOp.py` 的本次采集（sha `53967036`）。

### 3.3 精度 / 回退

| 项 | 结论 |
|---|---|
| 精度 | final 与生产逐字节相同；生产 run 正确性 12/12，perf5 L0 29/29、L1 8/8；smoke 仅精度、无性能记录 |
| 性能 | 不回退（final = baseline，差在 0.2% 抖动内）；无 valid 增益 |
| 资源 | 未改任何缓冲/预算；c1 探针的 UB 版本因 dynamic UB 266 496 > limit 被拒，最终降到单版本 24 576 B 才可运行，未采纳 |
| 采纳 | 不采纳新候选；`perf_opt/MLAVarlenBwdOp.py` = 生产 |

### 3.4 设计层天花板（[DESIGN_LIMIT]）

`perf_opt/perf_feedback.md` 已产出：剩余 idle 的主因是 dq store-atomic 与 L0 单版本 operand floor，不是 DESIGN §1.6.5 I.4 的 AIC↔AIV 串行链；结构性上界 2.58×（p6 cube busy 146.6 ms vs baseline 377.7 ms）。建议路由：**附录补记**（先修正归因）；若追 >2× 再设计修订。

## 4. Skill Retrospective

| area | issue | evidence | 建议 |
|---|---|---|---|
| 归因方法 | `PipeUtilization` 的 share 只是 stall 落点，不能当成本表；本轮用「删一个工作量、看墙动不动」的消融 + `PipeTimeline` gap 终结者双证据，才把 64% 空闲钉到 dq 原子 | p3 −21.6%，p1 −0.8%，timeline AIV 1.0% | 后续 AIC 空闲诊断固定用「消融阶梯 + gap 终结者」两件套 |
| 负结果价值 | 完整候选 c1 保精度但只 −0.9/−1.5%，证明原子成本在 GM RMW 流量而非 AIC fixpipe；这比"再调一版"更能封住参数级方向 | `c1_ub_atomic` parity PASS + 性能表 | 把「store-atomic 成本 = iterations×tile bytes，不是 pipe share」写入 attention 模式库 |
| Timeline 可用性 | `msopprof --aic-metrics=PipeTimeline` 在 950 上产出 `trace.json`（per-pipe ts/dur），但只采一条 AIC（core4），AIV 全核；大 kernel trace 127 MB | `profiles/timeline/.../trace.json` | 在 profile-collection 参考里记录该能力与体积/单核限制 |
| 设计反馈 | 设计层天花板来自 key-stationary + `_BN=96` 的容量锁，不是 tiling 参数；本轮按标准产出 `perf_feedback.md` | p6 288.7 vs 146.6 ms；L0B 4 KiB | conductor 按附录补记路由，避免无谓重开 Stage 1 |

### 4.1 Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp |
|---|---|---|---|---|
| **MLA-varlen-bwd 的 AIC 64% 空闲主因是 dq store-atomic：删原子 mixed −21.6% / 8x4k −27.0% / kimi −38.4%，cube 0.36→0.50；等 AIV 只 1.0%** | D | `perf_records.jsonl`、`diagnosis.md` §1/§2、`profiles/p3_no_atomic/*` | `probes/p3_no_atomic.py` + `collect.py --metrics pipe` | tilelang 0.1.15 / CANN 9.2.1 / 950PR |
| **store-atomic 的成本是 GM RMW 流量（iterations×64×192×4），搬到 UB/AIV 只值 1%；判断原子成本不能用 fixpipe share** | P（判据） | c1 `−0.93%/−1.45%`，fixpipe 0.461→0.157 但 cube 不升；p3 `fixpipe 0.118` 且 cube 0.498 | `probes/c1_ub_atomic.py` + `verify_parity.py` | 同上 |
| **A5 V=3 展开不引入屏障：V=1 慢 16.0%/8.5%，fixpipe 0.461→0.261；EP 被 GB(k−1) 盖住（AIV gap 1.0%）** | D | p5/p1、`diagnosis.md` §4 Q2 | `probes/p5_v1.py`、`probes/p1_no_ep.py` | 同上 |
| **cube-only 地板是 288.7 ms（mixed），不是 138 ms：p6 wall 288.7 / cube busy 146.6 = 1.97×，差额是 L0 单版本 MTE1（gap 终结者 76.4%）** | D | p6、timeline core4 表 | `probes/p6_gemm_only.py` + `analyze_timeline.py` | 同上 |

## 5. 记录与清理

- `perf_records.jsonl`：**8 行**（4 baseline + 4 final），同一 final 候选 `final-prod`，sha `53967036`。
- 原始采集：`profiles/{base,final,p1_no_ep,p2_no_fixpipe,p3_no_atomic,p4_no_dv,p5_v1,p6_gemm_only,c1_ub_atomic,timeline}/`；只保留 `OpBasicInfo`/`PipeUtilization` 与 baseline trace，dump/DeviceProf/visualize 已删。
- 日志：`logs/{tag}_{case}.out`。
- 部署文件未改；`/tmp/tileops_msprof_*` 已清理；未触碰 `/workspace/TileOps-ascend950`。
