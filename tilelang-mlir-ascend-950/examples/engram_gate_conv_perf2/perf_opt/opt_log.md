# opt_log.md — `EngramGateConvFwdOp` Stage-4 追加轮（perf2：ChainSpec「逐元素往返」假设的定向探测）

- 任务：`examples/engram_gate_conv_perf2`（scenario=optimize, mode=full, 平台 `ascend-950pr-9579` / `ascend`，单卡）
- **基线（只读、= 已生产采纳的 Stage-4 结果）**：
  `examples/TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/perf_opt/_engram_gate_conv_fwd_kernel.py`
  sha256 `3a2c4f5324a46e463a3e92fdda51b732b0fded6adf0cc773d34bdc1b43581638`
  （`inspect.getsourcefile(wrapper._engram_gate_conv_fwd_kernel.__wrapped__)` 实测指向该文件；wrapper 已激活 perf_opt 分支）。
- **本轮产物**：`perf_opt/EngramGateConvFwdOp.py`（= 上述文件**字节相同**，sha256 `3a2c4f53…`）。
  **本轮未采纳任何新分支**：定向探测证明本算子**不是 ChainSpec「逐元素 GM 往返」病根**，且「指令数」杠杆被设备编译代码尺寸上限封死（见 §3），故保持实测最优版本 = 部署版本，零回退。
- 设计：`examples/engram_gate_conv/_engram_gate_conv_fwd_kernel/DESIGN.md`
- **测量口径**：任务平台 `measurement` 规定 `msopprof` kernel-only `Task Duration(us)`（`raw_evidence_field = msprof_raw_path`）。
  裁决用**生产 report**（`tileops.reporting.cli run --op EngramGateConvFwdOp --prof-mode msprof`），
  诊断用 `experiments/diagnose.py`（`--launch-count=1 --aic-metrics=BasicInfo,PipeUtilization,…`，一次采集一次算子调用，
  `--reps 3` 独立采集进程取中位）。主指标 `msprof_task_duration`。

---

## 1. Performance Test Data（生产 report，单算子全链路 wraper→kernel→msprof）

| kernel_id | workload | dtype | kind | launch | T_op 基线 µs | T_op final µs（同文件） |
|---|---|---|---:|---:|---:|---:|
| `…/engram_gate_conv_kernel::_engram_gate_conv_fwd_kernel::main` | train-s96 | bf16 | **tune（主导）** | 1 | **8.30** | **8.11** |
| 同上 | train-s64 | fp16 | tune | 1 | 6.491 | 6.474 |
| 同上 | train-s128 | bf16 | tune | 1 | 5.598 | 5.659 |
| 同上 | train-s32 | fp16 | **smoke（仅精度）** | 1 | – | – |

- 两次生产 report（`reports/tileops/20261201_110114…` 基线 / `20261201_110637…` final）测量的是**同一 sha `3a2c4f53…`**；
  s96 8.30→8.11（−2.3%）、s128 5.598→5.659（+1.1%）方向相反，属 ±3% run-to-run 噪声，**非真实变化、非回退**。
- 独立直采（`diagnose.py`，3 进程中位）交叉核对：s96 中位 **8.67**（8.485/8.67/8.758）、s64 6.735、s128 5.867；
  与生产 report 偏差 ≤4%，同口径。
- smoke `train-s32`（benchmark param idx 0 带 `pytest.mark.smoke`）：只做精度回归（L0-1 PASS），
  仅记录直采 T_op ≈9.69 作诊断参考（在 §2.3 判为 launch/startup 地板，不参与调优）。

---

## 2. 诊断——逐 kernel 分解 / 每元素成本 / 是否同 ChainSpec 病根

ChainSpec 的病根（`examples/chain_speculative_sampling_perf4/perf_opt/opt_log.md` §2.1）：**fold 每元素一次 GM
lane-load，每条 load 后挂一次完整 GM 往返**——signature 是 `aiv_vec_ratio≈0.998`、每 128 元素步 **690 cycles**、
每核有效读 **2.4 GB/s**、生成码里 `vld*__gm__` 逐元素访存。修复 = 一个描述符搬 32 KB 到 UB 再归约。

**本算子的实测（`diagnose.py`，s96，grid=48）：**

### 2.1 launch 分解与逐 kernel

| 项 | 值 | 说明 |
|---|---:|---|
| 每调用 launch 数 | **1**（`main_kernel`, Block Dim 48） | 单 AIV launch |
| kernel Task Duration | **8.485**（直采 r0） | 生产 report 8.30/8.11 |
| 最大 block `aiv_time` | **8.10** | kernel − max_block = **0.385 µs** ⇒ **launch 固定开销仅 ~4%** |
| `aiv_vec_time` / ratio | 4.221 / **0.521** | |
| `aiv_scalar_time` / ratio | 1.937 / **0.239** | 循环体控制/寻址 |
| `aiv_mte2_time` / ratio | 1.250 / 0.154 | GM→UB 整窗装载 |
| `aiv_mte3_time` / ratio | 1.081 / 0.133 | UB→GM 输出 |

四管道忙时之和 4.22+1.94+1.25+1.08 = **8.49 ≈ aiv_time 8.10** ⇒ **管道近乎串行**（vec 等 DMA、DMA 等 vec）。
`grid=48`（M·nch=3×16，RC=6）已贴满 56 核单波。

### 2.2 每元素成本（s96 主导块）

| 指标 | 本算子 | ChainSpec 基线 | 判读 |
|---|---:|---:|---|
| 每元素 cycles（含 halo 重算，9×768 元素/块） | **1.93** | 5.4 | 本算子 **2.8× 更低** |
| 每元素 cycles（owned，6×768） | 2.90 | – | – |
| 每 **128 元素步** cycles（processed） | **247.6** | **690** | **2.8× 更低** |
| 每核有效读 | **5.12 GB/s** | 2.4 GB/s | **2.1× 更高** |
| `aiv_vec_ratio` | **0.52** | 0.998 | 非 lane-load 饱和态 |

### 2.3 是否存在逐元素 GM 往返？——**否**

生成码（`profiles/codegen/fwd_s96_kernel.cpp`，本任务 `get_kernel_source()` 实测导出）：
- **装载**只有 6 条描述符级 bulk copy：`asc_copy_gm2ub_align(…, 1, 4608 /*3 行 halo*/, …)` ×3 + `…, 1, 9216 /*6 行 owned*/, …` ×3；
- **计算**全部读写 UB（`buf_dyn_shmem`），**0 条** `vld/vsts` 直接访问 `__gm__`（`grep vld.*__gm__ = 0`）；
- **输出** 2 条 bulk `asc_copy_ub2gm_align(…, 1, 9216, …)`（Y/VHAT）+ 4 条 stat copy。

即 **ChainSpec 的「描述符搬运」修复本算子早已内建**（上一轮 window-bulk-copy 优化，见 `examples/engram_gate_conv_perf` §3 r2_c5）。
本算子 **不是** ChainSpec 病根；ChainSpec 的 2–3× 杠杆（把逐元素 lane-load 换成描述符搬运）在这里**无对象可换**。

### 2.4 逐 shape 的瓶颈归属

| workload | T_op µs | vec_ratio | scalar_ratio | 每 128 步 cycles | 每核读 GB/s | 归属 |
|---|---:|---:|---:|---:|---:|---|
| **s96** | 8.30 / 8.67 | 0.52 | 0.24 | 248 | 5.12 | **计算主导**（vec 4.2 + scalar 1.9，串行） |
| s64 | 6.49 / 6.74 | 0.43 | 0.28 | 353 | 3.59 | 计算主导 + 部分 startup |
| s128 | 5.60 / 5.87 | 0.36 | 0.36 | 612 | 2.07 | startup/scalar 占比升高 |
| s32（smoke） | ≈9.69 | **0.11** | 0.20 | 1846 | **0.69** | **launch/startup 地板**（RC=1，4 行算 1 行 owned，vec 仅 11% 忙） |

结论：s32/s128 已由 launch/startup 与 halo 重算（RC=1 时 4× 计算税）支配 → 按任务口径「launch 地板，不再投入」；
s96 计算主导，杠杆只在 vec/scalar 指令与管道重叠，二者均已由前轮与 §3 证伪。

---

## 3. 迭代记录（定向探测，2 个候选方向）

**候选 vs current best（current best = 部署版 `3a2c4f53…`，生产 report s96 = 8.30 µs）**

| 分支 | 优化点（单一） | workload | 结果 | Δ vs best | L0 | 结论 |
|---|---|---|---:|---:|---|---|
| **F1** | 把行循环 4 个内层 chunk 循环（gate/vhat/g/conv，`nchunks` 编译期常量）由 `T.serial` 改 `T.unroll`，消逐迭代寻址（测「指令数/循环开销」杠杆） | s96/s64/s128 | **设备编译失败** `Ascend device compilation failed`（s32 d=256 通过） | – | s32 PASS；s64/s128/s96 **compile-blocked** | **否决**：代码尺寸 ×nchunks 超 icache/编译上限（与 bwd perf2 r1_n1 unroll +140% 同根）；指令/循环杠杆被工具链封死 |
| **F2**（分析） | split-window DMA：halo 与 owned 分缓冲，令 owned 的 `asc_sync_wait(MTE2→V)` 推迟到 i=3，把 mte2（1.25 µs）藏到 halo 行计算下 | s96 | 估算上限 −1.0～1.2 µs（→ ~7.5，仍 >7.0 目标） | – | 未实现 | 留作下一轮结构性候选（需复制行体，代码 ~2×，icache 风险；即便成功仍不达 7.0） |

- F1 的编译失败是**实测**（不是推理）：同一份变体在 `nchunks=4 & RC=1`（s32）编译通过并在 L0-1 数值正确，
  在 `nchunks=4 & RC=4`（s128）/`nchunks=8`（s64）/`nchunks=12`（s96）上设备编译失败 ⇒ 上限由「行体×chunk 展开总尺寸」决定。
  该分支是 compile-blocked，按契约**不写 `perf_records.jsonl`**（duration 恒为实测数，不许 null）。
- 因此本轮**无 valid 分支**超过 current best；`perf_records.jsonl` 的 final 记录 = 对部署 best 在同一文件上重测，
  与 baseline 为同一 `candidate_id` 语义（字节相同），仅记录测得的 run-to-run 差异。

### 3.1 参照结构 diff 检查（plateau 前置，T-1）

- 参照：ChainSpec `perf4`（描述符搬运范式）与同族 `engram_gate_conv` 上一轮 r2_c5（window-bulk-copy）。
- 逐项对照：**数据流分相位**（window 装载 → 行流水 → 2-D 落盘）与参照一致；**描述符数**（6/块）已是最少；
  **片上驻留**（(rc+3)×dw 窗口 + fp32 slot）已在 UB 预算内最小化；**dtype 路径**（bf16→fp32 计算→bf16 舍入）已与语义绑定。
- 未发现可移植且未被实测否证的结构差异 ⇒ 允许进入 plateau 判定。

---

## 4. Final Summary

### 4.1 最终候选

`perf_opt/EngramGateConvFwdOp.py` = 部署版 `_engram_gate_conv_fwd_kernel.py`（sha256 `3a2c4f53…`，**字节相同**）。
语义零改动；L0 11/11（`logs/final/L0.log`：`[PRECISION_PASS] Y=1.221e-04 vhat=6.104e-05 alpha=1.788e-07 rrms_h/k=1.221e-04 rrms_v=1.190e-03`）。

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel::_engram_gate_conv_fwd_kernel::main | train-s96-bfloat16 | 8.30 | 8.11 | final-unchanged |
| tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel::_engram_gate_conv_fwd_kernel::main | train-s64-float16 | 6.491 | 6.474 | final-unchanged |
| tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel::_engram_gate_conv_fwd_kernel::main | train-s128-bfloat16 | 5.598 | 5.659 | final-unchanged |

- **无实质提升、无回退**：baseline 与 final 是同一 sha 的两次生产 report，s96 −2.3% / s64 −0.3% / s128 +1.1%，
  均在 ±3% 噪声带内；独立直采中位 s96=8.67、s64=6.735、s128=5.867 佐证。
- 之前各轮已把 s96 从 Stage-3 基线 11.084 降到 8.46（−23.7%）；本轮的目标 7.0 落在下述地板之下（§4.3）。

### 4.3 为什么 s96 ≤7.0 µs 在本工具链不可达（量化地板）

| 组成 | µs | 可压缩性（本任务实测） |
|---|---:|---|
| launch 固定开销 | 0.385 | 已最小（kernel − max_block） |
| 向量管道 | 4.221 | 指令数 −3% 无变化（前轮 bwd n4 同现象）；unroll → 设备编译失败（F1） |
| 标量 | 1.937 | 来自 chunk 循环控制/寻址；unroll 封死（F1）；掩码折叠前轮已证伪（c6） |
| mte2（整窗装载） | 1.250 | 仅 split-window 可藏 ~1 µs（F2，未实现，且成功也只到 ~7.5） |
| mte3（输出） | 1.081 | 末端落盘，无多缓冲输出重叠 |
| 管道串行修正 | – | 四管道和 ≈ aiv_time，串行为结构性；前轮 Pipelined(2) 不生成多版本（c1） |
| 合计 | 8.49 | 目标 7.0 需再砍 1.5 µs，须同时消除 mte2+mte3 全部暴露或把 vec+scalar 砍 25%——均被实测否定 |

**判 plateau（`stop_reason = plateau`），不出 `[DESIGN_LIMIT]`**：`perf-feedback.md` §1 双条件不满足——
① 天花板不是 DESIGN 算法/结构假设被推翻（主选单 launch+halo 重算在 `examples/engram_gate_conv_perf` §4 已实测胜出两段 launch），
② 结构性加速估计 < 2×（最好的 split-window 外推仅 ~15%）。属参数/指令级不足，留在 Stage 4，不触发逆向反馈。

### 4.4 smoke / skip
- smoke `train-s32-float16`：只做精度回归 → L0-1 PASS，`precision_pass=true`；不生成性能记录。
- skip：无。

---

## 5. Skill Retrospective

| # | 现象 | 建议 | vp_type |
|---|---|---|---|
| 1 | 「描述符搬运 2–3×」模式并非普适：同族算子若早已用 window-bulk-copy，则无对象可换；判断入口应是「生成码里是否有逐元素 `__gm__` 访存」，而非「T_op 低不低」 | iteration-diagnosis / pattern-library 增补判据：**先 greps 生成码 `vld.*__gm__` 计数**，>0 才考虑描述符搬运；=0 则转「管道串行/计算」诊断 | P |
| 2 | `T.unroll` 在 nchunks 维展开会让设备编译失败（s32 RC=1 通过、其余失败），而 profile 的 `aiv_icache_miss_rate` 恒 0 不反映真实上限 | traps 条目补：SIMD 向量 kernel 的「代码尺寸上限」用 **A/B 实编译**测，不靠 icache 列；给出 nchunks×行体 的失败阈值 | D |

### 5.1 价值点（value point proposals）

- **VP-D（D，实测代价常数）**：Engram GateConv FWD 在 `ascend-950pr-9579` 上 s96 的管道分解 =
  vec 4.22 / scalar 1.94 / mte2 1.25 / mte3 1.08 µs，`Σpipe ≈ aiv_time`（串行），launch 固定仅 0.385 µs；
  每元素 1.93 cycles、每 128 步 248 cycles、每核读 5.12 GB/s。证据三件套：evidence=`profiles/diag/*`（`diagnose.py` 3 进程）、
  repro=`experiments/diagnose.py`、stamp=toolchain `7a52f2f1…` / CANN 9.2.1。
- **VP-P（P，反向模式）**：对已用 window-bulk-copy 的访存算子，`T.unroll` 内层 chunk 循环**净负/编译失败**
  （s32 通过、s96 device-compile fail），与 ChainSpec 的「描述符搬运」正交——**不要**把 ChainSpec 经验误当普适加速。
- **VP-C（C，案例索引）**：本任务=「如何用每元素 cycles / 每核读 / vec_ratio / 生成码访存计数 四量，快速判定一个低 MBU 算子是否同 ChainSpec 病根」的范式：本例判**否**（已描述符化），节省整轮结构性重写。

---

## 6. 交付核对
- 未改 `DESIGN.md` / 部署 kernel / wrapper / op / manifest / test / bench；只写本任务 `perf_opt/`。
- `perf_opt/`：`EngramGateConvFwdOp.py`（= 部署字节）、`opt_log.md`、`perf_records.jsonl`、`workload_inventory.json`、
  `experiments/diagnose.py`、`profiles/{codegen,diag}`、`logs/{baseline,final}`、`engram_gate_conv_fwd_round1_unroll.py`（F1 否决分支留档）。
- 未触碰 `/workspace/TileOPs-ascend950`；`/tmp/tileops_msprof_*` 由 `diagnose.py` 清理。
