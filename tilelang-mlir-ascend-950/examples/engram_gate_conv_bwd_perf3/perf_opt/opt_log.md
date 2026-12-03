# opt_log.md — `EngramGateConvBwdOp` Stage-4 追加轮（perf3：ChainSpec「逐元素往返」假设的定向探测）

- 任务：`examples/engram_gate_conv_bwd_perf3`（scenario=optimize, mode=full, 平台 `ascend-950pr-9579` / `ascend`，单卡）
- **基线（只读、= 已生产采纳的 Stage-4 结果）**：
  `examples/TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py`
  sha256 `65c3133c38ec86ba26db72e90d620c2c4cac8c079b04e1a211fde0b11668ec81`
  （`inspect.getsourcefile(wrapper._engram_gate_conv_bwd_kernel.__wrapped__.__wrapped__)` 实测指向该文件；wrapper 已激活 perf_opt 分支）。
- **本轮产物**：`perf_opt/EngramGateConvBwdOp.py`（= 上述文件**字节相同**，sha256 `65c3133c…`）。
  **本轮未采纳任何新分支**：定向探测证明本算子**不是 ChainSpec「逐元素 GM 往返」病根**，且两次 launch 的地板
  （launch1 计算、launch2 确定性归约链）已被前轮与本轮实测封闭（见 §3/§4），故保持实测最优版本 = 部署版本，零回退。
- 设计：`examples/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/DESIGN.md`
- **测量口径**：任务平台 `measurement` 规定 `msopprof` kernel-only `Task Duration(us)`。本算子一次调用 **2 个 launch**
  （fused compute + ordered reduce，同名 `main_kernel`），平台 `T_op` = 两 launch 之和。裁决用**生产 report**
  （`tileops.reporting.cli run --op EngramGateConvBwdOp --prof-mode msprof`）；诊断用 `experiments/diagnose.py`
  （`--launch-count=2 --aic-metrics=BasicInfo,PipeUtilization,…`，`--reps 3` 独立采集进程中位）。主指标 `msprof_task_duration`。

---

## 1. Performance Test Data（生产 report，单算子全链路 wrapper→kernel→msprof）

| kernel_id | workload | dtype | kind | launch | T_op 基线 µs | T_op final µs（同文件） |
|---|---|---|---:|---:|---:|---:|
| `…/engram_gate_conv_bwd_kernel::_engram_gate_conv_bwd_kernel::main` | train-s96 | bf16 | **tune（主导）** | **2** | **12.767** | **13.103** |
| 同上 | train-s64 | fp16 | tune | 2 | 8.783 | 8.588 |
| 同上 | train-s128 | bf16 | tune | 2 | 7.091 | 7.102 |
| 同上 | train-s32 | fp16 | **smoke（仅精度）** | 2 | – | – |

- 两次生产 report（`reports/tileops/20261201_110232…` 基线 / `20261201_110748…` final）测的是**同一 sha `65c3133c…`**；
  s96 12.767→13.103（+2.6%）、s64 8.783→8.588（−2.2%）、s128 持平，方向相反 ⇒ ±3% run-to-run 噪声，**非真实变化、非回退**。
- 独立直采（`diagnose.py` 3 进程中位）交叉核对：s96 **12.86**（12.631/12.86/12.902）、s64 9.184、s128 7.328；与生产 report 偏差 ≤5%，同口径。
- smoke `train-s32`：benchmark param idx 0 带 `pytest.mark.smoke`，只做精度回归（L0-1 PASS）。

---

## 2. 诊断——逐 kernel 分解 / 每元素成本 / 是否同 ChainSpec 病根

ChainSpec 病根 signature（`examples/chain_speculative_sampling_perf4/perf_opt/opt_log.md` §2.1）：`aiv_vec_ratio≈0.998`、
每 128 元素步 **690 cycles**、每核读 **2.4 GB/s**、生成码逐元素 `vld*__gm__`。本算子实测如下。

### 2.1 launch 计数与逐 launch 分解（s96，主导 workload）

| 项 | launch #1（fused compute，grid=48） | launch #2（ordered reduce，grid=36） |
|---|---:|---:|
| Task Duration µs（r0/r1/r2） | 10.337 / 9.861 / 9.887 | 2.565 / 2.999 / 2.744 |
| 最大 block `aiv_time` | 9.730 | 1.766 |
| **launch 固定开销**（kernel − max block） | **0.607** | **0.799** |
| `aiv_vec_time` / ratio | 6.189 / **0.636** | 0.150 / 0.085 |
| `aiv_scalar_time` / ratio | 2.563 / 0.263 | **0.832 / 0.471** |
| `aiv_mte2_time` / ratio | 1.749 / 0.180 | 0.684 / 0.387 |
| `aiv_mte3_time` / ratio | 0.689 / 0.071 | 0.098 / 0.056 |

- **launch 数 = 2**：`T_op = launch1 + launch2`。launch1 占 ~77%（9.9–10.3 µs），launch2 占 ~21%（2.57–3.0 µs）。
- launch1：vec 6.19 + scalar 2.56 + mte2 1.75 + mte3 0.69 = 11.2 > aiv_time 9.73 ⇒ 部分重叠，但 **vec+scalar 主导**。
- launch2：**scalar 0.83（0.47）+ mte2 0.68（0.39）+ vec 0.15** = 1.77 ≈ aiv_time ⇒ **确定性归约链（48 深串行 vadd，升序核心 id，逐位契约）+ 描述符读 + ~0.8 µs launch 固定量**支配，与算力无关。

### 2.2 每元素成本（launch1 主导块，RC=6）

| 指标 | 本算子 | ChainSpec 基线 |
|---|---:|---:|
| 每元素 cycles（owned，6×768/块） | **3.48** | 5.4 |
| 每 **128 元素步** cycles | **446** | 690 |
| 每核有效读（launch1） | **6.63 GB/s** | 2.4 GB/s |
| `aiv_vec_ratio`（launch1） | **0.64** | 0.998 |

### 2.3 是否存在逐元素 GM 往返？——**否**

生成码（`profiles/codegen/bwd_s96_launch0_fused.cpp` / `_launch1_reduce.cpp`，`get_kernel_source()` 实测导出）：
- launch1：**16 条** `asc_copy_gm2ub_align`（vhat/dY 窗口 + H/k/v + 参数）+ **6 条** `asc_copy_ub2gm_align`（dH/dk/dv + PART）；
  launch2：**6 条** gm2ub（PART 分段）+ **6 条** ub2gm（dwh/dwv/dcw）。
- 计算全部读写 UB；**逐元素 `vld.*__gm__` 计数 = 0**（launch0/launch1 均为 0）。
- 即 **描述符搬运早已内建**（上一轮 O-1/O-2 bulk 2-D window：60→8 描述符/块），本算子 **不是** ChainSpec 病根。

### 2.4 逐 shape 归属

| workload | T_op µs | launch1 / launch2 µs | 每 128 步 cycles | 每核读 GB/s | 归属 |
|---|---:|---:|---:|---:|---|
| **s96** | 12.77 / 12.86 | ~9.9 / ~2.7 | 446 | 6.63 | launch1 vec+scalar 主导；launch2 固定归约 |
| s64 | 8.78 / 9.18 | 6.33–6.71 / 2.45–2.88 | 833 | 4.56 | launch1 计算 + launch2 固定（占比升高） |
| s128 | 7.09 / 7.33 | 4.85–5.41 / 2.05–2.35 | 1313 | 2.90 | launch2 固定量占比最大 |
| s32（smoke） | – | – | – | – | 只做精度 |

小 shape 的 `T_op` 被**固定 launch2（~2.5–2.9 µs）**抬高：s128 launch2 占 ~30%、s64 占 ~31%。

---

## 3. 迭代记录（本轮诊断 + 参照既有实测；无新增 valid 分支）

**候选 vs current best（current best = 部署版 `65c3133c…`，生产 report s96 = 12.77 µs）**

| 分支 | 优化点（单一） | workload | 结果 | Δ vs best | L0 | 来源 / 结论 |
|---|---|---|---:|---:|---|---|
| （本轮）F1' | 诊断：生成码无逐元素 `__gm__` 读、`Σpipe≈aiv_time` | s96 | 完成 | – | – | 本轮：**确认非 ChainSpec 病根**，否决「描述符搬运」整类方向 |
| n1（前轮 perf2） | chunk 循环全 `T.unroll` | s96 | 31.28 | **+140%** | PASS | 前轮实测：icache 打爆 → 否决 |
| n2（前轮 perf2） | 三段化 + 12 寄存器常驻 | s96 | 21.33 | **+64%** | PASS | 前轮实测：寄存器溢出 → 否决 |
| n4（前轮 perf2） | 融合指令形态（-324 向量指令） | s96 | 13.13 | +1.1% | PASS | 前轮实测：**非 issue-slot 受限** → 否决 |
| n3（前轮 perf2） | launch2 行/列链并行（逐位不变） | s96 | 12.81 | −1.4% | PASS | 前轮实测：−0.13 µs，噪声内，未采纳 |
| 合并 launch（用户/前轮提示） | 两次 launch 合一 | – | 不可行 | – | – | `CrossCoreSetFlag` 仅同 core AIV↔AIC；跨 grid barrier 本工具链**无 API**；GM 原子加破坏六输出逐位确定性 → 契约封死 |

- 本轮 + 前轮 perf2 已覆盖 4 个结构性方向（unroll / 寄存器常驻 / 指令形态 / launch2 并行）与 1 个契约方向（合并 launch），
  全部为**实测**否定或在噪声内；加本轮「生成码无逐元素 GM」确认，**不存在未验证且可达标的单点候选**。
- 本轮同为 `nchunks`-维 `T.unroll` 的设备编译上限在 forward 任务（`engram_gate_conv_perf2` §3 F1）**再次实测**（s32 通过、s96/s64/s128 编译失败），
  故「指令/循环开销」整类对 fwd/bwd 同族均封闭。
- 因无 valid 新分支，`perf_records.jsonl` 的 final 记录 = 对部署 best 在同一文件上重测（同 `candidate_id` 语义，字节相同）。

### 3.1 参照结构 diff 检查（plateau 前置，T-1）
- 参照：ChainSpec `perf4`（描述符搬运）+ 同族 fwd 的 window-bulk-copy；本算子 OF-1/2、O-11/O-12 已与参照数据流一致。
- 未发现可移植、未被实测否证的结构差异；剩余差异（合并 launch）被逐位确定性契约 + 无跨 block barrier 封死 ⇒ 允许进入 plateau。

---

## 4. Final Summary

### 4.1 最终候选
`perf_opt/EngramGateConvBwdOp.py` = 部署版 `_engram_gate_conv_bwd_kernel.py`（sha256 `65c3133c…`，**字节相同**）。
语义零改动；L0 10/10（`logs/final/L0.log`：`[PRECISION_PASS] dH=1.221e-04 dk=9.766e-04 dv=1.953e-03 drms_w_h=3.598e-04 drms_w_v=4.453e-04 dconv_w=1.194e-02`）。

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel::_engram_gate_conv_bwd_kernel::main | train-s96-bfloat16 | 12.767 | 13.103 | final-unchanged |
| tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel::_engram_gate_conv_bwd_kernel::main | train-s64-float16 | 8.783 | 8.588 | final-unchanged |
| tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel::_engram_gate_conv_bwd_kernel::main | train-s128-bfloat16 | 7.091 | 7.102 | final-unchanged |

- **无实质提升、无回退**：baseline/final 是同一 sha 的两次生产 report；s96 +2.6% / s64 −2.2% / s128 ~0%，均在 ±3% 噪声带内；
  独立直采中位 s96=12.86 佐证。

### 4.3 为什么 s96 ≤9.5 µs 在本工具链不可达（量化地板）

| 组成 | µs | 可压缩性（实测） |
|---|---:|---|
| launch #1 固定开销 | 0.607 | 已最小 |
| launch #1 向量 | 6.189 | 指令 −3% 无变化（n4）；unroll → 编译失败（n1 +140%）；寄存器常驻 → 溢出（n2 +64%） |
| launch #1 标量 | 2.563 | 同 n1/n2 封闭 |
| launch #1 DMA（部分重叠） | 1.749 | 已按使用点分 4 event；暴露 ~0.5 |
| **launch #2 固定开销** | **0.799** | 跨 grid barrier 无 API；合并 → 破坏逐位确定性 |
| **launch #2 归约链** | **~1.77** | 48 深升序 vadd 链 = 逐位契约本身；列并行（n3）仅 −0.13 µs |
| 合计 | **12.97** | 目标 9.5 需砍 **3.3 µs**；其中 2.5 µs 在 launch2（固定+契约链），另须把 launch1 vec+scalar（8.75）砍到 ~6.2（−29%） |

**判 plateau（`stop_reason = plateau`），不出 `[DESIGN_LIMIT]`**：双条件不满足——① 天花板非 DESIGN 算法/结构假设被推翻
（DESIGN R1「2 次 launch + 有序归约」被实测**支持**为当前工具链下唯一满足逐位确定性的路径），② 结构性加速 < 2×（合并 launch 也只有 ~10%）。

### 4.4 smoke / skip
- smoke `train-s32-float16`：只做精度回归 → L0-1 PASS，`precision_pass=true`；不生成性能记录。
- skip：无。

---

## 5. Skill Retrospective

| # | 现象 | 建议 | vp_type |
|---|---|---|---|
| 1 | 多 launch 算子的「T_op 越低越该优化」直觉有误：本算子 launch2（2.7 µs，21%）是**确定性归约契约**的固定量，占比随 shape 变大到 ~30%，不是可调参数 | iteration-diagnosis 增补：把 T_op 先拆「每 launch 固定量 + 每 launch body」，占比 >15% 的 launch 固定量先判「能否合法合并」，不能则计入地板 | P |
| 2 | `CrossCoreSetFlag` 只覆盖同 core AIV↔AIC，跨 grid barrier 在本工具链**无任何 API**（非「未认证」）；GM 原子加破坏逐位确定性 | traps/knowledge 明确该边界，避免后续任务重复调研「合并 launch」 | D |

### 5.1 价值点（value point proposals）

- **VP-D（D，实测代价常数）**：BWD s96 的 launch 分解 = launch1 9.9（vec 6.19 / scalar 2.56 / mte2 1.75 / mte3 0.69）+ launch2 2.7
  （scalar 0.83 / mte2 0.68 / vec 0.15 / 固定 0.80），launch1 每元素 3.48 cycles、每 128 步 446 cycles、每核读 6.63 GB/s。
  证据三件套：evidence=`profiles/diag/*`；repro=`experiments/diagnose.py`；stamp=toolchain `7a52f2f1…` / CANN 9.2.1。
- **VP-P（P，正向范式）**：低 MBU 多 launch 算子判定 ChainSpec 是否同病：**先拆 launch + 读生成码 `vld.*__gm__` 计数**——
  本例两次 launch 均 0 逐元素 GM 读、`Σpipe≈aiv_time`，判**否**，省去整轮结构性重写。
- **VP-C（C，案例索引）**：本任务=「两次 launch、launch2 为确定性归约地板」的量化收尾范式：把 T_op 拆到「2×launch 固定 + launch1 body(vec/scalar/dma) + launch2 body」，逐项给出可压缩性，证明目标在地板之下。

---

## 6. 交付核对
- 未改 `DESIGN.md` / 部署 kernel / wrapper / op / manifest / test / bench；只写本任务 `perf_opt/`。
- `perf_opt/`：`EngramGateConvBwdOp.py`（= 部署字节）、`opt_log.md`、`perf_records.jsonl`、`workload_inventory.json`、
  `experiments/diagnose.py`、`profiles/{codegen,diag}`、`logs/{baseline,final}`。
- 未触碰 `/workspace/TileOPs-ascend950`；`/tmp/tileops_msprof_*` 由 `diagnose.py` 清理。
