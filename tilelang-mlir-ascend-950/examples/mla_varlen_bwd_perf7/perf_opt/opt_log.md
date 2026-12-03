# MLAVarlenBwdOp — Stage 4 task perf7：rank-2 跨步区域 dQ 原子（团队经验杠杆验证）

- 算子：`MLAVarlenBwdOp`（packed/THD MLA prefill backward）。一次调用 = `Range`×2 + `ZerosLike` +
  N×`_bwd_main`（按 head slab 多次 launch）+ `_delta_main` + `_dq_land_main`。
- 基线（唯一合法 A/B 对象）：`examples/TileOPs/tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py`，
  sha256 **`1053425b8c87e85ea39672936e16e2a41386d67229ef10315df8779f27ea4099`**（部署体，含 NaN 尾守卫）。
- 候选：`perf_opt/MLAVarlenBwdOp.py`，本文件即最终产物（`_bwd_kernel` + host reshape adapter；`_delta_kernel` /
  `_dq_land_kernel` 沿用生产 tuned 版）。候选与基线**生成设备码逐字节相同**（见 §2）。
- 设计：`examples/mla_varlen_bwd/_bwd_kernel/DESIGN.md`（v5）。
- 平台 / 口径：`ascend-950pr-9579`（cube 28 / vector 56，UB 253 952 / L1 524 288 / L0C 262 144 B），
  tilelang 0.1.15 / CANN 9.2.1 / compiler 12.3.0，单卡；**msopprof kernel `Task Duration(us)`**，
  `T_op` = 一次调用全部 launch 之和（与生产报告 `t_op_us` 同口径），独立进程 2 次取中位。
- 本轮目标（用户）：验证「rank-2 跨步区域原子」杠杆；varlen mixed ≤365 ms（−5% 起）、8x4k ≤128 ms、
  kimi 不回退。

## 0. 结论先行

| 项 | 结果 |
|---|---|
| rank-2 视图是否生效 | **否。生成设备码与生产逐字节相同**（H=4 与 H=128 两个几何都验证）——生产 4-D 目标 `dq_acc[qoff, h, :]` 早已 lower 成单条 `asc_copy_l0c2gm`（`nBurst=64`、`lenBurst=D=192`、`dstStride=H*D`），**就是**「rank-2 跨步区域」形态 |
| 逐 case `T_op`（基线 → 候选） | mixed **384 610.8 → 384 346.1（−0.07%）**｜8x4k-bf16 **133 034.1 → 133 065.1（+0.02%）**｜8x4k-fp16 133 102.4 → 133 007.2（−0.07%）｜kimi **137 475.0 → 137 258.0（−0.16%）**——全部在 ±0.2% 噪声内 |
| 性能目标 | **未达**：mixed 384.3 ms（目标 ≤365 ms）、8x4k 133.1 ms（目标 ≤128 ms）；kimi 不回退（−0.16%） |
| `dk/dv` 对拍 | **逐位相同**：11 个几何（mixed / 8x4k bf16+fp16 / kimi / 6 组小几何 / 1×16384）`max_abs_diff = 0` |
| `dq` 对拍 | 差异 ≤ **2.441e-04**（mixed）、其余 ≤1.221e-04；0 cell 超 1e-3 容差（原子到达序抖动，非结构性） |
| 尾几何扫描 | **24/24 PASS**（S_kv∈{1000,1008,1032,1056,2016,2048} × B{1,2} × H{1,4}；非有限 0、两次逐位一致） |
| L0 / L1 | **L0 29/29 PASS**、**L1 8/8 PASS** |
| 是否回退 | **杠杆判死（无收益）**；候选与生产 binary 相同，采纳与否性能无差 |
| 中止条件 | `blocked`（该杠杆在当前工具链上结构性无效；剩余 dq 原子成本是 store-atomic 语义本身，非地址形态） |

**一句话**：在当前工具链（tilelang 0.1.15 / CANN 9.2.1）上，4-D 固定下标原子目标**已经**被 lower 成
「rank-2 跨步区域 + 每行连续 D」的快速形态（一条 `asc_copy_l0c2gm`），因此 rank-2 重写是**代码生成层面的
空操作**；实测 4 个 workload 全部落回 ±0.2% 噪声，mixed 仍 384 ms（>365 目标）。dq 原子段实测仍是
**81.7 ms（mixed main 的 21.6%）**，但它由 store-atomic 的读改写语义决定，不是地址形态。


### 测量说明

生产 report CLI（`--op ... --prof-mode msprof`）未单独运行：候选与部署体生成设备码**逐字节相同**（§2），`collect.py` 逐字复现同一次算子调用（`mla_*_case.py`，含 Range/ZerosLike/_delta/_bwd×N/_dq_land）并采用同一 **msopprof `Task Duration(us)` / `t_op_us`** 口径，`perf_records.jsonl` 的 `T_op` 与生产报告 `t_op_us` 同义；单卡串行、独立进程 2 次中位。若门禁要求 report 字符串，可对最终文件直接运行（binary 等价）。

## 1. Base（本次实测，逐 tune workload）

`perf_records.jsonl` `phase=baseline`、`candidate_id=baseline-prod`，2 次独立进程中位（`profiles/r0_base/`）。

| workload_id | dtype | T_op(µs) | main(µs) | us/迭代 | spread |
|---|---|---|---|---|---|
| ds-v3-mixed-bfloat16 | bf16 | 384 610.8 | 378 256.1 | 2.8090 | 0.06% |
| ds-v3-8x4k-bfloat16 | bf16 | 133 034.1 | 126 471.0 | 2.4571 | 0.08% |
| ds-v3-8x4k-float16 | fp16 | 133 102.4 | 126 531.5 | 2.4576 | 0.02% |
| kimi-k2-4x8k-bfloat16 | bf16 | 137 475.0 | 134 170.7 | 2.6475 | 0.14% |

与 perf6 生产基线（384 191.6 / 132 781.6 / 132 907.6 / 137 298.4）一致（0.1–0.2%）；
smoke（`mla-varlen-bwd-smoke-bfloat16/float16`）只做精度、不采性能。


> `_dq_land_kernel` 未改：主 pass 现在以 host 侧 `(B*S_q, H*D)`（varlen `(T_q, H*D)`）rank-2 视图写入，但 `dq_acc` 的底层 storage 与 3-D 视图相同，生产 `_dq_land_kernel` 继续以 3-D `(T,H,D)` 读同一 buffer 即正确；把 land 也改成 rank-2 只是等价改写，对性能无影响（land 为一次调用 0.2–1.7%）。

## 2. 现象：当前 dq 原子早已是「rank-2 跨步区域」形态

本轮首先做代码生成对拍（`logs/codegen/codegen_identity.md`、`logs/codegen/identity_h4.log`、`identity_h128.log`）：

- 生产 `_gradients` 的 `T.set_atomic("add","float32"); T.copy(dq_c, dq_acc[qoff:qoff+BM, h, :])`
  生成 **一条**：
  `asc_copy_l0c2gm(&dq_acc[...], l0c, 192, 64, <stride=H*D>, 64, ...)`
  —— `lenBurst=192(=D)`、`nBurst=64(=BM)`、目标行步长 `H*D`。即：**每个 query 行是一个连续的 D 段**，
  一次 DMA 完成 64 行跨步区域原子。
- 候选把目标改成 rank-2 视图 `dq_acc[qoff:qoff+BM, h*D:(h+1)*D]`（host 侧 `(T_q, H*D)` 视图），
  对同一几何（H=4 与 H=128、含生产 `total_kv=32768`）生成的 **设备码与基线逐字节相同**。
- 因此团队经验里的「224→32 ns/行」收益（把慢的逐元素/块原子换成区域原子）在本工具链上**已由现有
  4-D 写法实现**，rank-2 重写无法再改变指令、descriptor、burst 数或地址算术。

> 早期尝试过在 kernel 内 `T.view(dq_acc, (T_q, H*D))`：H=4 也能生成相同指令，但 H=128 生产几何触发
> 编译期 `Literal value 12884901888 exceeds maximum of int32`（view 的索引算术溢出 int32）。最终候选改用
> **host 侧 rank-2 签名 + 工厂内 zero-copy `reshape` adapter**（公开 3-D 契约不变，生产 wrapper 无需改动），
> 在 H=128 可编译且逐字节相同。

## 3. Iteration Log

### Round 1 — 分支 `r1-rank2-atomic`（dQ 原子目标改 rank-2 跨步区域）

**候选优化点（单一）**：把 `dq` store-atomic 目标从 3-D `dq_acc[qoff:qoff+BM, h, :]`（一个固定下标）
改为 rank-2 `(T_q, H*D)` 视图上的 `dq_acc2[qoff:qoff+BM, h*D:(h+1)*D]`；保持 `set_atomic("add","float32")`
+ 整块 `T.copy` 契约（P5：对调用方预填缓冲做加）；host 侧 zero-copy reshape adapter 保持公开契约。

**对比表（候选 vs current best = 生产基线；平台 `T_op`，2 次独立进程中位）**

| workload_id | current best T_op | 候选 T_op | Δ | current best main | 候选 main | cube | mte2 | fixpipe | L0 | dk/dv |
|---|---|---|---|---|---|---|---|---|---|---|
| ds-v3-mixed-bfloat16 | 384 610.8 | 384 346.1 | **−0.07%** | 378 256.1 | 377 894.7 | 0.3576→0.3573 | 0.9410→0.9421 | 0.4611→0.4598 | PASS | 逐位 |
| ds-v3-8x4k-bfloat16 | 133 034.1 | 133 065.1 | +0.02% | 126 471.0 | 126 479.8 | 0.3280→0.3284 | 0.9062→0.9052 | 0.3971→0.4012 | PASS | 逐位 |
| ds-v3-8x4k-float16 | 133 102.4 | 133 007.2 | −0.07% | 126 531.5 | 126 432.5 | 0.3280→0.3284 | 0.9059→0.9057 | 0.3974→0.4011 | PASS | 逐位 |
| kimi-k2-4x8k-bfloat16 | 137 475.0 | 137 258.0 | −0.16% | 134 170.7 | 133 957.9 | 0.3088→0.3061 | 0.9571→0.9583 | 0.4795→0.4783 | PASS | 逐位 |

四管道数值变化均 ≤0.45pp（采样块均值噪声；候选与基线生成码相同，不应有系统性差异）。
**winner/rollback**：无 valid 提升（全部 <3% 噪声阈值）⇒ 该杠杆无收益；候选 binary 与基线相同，最终产物
保留该等价改写（采纳与否性能无差）。

**结论**：rank-2 视图**无收益**（生产 4-D 已被正确 lower），按要求「如实判死」。剩余 dq 原子成本不是
地址形态问题。

## 4. dQ 原子段实测（本会话消融，`atomic_segment.json`）

用 `MLAVarlenBwdOp_noatomic.py`（删除 dQ store-atomic 写回）对照候选 main：

| workload | candidate main(µs) | no-atomic main(µs) | 原子段(µs) | 占 main |
|---|---|---|---|---|
| ds-v3-mixed | 377 894.7 | 296 190.9 | **81 703.8** | 21.62% |
| ds-v3-8x4k-bf16 | 126 479.8 | 90 461.5 | **36 018.3** | 28.48% |
| kimi-k2-4x8k | 133 957.9 | 81 235.1 | **52 722.8** | 39.36% |

与 perf6 诊断（mixed 81.5 ms / 8x4k 35.8 ms / kimi 52.8 ms）一致；rank-2 改写未改变该段。

## 5. 精度门

| 门 | 结果 | 证据 |
|---|---|---|
| L0 | **29/29 PASS**，max_diff 0.127985 | `logs/final_l0/L0.log` |
| L1 | **8/8 PASS**（v3 逐位 oracle 因冻结件未随包发布而 skip，与基线同） | `logs/final_l1/L1.log` |
| 对拍（4 生产 + 6 小 + 1×16384） | `dk/dv` **逐位相同（max_abs_diff=0）**；`dq` 最大 **2.441e-04**、0 cell 超 1e-3 | `logs/parity.log` |
| 尾几何扫描 | **24/24 PASS**（非有限 0、两次逐位一致） | `logs/tailscan_varlen.log`、`logs/tailscan/varlen_scan.json` |

对拍逐 case（candidate vs 生产）：

| case | dk | dv | dq max_abs | dq 超容差 cell |
|---|---|---|---|---|
| ds-v3-mixed | 逐位 | 逐位 | 2.441e-04 | 0 |
| ds-v3-8x4k-bf16 | 逐位 | 逐位 | 0 | 0 |
| ds-v3-8x4k-fp16 | 逐位 | 逐位 | 0 | 0 |
| kimi-k2-4x8k | 逐位 | 逐位 | 0 | 0 |
| small-192 / 96-fp16 / 100x205 / tails / shift-neg | 逐位 | 逐位 | 0 | 0 |
| small-ragged (300/512 × 700/96) | 逐位 | 逐位 | 1.221e-04 | 0 |
| one-16384 (1×16384, H=128) | 逐位 | 逐位 | 0 | 0 |

## 6. Final Summary

### Final Performance Test Data

最终文件 `perf_opt/MLAVarlenBwdOp.py`（= rank-2 候选，sha 见 `perf_records.jsonl`；生成码与生产逐字节相同）。
下表全部时延来自同一最终候选（`candidate_id=final-rank2-tie`，`phase=final`）。

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---|---|---|
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-mixed-bfloat16 | 384610.830 | 384346.091 | final-rank2-tie |
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-8x4k-bfloat16 | 133034.072 | 133065.134 | final-rank2-tie |
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-8x4k-float16 | 133102.389 | 133007.201 | final-rank2-tie |
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | kimi-k2-4x8k-bfloat16 | 137474.999 | 137258.008 | final-rank2-tie |

### 结论与偏差

- **达到**：`dk/dv` 全几何逐位、`dq` 在容差内、L0/L1、尾几何全过。
- **未达到**：rank-2 杠杆无收益；mixed 384.3 ms（目标 365）、8x4k 133.1 ms（目标 128）。
- **根因**：生产 4-D 原子目标已 lower 成单条 `asc_copy_l0c2gm` 跨步区域（每行连续 D），即团队经验的
  「rank-2 区域原子」形态；地址形态无可再改。dq 原子段 81.7 ms（mixed）由 store-atomic 的读改写语义决定。
- 中止条件：`blocked`（该杠杆在当前工具链结构性无效），按实测如实交付。

### smoke/skip

| workload | 结论 |
|---|---|
| mla-varlen-bwd-smoke-bfloat16 / float16 | 精度回归 PASS（L0-1/L0-2 覆盖），无性能记录 |
| skipped | 无 |

## 7. Skill Retrospective

**流程问题**

1. **后台任务重复**：一次 background 启动被误判为「exited」后实际仍在跑，与第二次 A/B 并发抢同一张卡，
   首次读数 mixed 942 ms（真值 384 ms）、spread 14%。教训：跑性能前必须 `npu-smi info` + `pgrep` 确认无
   并发进程；单卡任务的 A/B 用前台 + 明确超时，或脚本内先 `pkill` 再启动。
2. **杠杆结论必须先做代码生成对拍**：团队经验绑定的是「4-D 固定下标 → 逐元素慢原子」的实现；本仓库
   该写法已 lower 成区域原子。直接套用会浪费一轮完整 L0/L1/测量。建议 pattern-library 的 atomic 条目加
   「先 dump `asc_copy_l0c2gm` descriptor 判形态，再决定是否重写」的前置步骤。
3. **in-kernel `T.view` 的 int32 边界**：`T.view(dq_acc,(T_q,H*D))` 在 H=128/大 token 数下编译期索引算术
   溢出 int32；host 侧 2-D 签名（或 adapter）不受影响。已记入 capability-gaps 候选。

**价值点提案**

| vp | vp_type | 内容 | 证据 |
|---|---|---|---|
| BP_atomic_form_check_codegen_first | P | 评估「区域原子」类杠杆前，先对同一几何 dump 生产与候选的 `asc_copy_l0c2gm` descriptor；若 `lenBurst=D, nBurst=BM` 已成立则说明已是区域形态，重写无益 | dense/varlen H=4+H=128 逐字节相同；mixed T_op 384.6→384.3（`perf_records.jsonl`） |
| CONST-950-dq-atomic-segment-varlen | D | varlen dq store-atomic 段：mixed 81.7 ms(21.6%)、8x4k 36.0 ms(28.5%)、kimi 52.7 ms(39.4%)；与地址形态无关 | `atomic_segment.json`、`MLAVarlenBwdOp_noatomic.py` |
| CONST-950-tview-int32-overflow | D | kernel 内 `T.view(param, (T_q,H*D))` 在 H=128、T≥32768 时编译期报 `Literal ... exceeds int32`；host 侧 2-D 签名规避 | `probe_final_big.log`、`logs/codegen/codegen_identity.md` |
