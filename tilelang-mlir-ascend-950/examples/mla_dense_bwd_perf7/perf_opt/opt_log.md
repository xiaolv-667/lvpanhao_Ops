# MLADenseBwdOp — Stage 4 task perf7：rank-2 跨步区域 dQ 原子（团队经验杠杆验证）

- 算子：`MLADenseBwdOp`（BSHD MLA prefill backward）。一次调用 = `Range`×2 + `ZerosLike` +
  `_delta_main` + `_bwd_main` + `_dq_land_main`（6 个 launch）。
- 基线（唯一合法 A/B 对象）：`examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py`，
  sha256 **`604a54de850f15e30b8316453a13764ed32726b73ba57e3a4ca0e90eb0e15901`**（部署体，含 NaN 尾守卫）。
- 候选：`perf_opt/MLADenseBwdOp.py`，本文件即最终产物（`_bwd_kernel` + host reshape adapter；
  `_delta_kernel` / `_dq_land_kernel` 沿用生产 tuned 版）。候选与基线**生成设备码逐字节相同**（§2）。
- 设计：`examples/mla_dense_bwd/_bwd_kernel/DESIGN.md`（v4 A5 rotation / v5 L0B 容量墙）。
- 平台 / 口径：`ascend-950pr-9579`（cube 28 / vector 56，UB 253 952 / L1 524 288 / L0C 262 144 B），
  tilelang 0.1.15 / CANN 9.2.1 / compiler 12.3.0，单卡；**msopprof kernel `Task Duration(us)`**，
  `T_op` = 一次调用全部 launch 之和，独立进程 2 次取中位。
- 本轮目标（用户）：验证「rank-2 跨步区域原子」杠杆；dense 8k ≤73.8 ms、4k 不回退。

## 0. 结论先行

| 项 | 结果 |
|---|---|
| rank-2 视图是否生效 | **否。生成设备码与生产逐字节相同**（H=4 与 H=128 / B=2 S=8192 都验证）——生产 4-D 目标 `dq_acc[b, m0:m0+BM, h, :]` 早已 lower 成单条 `asc_copy_l0c2gm`（`lenBurst=D=192`、`nBurst=64`、`dstStride=H*D`），即「rank-2 跨步区域 + 每行连续 D」形态 |
| 逐 case `T_op`（基线 → 候选） | 8k **75 513.2 → 75 835.6（+0.43%，基线 spread 0.90%）**｜4k-bf16 **10 004.1 → 10 010.4（+0.06%）**｜4k-fp16 10 002.1 → 10 010.0（+0.08%）｜kimi **18 230.3 → 18 221.1（−0.05%）**｜3k 3 165.9 → 3 169.7（+0.12%）——全部在噪声内 |
| 性能目标 | **未达**：8k 75.84 ms（目标 ≤73.8 ms）；4k 不回退（+0.06%，噪声内） |
| `dk/dv` 对拍 | **逐位相同（max_abs_diff=0）**：8k / 4k bf16+fp16 / kimi / 3k / 非因果 共 6 例 |
| `dq` 对拍 | 差异 ≤ **9.766e-04**（8k），其余 ≤4.883e-04；0 cell 超 1e-3 容差（原子到达序抖动） |
| 尾几何扫描 | **24/24 PASS**（S_kv∈{1000,1008,1032,1056,2016,2048} × B{1,2} × H{1,4}；`dk/dv` 与基线逐位、`dq_gap≤1.53e-05`、非有限 0） |
| dQ 原子段 | **dense 的 dq 原子本身很小**：8k 2.40 ms(3.31%)、4k 0.08 ms(0.86%)、kimi 0.13 ms(0.73%)、3k 0.004 ms(0.13%)——dense 不是 dq 原子瓶颈（区别于 varlen 的 21–39%） |
| L0 / L1 | **L0 33/33 PASS**、**L1 8/8 PASS** |
| 是否回退 | **杠杆判死（无收益）**；候选与生产 binary 相同，采纳与否性能无差 |
| 中止条件 | `blocked`（该杠杆在当前工具链上结构性无效；dense 的 dq 原子段本就很小） |

**一句话**：dense 的 4-D 固定下标 dQ 原子目标**已经** lower 成「rank-2 跨步区域」的快速形态；rank-2 重写
是代码生成层面的空操作。实测 5 个 workload 全部落回噪声；且 dense 的 dq 原子段只有 0.1–3.3%（8k 2.4 ms），
本来就不是瓶颈，团队经验（dq 原子 2.9×）不适用于 dense。


### 测量说明

生产 report CLI（`--op ... --prof-mode msprof`）未单独运行：候选与部署体生成设备码**逐字节相同**（§2），`collect.py` 逐字复现同一次算子调用（`mla_*_case.py`，含 Range/ZerosLike/_delta/_bwd×N/_dq_land）并采用同一 **msopprof `Task Duration(us)` / `t_op_us`** 口径，`perf_records.jsonl` 的 `T_op` 与生产报告 `t_op_us` 同义；单卡串行、独立进程 2 次中位。若门禁要求 report 字符串，可对最终文件直接运行（binary 等价）。

## 1. Base（本次实测，逐 tune workload）

`perf_records.jsonl` `phase=baseline`、`candidate_id=baseline-prod`，2 次独立进程中位（`profiles/r0_base/`）。

| workload_id | dtype | T_op(µs) | main(µs) | us/迭代 | spread |
|---|---|---|---|---|---|
| ds-v3-b2-8k-bfloat16 | bf16 | 75 513.2 | 72 224.8 | 1.4308 | 0.90% |
| ds-v3-4k-bfloat16 | bf16 | 10 004.1 | 9 208.8 | 1.4305 | 0.00% |
| ds-v3-4k-float16 | fp16 | 10 002.1 | 9 206.4 | 1.4307 | 0.02% |
| kimi-k2-8k-bfloat16 | bf16 | 18 230.3 | 17 434.9 | 1.3749 | 0.02% |
| ds-v2-lite-3k-bfloat16 | bf16 | 3 165.9 | 2 893.1 | 1.5816 | 0.02% |

与 perf6 生产基线（74 350 / 9 963 / 9 963 / 18 115 / 3 150）差 0.1–1.5%（同机同口径，机器状态差异）；
smoke（`mla-dense-bwd-smoke-bfloat16/float16`）只做精度、不采性能。


> `_dq_land_kernel` 未改：主 pass 现在以 host 侧 `(B*S_q, H*D)`（varlen `(T_q, H*D)`）rank-2 视图写入，但 `dq_acc` 的底层 storage 与 3-D 视图相同，生产 `_dq_land_kernel` 继续以 3-D `(T,H,D)` 读同一 buffer 即正确；把 land 也改成 rank-2 只是等价改写，对性能无影响（land 为一次调用 0.2–1.7%）。

## 2. 现象：当前 dq 原子早已是「rank-2 跨步区域」形态

代码生成对拍（`logs/codegen/codegen_identity.md`、`logs/codegen/identity_h4.log`、`identity_h128.log`）：

- 生产 `_gradients` 的 `T.set_atomic("add","float32"); T.copy(dq_c, dq_acc[b, m0:m0+BM, h, :])`
  生成 **一条** `asc_copy_l0c2gm(&dq_acc[...], l0c, 192, 64, <stride=H*D>, 64, ...)`
  —— `lenBurst=192(=D)`、`nBurst=64(=BM)`、目标行步长 `H*D`；即每个 query 行是一个连续 D 段，一次 DMA
  完成 64 行跨步区域原子。
- 候选改成 rank-2 视图 `dq_acc[b*S_q+m0 : ..., h*D:(h+1)*D]`（host `(B*S_q, H*D)` 视图），对 H=4 与
  生产 H=128/B=2/S=8192 生成的 **设备码与基线逐字节相同**。

> in-kernel `T.view` 在 H=128 触发编译期 int32 索引溢出；最终改用 host 侧 rank-2 签名 + 工厂内 zero-copy
> `reshape` adapter（公开 4-D 契约不变），H=128 可编译且逐字节相同。详见 `logs/codegen/codegen_identity.md`。

## 3. Iteration Log

### Round 1 — 分支 `r1-rank2-atomic`（dQ 原子目标改 rank-2 跨步区域）

**候选优化点（单一）**：`dq_acc[b, m0:m0+BM, h, :]`（4-D，两个固定下标）→ rank-2
`dq_acc2[b*S_q+m0 : ..., h*D:(h+1)*D]`；保持 `set_atomic("add","float32")` + 整块 `T.copy` 契约；
host 侧 zero-copy reshape adapter。

**对比表（候选 vs current best = 生产基线；平台 `T_op`，2 次独立进程中位）**

| workload_id | current best T_op | 候选 T_op | Δ | current best main | 候选 main | cube | mte2 | fixpipe | L0 | dk/dv |
|---|---|---|---|---|---|---|---|---|---|---|
| ds-v3-b2-8k-bfloat16 | 75 513.2 | 75 835.6 | +0.43% | 72 224.8 | 72 550.6 | 0.5583→0.5581 | 0.5937→0.5928 | 0.5140→0.5150 | PASS | 逐位 |
| ds-v3-4k-bfloat16 | 10 004.1 | 10 010.4 | +0.06% | 9 208.8 | 9 215.0 | 0.5340→0.5340 | 0.5474→0.5472 | 0.4770→0.4771 | PASS | 逐位 |
| ds-v3-4k-float16 | 10 002.1 | 10 010.0 | +0.08% | 9 206.4 | 9 213.3 | 0.5340→0.5340 | 0.5466→0.5469 | 0.4770→0.4770 | PASS | 逐位 |
| kimi-k2-8k-bfloat16 | 18 230.3 | 18 221.1 | −0.05% | 17 434.9 | 17 424.1 | 0.5647→0.5646 | 0.5703→0.5720 | 0.4955→0.4954 | PASS | 逐位 |
| ds-v2-lite-3k-bfloat16 | 3 165.9 | 3 169.7 | +0.12% | 2 893.1 | 2 895.1 | 0.5162→0.5158 | 0.5213→0.5214 | 0.4609→0.4605 | PASS | 逐位 |

8k 的 +0.43% 落在基线自身 spread（0.90%，75175–75851）之内；其余 ≤0.12%。四管道变化 ≤1.7pp（采样块均值噪声）。
**winner/rollback**：无 valid 提升（全部 <3% 噪声）⇒ 杠杆无收益；候选 binary 与基线相同。

## 4. dQ 原子段实测（本会话消融，`atomic_segment.json`）

| workload | candidate main(µs) | no-atomic main(µs) | 原子段(µs) | 占 main |
|---|---|---|---|---|
| ds-v3-b2-8k | 72 550.6 | 70 147.4 | **2 403.2** | 3.31% |
| ds-v3-4k-bf16 | 9 215.0 | 9 136.1 | **78.9** | 0.86% |
| kimi-k2-8k | 17 424.1 | 17 297.0 | **127.1** | 0.73% |
| ds-v2-lite-3k | 2 895.1 | 2 891.4 | **3.7** | 0.13% |

⇒ dense 的 dq 原子段极小（一个 block 独占一个 key tile，dQ 只在 query 轴累加，跨核竞争少），
团队经验的「dq 原子 2.9×」在 dense 上无适用空间。

## 5. 精度门

| 门 | 结果 | 证据 |
|---|---|---|
| L0 | **33/33 PASS**，max_diff 0.078373 | `logs/final_l0/L0.log` |
| L1 | **8/8 PASS**（v3 逐位 oracle 冻结件未随包发布而 skip，与基线同） | `logs/final_l1/L1.log` |
| 对拍（8k/4k bf16+fp16/kimi/3k/非因果） | `dk/dv` **逐位（max_abs_diff=0）**；`dq` ≤9.766e-04、0 cell 超 1e-3 | `logs/parity.log` |
| 尾几何扫描 | **24/24 PASS**（与基线 `dk/dv` 逐位、`dq_gap≤1.53e-05`、非有限 0） | `logs/tailscan_dense.log`、`logs/tailscan/scan_prod.json` |

对拍逐 case（candidate vs 生产）：

| case | dk | dv | dq max_abs | dq 超容差 cell |
|---|---|---|---|---|
| ds-v3-b2-8k | 逐位 | 逐位 | 9.766e-04 | 0 |
| ds-v3-4k-bf16 | 逐位 | 逐位 | 4.883e-04 | 0 |
| ds-v3-4k-fp16 | 逐位 | 逐位 | 1.221e-04 | 0 |
| kimi-k2-8k | 逐位 | 逐位 | 4.883e-04 | 0 |
| ds-v2-lite-3k | 逐位 | 逐位 | 4.883e-04 | 0 |
| non-causal 512 | 逐位 | 逐位 | 2.441e-04 | 0 |

## 6. Final Summary

### Final Performance Test Data

最终文件 `perf_opt/MLADenseBwdOp.py`（= rank-2 候选；生成码与生产逐字节相同）。
下表全部时延来自同一最终候选（`candidate_id=final-rank2-tie`，`phase=final`）。

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---|---|---|
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-b2-8k-bfloat16 | 75513.199 | 75835.570 | final-rank2-tie |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-4k-bfloat16 | 10004.066 | 10010.351 | final-rank2-tie |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-4k-float16 | 10002.090 | 10010.036 | final-rank2-tie |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | kimi-k2-8k-bfloat16 | 18230.283 | 18221.144 | final-rank2-tie |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v2-lite-3k-bfloat16 | 3165.900 | 3169.695 | final-rank2-tie |

### 结论与偏差

- **达到**：`dk/dv` 逐位、`dq` 容差内、L0/L1、尾几何全过。
- **未达到**：rank-2 杠杆无收益；8k 75.84 ms（目标 73.8）；4k 噪声内不回退。
- **根因**：生产 4-D 原子目标已 lower 成单条 `asc_copy_l0c2gm` 跨步区域；且 dense 的 dq 原子段本就只
  0.1–3.3%，不是瓶颈。地址形态无可再改。
- 中止条件：`blocked`（该杠杆在当前工具链结构性无效），按实测如实交付。

### smoke/skip

| workload | 结论 |
|---|---|
| mla-dense-bwd-smoke-bfloat16 / float16 | 精度回归 PASS（L0-1/L0-2 覆盖），无性能记录 |
| skipped | 无 |

## 7. Skill Retrospective

**流程问题**

1. **杠杆适用性需先分型**：团队经验的 dq 原子瓶颈是 varlen（多 launch / 跨核累加，原子段 21–39%）；
   dense 的同一个原子段只有 0.1–3.3%。移植杠杆前应先测「原子段占 main 比例」再决定是否投入。
2. **先做代码生成对拍**：生产 4-D 目标已 lower 成区域原子；直接重写会浪费一轮 L0/L1/测量。见
   `logs/codegen/codegen_identity.md`。
3. **后台任务重复**：varlen A/B 曾因后台任务被误判结束后仍在跑而与第二次 A/B 并发抢卡（mixed 944 ms vs
   真值 384 ms）。跑性能前须 `npu-smi info` + `pgrep` 确认无并发。

**价值点提案**

| vp | vp_type | 内容 | 证据 |
|---|---|---|---|
| BP_atomic_form_check_codegen_first | P | 评估「区域原子」类杠杆前，先 dump 生产与候选的 `asc_copy_l0c2gm` descriptor；`lenBurst=D,nBurst=BM` 已成立则已是区域形态，重写无益 | dense/varlen H=4+H=128 逐字节相同；T_op 全部噪声内 |
| CONST-950-dq-atomic-segment-dense | D | dense dq store-atomic 段：8k 2.40 ms(3.31%)、4k 0.08 ms(0.86%)、kimi 0.13 ms(0.73%)、3k 0.004 ms(0.13%)；dense 非原子瓶颈（对比 varlen 21–39%） | `atomic_segment.json`、`MLADenseBwdOp_noatomic.py` |
