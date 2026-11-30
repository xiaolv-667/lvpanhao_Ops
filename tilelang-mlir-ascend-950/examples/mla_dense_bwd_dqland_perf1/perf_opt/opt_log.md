# Stage 4 调优日志 -- MLA 反向第三 launch `_dq_land`（MLADenseBwdOp / MLAVarlenBwdOp 共用）

- 任务目录：`examples/mla_dense_bwd_dqland_perf1/`
- 被调优 kernel：`_dq_land_kernel(heads, dim_qk, scale, dtype)`（dense 集成包
  `mla_dense_bwd_kernel/perf_opt/_dq_land_kernel.py`，varlen 集成包同名文件 re-export 同一实现）
- 交付：`perf_opt/MLADenseBwdOp.py`（= 调优后 `_dq_land_kernel` 模块，也是本任务 `MLADenseBwdOp.py` 门禁工件）
  + `perf_opt/_dq_land_kernel.py`（同字节、供集成包 `perf_opt/` 直接落位）
- 测量口径：任务平台 **msopprof 逐 kernel `Task Duration(us)`**（`_dq_land_main_kernel` 单条），
  每个 case ≥3 个独立进程取中位；不使用 NPU event / 端到端耗时。
- 有效带宽口径：`6 B/element x T_q x H x D_qk / Task Duration`（读 4 B + 写 2 B，算法下界）。

## 0. 算子与现状

`dq[t,h,d] = cast_dtype(float32(dq_acc[t,h,d]) * scale)`，无归约、无跨元素依赖，是纯
4 B-read / 2 B-write 流。Stage 3/集成包实现按「1 个 head × 64 行」切 tile（GM run 768 B、
pitch `heads*dim_qk`），`T.Pipelined(num_stages=2)` + 2 版本。

`PipeUtilization`（`ds-v3-4k`，baseline）：`aiv_mte2_ratio = 0.997`（load 管道 100% 忙）、
`aiv_mte3_ratio = 0.90`、`aiv_vec_ratio = 0.15`、`aiv_mte2_active_bw = 16.2 GB/s/core`。
⇒ **纯 DMA-bound，向量计算不是瓶颈**，head-strided GM run 是可疑点。

## 1. Performance Test Data（baseline，round 0）

测量：`msopprof --aic-metrics=Roofline --launch-count=3 --warm-up=5` + 3 个独立进程，
取 `_dq_land_main_kernel` 的 `Task Duration(us)` 中位。原始采集目录见下表。

| kernel_id | workload_id | baseline_us | eff TB/s | spread | raw dir |
|---|---|---:|---:|---:|---|
| `_dq_land_kernel` | ds-v3-4k-bfloat16 | 416.62 | 1.450 | 0.6% | `profiles/round0/baseline/ds-v3-4k-bfloat16__baseline/` |
| `_dq_land_kernel` | ds-v3-4k-float16 | 417.42 | 1.447 | 0.3% | `profiles/round0/baseline/ds-v3-4k-float16__baseline/` |
| `_dq_land_kernel` | ds-v3-b2-8k-bfloat16 | 1636.15 | 1.477 | 0.2% | `profiles/round0/baseline/ds-v3-b2-8k-bfloat16__baseline/` |
| `_dq_land_kernel` | kimi-k2-8k-bfloat16 | 413.62 | 1.460 | 0.4% | `profiles/round0/baseline/kimi-k2-8k-bfloat16__baseline/` |
| `_dq_land_kernel` | ds-v2-lite-3k-bfloat16 | 155.29 | 1.458 | 0.3% | `profiles/round0/baseline/ds-v2-lite-3k-bfloat16__baseline/` |
| `_dq_land_kernel` | ds-v3-8x4k-bfloat16 | 3280.94 | 1.473 | 0.0% | `profiles/round0/baseline/ds-v3-8x4k-bfloat16__baseline/` |
| `_dq_land_kernel` | ds-v3-8x4k-float16 | 3284.19 | 1.471 | 0.2% | `profiles/round0/baseline/ds-v3-8x4k-float16__baseline/` |
| `_dq_land_kernel` | ds-v3-mixed-bfloat16 | 3225.97 | 1.474 | 0.1% | `profiles/round0/baseline/ds-v3-mixed-bfloat16__baseline/` |
| `_dq_land_kernel` | kimi-k2-4x8k-bfloat16 | 1651.57 | 1.463 | 0.0% | `profiles/round0/baseline/kimi-k2-4x8k-bfloat16__baseline/` |

命令（每 case 3 次独立进程，示例）：
`cd examples/TileOPs && python ../mla_dense_bwd_dqland_perf1/perf_opt/collect.py --impl baseline \
 --tq 4096 --heads 128 --dim_qk 192 --dtype bfloat16 --launch-count 3 --warm-up 5 \
 --out ../mla_dense_bwd_dqland_perf1/perf_opt/profiles/round0/baseline/ds-v3-4k-bfloat16__baseline`

smoke（不做性能采集，仅精度）：`mla-dense-bwd-smoke-{bf16,fp16}`、`mla-varlen-bwd-smoke-{bf16,fp16}`；
精度结果见 §5。

## 2. 天花板定标（先测地板，再谈优化）

调优前先把「这个流量在该机型上的可达上限」测出来，避免把硬件地板当成实现缺陷：

| 探针 | 流量 | 实测 | 折算 |
|---|---|---|---|
| `probe_flat.py` width=16384 rows=1 v=2, 56 核 | 604.0 MB（6 B/elem） | **399.7 us** | **1.512 TB/s** |
| 同上，28 核 | 604.0 MB | 405.1 us | 1.49 TB/s |
| `probe_flat.py --read-only`（只读满幅 + 1/256 写） | 402.7 MB（4 B/elem） | 263.5 us | **1.528 TB/s 读** |
| `_delta_main`（同算子族读密集参考）`ds-v3-4k` | 268.4 MB | 187.7 us | 1.43 TB/s |
| Stage 3 `_dq_land`（baseline）`ds-v3-4k` | 604.0 MB | 417.3 us | 1.448 TB/s |

结论：
1. **28 核与 56 核几乎同速**（405 vs 400 us）⇒ 限制在**聚合访存带宽**，不在每核 DMA 或分核数；
2. **纯读上限 1.53 TB/s**（写几乎为零时）⇒ 任何读 4 B 的实现都不可能把 6 B/elem 的有效带宽推过 1.53 TB/s；
   任务书里的 1.9 TB/s 目标在该流量形态下**物理不可达**（不是 tiling 问题）；
3. 任务书引用的对照（"ZerosLike 2.7 TB/s / `_delta` 2.1 TB/s"）在本机型实测不成立：
   同法测得 `_delta_main` = 1.43 TB/s、`ZerosLike` 是写-only 路径（不构成 4B读+2B写 的对照）。

## 3. Iteration Log

### Round 1 -- head 分组（GM run 长度）｜候选 vs current best

固定 base = current best（集成包 `_dq_land_kernel`，即 round 0 的 baseline，
`perf_opt/_dq_land_kernel.py`，md5 `bd1b54b6…`）。
现象：MTE2 100% 忙、每核 16.2 GB/s、vec 15%，load run 仅 768 B。候选点：把 `hp` 个相邻 head
并入同一 tile（GM run = `hp*dim_qk*4`），其余（SIMD 体、2 版本、tile 内静态行循环）不变。

对比环境：`ds-v3-4k-bfloat16`（T_q=4096, H=128, 604 MB）。每个分支 1 个独立进程 ×3 launch，取中位。

| 分支 | 单点改动 | hp | rows | v | UB/tile pair | Task Duration(us) | eff TB/s | vs baseline | L0 |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| base | -- | 1 | 64 | 2 | 147 KB | 417.3 | 1.448 | -- | PASS |
| r1_c1 | hp=8 | 8 | 8 | 2 | 147 KB | 402.8 | 1.500 | -3.5% | PASS |
| r1_c2 | hp=16 | 16 | 4 | 2 | 147 KB | 402.0 | 1.502 | -3.7% | PASS |
| r1_c3 | hp=32 | 32 | 2 | 2 | 147 KB | 403.0 | 1.499 | -3.4% | PASS |
| r1_c4 | hp=64（=heads/2） | 64 | 1 | 2 | 147 KB | 415.7 | 1.453 | -0.4% | PASS |
| r1_c5 | v=3（更深深流水） | 16 | 2 | 3 | 110 KB | 402.0 | 1.502 | -3.7% | PASS |
| r1_c6 | v=3 + hp=8 | 8 | 4 | 3 | 110 KB | 403.0 | 1.499 | -3.4% | PASS |
| r1_c7 **winner** | hp=16 + rows=6（吃满 UB） | 16 | 6 | 2 | 221 KB | **400.5** | **1.508** | **-4.0%** | PASS |
| -- | 参照：平坦连续流地板 | -- | -- | -- | -- | 399.7 | 1.512 | -4.2% | -- |

- `hp ≥ 8`（run ≥ 6 KB）把 1.448 抬到 ~1.50 TB/s；再增大 run 无收益（`hp=64,rows=1` 反而回落，
  因为每 tile 只剩 1 条描述符，流水深度不足）⇒ 瓶颈已从「描述符/run 长度」转回聚合带宽。
- `v=3` 与 `v=2` 无差异（±0.3%，噪声内）：DMA 已 100% 忙，加深流水无用。
- winner `hp=16,rows=6,v=2` 与平坦连续流地板（399.7）只差 0.2% ⇒ **已到访存 roofline**。
- 因 vector 仅 15% 忙、且已到地板，用户清单里的 `vcvt/vmuls` 融合（#3）、去掉 `out` 中转（#2）、
  段长加大（#4）在机理上无收益空间，未单独成支；`v=3`（#6）已实测无收益；
  `T.copy` 的 strided 形态（#5）就是本轮 winner 的改动本身。

**winner 合并**：把 `hp=16/rows=6/v=2` 直接写入同一 `@T.prim_func`（无 Python 侧分派、无新增
factory 参数），即 `perf_opt/MLADenseBwdOp.py`。合并后在本 kernel 的全部 tune workload 上复测
（§4），smoke 仅精度（§5）。`dim_qk % 64 != 0` 的边界几何（96/144）保留原 one-head + 64 列
pad 路径（构建期分支），boundary 10/10 逐位通过。

`config_no_gain` 范围：`v=3`（r1_c5/r1_c6）在 `ds-v3-4k` 上无增益；`hp=64,rows=1` 回退。
`family_no_gain`：无（head 分组族整体有效）。

## 4. 最终逐 workload 复测（`phase=final`）

9 个 tune workload 全部在**同一最终候选** `perf_opt/MLADenseBwdOp.py`
（sha256 `1060c4e5ba31…`，= `perf_opt/_dq_land_kernel.py` 同字节）上，用 3 个独立进程重测，
取中位。原始采集 `perf_opt/profiles/final/r1_winner/<workload>__MLADenseBwdOp/`。

| kernel_id | workload_id | baseline_us | final_us | Δ | eff base → final (TB/s) | L0 |
|---|---|---:|---:|---:|---|---|
| `_dq_land_kernel` | ds-v3-4k-bfloat16 | 416.62 | **400.72** | -3.82% | 1.450 → 1.507 | PASS |
| `_dq_land_kernel` | ds-v3-4k-float16 | 417.42 | **400.65** | -4.02% | 1.447 → 1.508 | PASS |
| `_dq_land_kernel` | ds-v3-b2-8k-bfloat16 | 1636.15 | **1601.53** | -2.12% | 1.477 → 1.509 | PASS |
| `_dq_land_kernel` | kimi-k2-8k-bfloat16 | 413.62 | **401.38** | -2.96% | 1.460 → 1.505 | PASS |
| `_dq_land_kernel` | ds-v2-lite-3k-bfloat16 | 155.29 | **150.16** | -3.30% | 1.458 → 1.508 | PASS |
| `_dq_land_kernel` | ds-v3-8x4k-bfloat16 | 3280.94 | **3210.98** | -2.13% | 1.473 → 1.505 | PASS |
| `_dq_land_kernel` | ds-v3-8x4k-float16 | 3284.19 | **3208.91** | -2.29% | 1.471 → 1.506 | PASS |
| `_dq_land_kernel` | ds-v3-mixed-bfloat16 | 3225.97 | **3149.13** | -2.38% | 1.474 → 1.510 | PASS |
| `_dq_land_kernel` | kimi-k2-4x8k-bfloat16 | 1651.57 | **1601.70** | -3.02% | 1.463 → 1.508 | PASS |

三次重复的 spread 全部 ≤ 0.6%，且 9/9 同向（见 `perf_records.jsonl` 的 `repeats_us`）。
`< 5%` 的差异按 T-2 走 `ab_test.py` 交错 A/B 裁决（见 §4.1）。

### 4.1 交错 A/B 裁决（T-2）

`perf_opt/profiles/ab_r1/`（`ds-v3-4k-bfloat16`，3 对 A/B/A/B 交错，每臂 10 个 launch，
`--kernel-name _dq_land_main`）：

| | A=baseline | B=final | B 相对 |
|---|---:|---:|---:|
| 三次臂内中位 (us) | 415.224 / 415.740 / 416.572 | 400.814 / 400.861 / 400.500 | -- |
| 合并中位 (us) | **415.740** | **400.814** | **-3.59%** |

每对差值 -14.41 / -14.88 / -16.07 us，方向 100% 一致；`sign_test_p=0.25`
（n=3 的精确符号检验地板，按协议以方向一致性为准），`verdict = B_better`。
⇒ 虽然 -3.6% 落在 <5% 平区，交错协议判定为真实提升，不是 run-to-run 双态。

## Final Performance Test Data

`kernel_id | workload_id | baseline_us | final_us | final_candidate_id`（同一最终候选
`r1-c7-hp16r6v2` = `perf_opt/MLADenseBwdOp.py`，sha256 `1060c4e5ba31…`；时延为 msopprof
`Task Duration` 3 独立进程中位）：

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| examples/mla_dense_bwd_dqland_perf1/perf_opt/MLADenseBwdOp.py::_dq_land_kernel | ds-v3-4k-bfloat16 | 416.623 | 400.723 | r1-c7-hp16r6v2 |
| examples/mla_dense_bwd_dqland_perf1/perf_opt/MLADenseBwdOp.py::_dq_land_kernel | ds-v3-4k-float16 | 417.417 | 400.646 | r1-c7-hp16r6v2 |
| examples/mla_dense_bwd_dqland_perf1/perf_opt/MLADenseBwdOp.py::_dq_land_kernel | ds-v3-b2-8k-bfloat16 | 1636.151 | 1601.526 | r1-c7-hp16r6v2 |
| examples/mla_dense_bwd_dqland_perf1/perf_opt/MLADenseBwdOp.py::_dq_land_kernel | kimi-k2-8k-bfloat16 | 413.625 | 401.381 | r1-c7-hp16r6v2 |
| examples/mla_dense_bwd_dqland_perf1/perf_opt/MLADenseBwdOp.py::_dq_land_kernel | ds-v2-lite-3k-bfloat16 | 155.293 | 150.164 | r1-c7-hp16r6v2 |
| examples/mla_dense_bwd_dqland_perf1/perf_opt/MLADenseBwdOp.py::_dq_land_kernel | ds-v3-8x4k-bfloat16 | 3280.938 | 3210.977 | r1-c7-hp16r6v2 |
| examples/mla_dense_bwd_dqland_perf1/perf_opt/MLADenseBwdOp.py::_dq_land_kernel | ds-v3-8x4k-float16 | 3284.188 | 3208.910 | r1-c7-hp16r6v2 |
| examples/mla_dense_bwd_dqland_perf1/perf_opt/MLADenseBwdOp.py::_dq_land_kernel | ds-v3-mixed-bfloat16 | 3225.965 | 3149.131 | r1-c7-hp16r6v2 |
| examples/mla_dense_bwd_dqland_perf1/perf_opt/MLADenseBwdOp.py::_dq_land_kernel | kimi-k2-4x8k-bfloat16 | 1651.566 | 1601.700 | r1-c7-hp16r6v2 |

smoke（无性能记录，仅精度）：`mla-dense-bwd-smoke-{bfloat16,float16}`、
`mla-varlen-bwd-smoke-{bfloat16,float16}` → `precision_pass = true`（§5）。
skipped：无。

## 5. 精度回归

- kernel 自带分层（跑的是**最终文件** `perf_opt/MLADenseBwdOp.py`）：`--level all` →
  L0 **12/12**、L1 **5/5**、L2 **4/4**、boundary **10/10**，全部 `max_diff = 0`、
  `bit_diff = 0`（含 fp16 溢出阈值 65519/65520、±Inf/NaN、D_qk=96/144 pad、T_q 尾块、
  全零、tiny-scale）。
- 算子级（用 patch 把候选装进 op 的 `_dq_land_kernel`，不改 wrapper）：
  `pytest tests/ops/test_mla_dense_bwd.py tests/ops/test_mla_varlen_bwd.py -m "not full"`
  = **12 passed, 10 deselected**（dense 5 + varlen 7 的 L0/smoke 全集），候选工厂被调用 **8** 次
  （证明真的跑的是候选，不是包内实现）。日志 `logs/run/op_tests_c1_patched.log`。
  说明：任务书写的 "dense L0 33/33 / varlen L0 29/29" 是 `_bwd_kernel` 主 pass 自己的 L0
  用例数（本 launch 不涉及，本任务未改）；`_dq_land` 的 L0 层就是上面的 12 例 + 10 例 boundary。
- `dq` 与 golden 逐位一致（`max_abs = 0`），因此 dense/varlen 的 `dq` 容差结论不变；
  `dk/dv` 由 `_bwd_kernel` 产生，与本 launch 无关，完全不受影响（不同 kernel、不同文件）。

## 6. Final Summary

### 6.1 逐 tune workload（同一最终候选）

见 §4 表（baseline / final / Δ / eff / L0）。全部 final 记录来自同一候选
`r1-c7-hp16r6v2`，artifact = `perf_opt/MLADenseBwdOp.py`（sha256 `1060c4e5ba31…`）。

### 6.2 整算子 `T_op` 影响

`_dq_land` 的另外 5 个 launch（`Range`×2、`ZerosLike`、`_delta_main`、`_bwd_main`）在本任务的
集成包里是**同一份 kernel、同一份输入**，本任务未改；因此

```
ΔT_op(case) = Δ_dq_land(case)          （其余 launch 的期望时长不变）
```

`T_op` 取该 op **最近一次 Stage 4 记录**（dense: perf3 final；varlen: perf2 final，均使用与生产
一致的 `_bwd_kernel`/`_delta_kernel`），`Δ_dq_land` 取本任务 §4 的实测差：

| case | land 占比 T_op | Δ_dq_land (us) | **ΔT_op** |
|---|---:|---:|---:|
| ds-v3-4k-bfloat16 | 3.17% | -15.9 | **-0.121%** |
| ds-v3-4k-float16 | 3.18% | -16.8 | **-0.128%** |
| ds-v3-b2-8k-bfloat16 | 1.74% | -34.6 | **-0.037%** |
| kimi-k2-8k-bfloat16 | 1.74% | -12.2 | **-0.051%** |
| ds-v2-lite-3k-bfloat16 | 4.20% | -5.1 | **-0.139%** |
| ds-v3-8x4k-bfloat16 | 1.95% | -70.0 | **-0.042%** |
| ds-v3-8x4k-float16 | 1.95% | -75.3 | **-0.045%** |
| ds-v3-mixed-bfloat16 | 0.57% | -76.8 | **-0.014%** |
| kimi-k2-4x8k-bfloat16 | 1.04% | -49.9 | **-0.031%** |

交叉验证（`perf_opt/top_check.py`，两个臂用**同一个** harness 各测一次 op call）：
dense `ds-v3-4k-bfloat16` 的 `T_op` 两臂为 13597.2 / 13617.7 us、`ds-v3-b2-8k-bfloat16` 为
98955.0 / 99008.9 us——**实测差与解析方向相反**（+20.5 / +53.9 us），量级等于 `_bwd_main` 的
run-to-run 抖动（两 case 的 bwd 各偏 +54 us），远大于 land 的 -21 / -36 us。⇒ `T_op` 级差分
在该 launch 占比下**不可测**，只报解析值。原始数据 `perf_opt/profiles/top/*.json`。

（注：该 harness 的 fallback bwd 是 Stage-3 包，故其 `T_op` 绝对值与生产 perf_opt 不同；
两臂一致，只用于"差分不可测"这一判断。）

⇒ 任务书的整算子目标（8k ≤ -0.5%、4k ≤ -1.0%、3k ≤ -1.3%）**不可能由本 launch 达成**：
`_dq_land` 只占 `T_op` 的 0.57%~4.20%，即使把它压到 0 也只有 -0.57%~-4.20%，
而它的物理地板（§2）只允许 -2.1%~-4.0% 的 kernel 级改善。该结论与 kernel 级目标
（-25~35%）同样受**聚合访存带宽 1.51 TB/s** 约束，不是 tiling 可解问题。

### 6.3 中止原因

`saturation`（等价成功收敛）：唯一有效单点改动（head 分组）已合并且与实测地板相差 0.2%，
预算内无可继续的结构性候选 ⇒ 以实测最优结果收束。剩余候选方向（VCVT 融合、去 `out` 中转、
加深流水、加大段长）经 profile 归因（vec 仅 7~15% 忙、DMA 已 100% 忙、28/56 核同速）
在本机型上无收益空间，不构成"未尝试"。

`[DESIGN_LIMIT]`：**不产出**。判定依据（`perf-feedback.md` §1 两条须同时满足）：
（1）天花板确实在算法/设计层——`DESIGN.md` §1.6.0 R1-e 已论证唯一能减半流量的融合路径
需要设备级 barrier（平台未认证），本任务实测确认了该结论；（2）但**没有 >2x 的结构性加速
估计**，且实测（1.51 TB/s）**优于** DESIGN.md 的设计期估算（1.03-1.26 TB/s / 479-586 us @4k），
二者不矛盾 ⇒ 属"设计已被实测证实、任务目标定得高于硬件物理上限"，不触发逆向反馈。

## 7. Skill Retrospective

### 7.1 流程问题

1. **单 kernel 调优缺少现成 driver**：`tilelang-op-optimize` 的 profile-collection 假定
   "用 benchmark workload 参数直接运行 Stage 3 kernel"，但对多 launch 算子（本 op 一次调用
   6 个 launch，`_dq_land` 只占 1.5~4%）必须能单独拉起目标 kernel。本任务为此写了
   `dq_land_case.py` + `collect.py`（msopprof 单 kernel 口径），建议在 reference 里给一个
   "单 kernel driver + msopprof" 骨架。
2. **T_op 级差分在 multi-launch 小 kernel 上不可测**：本任务实测 `_bwd_main` 的 run-to-run
   抖动（±54 us）比 `_dq_land` 的增益（-16~-70 us）大，`T_op` 直接相减会给出反向结论。
   建议 Phase 2 明确"T_op 影响按未改 launch 不变解析计算"的规则（本轮已按此处理）。
3. **exploratory 阶段应先用探针定地板**：本轮先测平坦连续流/纯读/28核三个探针（§2），
   才没有把 1.45→1.51 TB/s 的 4% 误当成"还没调好"。建议 profile-collection 增加
   "先测同流量形态的可达上限"一步，避免给不可达目标反复换 tiling。

### 7.2 value point proposals

| id | vp_type | 断言 | 证据 | repro | toolchain_stamp |
|---|---|---|---|---|---|
| VP-dqland-1 | **D** | Ascend950PR_9579 上 4B读+2B写 纯逐元素流的聚合上限 = **1.51 TB/s**（平坦连续、56 核）；纯读上限 **1.53 TB/s**；28 核与 56 核同速 ⇒ 聚合受限而非每核受限 | 本任务 `perf_opt/probe_flat.py`（w16384/r1/v2：399.7 us@604 MB；`--read-only`：263.5 us@402.7 MB；`--cores 28`：405.1 us） | `perf_opt/probe_flat.py` + `perf_opt/collect_cmd.py` | `7a52f2f1…`（0.1.15 / CANN9.2.1） |
| VP-dqland-2 | **D** | 同族读密集参考 `_delta_main`（`ds-v3-4k`，268 MB）实测 **1.43 TB/s**，**不是**任务书引用的 2.1 TB/s；"ZerosLike 2.7 TB/s" 是写-only 路径，不能当作 4B读+2B写 的对照 | `perf_opt/delta_case.py`（187.7 us / 268.4 MB） | `perf_opt/delta_case.py` | 同上 |
| VP-dqland-3 | **P** | head-strided 逐元素 kernel 把相邻 `hp=16` 个 head 并进一个 tile（GM run 768 B→12 KB）可把有效带宽 1.448→1.508 TB/s（-4.0%）；`hp=heads,rows=1`（run 48 KB 但每 tile 仅 1 条描述符）反而回退到 1.453；`versions=3` 无收益 | `ds-v3-4k` 分支表（§3）；AB 交错 -3.59% | `perf_opt/make_candidate.py` | 同上 |
| VP-dqland-4 | **P/R** | op 级回归"不改 wrapper"注入候选的正确姿势：patch **kernel wrapper 模块**（`tileops.kernels.attention.mla_dense_bwd.mla_dense_bwd`）的 `_dq_land_kernel` 属性，而不是 kernel 实现模块或 op 模块——`mla_dense_bwd/__init__.py` 会在任何晚到的 patch 之前 import wrapper；用计数 wrapper 证明确实跑的是候选（本任务 8 次） | `perf_opt/run_op_tests.py`（12 passed / 0 failed，calls=8） | `perf_opt/run_op_tests.py` | 同上 |
| VP-dqland-5 | **C** | 案例索引：`examples/mla_dense_bwd_dqland_perf1/` —— "带宽地板上的小 kernel 调优"（先定标地板 → 单点结构改动 → AB 裁决 → 如实报告目标不可达） | 本 `opt_log.md` | 本目录 | 同上 |

> 说明：`perf_feedback.md` 未产出（见 §6.3）；以上 D/P 类条目建议由终态 evolver 合入
> `knowledge/constants.md`（VP-dqland-1/2）与 `knowledge/patterns-950pr-verified-forms.md`（VP-dqland-3）。
