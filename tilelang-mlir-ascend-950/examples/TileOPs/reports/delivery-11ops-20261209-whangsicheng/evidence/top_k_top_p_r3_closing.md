# TopKTopPMaskFwdOp r3 — 收尾与独立复核记录

> 任务目录：`examples/top_k_top_p_mask_opt_r3`
> 主工程：`examples/TileOPs`
> 记录时间：2026-12-08（本地）
> 状态：`phase=DONE`（沿用已有状态；本轮独立复核未产生新候选、未改变接入结果）

## 1. 变更与生效版本

| 项 | 路径 | SHA-256 |
|---|---|---|
| 主工程实际导入的 drop-in | `examples/TileOPs/tileops/kernels/sampling/top_k_top_p_mask/top_k_top_p_mask_kernel/perf_opt/_top_k_top_p_mask_kernel.py` | `f143d14991924526bc593edf40319fcd80340dad49678f573fed7bfc58d54df2` |
| r3 最终候选 | `examples/top_k_top_p_mask_opt_r3/perf_opt/TopKTopPMaskFwdOp_round3_maskvalue.py` | `f143d149…`（同上） |
| r3 任务最终工件 | `examples/top_k_top_p_mask_opt_r3/perf_opt/TopKTopPMaskFwdOp.py` | `f143d149…`（同上） |
| r2 最终产物 | `examples/top_k_top_p_mask_opt_r2/perf_opt/TopKTopPMaskFwdOp.py` | `4be77e721324b068c76cb83369a12006fbf2f324c7875100e97e381d9feac268` |
| r2 回退备份 | `.../perf_opt/_top_k_top_p_mask_kernel.py.bak-r2-4be77e` | `4be77e72…`（与 r2 一致，可直接回退） |

实际导入路径：wrapper
`examples/TileOPs/tileops/kernels/sampling/top_k_top_p_mask/top_k_top_p_mask.py`
第 107 行导入
`.top_k_top_p_mask_kernel.perf_opt._top_k_top_p_mask_kernel`。
在 `examples/TileOPs` 下实测该 factory 的模块文件即上面的 drop-in，SHA-256 为
`f143d149…`。

## 2. 可复跑环境

| 位置 | cwd | PYTHONPATH | Python | 解析结果 |
|---|---|---|---|---|
| 框架启动 | 个人仓库根目录 | 未设置 | `env/tileops-l1-align/bin/python` 3.12.15 | **本地 `tilelang/` 源码树优先，缺 `build/`/TVM，导入失败** |
| 独立调优/测量 | 任务目录 | 未设置 | 同上 | `tilelang 0.1.15` 来自 venv；需 `PYTHONPATH=examples/TileOPs` 才能导入 `tileops` |
| 主工程验收 | `examples/TileOPs` | `$PWD` | 同上 | `tilelang` 来自 venv；`tileops` 解析到 `examples/TileOPs/tileops/__init__.py` |

运行说明：**不要在仓库根目录直接跑 kernel 测试**，会命中未构建的本地 `tilelang/`；
任务目录/主工程目录才会解析到 venv 的 TileLang。共享工具链：
`gcc 12.3.0`（`team/lixing/.tools/gcc-12.3`）、CANN 编译 SDK `9.2.0`
（`team/lixing/.tools/cann-9.2.0`）、runtime/OPP `9.1.0`；这些是经验证的共享依赖，
不是任务路径。旧批量脚本（`run_opt_align.sh`、`run_opt_v2.sh` 等）仍写死
`team/lixing`，本轮未使用，仅登记风险。

设备：复核窗口使用**物理卡 3**（Health OK、无进程），4096³ fp16 哨兵
before/after `event_tflops = 368.35 / 368.51`（bar 350）。此前 r3 决策窗口用卡 0
（Health OK，但有其他容器常驻进程，util 0%），已在原记录中注明非独占。

## 3. 正确性

| 项 | 命令 | 结果 | 日志 |
|---|---|---|---|
| 候选完整精度 | `bash perf_opt/run_level.sh perf_opt/TopKTopPMaskFwdOp_round3_maskvalue.py all r3_maskvalue_all_personal` | L0 61/61、L1 11/11、L2 5/5、boundary 15/15 = **92/92** | `perf_opt/logs/precision/r3_maskvalue_all_personal_all.log` |
| 主工程单算子 pytest（成功） | `cd examples/TileOPs; PYTHONPATH=$PWD TILEOPS_ALIGN_DEVICES=1 python -m pytest tests/ops/test_top_k_top_p_mask.py -q -s` | **31 passed**（10.96s） | `perf_opt/logs/acceptance/r3_accept_pytest_card1_pass.log` |
| 主工程 pytest（失败归档） | 卡 0 / 卡 1 两次 | 均为 `gen_inputs` 阶段 vector core timeout（未进入被测 kernel） | `..._card0_fail.log`、`..._card1_fail.log` |

测试实际加载的 kernel：`examples/TileOPs/tileops/.../perf_opt/_top_k_top_p_mask_kernel.py`，
SHA-256 `f143d149…`（由上面的 import 实测确认，而不是只看 wrapper 注释）。

## 4. 性能

### 4.1 决策窗口（kernel 口径，原记录）

- 原始证据：`perf_opt/profiles/burst/w3_personal_1fe4f64d/summary.json`
- 日志：`perf_opt/logs/w3_personal/burst.log`
- 协议：1 GiB flush → 5 warmup → 100 次连续调用 → 设备事件；5 repeats，A/B 顺序交换；中位数
- 覆盖：8 tune + 3 smoke
- 逐项：`perf_records.jsonl` 的 8 baseline + 8 candidate + 8 final；final 全部
  `r3_maskvalue`、SHA `f143d149…`，与 summary 的 B 腿中位数逐条一致。
- Σt（8 tune）：**541.588 → 523.890 µs，+3.268%**。

### 4.2 独立复核窗口（Op 入口，本轮新增）

- 脚本：`perf_opt/op_ab_review.py`（从 `TopKTopPMaskFwdOp` 正常 Op 入口构造两腿，
  通过替换 kernel 模块符号绑定 r2/r3；每腿缓存自己的 kernel）
- 原始：`perf_opt/profiles/op_ab_review/op_review_card3/summary.json`
- 日志：`perf_opt/logs/op_review_card3.log`
- 覆盖：8 tune + 3 smoke；5 repeats × 100 calls；A/B 顺序交换；窗口有效性
  `max/median < 1.05` 全部通过
- 哈希：r2 腿 `4be77e72…`、r3 腿 `f143d149…`、活动 drop-in `f143d149…`

| workload | w3 A | w3 B | w3 Δ | review A | review B | review Δ | Δgain |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama-8b-b64-bf16 | 80.489 | 77.353 | +3.896% | 67.379 | 64.098 | +4.869% | +0.973 |
| llama-8b-b256-f16 | 94.465 | 91.150 | +3.510% | 94.470 | 91.269 | +3.389% | −0.121 |
| llama-8b-b256-bf16 | 80.978 | 77.620 | +4.146% | 80.896 | 77.677 | +3.979% | −0.167 |
| qwen3-235b-b128-bf16 | 94.101 | 90.167 | +4.181% | 94.160 | 90.313 | +4.085% | −0.096 |
| deepseek-v3-b100-bf16 | 80.626 | 77.301 | +4.124% | 80.632 | 77.333 | +4.092% | −0.032 |
| gpt2-b17-mixed-f16 | 60.247 | 60.151 | +0.159% | 60.270 | 59.860 | +0.680% | +0.521 |
| llama-8b-b1-f32 | 32.670 | 32.627 | +0.133% | 32.620 | 32.723 | **−0.317%** | −0.450 |
| llama-8b-b1-bf16 | 18.012 | 17.521 | +2.724% | 18.157 | 17.584 | +3.154% | +0.430 |
| **Σ (8 tune)** | **541.588** | **523.890** | **+3.268%** | **528.584** | **510.858** | **+3.353%** | **+0.085** |

- Smoke（kernel 口径）：f16 −0.094%、bf16 +0.227%、f32 +0.075%。
- 完整 Op 口径（含 aclnn/簿记开销）：Σt **1268.326 → 1259.331 µs，+0.709%**；
  端到端收益被固定簿记开销稀释，单独报告，不作为 3% 采纳线的分母。
- 单例退化：review 的 `llama-8b-b1-f32` 为 **−0.317%**，在 `≤1.5%` 约定内。
- 窗口间波动：Σt 差 0.085pp；逐项最大差 `b64` +0.973pp；`b1-f32` 符号摆动
  (+0.133 → −0.317) 属于小 kernel 噪声，但仍在上限内。

### 4.3 阈值来源

`3% 采纳线 / 6% 目标 / 单例 ≤1.5% 回退` 出自 r3 任务的
`user_requirement`（`.stage_state.json`，任务初始化
`20261208T074456Z`，对应 `~/env/runs/req_topk_topp_r3.txt` 15:44 本地）。
该文件早于测量窗口（w3 为 21:08 本地，review 为 22:xx 本地），**阈值是实测前确定的**。
它是本轮 Stage-4 采纳线，不等同于项目最终验收线；若项目另有验收口径，需另行确认。

## 5. 最终决定

- **保持 r3 接入**。两个独立窗口均达到 3% 采纳线（+3.268% / +3.353%），
  单例最大回退 −0.317% < 1.5%，主工程 31 passed。
- **未达到 6% 优化目标**（+3.35%）。
- 回退方案（如需）：把
  `.../_top_k_top_p_mask_kernel.py.bak-r2-4be77e`
  复制回 drop-in，生效哈希应回到 `4be77e72…`，再跑
  `pytest tests/ops/test_top_k_top_p_mask.py -q` 验证。
- 本轮没有修改 drop-in、perf_records、opt_log 或 state（沿用 DONE）。

## 6. 框架执行记录

- 执行方式：直接按 optimize 场景 Stage 4 执行，并用 `statectl` 做门禁/状态推进；
  未另起 conductor 子进程。
- `statectl verify`：`ok: true`，无 drift / schema failure。
- `statectl gate 4`：`pass: true`，0 failures / 0 warnings。
- `statectl complete 4`：`phase=DONE`，`final_artifact=examples/top_k_top_p_mask_opt_r3/perf_opt/TopKTopPMaskFwdOp.py`。
