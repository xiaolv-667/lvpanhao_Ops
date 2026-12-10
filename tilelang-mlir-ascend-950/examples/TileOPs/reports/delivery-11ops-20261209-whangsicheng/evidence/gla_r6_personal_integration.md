# GLA r6 — 个人主工程集成记录

> 任务：将 `examples/gla_fwd_opt_r6` 的 r6 bundle 接入个人主工程
> `examples/TileOPs`。记录时间 2026-12-09。
> 分支 `ascend950-agent-adaptation`，HEAD `14f2b15b0e8db6b2074fbef1831e98cb5b466173`。

## 1. 接线与哈希

| 项 | 路径 / SHA-256 |
|---|---|
| 独立副本 r6 bundle | `examples/gla_fwd_opt_r6/perf_opt/GLAFwdOp.py` = `b7884f33710aaa014596e9d0533161bb725334c92fa36bdb71308059925812bd` |
| 个人主工程 bundle | `examples/TileOPs/tileops/kernels/linear_attention/gla_fwd/gla_fwd_kernel/perf_opt/r6_bundle.py` = `b7884f33…`（同一文件） |
| 五个 thin re-export | `_gla_fwd_h0_scan_kernel.py` `472d0755…`、`_gla_fwd_h_summary_kernel.py` `e7dbe046…`、`_gla_fwd_partitioned_replay_kernel.py` `0bf98ba3…`、`gla_fwd_a_kernel.py` `af1e4d7c…`、`gla_precompute_g_kernel.py` `e23ecf87…` |
| wrapper 切换前（baseline） | `gla_fwd.py` = `7e5cf06cdb0c00625d9519fc9b485adb66b369084fa1fd1f7b1dce2baaf785db` |
| wrapper 切换后（r6） | `gla_fwd.py` = `fa52d3b5f9ac24f912a419f3b814e8adbb04f5b5b26c4a394923aa31ed54a67c` |
| 回退备份 | `gla_fwd.py.bak-baseline-7e5cf06c` = `7e5cf06c…` |

新进程从 `examples/TileOPs` 实测：wrapper 的五个符号全部解析到**同一个**
个人主工程 `.../gla_fwd_kernel/perf_opt/r6_bundle.py`（`b7884f33…`），
`distinct factory modules = 1`，没有 `TileOPs_gla` 串入。

`gla_fwd_a_kernel` 绑定的是 `k2_gla_fwd_a_kernel_pipeline`（bf16 `K=V=64` 为
alloc-only，融合 `replay` 填 `a`），不是 always-computing 的
`k2_gla_fwd_a_kernel`。这是 r6 的关键接线点。

## 2. 可复跑环境

| 位置 | cwd | Python | 导入 |
|---|---|---|---|
| 框架启动 | 个人仓库根 | venv 3.12.15 | 仓库根会命中本地未构建 `tilelang/`，不要在此跑 kernel |
| 独立调优 | 任务目录 | 同上 | `tilelang` 来自 venv；`tileops` 需 `PYTHONPATH=examples/TileOPs` |
| 主工程验收 | `examples/TileOPs` | 同上 | `tilelang` venv `0.1.15`；`tileops` 解析到 `examples/TileOPs/tileops/__init__.py` |

工具链：共享 gcc 12.3.0、CANN 编译 SDK 9.2.0、runtime/OPP 9.1.0。
设备：卡 1，Health OK 且开始时无进程；所有命令显式
`TILEOPS_ALIGN_DEVICES=1` 且 source 后 `ASCEND_RT_VISIBLE_DEVICES=1`
（避免 `activate-align.sh` 在 source 时固化默认卡）。

## 3. 正确性

| 项 | 命令 | 结果 | 日志 |
|---|---|---|---|
| 基线（切换前） | `pytest tests/ops/test_gla.py -q` | **13 passed**，402.25s | `perf_opt/logs/personal_baseline_pytest.log` |
| r6（切换后） | 同上 | **13 passed**，392.17s | `perf_opt/logs/personal_r6_pytest.log` |
| 官方 16k benchmark | `pytest benchmarks/ops/bench_gla.py -q -k 16k` | **2 passed**, 7 deselected, 22.63s | `perf_opt/logs/personal_bench_gla_16k.log` |

测试实际加载的 kernel：`.../gla_fwd_kernel/perf_opt/r6_bundle.py`（`b7884f33…`），
五个入口同源；不是只看 wrapper 注释。

## 4. 同窗口 A/B（主工程 Op 入口，卡 1，3 rounds）

原始证据：`perf_opt/profiles/personal_r6_ab.json`；日志：`perf_opt/logs/personal_r6_ab.log`。
A = 当前主工程生效版本（r6，包路径），B = `baseline_r5_artifact.py`
（`2aa2c99f…`），由 `bench_union.py` 在同一进程内交错重绑五符号；主指标为
`torch_npu.profiler` 的 kernel `Start/Duration` 设备忙碌并集（task 的 union 口径），
`events` 为 host 侧交叉检查。

| workload | launches r5→r6 | r5 µs | r6 µs | union Δ | host events Δ |
|---|---:|---:|---:|---:|---:|
| prefill-2k-bf16 | 5→4 | 97.00 | 76.75 | **+20.88%** | +33.73%* |
| prefill-4k-bf16 | 5→4 | 173.50 | 148.50 | **+14.41%** | +22.22%* |
| prefill-8k-bf16 | 5→4 | 293.00 | 250.00 | **+14.68%** | +14.84% |
| prefill-16k-bf16 | 5→4 | 536.00 | 457.75 | **+14.60%** | +14.47% |
| prefill-8k-scaled-bf16 | 5→4 | 295.75 | 249.00 | **+15.81%** | +13.81% |
| prefill-4k-wide-128-bf16 | 5→5 | 632.25 | 620.00 | +1.94% | +0.05% |
| prefill-2k-fp16 | 5→5 | 111.75 | 111.25 | +0.45% | −0.09% |
| prefill-16k-fp16 | 5→5 | 620.00 | 615.00 | +0.81% | −0.39% |
| **Σ (8 tune)** | — | **2759.25** | **2528.25** | **+8.37%** | — |
| smoke (bf16) | 5→4 | 75.50 | 59.75 | +20.86% | +13.25% |
| **Σ (9 例，含 smoke)** | — | **2834.75** | **2588.00** | **+8.70%** | — |

口径说明：**8 tune Σ** 是任务书口径，`2759.25 → 2528.25 µs = +8.37%`。
此前汇总误把 smoke 行计入 8 tune，得到 `2834.75 → 2588.00 µs = +8.70%`，
这是 **9 例（8 tune + smoke）** 口径；两种算法下 r6 都超过 2.35 ms
（2.528 / 2.588 ms），保留 r5 的决定不受影响。

\* 这几个 events 样本被窗口内的极端离群值污染（2k 3665 µs、4k 2439 µs，
kernel union 只有 97/173 µs），只作 sanity，不作性能结论。16k 及 8k 的
events 与 union 同向，可信。

## 5. 采纳判定（必须与 r6 任务书对齐）

r6 任务书的整轮验收线：

| 目标 | 要求 | r6 任务自报 | 个人 A/B |
|---|---|---|---|
| 8 workload Σ vs r5 | ≥1.17×（Σ ≤2.35 ms） | **1.077×（2 550 µs）— 未达** | **1.091×（2 528 µs，8 tune）/ 1.095×（2 588 µs，9 例含 smoke）— 未达** |
| time-weighted MFU | ≥1.66% | 1.539% — 未达 | 未重算（沿用 r6 记录） |
| time-weighted MBU | ≥10.1% | 9.33% — 未达 | 未重算 |
| O2b `a`+`replay` | ≥1.3× | 1.342–1.562× — **达到** | 本轮只测整体 bf16 总时延（14–21%），**无法独立复核 a+replay 子指标**；1.342–1.562× 来自 r6 历史子阶段测量 |

> 口径注：`personal_r6_ab.json` 的 `kind` 字段把 smoke 与 8 个 tune 分开。
> 8 tune Σ = 2 759.25 → 2 528.25 µs（+8.37%）；9 例（含 smoke）Σ =
> 2 834.75 → 2 588.00 µs（+8.70%）。此前把 smoke 计入 8 tune 得到 8.70%，
> 现按任务书口径更正为 8.37%。两种口径都 >2.35 ms，r5 保留决定不变。
> O2b 的 1.342–1.562× 是 r6 **历史子阶段**测量；本轮融合后只有 4 个 launch，
> `per_kernel` 的位置标签不可靠，无法从本轮 bf16 总时延独立反推该子指标。

**结论：r6 是真实改进，但未达到任务书的整轮采纳线，因此不采纳、主工程保留 r5。**
r6 的融合在 bf16 64 宽路径上是严格改进（5 个 workload 14–21%，4 launches，无回退），
但 fp16 与 K=V=128 两条未融合路径（个人 A/B 约 1 364 µs，占个人 8 例 Σ 的
约 49%；r6 历史记录约 1 354/2 550 = 53%）基本不变，因此
整轮 1.17× / MFU 1.66% / MBU 10.1% 目标未达。r6 任务自己的 opt_log 也明确写
“not met”，只在 O2b 方向 1.3× 的子验收上采纳了融合；按本轮任务“性能符合采纳条件
才切正式 wrapper”的规则，个人主工程**不保留 r6 接线**。

已执行的收尾：

1. 用 `gla_fwd.py.bak-baseline-7e5cf06c` 覆盖 `gla_fwd.py`，生效哈希回到
   `7e5cf06cdb0c00625d9519fc9b485adb66b369084fa1fd1f7b1dce2baaf785db`。
2. 新进程核对五个符号全部指回主工程 baseline 模块
   （`.../gla_fwd_kernel/*.py`，不是 `perf_opt/r6_bundle.py`）。
3. 回退后复跑受影响用例：`pytest tests/ops/test_gla.py -q` →
   **13 passed**（339.86s），日志
   `perf_opt/logs/personal_baseline_after_rollback_pytest.log`。
4. r6 bundle + 五个 thin re-export 仍保留在
   `examples/TileOPs/.../gla_fwd_kernel/perf_opt/`，但当前不被 wrapper 导入；
   若项目决定接受 O2b 的部分改进，切换只需改回 import 块并复跑本记录中的回归/A-B。

阻塞归类：**性能（未达整轮 1.17× / MFU / MBU 线）**；接口与精度均已验证通过，
运行环境正常（卡 1，Health OK）。

## 6. 框架执行记录

- 执行方式：直接按 Stage 4 集成流程执行（未另起 conductor 子进程），r6 任务本身已是
  `phase=DONE`，本次只做主工程接线、A/B 复核和回退验证。
- 未修改 r6 任务的 state/perf_records/opt_log；只新增主工程 `perf_opt/` 文件、
  wrapper 切换/回退、个人测试日志/A-B 原始证据和本记录。
- 设备：卡 1（Health OK，无进程）串行执行，未使用被占用或 Alarm 卡。
- 最终主工程生效版本：**r5**（wrapper `7e5cf06c…`，baseline kernel 五模块）。
