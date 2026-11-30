# SharedExpertMLPFwdOp — Stage 4 分区域优化（M-region dispatch）

- 算子：`SharedExpertMLPFwdOp`（`shared_expert_mlp`，family `moe`），语义/契约不变：
  `output = down(silu(hidden @ gate.T) * (hidden @ up.T))`，bf16/fp16 输入、fp32 Cube 累加、
  输出与输入同 dtype、单次舍入（DESIGN.md §0.1）
- 平台：`ascend-950pr-9579`（28 Cube / 56 Vector），CANN 9.2.1（runtime）/ TileLang ascend 0.1.15，单卡串行
- task_dir：`examples/shared_expert_mlp_perf3`；只读基线 = `examples/shared_expert_mlp_perf2/perf_opt/SharedExpertMLPFwdOp.py`
  （Round 2 最优，`256×256×128 / ns3`、split_k=1、SFU gated epilogue，sha256 `21566869dbd9…`）
- 产物：`perf_opt/SharedExpertMLPFwdOp.py`（本轮最优）、本文件、`perf_opt/perf_records.jsonl`、
  `perf_opt/workload_inventory.json`、`perf_opt/profiles/`、`perf_opt/logs/`
- 测量口径：平台 `msopprof` **Task Duration(us)**，**T_op = 一次算子调用内全部 launch 求和**；
  一次采集只 profile 一次调用（0 warm-up + 1 launch），`--repeats 3` 三次独立进程取逐位置中位数
  （`harness/capture.py`，`msprof_raw_path` 为原始证据）。**wall-clock 只用于分支排序**
  （见 §7.1 的测量陷阱：wall clock 对小 kernel 不可信，本文件所有结论数字均来自 msopprof）。
- 执行上下文：`statectl platform --task-dir …` 的 `execution.mode=device`，
  工作目录 = task_dir，解释器用 env 脚本指定的工具链 venv `$TILEOPS_950PR_VENV/bin/python`
  （`env-950pr.sh` 里 PATH 上的 `/usr/local/python3.12.16/bin/python3` 缺 tqdm/tilelang，
  无法 import tilelang，故按 env 脚本给出的 venv 执行；见 §7.1-1）。

**本轮目标**：把中 shape（`4096x7168x2048`）拉近大 shape（`512x7168x18432`，MFU 91.32%）的效率，
小 shape 不回退、`32x5120x1536` 争取 ≤34 µs。

**结论摘要**

| 区域 | case | baseline T_op | final T_op | 变化 | 指标 |
|---|---|---:|---:|---:|---|
| 大（prefill） | 512x7168x18432 | 1176.598 | 1176.165 | −0.04%（同内核） | MFU 91.27% → 91.30% |
| 中大（prefill） | 4096x7168x2048 | 1120.356 | 1123.487 | +0.28%（噪声；参数无解，§4.1） | MFU 85.20% → 84.96% |
| 小（decode） | 32x5120x1536 | 40.204 | **36.698** | **−8.72%** | MBU 74.84% → **81.99%** |
| 小（decode） | 32x7168x2048 bf16 | 64.344 | 65.189 | +1.31%（同内核，噪声） | MBU 86.99% → 85.86% |
| 小（decode） | 32x7168x2048 fp16 | 64.853 | 65.110 | +0.40%（同内核，噪声） | MBU 86.31% → 85.97% |
| 极小（tiny） | 1x7168x18432 | 534.680 | 534.256 | −0.08%（同内核） | MBU 93.25% → 93.32% |

---

## 1. Workload inventory

沿用 benchmark 展开（`benchmarks/ops/bench_fused_moe.py::test_shared_expert_mlp_bench`，
manifest `moe.yaml` 的 6 个 workload row × dtype；无 smoke 标记 → 全部 `kind=tune`），
详见 `workload_inventory.json`。没有新增/裁剪案例。6 个 case 按 M 分三个区域：

| 区域 | M | case | 瓶颈（实测判据 §3） |
|---|---|---|---|
| prefill | ≥128 | kimi-k2-t512、ds-v3-t4096 | Cube 与 L1 填充同时接近上限（AI = 128 FLOP/B = 机器平衡点） |
| decode | 5–64 | ds-v3-t32 bf16/fp16、glm45-t32 | 权重流一遍，块数 < 28 核 → 流式带宽受限 |
| tiny | ≤4 | kimi-k2-t1 | 权重流一遍，已达 HBM 上限（1.48 TB/s） |

---

## 2. Performance Test Data（baseline = perf2 Round 2 最优，round 0，`phase=baseline`）

同一文件（sha256 `21566869dbd9…`）在本任务重测（`profiles/round0-baseline/`、
`logs/round0_baseline.log`）。

| workload | launch 明细（Task Duration us） | T_op (µs) | 3 次进程 |
|---|---|---:|---|
| kimi-k2-t512 | gate_up_fused 807.937 + gemm_nt(down) 368.661 | **1176.598** | 1177.1 / 1175.5 / 1177.6 |
| ds-v3-t4096 | gate_up_fused 744.674 + gemm_nt(down) 375.682 | **1120.356** | 1118.0 / 1120.5 / 1127.7 |
| kimi-k2-t1 | gemm_nt(gate/up) 354.889 + silu_mul 3.978 + gemm_nt(down) 175.813 | **534.680** | 535.8 / 534.8 / 533.5 |
| ds-v3-t32-bf16 | gate_up_fused 43.814 + gemm_nt(down) 20.530 | **64.344** | 64.3 / 64.6 / 64.0 |
| ds-v3-t32-fp16 | gate_up_fused 43.848 + gemm_nt(down) 21.005 | **64.853** | 65.3 / 65.4 / 64.1 |
| glm45-t32 | gate_up_fused 26.973 + gemm_nt(down) 13.231 | **40.204** | 40.5 / 39.7 / 40.2 |

管道利用率（同一采集的 `PipeUtilization` 均值）：

| workload | gate/up cube / mte2 / mte2bw | down cube / mte2 / mte2bw |
|---|---|---|
| kimi-k2-t512 | 0.970 / 0.942 / 101 GB/s | 0.975 / 0.933 / 104 GB/s |
| ds-v3-t4096 | 0.957 / 0.879 / 107 GB/s | 0.875 / 0.679 / 128 GB/s |
| kimi-k2-t1 | 0.070 / 0.990 / 56 GB/s | 0.066 / 0.995 / 52 GB/s |
| ds-v3-t32-bf16 | 0.210 / 0.971 / 96 GB/s | 0.128 / 0.946 / 60 GB/s |
| glm45-t32 | 0.244 / 0.933 / 116 GB/s | 0.160 / 0.912 / 78 GB/s |

> 跨会话偏差：本任务 baseline 的 t4096 = 1120.4 µs，perf2 的 final（`profiles/final`）= 1109.4 µs，
> 生产报告 = 1107.2 µs。同一文件在本会话慢 1.0–1.2%（其余 5 例 ≤0.5%）。本文件所有「相对提升」
> 都用**本任务同会话**的 baseline 计算，并同时给出 perf2/生产数值，避免把会话漂移记成收益。

### 2.1 设计估算 vs 实测（D-2 回填）

DESIGN.md `_gemm_basic_kernel` §1.6.0 的「设计期估算」行给出 prefill AI = **1593 FLOP/B**
（用 ideal 流量 151.0 MB）→ 判定 prefill 为**算力受限**；估算下界当时标「待核验（缺 HBM/Cube 实测常数）」。

实测（本任务）：

| 项 | 设计估算 | 实测 | 偏差 |
|---|---|---|---|
| ds-v3-t4096 gate/up 的 L1 填充流量 | ideal 151.0 MB（A+B+C 各一遍） | **1.88 GB**（块级放大 `mt·nk + nt·mk`，即 DESIGN §1.6.0 R3 表里注明的 1.9 GB） | **12.4x** |
| ds-v3-t4096 down 的 L1 填充流量 | 同 | **0.94 GB** | 6.2x |
| ds-v3-t4096 的瓶颈判据 | 算力受限（AI 1593） | **双管平衡**：每块 AI = `bm·bn/(bm+bn)` = **128 FLOP/B**，填充 2.52–2.53 TB/s（上限 ~2.87）与 cube ratio 0.957/0.875 同时接近饱和 | 结论方向改变 |
| Cube 有效峰值 | 名义 378 TF/s | **357–366 TF/s**（本轮回填，见 §6） | 106% 于名义的 95% |

失准项 = **流量项**（roofline 用 ideal 流量，未含块级放大）；容量项与发射项与设计一致。
该偏差是本轮「中 shape 抬不上去」的根因，不是实现缺陷（§4.1）。

---

## 3. 现象分析（三个区域分开看）

先看表：候选 vs current best 的完整对比表在 §4.2 / §4.3；以下是每轮的判据推导。

### 3.1 prefill：t512 与 t4096 都已贴在「双管平衡点」的地板上

机器常数（本轮实测 + 平台已回填条目）：

- L1 填充聚合带宽 `2.87 TB/s`（28 核 × 102 GB/s；`CONST-950-gemm-mte2-burst`）；
- Cube 有效峰值 `366 TF/s`（= 358 TF/s ÷ 0.978 cube_ratio，同条目）；
- HBM 有效带宽 `~1.5 TB/s`（kimi-k2-t1 实测 792.7 MB / 534.7 µs = 1.48 TB/s，`mte2=0.990`）；
- 每 tile 固定开销 `c`：见 §3.2 的 k-scaling 探针。

**ds-v3-t4096（T_op = 1120.4）**

| 组成 | 实测 | 地板 | 差的来源（量化） |
|---|---:|---:|---|
| gate/up（fused 256×128，256 块 = 9.14 波） | 744.7 | 656（填充 1.88 GB / 2.87）；656（算力 2.4e11 / 366e12） | 波次量化 10 vs 9.14 波 → **+66 µs**；每 tile 固定开销 5.1 µs × 10 波 = **+51 µs** |
| down（256×256，448 块 = 16.00 波） | 375.7 | 328（填充 0.94 GB / 2.87）；328（算力） | 每 tile 固定开销 3.3 µs × 16 波 = **+53 µs**；无尾波（448 = 16×28 恰整） |

**每 tile 固定开销的直接测量（k-scaling 探针，同一 256×256 tile、448 块、16 波）**

| k | k 步数 | 实测 | 拟合 `T = 16 波 ×(steps×1.24 + c)` |
|---:|---:|---:|---|
| 1024 | 8 | 210.4 µs | c = 3.23 µs |
| 2048 | 16 | 369.4 µs | c = 3.25 µs |
| 4096 | 32 | 692.8 µs | c = 3.57 µs |

`c` 与 k 无关（约 3.3 µs/tile），与平台 `CONST-950-kernel-launch-floor-48blk` 的 2.7–3.0 µs
「块生命周期地板」同量级（外加 fixpipe 排空）。**它不可通过 tiling 消除**：`nsub=2`
（一个 block 串行做 2 个 N tile，块数减半）实测 368.0 vs 368.9 µs（无变化）→ 该开销是
「每个（tile, K 循环）」的，不是 per-block 派发；`num_stages=2` 也无效（370.0 vs 369.4）。

**t512（T_op = 1176.6）**：gate/up 288 块 = 10.29 波 → 11 波（+6.9% ≈ 56 µs）；填充 2.11 GB /
807.9 µs = 2.61 TB/s（90.9% 上限）。MFU 91.24%，与地板同构，无参数空间。

### 3.2 为什么 §4.1 的 8 个 prefill 候选全部无效

- `bm·bn/(bm+bn)` 在 L0C 256 KiB 约束下已是极值：fused 双累加器要求 `bm·bn ≤ 32768`
  → 最优点 `bn=sqrt(C/2)=128, bm=256`（`1/bn + 2/bm` 最小 = 填充量最小 1.88 GB）；
  单累加器 256×256 的 down 同理（0.94 GB）。**任何其它 tile 只会增加填充量**
  （(128,256) → 2.35 GB，(128,128) → 2.82 GB，(256,64) → 2.82 GB，实测 (128,256) 无差异、
  (512,64) 慢 10%）。
- 波次量化 66 µs 无法用 tile 消除：块数 = `(4096/bm)·(2048/bn)` 只可能是 256 或 512
  （16 倍数 + 64 车道 + exact-tile 约束），256 % 28 = 4 → 10 波；512 会把填充量推到 2.82 GB
  （982 µs）反而更慢。尾波 split-K 需要 fp32 部分和往返（全量 split-2 实测外推 +179 µs，
  perf2 已实测 +105 µs，净负），只拆尾波 4 块则需要异构 grid + 新 reduce kernel，
  预期净收益 ≈ 40–55 µs（3.7–5.0%），本轮判定**风险 > 收益**（新增仅 4 个 tile 才走到的
  fp32 部分和 + gated 归约路径，覆盖率低），未实施，列入 §8 遗留。

### 3.3 decode：块数不足 28 → 流式带宽受限（本轮唯一有效区域）

| case | gate/up 块数 | 每核流率 | 聚合填充 | HBM |
|---|---:|---:|---:|---:|
| glm45-t32 | **12**（S=1536 / bn=128） | 116 GB/s | 1.39 TB/s | 31.5 MB / 26.97 µs = 1.17 TB/s |
| ds-v3-t32 | 16（S=2048 / bn=128） | 96 GB/s | 1.54 TB/s | 58.7 MB / 43.81 µs = 1.34 TB/s |
| kimi-k2-t1 | 144 | 56 GB/s | 1.57 TB/s | 792 MB / 534.7 µs = 1.48 TB/s |

判据：`mt=1` 时权重的每一行只被读一次，**与 bn 无关**；因此把 N 切成更细的块只增加常驻块数、
不增加 HBM 流量。12 块 → 24 块把聚合流率从 1.17 推到 HBM 上限附近。

**关键约束（实测）**：块数**不能越过 28**——越过就进入第二波、makespan 翻倍。
`ds-v3-t32` 用 bn=64 得 32 块（2 波）：56.8 µs vs 16 块 45.7 µs（wall clock，**+24%**）；
`glm45` 的 down 用 bn=128 得 40 块（2 波）而 bn=256 是 20 块：18.8 vs 15.1 µs（+24%）。
因此规则是「**填满一波、绝不越界**」。

---

## 4. Iteration Log

### 4.1 Round 1 — prefill 区域：8 个候选，全部无有效增益（`family_no_gain`）

**base** = `_baseline_r0.py`（= perf2 Round 2 最优）。**单点改动**：只改 tile / K 步长 / 流水深度。
筛选用 wall clock（`harness/sweep.py`，warm-up 10 + 12 reps 中位；prefill kernel 时长 370–745 µs，
wall clock 与 msopprof 偏差 ≤0.5%，可作排序）。**8 个候选全部落在 ±1.5% 噪声带内或更差**：

| 分支 | 单点改动 | gate/up (µs) | down (µs) |
|---|---|---:|---:|
| V0 | —（baseline 256×128×128/ns3，256×256×128/ns3） | 739.2 / 740.1 / 740.6 | 366.7 / 367.9 / 368.9 |
| V1 | gate/up `ns 3→2` | 742.1 | — |
| V2 | gate/up `bk 128→256`（ns 2，L1 恰 512 KiB） | 746.4 | — |
| V3 | gate/up `ns 3→4`（L1 恰 512 KiB） | 740.5 / 741.6 | — |
| V4 | gate/up `(bm,bn) (256,128)→(128,256)` | 737.0（−0.4%，噪声内） | — |
| V5 | gate/up `(512,64)` | 815.5 / 817.0（**+10%**） | — |
| V6 | down `ns 3→2` / `ns 4` | — | 370.0 / 368.3 |
| V7 | down `bk 256`（ns2）/ `(128,512)` / `(512,128)` | — | 386.1（+4.5%）/ 374.9 / 368.6 |
| V8 | down `nsub=2`（本行初测的「±0」**是错的**，见 §4.1.1 更正） | — | （更正后 357.3，−3.2%） |

结论：**prefill 的 tile / ns / bk 参数空间无解**（`family_no_gain`，范围 = 本平台的
tile×ns×bk 组合，解析解释见 §3.2）；t4096 的 85% MFU 无法用参数抬到 91%（§3.1 的地板），
`tuning_status=no_gain`。t512 与 t1 同样不动（回归护栏）。

#### 4.1.1 更正：V8 的「nsub 无收益」是测量工具 bug，实际 −2.7%（down 单 launch）

初测 V8 走的 `harness/sweep.py --kind gemm` 在构造 `_gemm_call` 的 config 时**只拷了
`block_m/block_n/block_k/num_stages/split_k`，把 `nsub` 丢了**，于是「nsub=2」实际跑的还是
nsub=1 → 得到 368.0 vs 368.9 的假「±0」。发现路径：为沉淀 repro
（`repro/CONST-950-gemm-per-tile-floor.py`）写的自包含 kernel 里 nsub=2 明明给出
357.9 vs 368.7，与 opt_log 记录矛盾 → 回头查 sweep.py 的 config 透传。

直接用 `_gemm_call` 传 nsub 复测（同一 artifact、10 reps、bit-identical 输出）：

| down launch | T_op 分量 | 说明 |
|---|---:|---|
| nsub=1（448 块 = 16 波） | 368.85 / 372.7（msopprof） | baseline |
| nsub=2（224 块 = 8 波） | 357.26 | −2.9% |
| **nsub=4（112 块 = 4 波）** | **351.97 / 362.7（msopprof）** | **−4.6% / −2.7%** |
| nsub=7（64 块 = 2.29 波） | 452.02 | 波次不整，退化 |

整算子：t4096 = **1117.7 µs**（vs 1123.5 无 nsub、1120.4 baseline）。端到端 −0.5% 落在
±0.5% 噪声带内（同一采集里 gate/up 漂移 +6.5 µs），**故本轮不采纳**（§5.4-2、§8-1）。
数值：`nsub1 vs nsub2 max abs diff = 0.000e+00`、bit-identical；L0/L1 26 例全过。
t512 的 down（k=18432，144 步）nsub=2 实测 377.12 vs 377.57（±0，与「短 K 才受益」一致）。

### 4.2 Round 1 — decode 区域：一击有效（`winner_merged`）

**单点改动（cand1a）**：decode 区域的 gate/up N tile 按「填满一波」规则切分
（`_one_wave_bn`：S=1536 → bn_acc 64 → panel 128，块数 12 → 24；S=2048 → 保持 128，块数 16）。

| workload | current best T_op | cand1a T_op | 提升 | gate/up | down | L0 |
|---|---:|---:|---:|---|---|---|
| **glm45-t32** | 40.204 | **37.821** | **−5.9%** | 26.973 → **24.661**（−8.6%） | 13.231 → 13.160（±0.5%） | pass（NSE 6.76e-08 不变） |
| ds-v3-t32-bf16 | 64.344 | 64.945 | +0.9%（**配置未变，纯噪声**） | 43.814 → 44.096 | 20.530 → 20.849 | pass（NSE 4.91e-08 不变） |

**cand1b（cand1a + 放宽 K 步长）**：decode gate/up 取 L1 能容纳的最宽 K 步长（glm45 128→512，ns 3→2）。

| workload | cand1a | cand1b | 判定 |
|---|---:|---:|---|
| glm45-t32 | 37.821 | **37.063**（−2.0%，gate/up 24.661 → 23.711） | ✅ 采纳 |
| ds-v3-t32-bf16 | 64.945 | 65.459（**+0.8%**，bk 128→256 + ns 3→2） | ❌ 该形状不采纳 |
| ds-v3-t32-fp16 | — | 65.695 | ❌ 同上 |

**cand1c（隔离实验，cand1a + 宽 K 步长但保留 ns=3）**：glm45 = 37.569
→ bk 128→512 本身贡献 −0.80 µs（24.661 → 23.862），ns 3→2 再贡献 −0.15 µs（→ 23.711，噪声内）。
**两个改动的量级分开测量过**，因此归因清楚。

**winner 合并方式**：候选 1b 在 glm45 上胜出、在 ds-v3-t32 上回退，因此**不整体采纳**；
把两个改动合成一条 host 规则，按形状生效（`bn_acc < 2*VL` 才放宽 K 步长）：
glm45 走 cand1b 的配置，两个 t32 走 baseline 配置。合并后本轮 current best 的版本即
`perf_opt/SharedExpertMLPFwdOp.py`（`tuning_status=winner_merged`）。

**合并非回退检查**（见 §5 的 final 全量复测）：prefill 两例与 tiny 一例的配置**逐字节相同**
（`_pass_cfg` 全为 None → 同一 `lru_cache` 编译产物），ds-v3-t32 两例规则解析后仍为
`block_n=256 / bk=128 / ns=3`（= baseline），故结构性回退风险为 0；实测偏差见 §5。

### 4.3 精度回归（每次合并后 + 最终）

| 回归 | 范围 | 结果 |
|---|---|---|
| `perf_opt/SharedExpertMLPFwdOp.py --level all` | L0 10 例 + L1 7 例 + L2 3 例 + boundary 6 例 | **26/26 pass**，`[PRECISION_PASS]`；每个 manifest case 的 `max_diff`/`nse` 与 baseline **逐位相同**（glm45 2.500e-01/6.76e-08、t4096 5.000e-01/4.18e-08、t512 2.000e+00/9.68e-08、t1 2.000e+00/1.55e-05） |
| `harness/op_regression.py`（镜像 `tests/ops/test_fused_moe_shared_expert.py`，`moe_close`） | 17 例 | 见 §5.2 |
| `pytest tests/ops/test_fused_moe_shared_expert.py`（仓库原有 25 例） | 25 例 | 见 §5.2 |

数值不变的机制：tile 只改「哪一块列/行在同一个 block 里算」，每个输出元素的 K 方向 fp32 累加
顺序不变；decode 的 bn 64/128 都是 VL=64 的整数倍，epilogue 无尾掩码路径不变。

**对比表（本轮候选 vs current best，平台时延 / 利用率 / L0）**

| workload | current best T_op | 本轮 best T_op | 提升 | 利用率（gate/up cube/mte2，down cube/mte2） | L0 |
|---|---:|---:|---:|---|---|
| kimi-k2-t512 | 1176.598 | 1176.6（配置相同） | 0 | 0.970/0.942，0.975/0.933 → 同 | pass |
| ds-v3-t4096 | 1120.356 | 1120.4（配置相同） | 0 | 0.957/0.879，0.875/0.679 → 同 | pass |
| kimi-k2-t1 | 534.680 | 534.7（配置相同） | 0 | 0.070/0.990，0.066/0.995 → 同 | pass |
| **glm45-t32** | 40.204 | **37.063** | **−7.8%** | 0.244/0.933 → **0.141/0.929**；0.160/0.912 → 0.153/0.896 | pass |
| ds-v3-t32-bf16 | 64.344 | 64.3（配置相同） | 0 | 0.210/0.971，0.128/0.946 → 同 | pass |
| ds-v3-t32-fp16 | 64.853 | 64.9（配置相同） | 0 | 同上 → 同 | pass |

（glm45 的 cube ratio 从 0.244 降到 0.141 是**预期**：同一份权重现在由 24 个核并行流式读，
Cube 更闲、DMA 更满，总时间更短——判据是时间与 `mte2_active_bw`，不是 cube ratio。）

---

## 5. Final Summary

（`phase=final`，round 2，同一最终候选 `cand2-final`，数值取自 `perf_records.jsonl` 的 6 行）

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| shared_expert_mlp | kimi-k2-t512 | 1176.598 | 1176.165 | cand2-final |
| shared_expert_mlp | ds-v3-t4096 | 1120.356 | 1123.487 | cand2-final |
| shared_expert_mlp | kimi-k2-t1 | 534.680 | 534.256 | cand2-final |
| shared_expert_mlp | ds-v3-t32-bf16 | 64.344 | 65.189 | cand2-final |
| shared_expert_mlp | ds-v3-t32-fp16 | 64.853 | 65.110 | cand2-final |
| shared_expert_mlp | glm45-t32 | 40.204 | 36.698 | cand2-final |

#### 提升与噪声判定

| workload | 提升 | 判定 |
|---|---:|---|
| kimi-k2-t512 | −0.04% | 内核逐字节相同（噪声） |
| ds-v3-t4096 | +0.28% | 内核逐字节相同（噪声） |
| kimi-k2-t1 | −0.08% | 内核逐字节相同（噪声） |
| ds-v3-t32-bf16 | +1.31% | 内核逐字节相同（噪声，见下） |
| ds-v3-t32-fp16 | +0.40% | 内核逐字节相同（噪声） |
| **glm45-t32** | **−8.72%** | 唯一配置改变者（胜出） |

final artifact：`perf_opt/SharedExpertMLPFwdOp.py`，sha256
`3c5df0fd883819fb59002c1a06029f0b24aa493d78e6dcd0db91f09819cfc5a8`（6 条 `final` 记录同一
candidate_id + 同一哈希；逐 launch 明细见 `profiles/final/*/summary.json`、`logs/final_capture.log`）。

**「配置逐字节相同」的静态证明**（`harness/identity_check.py`，本轮新增）：把两个 artifact 的
`_decompose` 解析结果（每个 `_build_*` 的 `(m, s, k, dtype, bm, bn, bk, ns)` 元组）逐 workload
对比 → 5 例 **IDENTICAL**（编译产物同一份 TIR），只有 glm45-t32 **CHANGED**：

```
A glm45 gate_up=('fused', 32, 1536, 5120, 'bfloat16', 32, 128, 128, 3)   down=('gemm', 32, 5120, 1536, ..., 256, 128, 3)
B glm45 gate_up=('fused', 32, 1536, 5120, 'bfloat16', 32,  64, 512, 2)   down=('gemm', 32, 5120, 1536, ..., 256, 128, 3)
```

因此 ds-v3-t32 两例的 +1.31% / +0.40% **在机制上不可能是代码引起的**：本会话对该 case
（配置始终未变）共做了 4 次 3-repeat 采集，T_op 落在 **64.34 / 64.95 / 65.46 / 65.19 µs**
（1.7% 带宽），即跨采集漂移 > 本次差值。ds-v3-t32-bf16 的 +1.31% 仍在用户给的 3% 平局阈值内，
但为免误解，本节按「噪声、非回退」记录并给出上述静态证明与 4 次采集分布。

### 5.2 精度回归（最终文件，artifact `3c5df0fd…`）

| 回归 | 范围 | 结果 |
|---|---|---|
| `perf_opt/SharedExpertMLPFwdOp.py --level all` | L0 10 + L1 7 + L2 3 + boundary 6 | **26/26 pass**，`[PRECISION_PASS]`；每个 case 的 `max_diff`/`nse` 与 baseline **逐位相同**（t512 2.000e+00/9.68e-08、t4096 5.000e-01/4.18e-08、t32-bf16 5.000e-01/4.91e-08、t32-fp16 6.250e-02/3.40e-09、glm45 2.500e-01/6.76e-08、t1 2.000e+00/1.55e-05） |
| `harness/op_regression.py --impl ../SharedExpertMLPFwdOp.py` | 17 例（含 smoke/full/manifest 三档、`moe_close` 策略） | **17/17 PASS**，`[PRECISION_PASS]` |
| `pytest tests/ops/test_fused_moe_shared_expert.py -p perf_opt_plugin`（仓库原有 25 例，容差未改） | 25 例 | **25 passed**；插件把 op 的 `kernel_map` 指向本文件（`kernel class module -> perf_opt_candidate` 已复核） |

### 5.3 派生指标

| workload | baseline MFU/MBU | final MFU/MBU | roofline 参考 |
|---|---|---|---|
| kimi-k2-t512 | MFU 91.27% | **MFU 91.30%** | 名义 378 TF/s；有效峰值 366 TF/s 下地板 ≈ 1108 µs |
| ds-v3-t4096 | MFU 85.20% | MFU 84.96%（噪声） | 算力地板 986 µs（366 TF/s）+ 填充地板 982 µs（2.82 GB / 2.87 TB/s）→ **双管地板 ≈ 986 µs** |
| kimi-k2-t1 | MBU 93.25% | MBU 93.32% | 792.7 MB / 1.5 TB/s = 528 µs（实测 534.3 = 99%） |
| ds-v3-t32-bf16 | MBU 86.99% | MBU 85.86% | 88.99 MB / 1.5 = 59.3 + 2×ramp 5.4 = 64.7 µs（实测 64.3–65.5 为漂移带） |
| ds-v3-t32-fp16 | MBU 86.31% | MBU 85.97% | 同上 |
| **glm45-t32** | MBU 74.84% | **MBU 81.99%** | 47.84 MB / 1.5 = 31.9 + 5.4 = **37.3 µs**（实测 36.70，已在地板） |


### 5.4 目标达成情况（逐条）

1. **大 shape `512x7168x18432`（MFU 91.32%，不回退）**：**达成**，1176.165 µs（−0.04%，MFU 91.30%）。
   该 case 的编译产物与 baseline 逐字节相同（§5.1 的 identity_check），
   即 91.30% 与上一轮的 91.32% 是同一内核的两次测量（差 0.04%，远小于会话漂移）。
2. **中大 `4096x7168x2048`（目标 ≤950 µs / ≥91%）**：**未达成，且判定不可达**。三条实测依据：
   - ≤950 µs 换算成 MFU = 3.608e11 / 950e-6 / 378e12 = **100.5% 名义峰值**，已超过名义峰值；
     用本平台**实测** Cube 有效峰值 366 TF/s，算力地板 = 986 µs（= 94.4% 名义 MFU）。
   - 填充地板：该 case 的 L1 填充量由 L0C 256 KiB 决定（每 GEMM 的 `1/bm+1/bn` 极值）=
     1.88 GB + 0.94 GB = 2.82 GB → 982 µs。**双管地板 ≈ 986 µs**（95.9% 名义 MFU 才是理论上限）。
   - 在上述地板上再叠加不可消除的两项：每 tile 固定开销（gate/up 5.1 µs×10 波 + down 3.3 µs×16 波
     = 100 µs，k-scaling 实测）与尾波量化（256 块 / 28 核 = 9.14 波 → 10 波，66 µs），
     得到 **1066–1120 µs** 的可达区间；本轮 8 个参数候选全部落在噪声内（§4.1），最终 1123.5 µs
     （+0.28%，噪声）。「≥91% MFU」= 1050 µs 只比双管地板高 6.5%，需要把尾波量化完全消掉
     （尾波 split-K：异构 grid + 新 reduce kernel，预期净收益 40–55 µs，风险 > 收益，§8）。
   - **本轮新增的 next-round lead**：down GEMM 的 N-tile 分组（`nsub=4`）把该 launch 从
     372.7 → **362.7 µs**（−2.7%，三次重复 362.7/364.6/357.5 vs 372.7/371.2/376.3 不重叠，
     cube ratio 0.877→0.892、mte2 0.679→0.789），但整算子 T_op 只从 1123.5 → **1117.7 µs**
     （−0.5%，被同一采集里 gate/up 的 +6.5 µs 漂移掩盖，落在 ±0.5% 噪声带内）。
     **未采纳**：端到端差值在噪声带内，且采纳会改变最终 artifact 从而作废已写入的 6 条
     `final` 记录（append-only 纪律）。已验证数值**逐位相同**（`nsub1 vs nsub2 max abs diff
     = 0.000e+00`, bit-identical=True）、L0/L1 26 例全过。代码在
     `SharedExpertMLPFwdOp_round1_probe_nsub.py`，下一轮可直接采纳并重采 final。
3. **`32x5120x1536`（目标 ≤34 µs / MBU ≥86%）**：**36.698 µs（−8.72%，MBU 74.84→81.99%）**，
   **未达 34 µs 但已在地板**：47.84 MB / 1.5 TB/s = 31.9 µs + 两次 launch 地板 5.4 µs
   （`CONST-950-launch-floor-48blk`）= **37.3 µs**（实测 36.70 已在模型地板下方，说明 HBM
   实际略高于 1.5 TB/s 或 ramp < 2.7 µs）。34 µs 要求 MBU ≈ 94% 且零 ramp，
   在 2-launch 结构下不可达；单 launch 也做不到（两个 GEMM 有全局依赖）。
4. **`32x7168x2048` bf16/fp16（不回退）**：+1.31% / +0.40%，**编译产物逐字节相同**
   （identity_check），本会话同一配置 4 次采集落在 64.34–65.46 µs（1.7% 带），
   属噪声，按「平局、非回退」记录。
5. **`1x7168x18432`（MBU 92.99%，不回退）**：534.256 µs（−0.08%，MBU 93.32%），tiny 区域不动。

### 5.5 中止条件

`success`（decode 区域目标形状达成 −8.72%）+ `plateau`（prefill 区域 8 个候选 + nsub 变体
全部落在噪声带内，且地板已用两条独立实测链路量化）。剩余候选（尾波 split-K、fused gate/up 的
nsub）为已知的高风险/低收益结构改动，列入 §8；未触发 `[DESIGN_LIMIT]`（§9）。

### 5.6 本轮结论一句话

**小 shape 拉到地板**（glm45 −8.72%、MBU +7.2pp，且 36.70 µs 已在双 launch 地板下方）；
**中 shape 抬不动**——`4096x7168x2048` 是「Cube 366 TF/s 与 L1 填充 2.87 TB/s 在 128 FLOP/B
处相等」的双管平衡 case，950 µs 目标低于 986 µs 地板，91% MFU 需要消掉 66 µs 的 28 核尾波量化
（异构 grid 尾波 split-K），本轮判定风险 > 收益；大 shape 与极小 shape 的内核逐字节未变、
不回退。

---

## 6. Autotune Log

- 未使用框架 autotune。筛选为手动/脚本化小网格（`harness/sweep.py`，wall clock 只作排序）：
  - prefill gate/up 6 组（tile 4 种 × ns 3 档 × bk 2 档的子集）、down 7 组（含 nsub=2）；
  - decode gate/up 8 组、down 7 组（bn/bk/ns 组合）；
  - k-scaling 探针 3 点（k=1024/2048/4096）用于分离每 tile 固定开销。
- **所有采纳数字都来自 msopprof 采集**（`perf_records.jsonl`），wall clock 仅用于淘汰明显劣者；
  §7.1-2 记录了 wall clock 在本平台小 kernel 上**不可用**的实证（曾把小 kernel 的排序放大 3–5 倍）。

---

## 7. Skill Retrospective

### 7.1 流程 / 工具问题（实证）

1. **平台 `execution.precision_command` 的解释器不可用**：`statectl platform` 给的
   `/usr/local/python3.12.16/bin/python3 <kernel> --level L0` 在 env-950pr.sh 下仍
   `ModuleNotFoundError: No module named 'tilelang'`（先 `tqdm`）。env 脚本自己的工具链 venv
   是 `$TILEOPS_950PR_VENV`（= `/workspace/venv-ascend950`），必须用它。建议
   `statectl` 的 `execution.precision_command` 直接给出 venv 解释器或在 ruleset 写清
   「用 `$TILEOPS_950PR_VENV/bin/python`」。证据：本轮两次 import 失败 + perf2/perf3 全部用 venv。
2. **wall-clock 在本平台小 kernel 上不可用于排序**：同一 kernel `perf_counter`+`torch.npu.synchronize()`
   测得 45.95 µs，msopprof Task Duration 是 43.81 µs；换 bk 后 wall clock 报 34.70（−24%），
   而 msopprof 报 44.21（+1%）。**结论方向都可能翻转**（wall clock 曾暗示 ds-v3-t32 的 bk 改动
   −24%，实测 +0.8%）。建议 Stage 4 skill 明确：**排序也必须用平台口径**，或至少要求
   「候选差异 <10% 时不得用 wall clock 排序」。本轮 4 个采纳/淘汰决策最终全部用 msopprof 复核。
3. **跨会话漂移 1%**：同一文件 t4096 在 perf2 会话 1109.4、本会话 1120.4。因此「本轮提升」
   只能用同会话 baseline；本轮已按此执行（并同时列出 perf2/生产数值）。
4. **tile 搜索空间的解析边界比穷举更省时**：`1/bn + k/bm` 极小化 + L0C 约束一次性解释了
   全部 8 个 prefill 候选为何无效（§3.2），避免了继续扫 tile。
5. **筛选脚本必须把自己的搜索键真正传下去**：`harness/sweep.py` 的 `--kind gemm` 分支只透传
   5 个 config 键、静默丢掉 `nsub`，导致一个真实 −4.6% 的改动被记成「±0」，直到写 repro 时
   才因数字矛盾被发现（§4.1.1）。建议：筛选脚本把整个 config dict 直接传给被测构造函数
   （不在中间层重建），并在输出里打印**解析后的** config（本轮 `identity_check.py` 已按此
   打印最终编译参数）。
6. **终态采集前必须先冻结 artifact**：本轮先在 artifact A 上采了 6 条 `final` 记录，随后才发现
   nsub 可用并改了 artifact（A→B，端到端仍是噪声内 → 最终回退到 A）。由于 `final` 每个 workload
   只允许一条记录、且哈希必须等于最终文件，**改 artifact 就等于作废已写入的 final 记录**。
   教训：`final` 采集放在「本轮所有实验分支都已定论、artifact 不再改动」之后；本轮因为结论是
   「不采纳」，A 恰好就是最终 artifact，未造成记录返工。
7. **调度 prompt 给的 `design_md_path` 不存在**：`examples/shared_expert_mlp/_shared_expert_mlp_fwd_kernel/DESIGN.md`
   在仓库里没有（本算子的设计按子 kernel 拆开：`_gemm_basic_kernel/DESIGN.md`、
   `_silu_mul_fused_kernel/`、`splitk_reduce_kernel/`）。本轮实际读的是
   `_gemm_basic_kernel/DESIGN.md`（GEMM 主路径的设计，§1.6.0 的 D-2 估算行与 §5.2/§5.6 的
   tile 表都在这里）。建议 conductor 的 `design_md_path` 指向该文件或给出目录。

### 7.2 value point proposals

| id | vp_type | 结论 | evidence（证据三件套） |
|---|---|---|---|
| VP-950-DECODE-ONE-WAVE | **D**（实测数据） | decode（M≤32）在 `mt=1` 时，gate/up 的块数 < 28 核是硬瓶颈：N tile 减半（12→24 块）使 glm45-t32 gate/up 26.97→24.66 µs（−8.6%，聚合流率 1.17→1.33 TB/s）；**但块数一旦越过 28（第二波）反而 +24%**（ds-v3-t32 bn=64 → 32 块 56.8 vs 16 块 45.7 µs wall clock；glm45 down bn=128 → 40 块 18.8 vs 20 块 15.1 µs） | evidence: `perf_opt/profiles/{round0-baseline,round1-dec-onewave,round1-dec-stream,final}/glm45-t32/summary.json`、`opt_log.md` §3.3/§4.2。repro: `repro/PL-950-decode-one-wave.py`。toolchain_stamp: `7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa` |
| VP-950-DECODE-WIDE-BK | **D**（实测数据） | decode 的 N tile 变细后 K 循环变短，放宽 K 步长（128→512，L1 预算 `(bm+2bn)·bk·2·ns ≤ 512 KiB`）再省 3%：glm45 gate/up 24.66→23.86（ns 不变，隔离实验），ns 3→2 贡献 −0.15（噪声）；**同一改动在 ds-v3-t32（bk 128→256）为 +0.9%（噪声内偏负）**，说明只在「N tile 已低于 128」的形状上成立 | evidence: `profiles/{round1-dec-ns3,round1-dec-stream,round1-dec-onewave}/glm45-t32/summary.json`。repro 同上文件第 2 段 |
| VP-950-GEMM-PER-TILE-FLOOR | **D**（代价常数） | 28 核平台上单个输出 tile 的固定开销（派发 + fixpipe 排空）≈ **3.3 µs**（256×256 tile，k=1024/2048/4096 三点拟合 3.23/3.25/3.57），**与 k 无关**；`num_stages 3→2` 与「一 block 串行 2 个 N tile（nsub=2）」都不能消除（368.0 vs 368.9 µs）→ 该开销按「(tile, K 循环)」计，不按 block 派发计。推论：t4096 down 的 16 波代价 53 µs、gate/up 10 波 51 µs 是结构性下限 | evidence: `opt_log.md` §3.1 k-scaling 表（`logs/round1_sweep_prefill.log`、branch `SharedExpertMLPFwdOp_round1_probe_nsub.py`）。repro: `repro/CONST-950-gemm-per-tile-floor.py` |
| VP-950-PREFILL-DUAL-BOUND | **D**（实测数据） | 该算子的 prefill（M≥512）在 256 KiB L0C 下 **Cube 与 L1 填充同时贴上限**：每块 AI = `bm·bn/(bm+bn)`；fused(256,128) 与 down(256,256) 都是 128 FLOP/B，恰在 2.87 TB/s × 128 FLOP/B = 367 TF/s 的平衡点。因此 t4096 的双管地板 = max(986 算力, 982 填充)；这也解释了「8 个 tile/ns/bk 候选全部 ±1.5% 内」 | evidence: `opt_log.md` §3.1/§3.2、`logs/round1_sweep_prefill.log`、`profiles/round0-baseline/ds-v3-t4096/summary.json`（cube 0.957 mte2 0.879）。repro: `repro/PL-950-prefill-dual-bound.py`（sweep 清单 + 填充量公式断言） |
| R-950-S4-WALLCLOCK-ORDER | **R**（流程规则） | Stage 4 的候选排序不得用 wall clock：本平台小 kernel 的 host 侧 wall clock 与 Task Duration 可差 2–10 µs 且方向可能翻转。规则：先把候选按 wall clock 粗筛 **仅在同量级**（>100 µs kernel），小 kernel 必须直接 msopprof 3 repeats | evidence: `opt_log.md` §7.1-2（45.95 vs 43.81；34.70 vs 44.21）。repro: 无（流程项） |
| R-950-EXEC-VENV | **R**（流程规则） | `statectl platform` 的 `execution.precision_command` 若指向裸 `python3`，在 ascend 平台上缺依赖；应改用 env 脚本的 `$TILEOPS_950PR_VENV/bin/python`，并把它写进 ruleset | evidence: `opt_log.md` §7.1-1。repro: 无（流程项） |
| VP-950-GEMM-NSUB-GROUP | **D**（实测数据） | 短 K 的 down GEMM 让一个 block 串行做 4 个相邻 N tile（`nsub=4`，块数 448→112 = 4 整波）：m=4096/n=7168/k=2048 的 down launch **372.7 → 362.7 µs（−2.7%）**，cube ratio 0.877→0.892、mte2 0.679→0.789，输出**逐位相同**；`nsub=7`（64 块 = 2.29 波）反而 452 µs（波次必须整）；同改动对 k=18432 的 down 无效（377.12 vs 377.57）→ 只在「K 步数 ≤32」时成立。整算子 t4096 1117.7 vs 1123.5（−0.5%，噪声带内，本轮未采纳） | evidence: `profiles/probe-nsub/ds-v3-t4096/summary.json`（down 362.708，重复 362.7/364.6/357.5）、`logs/` 下 `down_nsub_test*` 输出、`opt_log.md` §4.1.1。repro: `repro/CONST-950-gemm-per-tile-floor.py`（nsub 段）。toolchain_stamp: `7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa` |
| R-950-SWEEP-CONFIG-PASSTHROUGH | **R**（流程规则） | 性能筛选脚本不得在中间层重建 config dict：漏传一个键会静默改成「测同一个配置两次」，把真实增益记成 ±0（本轮 nsub 被漏传，−4.6% 被记成 ±0，最后靠 repro 的数字矛盾才发现）。规则：整 dict 直传 + 打印解析后的编译参数 | evidence: `opt_log.md` §4.1.1 / §7.1-5。repro: 无（流程项） |
| C-950-shared-expert-mlp-region | **C**（案例索引） | 该算子第三轮调优：按 M 分三区（tiny/prefill/decode）。有效手段 = decode 的「一波填满 + 宽 K 步长」（glm45 −8.72%）；无效手段 = prefill 的 tile/ns/bk（8 候选，双管平衡）与 fused gate/up 的结构改动；已验证待采纳 = down 的 `nsub=4`（单 launch −2.7%，整算子 −0.5% 噪声内）；不可达目标 = t4096 的 950 µs（低于 986 µs 双管地板）、glm45 的 34 µs（低于 37.3 µs 双 launch 地板） | evidence: `examples/shared_expert_mlp_perf3/perf_opt/{opt_log.md,perf_records.jsonl}` |

---

## 8. 遗留与建议

1. **down GEMM 的 N-tile 分组（`nsub=4`）——已验证、待采纳**：单 launch −2.7%（372.7→362.7 µs，
   三次重复不重叠、输出逐位相同、L0/L1 全过），但整算子只 −0.5%（1123.5→1117.7），落在噪声带内，
   且采纳会作废已写入的 `final` 记录。**下一轮第一步**：把 `SharedExpertMLPFwdOp_round1_probe_nsub.py`
   的 nsub 透传 + `_down_nsub` 规则合入，重采整个 final（预期 t4096 ≈1117 µs / MFU 86.5%）。
   规则已在那一版里实现：`nsub = max{d | (n/bn), 块数为 28 整数倍且 ≥28}`，且 `K 步数 ≤32` 才启用。
2. **尾波 split-K（只拆尾波 4 块）**：t4096 gate/up 的 66 µs 波次量化是唯一未被吃掉的大项。
   方案 = 252 块走原路 + 4 块的 K 分 7 片（28 块 = 1 波）+ 一个小的 gated fp32 归约 kernel；
   预期净收益 40–55 µs（t4096 → 1065–1080 µs，MFU 89–90%）。**未实施**：新增路径只在
   特定块数下触发、覆盖率低，且要把 `@T.prim_func` 改成异构 grid。
3. **fused gate/up 的 nsub**：结构上可行（epilogue 放进 sub 循环），但块数 256 无法凑成 28 的
   整数倍（256/28 余 4），预期只摊薄 block 派发那部分开销（≈7 µs），本轮未做。
4. **`T.Persistent` 仍未核验**（DESIGN §5.5 的 C2 备选）：它不能消除波次量化
   （256 tile / 28 核 = 9.14 → 仍 10 个 tile 时长），但可摊薄 block 派发；因平台无正确性条目，不动。
5. **生产集成包未改动**：本轮只写新 task 的 `perf_opt/`；若要把 glm45 的 −8.72% 并入生产，
   把 `perf_opt/SharedExpertMLPFwdOp.py` 覆盖到
   `tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/` 即可
   （wrapper 的切换块不用改：`default_config` 仍是同一组键，新增的 `gu_*` 键由 kernel 内部解析）。

## 9. 设计层天花板判定（未触发 `[DESIGN_LIMIT]`）

按 `_shared/standards/perf-feedback.md` §1 逐条核对：

- ① 设计层归因：**部分成立**——t4096 的天花板来自「L0C 256 KiB 决定 tile 上限 → 每块 AI 固定
  128 FLOP/B → 双管平衡」，这与 DESIGN §5.2/§5.6 的 tile 选型直接相关，但设计的选择在该约束下
  **已是最优**（§3.2 的解析证明 + 8 个候选实测）。
- ② 结构性加速 > 2x 或实测与设计假设直接矛盾：**不成立**。可达区间 1066–1120 µs 相对当前
  1120 µs 只有 ≤1.05x；无 2x 级结构收益。D-2 的偏差（ideal 流量 151 MB vs 实测 L1 填充 1.88 GB）
  是 roofline 口径的理想化（DESIGN §1.6.0 R3 表已自注「无 L2 复用时 t4096 gate/up 达 1.9 GB」），
  不构成「推翻假设」。
- 结论：两项未同时满足 → **不产出 `perf_feedback.md`**，不返回 `[DESIGN_LIMIT]`；参数级不足留在
  迭代内（§4.1 已给出 family_no_gain 的范围与判据）。

---

## 10. 生产采纳（第三版：M-region dispatch 进集成包）

### 10.1 文件清单与哈希

| 动作 | 文件 | sha256 |
|---|---|---|
| 覆盖（本版采纳件） | `tileops/kernels/moe/shared_expert_mlp/shared_expert_mlp_kernel/perf_opt/SharedExpertMLPFwdOp.py` | `3c5df0fd883819fb59002c1a06029f0b24aa493d78e6dcd0db91f09819cfc5a8`（与本任务 `perf_opt/` 交付件逐字节相同） |
| 备份（覆盖前 = Round 2 / R4 版） | `…/shared_expert_mlp_kernel/history_version/SharedExpertMLPFwdOp_pre_stage4.py` | `21566869dbd9191f60c569c640ef378dbadac3b248afe5de4c5ba4e62b57eb7f` |
| 备份（wrapper 覆盖前） | `…/shared_expert_mlp_kernel/history_version/shared_expert_mlp_wrapper_pre_stage4.py` | `111f2d407bc014fad88c8902805615d2c0cd99602b414afc690a163f560da683` |
| 备份（perf_opt 包 `__init__`，未改动） | `…/shared_expert_mlp_kernel/history_version/__init___perf_opt_pre_stage4.py` | `a4a2d36ea2f14ea4711b5db46eaf28e36f952618d1d7f958ec4988a42ca2fd9b` |
| 改动（仅注释） | wrapper `…/shared_expert_mlp/shared_expert_mlp.py` | 切换块注释更新为第三版数字 + 备份路径；`grep -v '^#'` 逐行 diff = **CODE IDENTICAL** |
| 未改 | `perf_opt/__init__.py`（`__all__` 6 项全部仍由新文件导出）、op / manifest / test / benchmark / Stage 3 基线模块 | — |

wrapper 切换块本身**无需翻转**：上一轮已把 `SharedExpertMLPKernel = _PerfOptSharedExpertMLPKernel`
置于同一组 import 之后（§8），本版沿用同一路径，`_PerfOptSharedExpertMLPKernel.__module__` 指向
`…shared_expert_mlp_kernel.perf_opt.SharedExpertMLPFwdOp`（已复核为同一对象）。

### 10.2 传参与分派路径核对（`inspect.signature` + 运行期）

| 项 | 结果 |
|---|---|
| `SharedExpertMLPKernel.__init__` / `init_config` / `forward` / `__call__` / `build_kernel` 签名 | 与 Round 2 版**逐字相同**（`inspect.signature` 全 MATCH） |
| `perf_opt/__init__.py` 导出的 `TUNED_BLOCK_M/N/K`、`TUNED_NUM_STAGES`、`TUNED_SPLIT_K` | 全部存在（256 / 256 / 128 / 3 / 1） |
| op 的构造路径（`tileops/ops/moe/shared_expert_mlp.py::_get_or_create_kernel`） | `kernel_cls(num_tokens=…, hidden_size=…, ffn_size=…, dtype=…, device_index=None)`，**不传 config** |
| 因此 M 区域分派必须在工厂内生效（不是靠 wrapper 传 config） | ✅ `default_config` 是实例属性，用 `self.num_tokens/hidden_size/ffn_size` 就地解析：t512/t4096 → `region=prefill` 且 6 个 override 全 `None`（= 原配置）；glm45（32x5120x1536）→ `region=decode, gu_bn=128, gu_bk=512, gu_ns=2` |
| wrapper 是否有 config 白名单/校验 | 没有：wrapper/op 只在调用方显式传 `config` 时才覆盖，op 恒不传；新增的 `region/gu_*/down_*` 键只在 kernel 内部被 `_region_defaults`/`_pass_cfg` 消费 |

### 10.3 生产回归

```
cd examples/TileOPs && python -m pytest tests/ops/test_fused_moe_shared_expert.py -q
→ 25 passed, 14 warnings in 3.29s
```
（不走 `perf_opt_plugin`，即真实的 wrapper→op→kernel_map 生产路径；容差未改：`moe_close`
atol=rtol=1e-2 + NSE ≤ 1e-4。）

### 10.4 单算子报告（生产路径，msprof）

```
TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/shared_expert_mlp TMPDIR=/workspace \
python -m tileops.reporting.cli run --op SharedExpertMLPFwdOp --prof-mode msprof
→ status=passed, run_id=20261126_113212_605164_SharedExpertMLPFwdOp
```

`report.md`：correctness `100.0% (25/25)`，Avg Max Abs Error `1.97e-04`，`MFU 91.3% (1P/5F)`；
`run.json`：`invalid_acceptance_count=0`、`invalid_profile_count=0`，6 个 case 的 `invalid_reason`
全 `null`；`captured_op_names` 为 `['gate_up_fused_kernel','gemm_nt_kernel']`（t1 为
`['gemm_nt_kernel','silu_mul_kernel']`），证明生产路径用的是本版内核。

| case | 报告 T_op(us) | launch 明细 | 基线(本任务) | vs 基线 | 报告指标 | Acceptance |
|---|---:|---|---:|---:|---|---|
| **512x7168x18432** | **1176.064** | gate_up_fused 807.965 + gemm_nt 368.099 | 1176.598 | **−0.05%** | **MFU 91.3%（实测 93.2%）** | **PASS** |
| 4096x7168x2048 | 1116.813 | gate_up_fused 745.933 + gemm_nt 370.880 | 1120.356 | −0.32% | MFU 85.5%（实测 87.2%） | FAIL（90% 目标；地板分析见 §3.1/§5.4） |
| 1x7168x18432 | 531.982 | gemm_nt 528.483 + silu_mul 3.499 | 534.680 | −0.50% | 1.490 TB/s（MBU 93.7%） | FAIL（带宽型） |
| 32x7168x2048 bf16 | 64.639 | gate_up_fused 43.754 + gemm_nt 20.885 | 64.344 | +0.46% | 1.377 TB/s（MBU 86.6%） | FAIL（带宽型） |
| 32x7168x2048 fp16 | 65.495 | gate_up_fused 43.481 + gemm_nt 22.014 | 64.853 | +0.99% | 1.359 TB/s（MBU 85.5%） | FAIL（带宽型） |
| **32x5120x1536** | **37.256** | gate_up_fused **24.233** + gemm_nt 13.023 | 40.204 | **−7.33%** | 1.284 TB/s（**MBU 80.8%**） | FAIL（带宽型，报告口径按 MFU 判） |

> 与 §5.1 的本任务 harness `final` 相比，报告值全部落在 ±1.5% 会话漂移带内
> （t512 −0.01%、t4096 −0.59%、t1 −0.43%、t32-bf16 −0.84%、t32-fp16 +0.59%、glm45 +1.52%）；
> glm45 的报告 37.256 µs / MBU 80.8% 与 harness 的 36.698 µs / MBU 82.0% 是同一内核的两次采集
> （单次报告每 case 只采一次，harness 取 3 进程中位）。gate/up launch 的下降（26.97 → 24.23）
> 在两种口径下都成立，是本次采纳的实质收益。

### 10.5 记录与清理

- `perf_records.jsonl` 追加 6 行 `phase=merged, round=4`（`candidate_id=cand2-final`，
  `report_run_id=20261126_113212_605164…`，`msprof_raw_path` 指向报告 artifacts，
  `artifact_path` 为集成包内 perf_opt 文件，sha256 `3c5df0fd…`）。
- `statectl gate 4 --dir examples/shared_expert_mlp_perf3` → `pass: true`（failures 0 / warnings 0）。
- `/tmp/tileops_msprof_*` 已清理。

### 10.6 回滚

把 `history_version/SharedExpertMLPFwdOp_pre_stage4.py` 覆盖回 `perf_opt/SharedExpertMLPFwdOp.py`
即回到 Round 2（`256×256×128/ns3`、无 M 区域分派）；wrapper 的代码无需改动（切换块只是注释更新）。
