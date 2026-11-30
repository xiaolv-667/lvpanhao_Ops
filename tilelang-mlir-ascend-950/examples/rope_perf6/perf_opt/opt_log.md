# `RoPEFwdOp` — Stage 4 调优日志（round 6：整行 chunk = 连续 GM 段，MBU 过 90%）

- 任务：`examples/rope_perf6`（scenario=optimize, mode=full；平台 `ascend-950pr-9579` / `ascend`，单卡）
- 基线（只读）：`examples/rope_perf6/perf_opt/RoPEFwdOp_baseline.py`
  = 生产集成包 round-5 内核 `perf_opt/_rope_positions_kernel.py`，sha256 `8cb04a08…`
- 设计：`examples/rope/_rope_positions_kernel/DESIGN.md`；生产集成包：`examples/TileOPs/tileops/kernels/rope/`
- **交付**：`perf_opt/RoPEFwdOp.py`，sha256 `820c50a1…`（= `perf_opt/RoPEFwdOp_r5_merged.py`，逐字节相同）
- 口径：平台规则 = msopprof `Task Duration(us)`；裁决口径 = **生产 report**
  （`tileops.reporting.cli run --op RoPEFwdOp --prof-mode msprof`）。harness 已改成与生产 report **同一开窗方式**
  （warm-up 5 + 实测 launch，且取 10 个采样中位）；生产 report 本身每个 case 只落 **1 个采样**
  （`metadata.sample_count = 1`，`--aic-metrics=Roofline` 模式下 msopprof 只保留一次迭代），
  所以每臂跑 **2 次独立 report 取中位**。两口径在 b2-2k 上差 <1.5%（round-5 的 harness 是「一次采集一次调用」且无 10 采样中位，
  在该 case 上系统偏高 5.6%，见 §1.5）。
- 环境：`TMPDIR=/workspace`、`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-rope6`、cwd = 任务目录、单卡 0。

---

## 0. 结论先行

| 区域 | case | baseline（生产） | **final（生产）** | Δ | MBU base → final | 目标 | 结果 |
|---|---|---:|---:|---:|---:|---|---|
| 大 | **llama3-8b-b2-2k fp32** | 119.508 | **114.629** | **−4.1%** | 87.8% → **91.5%** | **≥90%** | **✓ 达标** |
| 中 | llama3-8b-prefill-4k bf16 | 66.183 | **62.655** | **−5.3%** | 79.2% → 83.7% | ≥90%（争取）| 相对 −5.3%✓ / 绝对值受按 session 偏慢影响，见 §0.1 |
| 中 | llama3-8b-prefill-4k fp16 | 64.620 | **61.311** | **−5.1%** | 81.2% → 85.5% | ≥90%（争取）| 同上 |
| 中 | gptj-6b-prefill fp16 | 60.490 | **57.113** | **−5.6%** | 69.4% → 73.4% | ≤46.8（尽量）| 未达，剩余受 vec 指令流约束（§1.6）|
| 小 | phi-2-query-only bf16 | 10.069 | 10.311 | +2.4%（同二进制噪声）| 63.6% → 62.1% | — | ✓ 设备码逐字节相同 |
| 小 | llama3-8b-decode-b64 bf16 | 6.134 | **5.823** | **−5.1%** | — | 不回退 | ✓ |
| 小 | gptj-6b-decode-b32 fp16 | 3.656 | 3.730 | +2.0%（交错 A/B：−1.7%，tie）| — | 不回退 | ✓ |

**本轮核心（一句话）**：把三处「列 chunk」都改成**整行**，使每个 block 的 GM tile 成为一个**连续区域**
（q: 4/8 行 × 整行 = 64 KB 单 burst；k: 整行 = 连续），把 b2-2k 的 GM run 从 4 KB 提到 16 KB、并把
cos/sin 表的重复 gather 从 5 份降到 2 份 —— b2-2k 121.3 → **114.6 µs**，MBU **88.2% → 91.5%**。

### 0.1 关于 prefill 「±10% 的 session 偏差」（必须和读数一起看）

同一份 baseline 二进制在本任务不同 session 的 prefill-4k bf16 读数：**66.2 / 66.1**（本轮两次 report）与历史
**59.9 / 61.2 / 62.0 / 65.0**（round-5 的 5 次）——跨 run 就有 59.9–66.2 的 10% 摆动，而 b2-2k 的同批读数只有
119.5 vs 历史 120.2（0.6%）。因此 prefill 只能用**同 session 相对量**裁决：本轮 report 同 session baseline 66.18 →
final 62.66（−5.3%），交错 A/B（3 对，方向全一致）−6.3%。若把 −5.3% 投影到历史 baseline 59.9，则约 **56.7 µs /
93.7% MBU**——这是**投影**而非实测，故不写进 Final 表。b2-2k 的达标结论不受此影响（两种口径、四个独立采集一致）。

---

## 1. 诊断章节（改之前的第一步，先证据后手段）

### 1.1 b2-2k fp32 的逐管道分解（baseline，`profiles/prod/diag_base_b2_r0/`）

`PipeUtilization.csv` 对全部 block（640 块 × 10 次采集）求均值：

| case | blocks | aiv_time/块 | vec | scalar | mte2 | mte3 | mte2_active_bw/核 | T_op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| b2-2k fp32 baseline | 640 | 9.89 µs | 5.10 (0.517) | 0.53 (0.054) | **6.74 (0.688)** | 1.53 (0.156) | 18.8 GB/s | 121.3 |
| b2-2k fp32 **final** | **256** | 19.67 µs | 7.35 (0.392) | 0.78 (0.041) | **15.08 (0.740)** | 7.69 (0.370) | 19.1 GB/s | 114.6 |

`Memory.csv` 每次 launch 的主存计数：

| case | read_main | write_main | GM→UB | 差额（= cos/sin 表 gather） |
|---|---:|---:|---:|---:|
| baseline | 90.3 MB | 80.0 MB | 80.2 MB | **10.1 MB（占 payload 6.3%）** |
| final | 84.2 MB | 80.0 MB | 80.1 MB | **4.1 MB（2.6%）** |

结论：b2-2k 是 **mte2/mte3 带宽型**（vec 只占块时间 39–52%），不是计算型；唯一的“多余流量 + 多余指令”是
**同一张表被每个列 chunk 各 gather 一遍**（5 个 chunk ⇒ 5 份；整行后 2 个 chunk ⇒ 2 份）。

### 1.2 生成码（`bench_prod.py --dump-src` → `profiles/src/*.cce`）

b2-2k baseline（`RoPEFwdOp_baseline_llama3-8b-b2-2k-float32.cce`，170 行）：

- q tile 的 DMA：`asc_copy_gm2ub_align(dst, src, min(4,rows), 4096, …, 16384, 4096)` ⇒ **4 个 4 KB burst，间隔 16 KB**
  （列 chunk = 8 heads = 1024 元素 = 4 KB）。
- k tile 的 DMA：`(…, 1, min(4,…)*4096, …)` ⇒ 因为 key 整行只有 4 KB，4 行天然连续，已被合成**一条 16 KB**。
- 旋转：`main_kernel_simd_vf_0`，每行 `2 vlds_norm(cs,sn) + 8 heads ×(2 vlds_norm + vmul×2 + vsub + vadd + 2 vsts_norm)`
  = **66 条/行**，每个子块 4 行 = 264 条（64 lane = 256 B/条）。
- 表 gather：独立的 **SIMT VF**（`main_kernel_simt_vf_0`），每线程 4 次 `float2`（8 B）GM 读 → 每 lane 16 B，256 线程覆盖
  32 行 × 64 列。
- 每个子块之间 `asc_sync_notify/wait(PIPE_MTE2→PIPE_V)`、`(PIPE_V→PIPE_MTE3)` 各一对；`num_stages=3` 只做
  buffer 多版本，不改变「本例 load→vec→store」的依赖结构。

⇒ **块内 GM run 长度**（可直接对照 round-3 的 `_dq_land` 结论，768 B→12 KB 使有效带宽 1.447→1.51 TB/s）：
b2-2k baseline 的 q 侧只有 **4 KB**，而整行 chunk 后变成 **16 KB 且 4 行连续（单 64 KB 区域）**。

### 1.3 单点 ablation：表 gather 的份额（诊断分支，非合法 kernel）

`_SKIP_TBL=1`（把 `cos/sin` 换成常量 1/0，其余不变，`perf_opt/RoPEFwdOp_r1_abl_notbl.py`）：

| case | baseline | 去掉表 gather | 差 |
|---|---:|---:|---:|
| **b2-2k fp32** | 121.30 | **112.57** | **−8.7 µs = −7.2%** |
| gptj-6b-prefill fp16 | 60.97 | 50.79 | −10.2 µs = −16.7% |

b2-2k 去掉表后的 112.6 µs 与 §1.4 的纯拷贝地板 112.4 µs **重合** ⇒ 表 gather 就是 b2-2k 与地板之间的**全部**差距。
（这两个数字只用于归因，不进入交付：`_SKIP_TBL=0`。）

### 1.4 「RoPE 自己形态」的纯流式地板（交付 ①；`experiments/probe_stream.py`）

探针 = 同 shape/同 tiling/同 dtype 的 `T.copy` GM→UB→GM（无 gather、无算术），生产协议采集：

| 形态 | tiling | 搬移字节 | T_floor | 有效带宽 | MBU 上限 = BW/1.6 |
|---|---|---:|---:|---:|---:|
| **b2-2k fp32**（q 4096×4096 fp32 + k 4096×1024）| chunk 1024（4 KB run）| 167.8 MB | 112.43 µs | **1.492 TB/s** | 93.3% |
| 同上 | chunk 2048 | 167.8 MB | 111.54 | 1.504 | 94.0% |
| 同上 | chunk 4096（整行，单 64 KB 区）| 167.8 MB | **112.26** | 1.494 | 93.4% |
| 同上 | chunk 4096, bt8 | 167.8 MB | 113.14 | 1.483 | 92.7% |
| prefill-4k 16-bit | chunk 4096, bt8, step16 | 84.0 MB | **56.48**（bf16）/ 56.34（fp16）| 1.485 / 1.489 | 92.8% |
| gptj 16-bit（2048×4096 ×2）| chunk 4096, bt2, step4 | 67.1 MB | **49.07** | 1.368 | 85.5% |

**判定：90% 对 b2-2k 物理可达**（需要 ≤118.0 µs；地板 112.3–112.4 µs，上限 93.3–94.0%，余量 4–5%）。
与上一任务 `_dq_land` 的纯读 1.53 / 读写平衡 1.512 TB/s 一致（本轮同族地板 1.49–1.50，差在 fp32 的 16 KB 行跨度）。
gptj 形态的地板本身只有 1.368（小 shape + 16-bit 行宽 8 KB），**其 MBU 上限即 85.5%**，46.8 µs 的 90% 目标对该形态不可达。

### 1.5 测量口径的统一（本轮重要修正）

round-5 的 harness 每次采集只包 **1 次** launch（无中位），b2-2k 读 127.5 µs；生产 report 读 120.4 µs —— **5.6% 的系统偏差**。
本轮把 harness 改成同样的开窗方式并取 **10 个采样中位**（`bench_prod.py`），b2-2k baseline 随即读 122.3/122.5/122.9
（交错 A/B 三对）与 121.3（diag），生产 report 读 119.8/119.2 —— 差距缩到 1.5% 以内，且**同向**。
生产 report 侧每个 case 只落 1 个采样（`metadata.sample_count = 1`），故其不确定性用「每臂 2 次独立 report 取中位」压掉。

### 1.6 16-bit 路径的两个旧结论：一个被证实、一个被否证

- **否证**：「fp16 比 bf16 多 8 pt MBU 差」不是指令序列差异。两份生成码 **除类型拼写外逐行相同**
  （`vlds_unpack+vcvt(PART_EVEN) ×2 + 4 arith + 2×(vcvt+vsts_pack_b32)`，10 条/head-row），
  `diff` 只有 `bfloat16_t ↔ half`。round-6 用同一 tiling 后 bf16 58.59 / fp16 58.08（harness）——**两者收敛**。
  round-5 观察到的 80.7% vs 88.7% 是**旧 tiling 下 mtE/vec 交叠比例不同 + run 间摆动**。
- **证实**：16-bit 路径是 **vec-pipe 型**。final 的 prefill 块画像：`vec 5.04 µs (0.862)`、`mte2 2.65 (0.451)`、
  `mte3 0.71 (0.120)`。即 86% 的块时间压在向量管上（fp32 精确旋转需要 10 条/head-row，无法再省），
  所以 16-bit 的 MBU 上限≈ BW/1.6 只有在 vec 完全被 DMA 掩盖时才可达；当前是「vec 主导、DMA 已让位」。
  ⇒ prefill 想再上 90% 只能改**数值口径**（16-bit 算术 = 精度风险，L1 不允许），本轮不做。

---

## 2. Iteration Log

每轮都从**已合并的 current best** 派生分支，每支只改一个主要点；`≤3%` 的差异一律走交错 A/B
（`.agents/tools/ab_test.py`，3 对，交替顺序）。

### Round 1 — b2-2k fp32：列 chunk 加宽到整行（current best = round-5 内核）

**候选优化点**：(a) 列 chunk 1024 → 2048（8 KB run，2+1 chunk）；(b) 列 chunk → **整行** 4096（16 KB run，1+1 chunk，
每个 tile 是**一个连续 GM 区**，表 gather 5→2 份）；结构参数（bt / step / stages / tab_vec）各自单独一支。

**候选 vs current best（平台测量，生产协议，b2-2k fp32）**

| candidate | T_op (µs) | vs best | blocks | q GM run | vec/块 | mte2/块 | 表读/launch | L0 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| current best（baseline） | 121.295 | — | 640 | 4 KB | 5.10 (0.517) | 6.74 (0.688) | 10.1 MB | 13/13 |
| （诊断）无表 ablation | 112.567 | −7.2% | 640 | 4 KB | — | — | 0 | 不合法 |
| r1-wide-2048 | 120.133（113.4–128.1 双峰）| −0.9% | 384 | 8 KB | — | — | 6.3 MB | — |
| **r1-wide-4096** | **114.161** | **−5.9%** | 256 | **16 KB** | 7.35 (0.392) | 15.08 (0.740) | **4.1 MB** | **13/13 ✓** |
| r1-wide-4096-stages2 | 115.809 | −4.5% | 256 | 16 KB | — | — | 4.1 MB | — |
| r1-wide-4096-bt8 | 117.278 | −3.3% | 256 | 16 KB | — | — | 4.1 MB | — |
| r1-wide-4096-bt2-stages4 | 114.665 | −5.5% | 256 | 16 KB | — | — | 4.1 MB | — |
| r1-wide-4096-step64 | 121.716 | +0.3% | 128 | 16 KB | — | — | 4.1 MB | — |
| r1-tabvec8（gather 32 B/lane）| 133.494 | **+10.1%** | 640 | 4 KB | — | — | 10.1 MB | — |

- **交错 A/B（3 对，b2-2k）**：baseline 122.323 / 122.514 / 122.874 ↔ wide-4096 114.195 / 114.142 / 114.165
  ⇒ **−6.8%，3 对方向一致，verdict=B_better**（`perf_opt/ab_b2.json`）。
- 交付形态取 bt=4 / step=32 / stages=3（blocks 256 = 4.6 波）；bt2-stages4 与它落在噪声内，取更简单的前者。
- `tabvec8` 是**负向实证**：把表 gather 的每 lane 宽度从 16 B 提到 32 B 反而 +10%（gather 的槽位/合并比算术更敏感）。

### Round 2 — prefill-4k 16-bit：整行 chunk，但块步长要兼顾 decode

**候选 vs current best（生产协议；bf16 / fp16 / decode-b64）**

| candidate | bf16 (µs) | fp16 (µs) | decode b64 (µs) | blocks(prefill) | L0 |
|---|---:|---:|---:|---:|---|
| current best（baseline，chunk 2048，bt8，step32）| 64.866 | 65.955 | 6.025 | 384 | 13/13 |
| r2-pre-4096-bt4-step32 | 60.270 | 61.495 | — | 256 | 13/13 ✓ |
| r2-pre-4096-bt8-step32 | 58.586 | **58.080** | **7.883 ✗** | 256 | 13/13 ✓ |
| r2-pre-2048-bt8 | 66.675 | 65.012 | 5.862 | 384 | — |
| **r2-pre-4096-bt8-step16** | 60.659 | — | **5.764** | 512 | **13/13 ✓（交付）** |
| r2-pre-4096-bt8-step24 | 57.336 | — | 6.424 | 342 | 未取 |
| r2-pre-4096-bt8-step8 | 74.626 | — | 4.559 | 1024 | — |
| r2-pre-4096-bt4-step8 | 74.336 | — | 4.233 | 1024 | — |
| r2-pre-4096-bt4-step32（第二形态）| 60.703 | — | 7.978 | 512 | — |

**交错 A/B（prefill bf16 / decode b64）**

| 对比 | A（baseline）| B（候选）| 相对 | verdict |
|---|---:|---:|---:|---|
| prefill bf16：baseline vs step32 | 64.042 | 58.324 | **−8.9%** | B_better |
| decode b64：baseline vs step32 | 5.875 | 7.842 | **+33.5%** | **A_better** |
| prefill bf16：baseline vs step16 | 65.446 | 61.305 | **−6.3%** | B_better |
| decode b64：baseline vs step16 | 5.943 | 5.864 | −1.3% | **tie** |

- 取舍机理：step=32 时 decode（64 token）只剩 `64/32 ×(1+1)=4` 个 block ⇒ 7.88 µs；step=16 保留 8 块 ⇒ 与 baseline 持平。
  **一个二进制、tokens 是动态符号**，无法按 tokens 选择 tiling（编译期才允许分派），故取 step=16：
  prefill 拿 −6.3%，decode 不回退。step=24（nsub=3，prefill 57.34，最好的 prefill 读数）因 decode +6.5% 被否。
- `nsub=1`（step8）在 prefill 上 −15%（无流水），round-5 记录的 `nsub=1` 数值缺陷本轮未复现（未采用）。

### Round 3 — gptj-6b-prefill（16-bit 交错对）：整行 chunk + 4 行块步长

表 gather 的份额先量：`_SKIP_TBL=1` ⇒ 60.97 → **50.79 µs（−16.7%）**，仍是最大单项。

| candidate | gptj prefill (µs) | gptj decode b32 (µs) | decode blocks | L0 |
|---|---:|---:|---:|---|
| current best（chunk 2048，step8，bt4） | 60.971 | 3.49 | 16 | 13/13 |
| r5-gptj-full-step8-bt4 | **50.197** | 4.416 ✗ | 8 | 13/13 ✓ |
| r5-gptj-full-step8-bt2 | 53.773 | 4.334 ✗ | 8 | — |
| **r5-gptj-full-step4-bt2** | 57.058 | **3.487** | **16** | **13/13 ✓（交付）** |
| 交错 A/B：baseline ↔ 交付形态（b32）| — | 3.787 ↔ 3.721 | 16 | **tie（−1.7%）** |

gptj 拿 −6.4%，decode b32 与 baseline 持平（A/B tie）。80% 的潜在收益（50.2 µs）需要 8 块 decode，故放弃。

### Round 4 — 核内合并（同一个 `@T.prim_func`，全部编译期按几何选择）

三条路径互不重叠（fp32-wide / 16-bit NeoX / 16-bit 交错对），合并后**全量复测**：

| workload | r4-merged（harness）| 说明 |
|---|---:|---|
| b2-2k fp32 | 114.386 | 与 r1-wide-4096 一致 |
| prefill bf16 / fp16 | 60.276 / 61.828 | 与 r2-pre-4096-bt8-step16 一致 |
| gptj prefill / b32 | 61.727 / 3.490 | gptj 尚未合并（本轮 r4 未含），设备码与 baseline 相同 |
| phi / decode b64 | 10.310 / 5.802 | phi 设备码逐字节相同 |
| 精度 | L0 13/13、L1 7/7、L2 3/3、boundary 11/11 | max_diff 4.77e-07（与基线相同，来自 fp32 例）|

合并 gptj 后 = `r5-merged-all`（交付），同一全量复测（每例 2 次采集取中位）：

| workload | r5-merged（harness，2 次）| 设备码 vs baseline |
|---|---:|---|
| b2-2k fp32 | 114.571 / 114.358 | 变了（预期）|
| prefill bf16 | 61.421 / 61.818 | 变了（预期）|
| prefill fp16 | 61.565 / 61.496 | 变了（预期）|
| gptj prefill | 58.066 / 56.999 | 变了（预期）|
| phi | 10.329 / 10.396 | **逐字节相同**（`diff` 0 行）|
| decode b64 | 5.635 / 5.916 | 变了（预期）|
| gptj b32 | 3.321 / 3.841 | 变了（预期，A/B tie）|
| 精度 | **34/34**（L0 13 + L1 7 + L2 3 + boundary 11）| 与基线 max_diff 相同 |

### Round 5 — final：生产 report 裁决（每臂 2 次独立 report）

| 采集 | 路径 |
|---|---|
| baseline run1 / run2 | `reports/tileops/20261127_041432_870521_RoPEFwdOp` / `…_042247_077509_…` |
| final run1 / run2 | `reports/tileops/20261127_041112_878256_RoPEFwdOp` / `…_042037_360116_…` |

逐次样本（µs，Task Duration 中位）：

| workload | baseline r1 / r2 | final r1 / r2 |
|---|---|---|
| b2-2k fp32 | 119.799 / 119.216 | 114.596 / 114.662 |
| prefill bf16 | 66.225 / 66.141 | 62.636 / 62.673 |
| prefill fp16 | 65.602 / 63.638 | 61.782 / 60.840 |
| gptj prefill | 60.876 / 60.103 | 57.131 / 57.094 |
| phi | 10.053 / 10.084 | 10.334 / 10.287 |
| decode b64 | 6.229 / 6.039 | 5.826 / 5.819 |
| gptj b32 | 3.693 / 3.619 | 3.789 / 3.670 |

同二进制 repeat 差 ≤1.2%，两臂之间的差（−4.1…−5.6%）远大于噪声；phi / gptj-b32 的 +2% 属于同二进制噪声
（phi 设备码逐字节相同；b32 交错 A/B 为 tie）。

### 中止条件

**success**（主导 case 达标 + 其余不回退）；预算：本轮 26 个实验分支（`max_experiments=30`），未触发 plateau。

---

## 3. Final Summary

最终候选 `r5-merged-all` = `perf_opt/RoPEFwdOp.py`（sha256 `820c50a1…`，与 `perf_opt/RoPEFwdOp_r5_merged.py`
逐字节相同）。final 记录全部来自该文件装入生产 `perf_opt/` 后的两次 report（`status=passed`、correctness 34/34），
baseline 为**本任务内**对 round-5 内核（sha `8cb04a08…`）的两次 report；表中为各自两次的中位。

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-b2-2k-float32 | 119.508 | 114.629 | r5-merged-all |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-prefill-4k-bfloat16 | 66.183 | 62.655 | r5-merged-all |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-prefill-4k-float16 | 64.620 | 61.311 | r5-merged-all |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | gptj-6b-prefill-float16 | 60.490 | 57.113 | r5-merged-all |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | phi-2-query-only-bfloat16 | 10.069 | 10.311 | r5-merged-all |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-decode-b64-bfloat16 | 6.134 | 5.823 | r5-merged-all |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | gptj-6b-decode-b32-float16 | 3.656 | 3.730 | r5-merged-all |

`achieved`（report 列，MBU 见 §0 表）：b2-2k 1.4045 → **1.4635 TB/s**（MBU 87.8% → **91.5%**）；
prefill 1.268→1.340、1.299→1.368；gptj 1.110→1.175；phi 1.017→0.993；decode b64/total 无带宽指标。

### 精度（smoke / 全量）

benchmark 7 例全为 `tune`（manifest 无 smoke/skip 标记）。交付件分层精度：**L0 13/13、L1 7/7、L2 3/3、boundary 11/11
= 34/34**（在最终文件 `perf_opt/RoPEFwdOp.py` 本身上重跑：`perf_opt/logs/final/all_levels_final.log`），
`max_diff=4.76837e-07`（与基线逐位相同，来自 fp32 例）；生产 report correctness **34/34**、
`Avg Max Abs Error 5.02e-08`、`invalid_*`=0。dtype/容差/契约/golden 未改动。

### 逐 case 的物理证据（是否还有余量）

| case | final | 同形态纯拷贝地板 | 距地板 | MBU 上限 | 结论 |
|---|---:|---:|---:|---:|---|
| b2-2k fp32 | 114.6 | 112.3 | +2.1% | 93.3% | 已贴近地板；再要提升必须减少表读（已降到 2 份）或改数值口径 |
| prefill-4k 16-bit | 62.7 | 56.5 | +11% | 92.8% | vec 管占用 86%（§1.6），剩余差额是 10 条/head-row 的精确旋转指令 |
| gptj-prefill 16-bit | 57.1 | 49.1 | +16% | **85.5%** | 该形态到 90%（46.8 µs）**物理不可达**（地板 1.368 TB/s）|

---

## 4. 交付件结构（`perf_opt/RoPEFwdOp.py`）

factory 内新增的模块级 tunable（全部**编译期**按 `dtype / neox / head_size / rotary_dim` 选择；无运行期分派、
无 Python factory/wrapper/op 层改动）：

```
# fp32 "wide" NeoX（b2-2k）
_HPC_ELEMS_WIDE=4096  _TILE_ELEMS_WIDE=16384  _BUDGET_MULT_WIDE=4
_BT_WIDE=4  _STEP_WIDE=32  _NUM_STAGES_WIDE=3  _TAB_VEC_WIDE=4
# 16-bit NeoX（prefill-4k / decode-b64）
_HPC_ELEMS_PRE=4096  _BT_ROT=8  _TILE_ELEMS_PRE=32768  _STEP_PRE=16
# 16-bit 交错对（gptj）
_HPC_ELEMS_ILV=4096  _TILE_ELEMS_ILV=16384  _STEP_ILV=4  _BT_ILV=2
```

适用条件（不满足即回落原路径，契约不变）：
`simd_rot` = NeoX ∧ `rotary_dim/2 % 64 == 0`（fp32 走 wide 分支，16-bit 走 `_BT_ROT` 分支）；
`simd_ilv` = 非 NeoX ∧ 16-bit ∧ `2*half ≤ 64` ∧ `dim ≥ 64` ∧ `(dim·itemsize)%32 == 0`；
`simd_shift`（phi）= NeoX ∧ 16-bit ∧ `half % 64 != 0` ∧ 同上（本轮**未改动**）。

通用规则（本轮结论，已回写 pattern-library）：**当列 chunk 等于该张量的整行宽度时，tile 成为连续 GM 区域**
（行跨度 == chunk 宽度），DMA 退化为单条大 burst；只要块数仍 ≥ 2–4 波，这就是该形态的最优搬运几何。

---

## 5. Skill Retrospective

### 5.1 流程发现

1. **「先测这个形态的纯拷贝地板」必须是第一动作**：本轮 6 个探针（§1.4）在动手前就给出了三条互不相同的上限
   （fp32 93.3% / 16-bit 92.8% / gptj 85.5%），直接避免了在 gptj 上追求 90% 的死路，也给 b2-2k 的 90% 目标提供了
   「可达」的量化背书。建议 skill 把「同形态流式地板探针」列为 Phase 1 的固定项（与 baseline 采集同批）。
2. **harness 口径必须与裁决口径同协议**：round-5 的「一次采集一次调用」在生产口径上系统性 +5.6%，导致 5% 量级的
   结论必须靠 report 复核。本轮把 harness 改成同样的开窗方式（warm-up 5 + 实测 launch）并取 10 采样中位后，两口径差
   ≤1.5%、A/B 与 report 同向。注意**生产 report 自己每个 case 只落 1 个采样**（Roofline 指标模式），所以「同协议」=
   同开窗 + 多采样中位 + 每臂多次独立 report，缺一不可。建议写进 profile-collection.md。
3. **单点 ablation 再一次给出「差距的全部」**：b2-2k 去表后 112.6 µs == 地板 112.4 µs，说明「表重复 gather」
   是唯一剩余项，于是加宽 chunk 的方向一次命中（−5.9%）；而不做 ablation 时很容易去调 step/stages 的噪声。
4. **`nsub` 与「块数」是一对相反的旋钮，动态 shape 无法两全**：16-bit 路径在 prefill（tokens 4096）要 step 32、
   在 decode（tokens 64）要 step 8–16，而 tokens 是动态符号 ⇒ 只能取交集（step 16）。这是**结构性的取舍点**，
   建议 pattern-library 记为一条明规则：*整行 chunk + 动态 tokens 时，块数由「最小 tokens 用例」决定*。
5. **旧结论要按 dtype 复核**：「fp16 比 bf16 慢 8 pt」在本轮被生成码 diff 否证（仅类型拼写不同）。round-5 把它
   归因为「vcvt 舍入路径」是**未实证假设**；正确做法是先 diff 生成码再下结论。

### 5.2 价值点提案（vp_type + 证据三件套）

| id | vp_type | 内容 | 证据 |
|---|---|---|---|
| VP-R6-1 | P | **整行 chunk = 连续 GM 区**：把列 chunk 加到该张量整行宽度，使 tile 的行跨度为 0（连续），DMA 从 N 条 4 KB burst 变为 1 条 64 KB burst，同时把 cos/sin 表重复 gather 减半；b2-2k 121.3→114.2 µs（−5.9%）、prefill 16-bit −5~9%、gptj −6.4% | evidence：`opt_log.md` §1.2/§2；生成码 diff（`profiles/src/*.cce`）；`perf_records.jsonl` 的 r1-wide-4096 / r2-pre-* / r5-gptj-* 行；repro：`knowledge/.../repro/PL-950-rope-whole-row-chunk.py` | toolchain `7a52f2f1…` |
| VP-R6-2 | D | **RoPE 形态流式地板（950PR，读一写一）**：fp32/16 KB 行 1.492–1.504 TB/s；16-bit/8 KB 行 1.485–1.489；gptj 小 shape 1.368。翻成 MBU 上限 93.3% / 92.8% / 85.5% | evidence：`profiles/probe/*`、`experiments/probe_stream.py`；repro：同文件 + `perf_opt/profiles/probe/*/OpBasicInfo*.csv` | 同上 |
| VP-R6-3 | D | **RoPE 的表 gather 份额（fp32 b2-2k）= 7.2%，且与「列 chunk 数」线性**（5 chunk ⇒ 10.1 MB/launch；整行 2 chunk ⇒ 4.1 MB）；gptj 当前形态仍占 16.7% | evidence：`r1_abl_notbl`（121.30→112.57）、`r3_abl_gptj`（60.97→50.79）、`Memory.csv` 的 read_main | repro：见 opt_log §1.3 |
| VP-R6-4 | D | **16-bit NeoX 路径是 vec-pipe 型**（vec ratio 0.862 @ final），其 MBU 上限受 10 条/head-row 的精确旋转限制；想上 90% 只能改 16-bit 算术（精度风险），不是 tiling 问题 | evidence：`profiles/prod/diag_r5_merged_llama3-8b-prefill-4k-bfloat16_r0/PipeUtilization*.csv` | — |
| VP-R6-5 | R | **harness 必须与生产裁决口径同协议**（launch-count/warm-up 一致）；跨口径比较会引入 5% 级系统偏差，足以翻转 <5% 的采纳决策 | evidence：round-5 harness 127.5 vs report 120.4；本轮对齐后 122.5 vs 119.8 | repro：`experiments/bench_prod.py` | 
| VP-R6-6 | C | CASE 索引：RoPE round-6「整行 chunk + 块步长与动态 tokens 的取舍」完整案例（含三种 dtype 路径、地板探针、逐轮 A/B）| evidence：本文件 | repro：`examples/rope_perf6/perf_opt/` |

### 5.3 回写 pattern-library（本轮已完成）

- `knowledge/constants.md`：`CONST-950-rope-stream-floor`（三形态地板 1.492/1.485/1.368 TB/s + MBU 上限）、
  `CONST-950-rope-table-gather-share-r6`（fp32 b2-2k 7.2%，随 chunk 数线性 10.1→4.1 MB）。
- `knowledge/patterns-950pr-verified-forms.md`：`PL-950-rope-whole-row-chunk`（含 before/after 最小 diff 与机制说明）。
- repro：`knowledge/repro/PL-950-rope-whole-row-chunk.py`（自包含探针：同一 shape 下 chunk=1024 vs 整行，断言带宽差）；
  两条 CONST 条目登记 `repro: repro/PL-950-rope-whole-row-chunk.py`（同一脚本产出其数据），已在本机跑通。

---

## 6. 生产包核对、清理与状态

| 项 | 值 |
|---|---|
| 生产集成包路径 | `examples/TileOPs/tileops/kernels/rope/rope/rope_kernel/perf_opt/_rope_positions_kernel.py` |
| 本轮安装/还原 | 裁决时两次装入 `RoPEFwdOp.py`（sha `820c50a1…`）；结束时**已还原**为 round-5 内核 sha `8cb04a08…`（校验通过）|
| 备份 | `history_version/_rope_positions_kernel_pre_r6.py`，sha256 `8cb04a08…` |
| wrapper / op / manifest / test / bench | **未改动**（工厂签名不变：`_rope_positions_kernel(...)` / `_build(..., units_per_block=2048, staged=False)` / `_UNITS_PER_BLOCK=2048`）|
| 接口核对 | `inspect.signature` 与 round-5 完全一致（bench_prod/launch_op 均走 `_build` + `_launch`）|
| 清理 | `/tmp/tileops_msprof_*` 已清理；msopprof 输出全部落在 `perf_opt/profiles/`（约 1.4 GB，见 `du`）|

原始证据：`perf_opt/profiles/prod/**`（每分支的 OpBasicInfo/PipeUtilization/Memory CSV）、`perf_opt/profiles/probe/**`
（地板探针）、`perf_opt/profiles/src/*.cce`（生成码）、`perf_opt/ab_*/`（交错 A/B 原始采集）、`perf_opt/logs/**`。

---

## 7. 生产采纳（Stage 5 前的一次单算子验收）

**采纳动作**（只动集成包的 `perf_opt/` 一处 + 备份；op / manifest / test / bench / wrapper 未改动）：

| 项 | 值 |
|---|---|
| 集成包路径 | `examples/TileOPs/tileops/kernels/rope/rope/rope_kernel/perf_opt/_rope_positions_kernel.py` |
| 采纳前（= round-5 内核） | sha256 `8cb04a0889a5ac376154ecbe7c7716b7d686075068900cdef3fc32446dc036fa`（与任务状态记录的基线一致）|
| 备份 | `history_version/_rope_positions_kernel_pre_r6.py`，sha256 `8cb04a08…`（与采纳前逐字节相同）|
| 覆盖来源 | `examples/rope_perf6/perf_opt/RoPEFwdOp.py`，sha256 `820c50a16758ddc79021abbec656f199aae90bd2ef6c11a578f90e0bc8929363`（覆盖后 `cmp` 与源文件逐字节相同）|
| wrapper | **无改动**（`rope.py` 已 `from .rope_kernel.perf_opt._rope_positions_kernel import …`）；`git status` 中 rope 目录只有该 perf_opt 文件与两份备份 |

**接口核对**（`inspect.signature`，与 round-5 完全一致）：

```
_rope_positions_kernel(query_heads, key_heads, head_size, rotary_dim, max_position,
                       dtype, position_dtype, offset_dtype, neox, rot_vec, tail_vec, row_vec)
_build(query_heads, key_heads, head_size, rotary_dim, max_position, dtype,
       position_dtype, offset_dtype, neox, units_per_block=2048, staged=False)
_UNITS_PER_BLOCK = 2048
生效 tunable: _HPC_ELEMS_WIDE=4096 _BT_WIDE=4 _STEP_WIDE=32 _HPC_ELEMS_PRE=4096
             _BT_ROT=8 _STEP_PRE=16 _HPC_ELEMS_ILV=4096 _BT_ILV=2 _STEP_ILV=4 _SKIP_TBL=0
```

**回归**：`pytest tests/ops/test_rope.py -q`（cwd `examples/TileOPs`）→ **34 passed**, 4.61 s
（`perf_opt/logs/production/pytest_adopt_r6.log`）。

**单算子报告（两次独立）**：`TILEOPS_TASK_DIR=…/examples/rope TMPDIR=/workspace … reporting.cli run --op RoPEFwdOp --prof-mode msprof`

| run | run_id | status | correctness |
|---|---|---|---|
| 1 | `20261127_043436_065994_RoPEFwdOp` | passed | 34/34 |
| 2 | `20261127_043800_295820_RoPEFwdOp` | passed | 34/34 |

逐 case（`run.json` 的 `acceptance.t_op_us` / `roofline_bytes` / `achieved_tbps`；MBU = achieved_TB/s ÷ 1.6，
与题面口径一致；两次各自采样数 `sample_count=1`，表中给两次的值与中位）：

| case | bytes | T_op run1 / run2 | 中位 | eff TB/s run1 / run2 | **MBU run1 / run2（中位）** | 期望 | Δ vs round-6 final |
|---|---:|---:|---:|---:|---:|---|---:|
| **llama3-8b-b2-2k fp32** | 167.80 MB | **114.117 / 114.183** | **114.150** | 1.470 / 1.470 | **91.90% / 91.85%（91.88%）** | ≥90% | −0.4% |
| llama3-8b-prefill-4k bf16 | 83.92 MB | 61.533 / 61.156 | 61.344 | 1.364 / 1.372 | 85.24% / 85.76%（85.50%）| ≈62.7 | −2.1% |
| llama3-8b-prefill-4k fp16 | 83.92 MB | 61.806 / 61.064 | 61.435 | 1.358 / 1.374 | 84.86% / 85.89%（85.37%）| ≈61.3 | +0.2% |
| gptj-6b-prefill fp16 | 67.13 MB | 57.616 / 57.675 | 57.645 | 1.165 / 1.164 | 72.82% / 72.74%（72.78%）| ≈57.1 | +0.9% |
| phi-2-query-only bf16 | 10.24 MB | 10.454 / 10.381 | 10.418 | 0.980 / 0.987 | 61.24% / 61.68%（61.46%）| ≈10.3 | +1.0%（设备码逐字节相同）|
| llama3-8b-decode-b64 bf16 | 1.31 MB | 5.676 / 5.874 | 5.775 | 0.231 / 0.223 | 14.44% / 13.95%（14.19%）| ≈5.8 | −0.8% |
| gptj-6b-decode-b32 fp16 | 1.05 MB | 3.480 / 3.725 | 3.603 | 0.301 / 0.282 | 18.84% / 17.60%（18.20%）| ≈3.7 | −3.4% |

**b2-2k 达标结论**：两次独立 report 分别 **91.90% / 91.85% MBU（114.117 / 114.183 µs）**，中位 **114.150 µs / 91.88%**，
**均 ≥90%**。与 round-6 final 的 10 采样中位（114.629 / 91.5%）相差 0.4%，与纯拷贝地板 112.3 µs 相差 1.6%。

**其余 case 是否回退：否。** 相对 round-6 final（同二进制、10 采样中位）逐项差 −3.4%…+1.0%，
其中 phi（+1.0%）与 gptj-b32（−3.4%）的设备码与基线相比未变或只差 ILV 分块（交错 A/B tie），属单采样噪声。
相对 round-6 之前的基线（同 session、两臂各 2 次 report 中位）：b2-2k −4.5%、prefill bf16 −7.3%、fp16 −4.9%、
gptj −4.7%、decode-b64 −5.9%、gptj-b32 −1.5%、phi +3.5%（同二进制噪声）。

**记录**：以上 7 行以 `phase=merged, candidate_id=r6-adopted-production, parent_id=r5-merged-all`
追加进 `perf_records.jsonl`（append-only；final 行保持不变），由 `experiments/emit_adoption_r6.py` 生成。
