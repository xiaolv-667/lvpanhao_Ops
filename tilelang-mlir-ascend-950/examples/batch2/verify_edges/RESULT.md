# 11 算子 边界几何 + 确定性 加固扫描

日期：2026-12-01 · 设备：Ascend950PR_9579（单卡，串行）· 驱动：`sweep.py`
机读结果：`result.json`（129 条几何）· 原始追加日志：`results.jsonl`

**未修改任何 kernel / op / manifest / test / bench**；本目录只新增 `sweep.py`、`RESULT.md`、`result.json`、`results.jsonl`。

---

## 0. 结论（先看这里）

**有失败**，且失败集中在 MLA 两个反向算子；其余 9 个算子全过。

| 结论 | 算子 |
|---|---|
| ✅ 全过（NaN/Inf、确定性、golden 三项都过） | MoEPermuteAlignFwd、SharedExpertMLPFwd、EngramGateConvFwd、EngramGateConvBwd、EngramDecodeFwd、PagedKVCacheWriteFwd、RoPEFwd、SSDChunkCouplingFwd、ChainSpeculativeSamplingFwd（9 个） |
| ❌ 出现失败 | `MLADenseBwdOp`、`MLAVarlenBwdOp` |

三个独立的真实缺陷（都与 3k/4k/8k 生产几何 + pytest 无关地存在）：

1. **`dk` 某个 head 的整块 slab 没有被写** —— 两个 MLA 反向算子都有。
   内存是 `dk = torch.empty_like(k)`（未初始化），未写的 slab 保留分配器里的残留内容：
   多数情况是 bf16 `0x7fff`(=NaN)，偶尔是有限垃圾。**可复现**（固定 seed，5 个独立进程 5/5）：
   - `MLADenseBwdOp`：`S_kv=97, H=127` → `dk[0, :, 126, :]` 全部 18624 格非有限；`S_kv=193, H=127` → `dk[0, :, 27, :]` 37056 格。
   - `MLAVarlenBwdOp`：`q_lens=[1], H=128` → `dk[0, 50, :]` 192 格；`q_lens=[96,97], H=128` → `dk[96:193, 117, :]` 18624 格。
   - 受影响 head 随几何变化（126 / 27 / 50 / 117），**不是"最后一个 head"这种固定规则** ⇒ 调度竞争，而非静态网格算错。
2. **`dq` 不是逐位可复现**（两个 MLA 反向算子，`dk`/`dv` 逐位一致）。
   根因是 `dq_acc` 用 `T.atomic_add` 累加，key-tile 之间加法顺序不固定。
   差异元素数随 tile 数增长：`S=296 → 8`、`S=1056 → 303`、**生产几何 `S=8192 → 415`**；varlen `[4096], H=128 → 162`。
   占总量 1e-5 量级，但"同输入两次运行逐位一致"这条**不成立**。
   ⚠️ 已知全绿的 `S_kv∈{1000..2048}×B{1,2}×H{1,4}`（48/48）只证明了有限性+golden，**没有证明确定性**。
3. 其余 24 条 MLA 几何的 golden 是"marginal"（1–14 个 bf16 元素落在容差带边缘，占比 ≤3.8e-6，见 §4），不是功能错误。

---

## 1. 方法

### 1.1 每条几何断言三件事

| # | 断言 | 实现 |
|---|---|---|
| 1 | **无 NaN / Inf** | 每个输出张量（含 in-place 被改写的 cache pool；MLA 的 `dq/dk/dv`）逐元素 `isfinite`；非有限时记录坐标跨度（哪个 head、哪些行） |
| 2 | **确定性** | 同一输入、同一进程内重复调用，输出按**原始字节**比较（NaN==NaN 成立）。默认每个 seed 跑 2 次；MLA 两个反向算子每 seed 跑 6 次（该缺陷间歇，2 次不够） |
| 3 | **golden** | 算子自带参考：`Workload.ref_program`（Engram/RoPE/Paged/Chain/SharedExpert）、`ssd_chunk_coupling_fwd_ref`（SSD）、route-等价结构判定（MoE）、contract-aligned fp32 反向（MLA）。容差直接抄 `tests/ops/*.py`，不新造 |

两个 seed：`20261201`、`20261202`（`torch.manual_seed` + `dev.manual_seed_all`）。

### 1.2 为什么 MLA 用 contract-aligned 参考而不是 `Workload.ref_program`

`MLADenseBwdWorkload.ref_program` 用 `delta = Σ_j P_j (do·v_j)`（fp32）；算子 `_delta_kernel` 用
`delta = rowsum(o*do)`（从 bf16 的 `o` 算）。两者数学等价，但在"可见 key 很少"的行上数值不等。
实测：小 S 用 legacy 参考会固定多出 2 个超带元素（`dv`），换成 contract 参考后消失。
所以 **判据用 contract 参考**，legacy 的对比结果作为诊断保存在 `result.json` 的 `golden_extra` 里。

### 1.3 "marginal" 规则（不隐藏问题，也不误报）

bf16 输出 + fp32 参考 + 严格 `allclose`，在 10⁶ 量级元素上只有 1–14 个元素超带，且每个都只超 1 个输出 dtype 的 ulp —— 这是**带边效应**。
判定：`n_bad/numel > 1e-5` → `fail`；否则 `marginal`（状态记为 `warn`，**不算通过**）。
`result.json` 里 `golden.ok` 是**严格**结果，`golden_verdict`/`golden_bad_frac` 是上述分级，两者都保留。

### 1.4 几何怎么来的

从各 kernel 的 tile 常量出发，取 `S = k·块 + d`（`d ∈ {0,±1,±8,±16,±32,±64}`）：

| 算子 | 块常量（来源） | 扫描轴 |
|---|---|---|
| MLA dense | `_BN=96`（key 行）, `_BM=64`（query 行）, `PERSIST_CORES=28` | `S_kv` 96/97/100/112/160/192/193/296/1056；`H` 4/127/128/100 |
| MLA varlen | `BLOCK_N=96`, `HEAD_SLAB=32`, grid 上限 65535 | `q_lens` 1/96/97/100/193/`[96,1,96]`/`[97,100]`/`[0,96]`；`H` 4/128/127 |
| MoE permute | `block_size=64` | tokens 0/1/64/65/72/96/128/129；experts 1/7/129/256/384 |
| SharedExpert | `block_m=128`, `block_n=256`, `block_k=64` | T 1/127/128/129/136/144/192/256；hidden 1024/1032/1088；ffn 512/520/768 |
| Engram fwd/bwd | `ALIGNMENT=256`（d 补齐）, grid=(seq_len, M) | d 256/264/512/768/1024；M 1/2/3/128；seq 1/8/32/33/64/65/96/127 |
| Engram decode | `ALIGNMENT=256`, `block_m` 批量维 | batch 1/4/64/65/128/129/256；d 256/264/512；d_mem 512/1024/1088 |
| PagedKV write | `block_rows=16`, `block_cols=128`, `page_size` | tokens 0/1/15/16/17/64/65/128/129；slot 边界(-1/页首/页尾/逆序)；fp8 cache；dim 64 |
| RoPE | `units_per_block=2048`, 向量 16B | tokens 1/10/11/31/32/33/64/65；Hq 1/16，Hk 8/None；head_size 64/128；fp32/bf16 |
| SSD coupling | `block_l/block_s/block_n=64` | chunk_len 64/96/128/256；chunks 1/2/3/4/12；G 1/8；N 64/128 |
| Chain sampling | 行 tile 由 (B,N,V) 推 | B 1/2/7/33/63/64/65/128；N 1/3/4；V 1000/1023/1024/1031 |

---

## 2. 总表

| 算子 | 几何数 | NaN/Inf 失败 | 确定性失败 | golden pass/marginal/fail | 最大 golden bad_frac | 判定 |
|---|---|---|---|---|---|---|
| MLADenseBwdOp | 16 | **2** | **2** | 3 / 11 / 2 | 1.5e-3 | ❌ |
| MLAVarlenBwdOp | 16 | **2** | 0 | 1 / 13 / 2 | 1.5e-3 | ❌ |
| MoEPermuteAlignFwdOp | 12 | 0 | 0 | 12 / 0 / 0 | 0 | ✅ |
| SharedExpertMLPFwdOp | 11 | 0 | 0 | 11 / 0 / 0 | 0 | ✅ |
| EngramGateConvFwdOp | 10 | 0 | 0 | 10 / 0 / 0 | 0 | ✅ |
| EngramGateConvBwdOp | 10 | 0 | 0 | 10 / 0 / 0 | 0 | ✅ |
| EngramDecodeFwdOp | 10 | 0 | 0 | 10 / 0 / 0 | 0 | ✅ |
| PagedKVCacheWriteFwdOp | 12 | 0 | 0 | 12 / 0 / 0 | 0 | ✅ |
| RoPEFwdOp | 12 | 0 | 0 | 12 / 0 / 0 | 0 | ✅ |
| SSDChunkCouplingFwdOp | 10 | 0 | 0 | 10 / 0 / 0 | 0 | ✅ |
| ChainSpeculativeSamplingFwdOp | 10 | 0 | 0 | 10 / 0 / 0 | 0 | ✅ |

说明：

- "确定性失败"列只数了本次几何表里 `deterministic_all=False` 的几何。**生产几何的确定性另有补测**（§3.4/§3.5）：
  `dense S=8192 H=4 → dq 415`、`varlen [4096] H=128 → dq 162`，这两条不在上表内，但同样算失败。
- `S=193 H=127` 那条是 NaN 失败却字节一致 —— 未写的 slab 一旦被池里的 NaN 填满，后续每次调用都读到同一片 NaN，
  反而"逐位一致"。所以**不能只靠确定性检测这类缺陷**，必须有 NaN/Inf 断言。
- golden 列（pass/marginal/fail）与状态列（pass/warn/fail）不等，是因为"确定性失败"的两条几何其 golden 只是 marginal。

---

## 3. 失败项详表与复现

### 3.1 复现前置（很重要）

必须在 `examples/TileOPs` 下运行：在仓库根运行时 `import tilelang` 会解析到 `dev root`（`/workspace/tilelang-mlir-ascend-950/build`），
报 `ImportError: TileLang's private TVM Python package is missing`。

```bash
source .agents/platforms/toolchains/ascend/env-950pr.sh
cd examples/TileOPs                       # ← 必须
export TMPDIR=/workspace TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-edges
```

### 3.2 F1 — `dk` 的某个 head slab 未写：MLADenseBwdOp（H=127）

| 几何 | 非有限格数 | 位置 | 复现命令 |
|---|---|---|---|
| `B=1, S_q=S_kv=97, H=127, D_qk=192, D_v=128, bf16, causal` | 18624 = 97×192 | `dk[0, 0:97, 126, 0:192]` 全非有限 | `../batch2/verify_edges/sweep.py --op mla_dense --case "97 H127"` |
| `B=1, S_q=S_kv=193, H=127, ...` | 37056 = 193×192 | `dk[0, 0:193, 27, 0:192]` | `--op mla_dense --case "193 H127"` |

- 对照（同批跑、同进程）：`S=96/192/112/160` 干净。即**尾块**（`S%96≠0`）才触发，且 `d=1` 的尾块最敏感。
- 另有一次观测（本次会话最开始，`S=96, H=4`）：`dk` 有 18432 格非有限（=96×192，一个 head 全灭）且两次运行字节不同。
  其后 12 次/几何、冷 JIT 缓存、NaN 脏池三种方式**均未再复现**。与 F1 同型（单 head slab 未写），
  说明该缺陷的出现依赖调度/内存池状态，不局限于 H=127/128。

**这不是 golden 容差问题**：那 18624 格的值根本不是算子算出来的。

### 3.3 F2 — `dk` 的某个 head slab 未写：MLAVarlenBwdOp（H=128）

| 几何 | 非有限格数 | 位置 | 复现命令 |
|---|---|---|---|
| `q_lens=[1], H=128` | 192 = 1×192 | `dk[0, 50, 0:192]` | `--op mla_varlen --case "H128 q_lens=[1]"` |
| `q_lens=[96,97], H=128` | 18624 = 97×192 | `dk[96:193, 117, 0:192]` | `--op mla_varlen --case "H128 q_lens=[96,97]"` |

- **5 个独立进程、5/5 复现**，head 索引（50 / 117）与行范围每次都一致。
- 未受影响的同批几何：`[96]`、`[97]`、`[100]`、`[193]`、`[96,1,96]`、`[0,96]`（H=128/127）。
  注意 `[96,97]` 坏而 `[96,1,96]`（同样 total_kv=193）好 —— 依赖 batch 与 tile 的组合，不是"长度"本身。
- 一个 seed 敏感性提示：seed=5 时 `[96,97]` 的 dk 反而正确（只差 2 个带边元素），seed=20261201 时 head 117 整块 NaN。
  即**同一几何换输入数据可以躲开**，符合"竞争 + 未初始化内存"的特征；报告里给的是能稳定复现的 seed。

### 3.4 F3 — `dq` 非确定性（两个 MLA 反向算子）

| 算子/几何 | 两次运行不同的元素数 | 复现命令 |
|---|---|---|
| dense `S=296, H=127` | 8 / 7.2e6 | `--op mla_dense --case "296 H127"` |
| dense `S=1056, H=128` | 303 / 2.6e7 | `--op mla_dense --case "1056 H128"` |
| dense `S=8192, H=4`（**生产几何**） | 415 / 6.3e6 | 见 §3.5 脚本 |
| varlen `[4096], H=128`（**生产几何**） | 162 / 1.0e8 | 见 §3.5 脚本 |

`dk`/`dv` 在这些几何上逐位一致，只有 `dq` 不同 ⇒ 与 `dq_acc` 的 `T.atomic_add` 累加顺序一致（key-tile 越多越明显）。
差异是 1 ulp 级、占总量 1e-5，不影响精度判定，但**违反"同进程两次运行逐位一致"**。

### 3.5 生产几何确定性补测（不经过 sweep 的固定几何表）

```bash
cd examples/TileOPs
python - <<'PY'
import sys, torch
sys.path.insert(0, '.')
from tileops.device import get_device_backend
from tileops.ops.attention.mla_dense_bwd import MLADenseBwdOp
from tileops.workloads.attention import MLADenseBwdWorkload
dev = get_device_backend(); torch.manual_seed(5); dev.manual_seed_all(5)
wl = MLADenseBwdWorkload(1, 8192, 8192, 4, 192, 128, torch.bfloat16); inp = wl.gen_inputs()
op = MLADenseBwdOp(is_causal=True); op(*inp)
base = [t.detach().cpu().clone() for t in op(*inp)]
for _ in range(5):
    for n, a, b in zip(('dq','dk','dv'), op(*inp), base):
        d = int((a.detach().cpu() != b).sum())
        if d: print(n, d)
PY
```

输出 `dq 415`（varlen 版把 workload 换成 `MLAVarlenBwdWorkload([4096],[4096],128,192,128,torch.bfloat16)`，输出 `dq 162`）。

---

## 4. golden "marginal" 的 24 条几何（不是失败，但如实记录）

全部集中在 MLA 反向，`n_bad ∈ [1,14]`，`bad_frac ≤ 3.8e-6`；超带元素几乎都在 `dv`（H≥100 时另有少量 `dq`）。

| 算子 | 几何 | contract 参考 n_bad（两个 seed） | bad_frac | legacy 参考 n_bad |
|---|---|---|---|---|
| mla_dense | S=96/97/100/160/193 × H4 | 1, 0 | 1.3e-6–2.5e-6 | 2 |
| mla_dense | S=97/100 × H128 | 10, 8 | 1.4e-6 | 32 |
| mla_dense | S=1056 × H128 | 8, 3 | 7.9e-8 | 34 |
| mla_dense | S=96 × H127 | 6, 1 | 5.6e-7 | 65 |
| mla_dense | S=296 × H127 | 9, 4 | 3.4e-7 | 29 |
| mla_dense | S=97 × H100 | 5, 7 | 1.2e-6 | 17 |
| mla_varlen | `[96] [97] [100] [193] [0,96]` × H4 | 1, 0 | 1.3e-6–2.5e-6 | 2 |
| mla_varlen | `[96,1,96] [97,100]` × H4 | 3, 0 | 3.7e-6–3.8e-6 | 2 |
| mla_varlen | `[96] [97] [100]` × H128 | 9–10, 6–8 | 1.2e-6–1.4e-6 | 31–32 |
| mla_varlen | `[193] [96,1,96]` × H128 | 7–13, 9–14 | 6.3e-7–1.1e-6 | 38–58 |
| mla_varlen | `[96,97]` × H127 | 12, 7 | 7.6e-7 | 42 |

判定依据：这些元素**每个只超 1 个 bf16 ulp**，而 legacy 参考（换一种 delta 约定）在同一几何上超带 2–65 个元素 ——
即超带位置随参考实现变化、量级在输出 dtype 的舍入位上 ⇒ 归因为 bf16 输出舍入，不归因为 kernel 计算。
`result.json` 里保留了每个几何的严格 `golden.ok`（=false）与 `golden_bad_frac`，可按更严口径自行复核。

---

## 5. 覆盖清单（如实）

### 5.1 已覆盖（129 条几何，全部实跑）

每个算子的几何标签见 `result.json` 的 `geometry` 字段。要点：

- **MLA dense（16）**：`S_kv` 96/97/100/112/160/192/193/296 × H4；97/100/1056 × H128；97/96/193/296 × H127；97 × H100。
- **MLA varlen（16）**：`q_lens` `[96] [97] [100] [193] [1] [96,1,96] [97,100] [0,96]` × H4；`[97] [96] [100] [193] [1] [96,97] [96,1,96]` × H128；`[96,97]` × H127。
  其中 `[0,96]` 覆盖"空请求/length=0"的 packed 情形（**正常通过**）。
- 其余 9 个算子见 §2 与 `result.json`。空输入覆盖：MoE `tokens=0`、PagedKV `tokens=0`、varlen 零长请求。

### 5.2 未覆盖（这次没跑，原因是 JIT/显存/时间预算）

| 算子 | 未覆盖项 | 原因 |
|---|---|---|
| MLA 两个反向 | `H=1` 的 dense；`D_qk/D_v` 换值（只跑 192/128）；`is_causal=False`；自定义 `sm_scale`；varlen 4k 以上的规模 × H=128 组合 | 每几何 3 个 kernel 编译 ≈ 40 s；非 causal 分支与 head 宽度不是本次"尾块"假设的重点 |
| PagedKV write | `tokens ≥ 6144`（`_FULL_ROW_MIN_TOKENS` 触发的 full-row/列 tile 换路）、fp16 cache | 该分支是另一条编译路径，单几何编译 + 取值成本高；**建议单独补一次** |
| SharedExpert | fp16；tokens > 256 | golden 需 fp32 参考，fp16 另需一套容差 |
| Engram fwd/bwd/decode | fp16 | 同上；bf16 已覆盖主要尾块 |
| RoPE | `H=127`；`rotary_dim < head_size` 的多种切分（只跑了 64/32）；fp16；position_dtype=int32 | 时间 |
| SSD coupling | fp16；`chunk_len > 256` | 时间 |
| Chain sampling | `N ≥ 5`；`V > 1031`（含 129280 生产词表） | V 大时 golden 的 `torch.multinomial` 与 host 比较成本高 |
| MoE permute | tokens 129 以上（生产 4096） | 生产几何已在 `workload_correctness` 覆盖，本次只扫尾块 |

### 5.3 引用：未重测的已知全绿集合

`MLADenseBwdOp` 的 `S_kv ∈ {1000,1008,1032,1056,2016,2048} × B{1,2} × H{1,4}`（48/48）来自
`examples/mla_dense_bwd_perf6/perf_opt/logs/prod_scan/scan_prod.json`，本次未重跑。
**注意该 48/48 没有覆盖 H=127/128，也没有覆盖"逐位确定性"**：本次在 `S=8192, H=4` 上补测到 `dq` 415 个元素不确定（§3.4），
说明"生产几何全绿"与"边界几何正确"是两个不同的命题 —— 本次的价值就在这里。

---

## 6. 环境与运行方式

```bash
source .agents/platforms/toolchains/ascend/env-950pr.sh
cd examples/TileOPs
export TMPDIR=/workspace TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-edges

python ../batch2/verify_edges/sweep.py --list                 # 几何数一览
python ../batch2/verify_edges/sweep.py --op rope --fast       # 单算子快扫（3 几何）
python ../batch2/verify_edges/sweep.py --op mla_dense --case "97 H127"  # 单几何复现
python ../batch2/verify_edges/sweep.py --all                  # 全量 129 几何
python ../batch2/verify_edges/sweep.py --merge ../batch2/verify_edges/result.json  # 合并 jsonl
```

- 解释器 `/workspace/venv-ascend950/bin/python`（`/usr/local/python3.12.16/bin/python3` 里没有 torch）。
- 耗时：129 条几何的**计算**时间合计 506 s（kernel 已编译、磁盘缓存命中）。冷缓存时每个新几何多 ~30–40 s 编译，
  全量约 60–70 min；`--fast`（每算子 3 几何）冷启动约 15 min。
- `results.jsonl` 是追加日志（崩溃不丢已完成项），`--merge` 按 `(op, params)` 取最后一条生成 `result.json`。
- 全程单卡串行；未触碰 `/workspace/TileOPs-ascend950`；未使用 msprof。

---

## 7. 给后续修复的最小切入点（不改代码，仅观察）

1. `dk` 未写：两个算子都是 `dk = torch.empty_like(k)`。把 grid/head 映射与 `dk` 的 store 条件对一遍
   （`h < heads` 的守卫、packed 情形 `h_off + slab` 的边界、尾块 `n0[0]+i < len_kv` 的守卫）。
   注意命中 head 不固定（dense `S=97,H=127` → 最后一个 head 126；`S=193,H=127` → 27；varlen → 50 / 117），
   更象是块级竞争而不是静态网格少算，但 head 维的 store 条件仍是最先该看的地方。
   一个零成本的诊断：把 `dk` 临时改成 `torch.full_like(k, float('nan'))` 就能让"未写"必然表现为 NaN（本次已用等价手段观察到）。
2. `dq` 非确定性：`dq_acc` 的 `T.atomic_add`。若需要逐位可复现，得改成确定性归约（每 (m-tile) 固定累加顺序）。
3. 建议把"边界几何 + 确定性"做成 CI 的一档（`--fast` 全算子，热缓存约 1 min、冷缓存约 15 min），
   至少覆盖 `S_kv % 96 == 1` 的尾块 × `H ∈ {127,128}`。
