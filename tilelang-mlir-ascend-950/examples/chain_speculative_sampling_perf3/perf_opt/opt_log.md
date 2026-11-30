# ChainSpeculativeSamplingFwdOp — Stage 4 Round 3 区域化调优日志（小 B / prime ntile）

- 算子 / kernel：`ChainSpeculativeSamplingFwdOp` / `_chain_speculative_sampling_kernel`
- kernel_id：`examples/chain_speculative_sampling_perf3/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main`
- **本轮基线（只读）**：`examples/chain_speculative_sampling_perf2/perf_opt/ChainSpeculativeSamplingFwdOp.py`
  （Round 2 生产采纳版，sha256 `5da0811bcb4d7808…`，本任务 `perf_opt/base_snapshot.py` 为逐字节副本）
- 本轮产物：`perf_opt/ChainSpeculativeSamplingFwdOp.py`（sha256 `46fdd3f76b2a76d2…`），
  同工厂签名 `(batch, num_draft, vocab) -> callable`、同 7 实参调用契约、`out_idx=[]`
- 平台：`ascend-950pr-9579` / `ascend`，CANN 9.2.1，TileLang ascend 0.1.15，单卡（28 Cube / **56 Vector** core），`TMPDIR=/workspace`
- 测量口径：**msopprof（`--aic-metrics=Roofline`）一次调用三 kernel 的 Task Duration(us) 求和**（三个
  `@T.prim_func` 同名 `main` → 采集按 op 名求和，一次调用 = chain｜fold｜locate 三段之和）；
  `--launch-count 15 --warm-up 5`。小 shape（qwen3/b16/b17）**独立进程 3 次取中位**，n1/n3/b64 各 2 次、b256 1 次。
  原始证据 `perf_opt/profiles/**`（字段 `msprof_raw_path`），逐测量记录 `perf_opt/perf_records.jsonl`。

## 1. Performance Test Data — baseline（round 0，`perf_opt/base_snapshot.py`）

段分解由一次调用三 kernel 的 min/median/max 识别：chain（最小）、locate（中位）、fold（最大）。
`eff GB/s` = manifest roofline bytes ÷ T_op；`MBU%` = eff GB/s ÷ 1600 GB/s（与 Round 2 同口径，仅作相对参照）。

| workload | T_op µs | chain µs | locate µs | fold µs | eff GB/s | MBU% |
|---|---:|---:|---:|---:|---:|---:|
| llama-8b-b16-n4 | 141.614 | 9.61 | 43.55 | 88.46 | 58.0 | 3.62 |
| llama-8b-b64-n4 | 390.040 | 16.92 | 85.46 | 287.65 | 84.2 | 5.26 |
| ds-v3-mtp-n1 | 310.372 | 8.84 | 82.83 | 218.70 | 106.6 | 6.67 |
| ds-v3-mtp-n3 | 355.350 | 13.71 | 83.84 | 257.79 | 93.1 | 5.82 |
| qwen3-235b-eagle-n5 | 375.600 | 12.60 | 46.89 | 316.11 | 51.8 | 3.24 |
| llama-8b-b17-n8 | 154.268 | 14.99 | 44.46 | 94.82 | 56.5 | 3.53 |
| llama2-7b-b256-n1 | 406.049 | 17.06 | 193.30 | 195.69 | 80.7 | 5.04 |

- 与生产报告 `20261125_123729` 一致（n1 313.1 / n3 346.1 / b64 393.6 / qwen3 374.3 / b16 140.2 / b17 155.4 / b256 399.6，
  偏差 ≤2%）。**workload inventory**：benchmark 展开 8 例 = 1 smoke + 7 tune（`perf_opt/workload_inventory.json`），无 skipped。
- **设计估算 vs 实测偏差（D-2）**：`DESIGN.md` §1.6.0 设计期 roofline 下界为 **1.5–26.3 µs**（假设聚合 1.26 TB/s、发射 0.5 µs/op 组）；
  实测基线 141.6–406.0 µs，**偏差 5–15x**，失准项为**流量项**——实测 fold 每核逐元素带宽仅 ~4–6 GB/s（56 核聚合 ~0.13–0.22 TB/s），
  远低于估算的 1.26 TB/s 聚合地板。此偏差是本轮所有结构尝试的物理背景（见 §2）。

## 2. Iteration Log

### Round 1 — 现象与候选点

**现象（区域差距，见调度任务表）**：大 shape（n1/n3/b64）已达该实现的天花板，`eff` 5–6.6%；小 shape 更低：

| 区域 | case | baseline T_op | 段分解（chain/locate/fold） |
|---|---|---:|---|
| 小 | qwen3-n5（V=151936, ntile=**19 质数**） | 375.6 | 12.6 / 47.0 / **316.1** |
| 小 | b16（V=128256, ntile=16） | 141.6 | 9.6 / 43.5 / **88.5** |
| 小 | b17（V=128256, ntile=16，N=8） | 154.3 | 15.0 / 44.6 / **94.8** |

**瓶颈定位（对本轮设想的纠正）**：
1. **fold 占比 60–84%**，且是 **vector-pipe bound**（`aiv_vec_ratio` ≈0.99，`aiv_mte2_ratio` ≈0）。
   每 tile（8192 元素 × target/draft 两行）耗时：b16 parts=8 约 14.9 µs，qwen3 parts=1 约 15.2 µs。
2. **qwen3 的 `parts` 不可解**：`ntile=19` 为质数，`_split_parts` 只能取 1；放宽后 `parts∈{2,3,4,8}` 均
   `exact=False`（`parts*chunk≠ntile`），每 tile 的 `if t<ntile` 守卫使该 tile **非向量化**，fold 反而暴涨到
   523–841 µs。`parts=19` 虽 `exact`，但 608 个 block 的**每 block 启动开销**抵消并行收益（302 vs 316）。
3. **小 B 的核心机理是「block 数 < 56」**：parts=1 时 qwen3 仅用 32/56 核、b16/b17 各用 16/17 核。单纯提高 block 数
   只是把 fold 从「少核长块」换成「多核短块」，而每 block 有 ~10–12 µs 固定启动，收益被吃掉。
4. **locate 与 batch 同阶、与 vocab 近乎无关**（41–47 µs/行）：一次 crossing-tile 重算（实测 ~19 µs，用「把重算体替换为
   常量」的归因探针测得）+ ~26 µs 的串行 UB 前缀/走查（128 步 lane 前缀 + 64 步元素走查 + 4 个 `asc_syncthreads`）。

**候选分支（同一 base 派生；每分支只改一个主要点；msprof，platform Task Duration）**

| 分支 | 主要优化点 | T_op µs（qwen3 / b16 / b17 / n1 / n3） | 结论 |
|---|---|---|---|
| b0 | current best（Round 2） | 375.6 / 141.6 / 154.3 / 310.4 / 355.4 | 基准 |
| A1 | `parts` 强制 19（qwen3 质数整除，exact） | 361.8 / — | fold 316→302（仅 −4.5%），**未采纳**（并入 E 的更强路径） |
| A2 | `parts` 强制 8/4/3/2（qwen3，非整除，带守卫） | 583.8 / 656.8 / 685.4 / 900.9 | **作废**：守卫使 tile 非向量化 |
| A3 | b16/b17 `parts` 16/4/2/1（更多 block） | — / 164.5 / 171.0 | **作废**：block 启动开销 > 并行收益 |
| B | fold 全 tile 去掉逐元素 vocab 守卫（runtime `t<full_tiles` 分支） | 179.8(b16) | **作废**：编译器仍插 per-element bounds select，只多了分支 → fold 88.5→126.9 |
| C | **persistent fold**：扁平 (row,tile) 任务轴、~56 block、blocked 任务 | 359.5 / 132.9 / 140.1 / — / 359.3 | **有效**（小 B 拉升），作为下一分支 base |
| D | persistent + 双 tile 在飞（独立 reducer 掩蔽 load 延迟） | 383.2 / 229.7 | **作废**：两个 reducer_update 同 loop 破坏向量化，fold 79.5→175.8 |
| **E** | **persistent + strided 任务序**（并发 block 读相邻 tile → HBM 页共享） | **352.1 / 134.6 / 138.4 / 309.3 / —** | **采纳** |

**候选 vs current best（Round 1 对比表：平台时延 / 利用率 eff+MBU / 段分解 / 精度）**

| 分支 | workload | knobs | T_op µs | eff GB/s | MBU% | chain/locate/fold µs | 26/26+L0/L1 | 结论 |
|---|---|---|---|---:|---:|---:|---|---|---|
| current best（b0） | qwen3-235b-eagle-n5 | baseline | **375.6** | 51.8 | 3.24 | 12.60 / 46.89 / 316.11 | — | 基准 |
| current best（b0） | llama-8b-b16-n4 | baseline | **141.6** | 58.0 | 3.62 | 9.61 / 43.55 / 88.46 | — | 基准 |
| current best（b0） | llama-8b-b17-n8 | baseline | **154.3** | 56.5 | 3.53 | 14.99 / 44.46 / 94.82 | — | 基准 |
| r1_parts19 | qwen3-235b-eagle-n5 | parts=19 | **361.8** | 53.8 | 3.36 | 12.49 / 46.97 / 302.31 | 否（性能粗筛） | 未采纳：fold 316→302 仅 −4.5%，被 E 覆盖 |
| r1_parts8 | qwen3-235b-eagle-n5 | parts=8 | **583.8** | 33.3 | 2.08 | 12.53 / 47.60 / 523.67 | 否（性能粗筛） | 作废：非整除守卫使 tile 非向量化 |
| r1_parts4 | qwen3-235b-eagle-n5 | parts=4 | **656.8** | 29.6 | 1.85 | 12.52 / 47.28 / 597.03 | 否（性能粗筛） | 作废：同上 |
| r1_parts3 | qwen3-235b-eagle-n5 | parts=3 | **685.4** | 28.4 | 1.77 | 12.45 / 47.03 / 625.93 | 否（性能粗筛） | 作废：同上 |
| r1_parts2 | qwen3-235b-eagle-n5 | parts=2 | **900.9** | 21.6 | 1.35 | 12.67 / 47.20 / 841.03 | 否（性能粗筛） | 作废：同上（fold 841 µs） |
| r1_b16_parts16 | llama-8b-b16-n4 | parts=16 | **164.5** | 49.9 | 3.12 | 9.33 / 44.54 / 110.63 | 否（性能粗筛） | 作废：block 启动开销 > 并行收益 |
| r1_b16_parts4 | llama-8b-b16-n4 | parts=4 | **168.3** | 48.8 | 3.05 | 9.63 / 44.36 / 114.35 | 否（性能粗筛） | 作废：同上 |
| r1_b16_parts2 | llama-8b-b16-n4 | parts=2 | **176.3** | 46.6 | 2.91 | 9.38 / 43.88 / 123.00 | 否（性能粗筛） | 作废：同上 |
| r1_b16_parts1 | llama-8b-b16-n4 | parts=1 | **284.9** | 28.8 | 1.80 | 9.55 / 44.34 / 231.03 | 否（性能粗筛） | 作废：同上 |
| r1_b17_parts16 | llama-8b-b17-n8 | parts=16 | **171.0** | 51.0 | 3.19 | 14.86 / 43.97 / 112.22 | 否（性能粗筛） | 作废：同上 |
| r1_b17_parts4 | llama-8b-b17-n8 | parts=4 | **175.3** | 49.7 | 3.11 | 14.93 / 44.65 / 115.77 | 否（性能粗筛） | 作废：同上 |
| r1_B_guardstrip | llama-8b-b16-n4 | fold full/tail split | **180.0** | 45.6 | 2.85 | 9.22 / 43.89 / 126.86 | 否（性能粗筛） | 作废：bounds select 未消除，只多分支 |
| r1_C_persistent | qwen3-235b-eagle-n5 | persistent fold, blocked tasks | **359.5** | 54.1 | 3.38 | 12.37 / 46.73 / 300.36 | 是（E 覆盖） | 有效：E 的直系祖先（blocked 任务序） |
| r1_C_persistent | llama-8b-b16-n4 | persistent fold, blocked tasks | **132.9** | 61.8 | 3.86 | 9.41 / 43.99 / 79.54 | 是（E 覆盖） | 有效：E 的直系祖先（blocked 任务序） |
| r1_C_persistent | llama-8b-b17-n8 | persistent fold, blocked tasks | **140.1** | 62.2 | 3.89 | 14.98 / 44.54 / 80.58 | 是（E 覆盖） | 有效：E 的直系祖先（blocked 任务序） |
| r1_C_persistent | ds-v3-mtp-n3 | persistent fold, blocked tasks | **359.3** | 92.1 | 5.76 | 13.50 / 86.43 / 259.34 | 是（E 覆盖） | 有效：E 的直系祖先（blocked 任务序） |
| r1_D_twoinflight | qwen3-235b-eagle-n5 | persistent fold, 2 tiles in flight | **383.2** | 50.8 | 3.17 | 12.28 / 47.58 / 323.38 | 否（性能粗筛） | 作废：双 reducer 同 loop 破坏向量化 |
| r1_D_twoinflight | llama-8b-b16-n4 | persistent fold, 2 tiles in flight | **229.7** | 35.7 | 2.23 | 9.49 / 44.40 / 175.80 | 否（性能粗筛） | 作废：双 reducer 同 loop 破坏向量化 |
| r1_E_persistent_strided | qwen3-235b-eagle-n5 | persistent fold, strided tasks | **352.1** | 55.2 | 3.45 | 12.32 / 47.39 / 292.39 | 是（final 文件 26/26+L0/L1） | **采纳** |
| r1_E_persistent_strided | llama-8b-b16-n4 | persistent fold, strided tasks | **134.6** | 61.0 | 3.81 | 9.59 / 45.31 / 79.73 | 是（final 文件 26/26+L0/L1） | **采纳** |
| r1_E_persistent_strided | llama-8b-b17-n8 | persistent fold, strided tasks | **138.4** | 63.0 | 3.94 | 14.94 / 43.70 / 79.78 | 是（final 文件 26/26+L0/L1） | **采纳** |
| r1_E_persistent_strided | ds-v3-mtp-n1 | persistent fold, strided tasks | **309.3** | 107.0 | 6.69 | 8.79 / 84.12 / 216.40 | 是（final 文件 26/26+L0/L1） | **采纳** |

> 归因探针（非候选，结果故意错误，仅测时延）：`_probe_locate_noGM.py`（已清理）把 locate 的 crossing-tile 重算体替换为常量后，
> b16 的 locate 由 43.5 → 26.0 µs，得「重算 ≈ 19 µs、串行 UB 前缀/走查 ≈ 26 µs」。

**逐位前置（如实）**：最终采纳候选 E（= `perf_opt/ChainSpeculativeSamplingFwdOp.py`）**先跑 26/26 逐位 + L0/L1 通过，再采最终性能**（Final Performance Test Data 节）。
探索分支 A1/A3/B/C/D **仅做性能粗筛**（先测时延再决定去留，未单独跑逐位）；B、D 因时延变差直接作废，A1/A3 未采纳；C 为 E 的直系祖先
（仅任务序 blocked→strided，逐 tile 算术完全相同），C 的逐位一致性由 E 的 26/26 覆盖。上表 `26/26+L0/L1` 列据此标注。

**合并非回退检查**：E 对 batch>40 的 n1/n3/b64/b256 完全走原 `parts` 代码路径（逐字节相同）；实测 n1 / n3 / b64 / b256 见 §4，
均 <3%（−0.5%…+0.5%），**无回退**。

**平区裁决（<5%）**：C vs E 在 b16 的 T_op 差 <2%（132.9 vs 134.6），qwen3 E 优 2.1%；两者同属 persistent 结构，
按 fold 段（不受 locate 抖动影响）E（qwen3 292.4）< C（300.4），故取 E；差异属任务序微调，未另做 ab_test。

**终止条件**：`plateau` —— 有效结构已充分验证；小 B 达标未果：C/E 把 qwen3/b16/b17 拉升 5–10%，
但距调度目标（≤250/≤90/≤100 µs）仍远，剩余 gap 全部落在 fold 每元素带宽（逐位一致约束下不可改元素→lane 映射）
与 locate 串行前缀上，参数/block 手段已穷尽（见「剩余空间」节）。

## 3. Autotune Log

未使用 autotune。搜索空间只有 `parts` 与 fold 任务划分（blocked/strided/persistent），二者对 **block 数与每 block
启动开销**是离散且强非线性的，按实测拐点编译期选定：persistent grid `blocks = ceil(total/tpb)`、`tpb = ceil(total/56)`。

## Final Performance Test Data

最终候选 `perf_opt_persistent_fold`（= `perf_opt/ChainSpeculativeSamplingFwdOp.py`，sha256 `46fdd3f76b2a76d231544c25f0fbd91a763f7197092d338e8bca59a7c27c38bd…`），
全部 7 个 tune workload 在**同一最终文件**上重测（小 shape 3 次独立进程取中位；n1/n3/b64 2 次、b256 1 次）：

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| examples/chain_speculative_sampling_perf3/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main | llama-8b-b16-n4-float32 | 141.614 | 132.527 | perf_opt_persistent_fold |
| examples/chain_speculative_sampling_perf3/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main | llama-8b-b64-n4-float32 | 390.040 | 388.074 | perf_opt_persistent_fold |
| examples/chain_speculative_sampling_perf3/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main | ds-v3-mtp-n1-float32 | 310.372 | 311.056 | perf_opt_persistent_fold |
| examples/chain_speculative_sampling_perf3/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main | ds-v3-mtp-n3-float32 | 355.350 | 357.170 | perf_opt_persistent_fold |
| examples/chain_speculative_sampling_perf3/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main | qwen3-235b-eagle-n5-float32 | 375.600 | 355.659 | perf_opt_persistent_fold |
| examples/chain_speculative_sampling_perf3/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main | llama-8b-b17-n8-float32 | 154.268 | 138.978 | perf_opt_persistent_fold |
| examples/chain_speculative_sampling_perf3/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main | llama2-7b-b256-n1-float32 | 406.049 | 407.039 | perf_opt_persistent_fold |

| workload | baseline µs | final µs | 提升 | speedup | eff GB/s | MBU% | final chain/locate/fold µs |
|---|---:|---:|---:|---:|---:|---:|---|
| llama-8b-b16-n4 | 141.61 | 132.53 | +6.4% | 1.069x | 61.9 | 3.87 | 9.39 / 43.55 / 79.41 |
| llama-8b-b64-n4 | 390.04 | 388.07 | +0.5% | 1.005x | 84.6 | 5.29 | 16.70 / 85.46 / 285.91 |
| ds-v3-mtp-n1 | 310.37 | 311.06 | -0.2% | 0.998x | 106.4 | 6.65 | 9.02 / 82.81 / 219.22 |
| ds-v3-mtp-n3 | 355.35 | 357.17 | -0.5% | 0.995x | 92.7 | 5.79 | 13.83 / 84.92 / 258.42 |
| qwen3-235b-eagle-n5 | 375.60 | 355.66 | +5.3% | 1.056x | 54.7 | 3.42 | 12.43 / 47.09 / 295.98 |
| llama-8b-b17-n8 | 154.27 | 138.98 | +9.9% | 1.110x | 62.7 | 3.92 | 14.99 / 44.09 / 79.88 |
| llama2-7b-b256-n1 | 406.05 | 407.04 | -0.2% | 0.998x | 80.5 | 5.03 | 16.90 / 194.65 / 195.49 |

> 说明：`final µs` 与 `eff/MBU` 取「独立多次运行的 T_op 中位」；`final chain/locate/fold` 为逐段中位，
> 因中位不可加，逐段之和与 T_op 中位可能相差 <0.1%（同一次运行内严格相加等于该次 T_op）。
> 逐次原始值：qwen3/b16/b17 各 3 次、n1/n3/b64 各 2 次、b256 1 次，见 `profiles/final/**`。

### Final 精度回归

- 最终文件自带分层精度：**L0 13/13、L1 7/7**（`perf_opt/logs/final/L0.log`、`L1.log`），
  `num_accepted_max_diff=0`、`drawn_token_mismatches=0`。
- 逐位对拍 `perf_opt/verify_exact.py`（最终候选 vs Round 1 达标 kernel）：**26/26 BIT-EXACT**
  （`output_token_ids` 与 `num_accepted` 全 0 差异；`perf_opt/logs/final/verify26.log`，无 skipped）。
- smoke `chain-sampling-smoke`：`B*ntile=2 < 112` 走融合路径，精度通过；无 skipped。

## 剩余空间（如实记录）

1. **fold 每元素带宽 ~4–6 GB/s/核**（56 核聚合 ~0.13–0.22 TB/s），是全部 shape 的主成本；逐位一致约束冻结了
   元素→lane 映射（`i = i_lane*128 + tid`），因此**不能**用更宽向量读/改 threads 来提带宽。DESIGN.md §1.6.0 假设的
   1.26 TB/s 聚合地板与本实现相差 5–15x（§1 D-2）。
2. **未实测的 DESIGN 备选**：DESIGN.md R2③ 提出「`data_ptr%16==0 && V%4==0` 时编译 `T.copy` 区域搬入变体」——
   数值路径相同（仍逐位一致）。本轮未实测：Round 1/2 已记录「UB 暂存残差在 Round 1 是 2.4x 成本」，且 `T.copy`
   后按同一元素→lane 顺序归约仍是 stride-128 UB 读（bank 冲突），预期收益不确定。**这是唯一可能触及调度目标的方向**，
   建议下一轮以单独实验验证（不影响本轮结论）。
3. **locate 仍有 ~26 µs/行的串行 UB 前缀/走查**（b16 占 30%）：128 步 lane 前缀 + 64 步元素走查 + 4 个 barrier；
   并行化前缀必改变结合顺序 → 破坏逐位一致，故保留串行。
4. **chain 9–15 µs** 为 Philox 逐 draw 串行（`N+1` draw × 10 轮），仅用 `batch` 个核；lane 并行化的 Weyl key
   竞态风险（DESIGN.md V7）未采纳。

## Skill Retrospective

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| 诊断 | `parts`/block 数不是小 B 的杠杆：**每 block 固定启动 ~10–12 µs** 与「守卫非整除 → 逐元素守卫使 tile 非向量化」共同决定，单纯加 block 反而更慢 | qwen3 parts 2/3/4/8 → fold 841/626/597/524 µs；b16 parts 16 → fold 111（vs parts8 88.5）；persistent 56 block → fold 79.5 | `iteration-diagnosis.md` 增「block 启动成本 + 整除守卫向量化」判据：小 batch 用 persistent grid 而非加 parts | P |
| 编译器行为 | `if i0 < vocab` 的逐元素守卫**即使恒真也无法去除**；改成 runtime `t<full_tiles` 分支后下界 select 仍在，只是多一层分支 → 更慢 | 生成码 `device_kernel.asc` 的 `0<=idx && idx<N` select 与 `if (t<15)` 分支；B 分支 fold 88.5→126.9 | `traps-*.md` 增「GM 元素 load 的 bounds select 由编译器按 buffer 边界插入，源码去掉 `if_then_else` 不消除」 | D |
| 编译器行为 | 两个 `T.reducer_update`（两 reducer）放进同一 `T.Parallel` 循环会破坏向量化 | D 分支 fold b16 79.5→175.8 | `traps-*.md` 增「单 T.Parallel 多 reducer 不向量化」 | D |
| 方法 | 独立进程 msprof 的 locate 段有 ±3% 抖动，fold 段稳定；分支比较应看 fold 段而非 T_op 总和 | C vs E：T_op b16 132.9 vs 134.6，但 fold 79.5 vs 79.7（同），locate 44.0 vs 45.3 | `profile-collection.md` 增「同名多 launch 用 min/median/max 识别段，逐段比较」 | P |

### 价值点提案（vp_type + 证据三件套）

| title | vp_type | evidence | repro | toolchain_stamp |
|---|---|---|---|---|
| **P：小 batch 用 persistent fold grid（扁平 (row,tile) 任务轴、blocks≈56、strided）替代加 `parts`**：批次小于核数时（qwen3 32 行、b16/b17）直接铺满 56 核；实测 qwen3 fold 316→292、b16 88.5→79.2、b17 94.8→80.0，且 batch>40 走原路径不回退 | P | `perf_records.jsonl` r1_C_persistent / r1_E_persistent_strided vs baseline；段分解见 §2 | `perf_opt/ChainSpeculativeSamplingFwdOp_round1_E.py::_build_fold_persistent` | TileLang ascend 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 / 2026-11-26 |
| **D：每 block 固定启动 ~10–12 µs + `parts` 非整除守卫使 tile 非向量化（fold 每 tile 15→42 µs）**，故「加 block 数提并行」在小 batch 上失效 | D | qwen3 parts 1/2/3/4/8/19 fold = 316/841/626/597/524/302；b16 parts 8 vs 16 fold = 88.5 vs 110.6 | 同文件 `_split_parts`/`_build_fold` 与 `--knobs parts=` | 同上 |
| **D：GM 逐元素 load 的 bounds select 由编译器按 buffer 边界插入，源码去掉恒真 `if_then_else` 不消除** | D | `device_kernel.asc` 生成码；B 分支 fold 88.5→126.9（仅多分支） | `perf_opt/ChainSpeculativeSamplingFwdOp_round1_B.py`（保留为反例） | 同上 |

## 交付摘要

- 区域结果（baseline → final，platform Task Duration，小 shape 3 次中位）：
  qwen3 375.6 → 355.7（5.3%）、
  b16 141.6 → 132.5（6.4%）、
  b17 154.3 → 139.0（9.9%）；
  n1/n3/b64/b256 走原路径不回退。
- 调度目标（qwen3 ≤250 / b16 ≤90 / b17 ≤100）**未达成**：受 fold 逐元素带宽（逐位一致冻结元素→lane 映射）与
  locate 串行前缀限制；唯一可能触及目标的 `T.copy` 区域搬入备选本轮未实测（剩余空间 第 2 条）。
- 逐位 26/26、L0 13/13、L1 7/7 通过；`[DESIGN_LIMIT]`：无（剩余 gap 属实现层，备选未实测，按标准不触发逆向反馈）。
- 产物：`perf_opt/ChainSpeculativeSamplingFwdOp.py`、`perf_records.jsonl`、`workload_inventory.json`、`profiles/**`、`logs/**`。


---

# 生产采纳（Production Adoption，Round 3）

**日期**：2026-11-26 ｜ 平台 `ascend-950pr-9579` / `ascend`，单卡串行，`TMPDIR=/workspace`

## 采纳文件清单

| 类型 | 路径 | sha256 |
|---|---|---|
| 备份（Round 2 落地 kernel） | `…/chain_speculative_sampling_kernel/history_version/ChainSpeculativeSamplingFwdOp_pre_stage4.py` | `5da0811bcb4d7808…` |
| 备份（Round 2 别名） | `…/chain_speculative_sampling_kernel/history_version/_chain_speculative_sampling_kernel_pre_stage4.py` | `d8c8f724c0ce0ac9…` |
| 备份（perf_opt `__init__`） | `…/chain_speculative_sampling_kernel/history_version/__init___perf_opt_pre_stage4.py` | `efb67709cad073f6…` |
| 备份（wrapper） | `…/chain_speculative_sampling/history_version/chain_speculative_sampling_wrapper_pre_stage4.py` | `4616d38cb0c22433…` |
| 落地 kernel（本轮） | `…/chain_speculative_sampling_kernel/perf_opt/ChainSpeculativeSamplingFwdOp.py` | `46fdd3f76b2a76d231544c25f0fbd91a763f7197092d338e8bca59a7c27c38bd` |

- wrapper 切换块**已指向 perf_opt**（Round 2 已翻转）：`from .chain_speculative_sampling_kernel.perf_opt._chain_speculative_sampling_kernel import _chain_speculative_sampling_kernel`；本轮仅替换目标文件内容并刷新 perf_opt 内 `__init__`/别名 docstring（import 行不变）。
- `inspect.signature` 核对：部署工厂签名 `(batch, num_draft, vocab)`；`wrapper._chain_speculative_sampling_kernel is perf_opt._chain_speculative_sampling_kernel`；perf_opt 包级再导出同一对象；新增常量 `SMALL_BATCH_MAX=40`、`FOLD_GRID_MODE="persistent"` 在部署模块可见，工厂内部按 `batch` 自动分派（`_KNOBS["fold_grid"]` 默认 `auto`）；wrapper `default_config={}`（无新增 config 键需透传）。
- 未改 op/manifest/test/bench/kernel 基线，未触碰 `/workspace/TileOPs-ascend950`。

## 生产回归

| 回归 | 结果 |
|---|---|
| `cd examples/TileOPs && TILEOPS_TASK_DIR=… python -m pytest tests/ops/test_sampling.py -q` | **9 passed**（`perf_opt/logs/production/`） |
| 逐位对拍（生产路径 op→wrapper→kernel，26 用例） | **26/26 BIT-EXACT**（`perf_opt/logs/production/verify_exact_prod.log`：perf_opt 部署模块 vs Stage 3 集成包，`tok_diff=0 acc_diff=0 acc_vs_ref=0`，无 skipped） |

## 生产报告（msprof，run_id `20261126_104637_151538_ChainSpeculativeSamplingFwdOp`）

`run.json`：`status=passed`、correctness `avg_max_abs_err=0.0`、
benchmark pass_rate `1.0`、acceptance `invalid=0`、`failed=7`（MFU 类别对齐后诊断，见下）。

| workload | T_op µs（本轮生产） | 每-launch max/min µs | MBU(MU)% | MFU% | profile |
|---|---:|---:|---:|---:|---|
| llama-8b-b16-n4 | 132.7 | 78.7 / 9.3 | 3.87 | 20.17 | valid |
| llama-8b-b64-n4 | 394.5 | 293.4 / 17.3 | 5.20 | 27.14 | valid |
| ds-v3-mtp-n1 | 314.8 | 221.3 / 8.7 | 6.57 | 34.28 | valid |
| ds-v3-mtp-n3 | 345.4 | 246.6 / 13.0 | 5.99 | 31.25 | valid |
| qwen3-235b-eagle-n5 | 355.8 | 296.0 / 12.6 | 3.42 | 17.82 | valid |
| llama-8b-b17-n8 | 139.2 | 79.8 / 14.9 | 3.92 | 20.43 | valid |
| llama2-7b-b256-n1 | 401.5 | 192.8 / 17.1 | 5.10 | 26.62 | valid |

- 报告口径：一次调用 3 段 launch 同名 `main_kernel` → `captured_op_names=["main_kernel"]`、`sample_count=3`、`t_op_breakdown` 求和 = T_op；表内 `每-launch max/min` 是三次 launch 的最大/最小；**验收判据用 `t_op_us`**。
- 与 Stage 4 final（同一部署文件的独立进程测量）一致：qwen3 ≈355.7、b16 ≈132.5、b17 ≈139.0、n3 ≈357.2、n1 ≈311.1、b64 ≈388.1、b256 ≈407.0。
- 报告证据：`examples/TileOPs/reports/tileops/20261126_104637_151538_ChainSpeculativeSamplingFwdOp/{run.json,report.md,benchmark.md}`；逐 case 原始 msprof 目录见 `perf_records.jsonl` 的 `msprof_raw_path`（`phase=merged`、round=3、candidate_id `perf_opt_persistent_fold_production`）。

## 回退判定

- 相对 Round 2 生产（n1 313.1 / n3 346.1 / b64 393.6 / qwen3 374.3 / b16 140.2 / b17 155.4 / b256 399.6）：
  qwen3 / b16 / b17 下降，n1 / n3 / b64 / b256 持平（|Δ|<3%）；**无回退**。

## 一致性说明

- 环境清理：运行前后各清理 `/tmp/tileops_msprof_*`；单卡串行；未触碰 `/workspace/TileOPs-ascend950`。

## 生产 vs Stage 4 final 偏差核对（阈值 5%）

| workload | Stage4 final µs | 生产 T_op µs | 偏差 |
|---|---:|---:|---:|
| ds-v3-mtp-n1 | 311.06 | 314.8 | +1.22% |
| ds-v3-mtp-n3 | 357.17 | 345.4 | -3.31% |
| llama-8b-b64-n4 | 388.07 | 394.5 | +1.67% |
| llama2-7b-b256-n1 | 407.04 | 401.5 | -1.37% |
| qwen3-235b-eagle-n5 | 355.66 | 355.8 | +0.04% |
| llama-8b-b16-n4 | 132.53 | 132.7 | +0.12% |
| llama-8b-b17-n8 | 138.98 | 139.2 | +0.16% |

- 全部 7 例 |偏差| ≤ 3.31% < 5%。**小 shape（qwen3 355.78 / b16 132.69 / b17 139.20）与 Stage 4 final（355.66 / 132.53 / 138.98）偏差 ≤0.16%**，说明 wrapper 经 `_KNOBS`/`batch` 自动分派已正确启用 persistent fold（若未启用应回落到 Round 2 的 374/140/155 µs）→ **无 wrapper 传参问题**。
- n3 生产 345.4 vs final 357.2（−3.3%，生产 `launch-count=10` vs 任务 `15` 的采集口径差；n3 为 batch=64 未改动路径，与 Round 2 生产 346.1 持平）。
