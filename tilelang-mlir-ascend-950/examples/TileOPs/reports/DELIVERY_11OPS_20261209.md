# 11 算子交付总报告（主工程生效版本与验收证据）

> 核对时间：2026-12-09 18:12 CST
> 个人仓库：`<worktree>`
> 正式主工程：`examples/TileOPs`
> 分支 / HEAD：`ascend950-agent-adaptation` / `14f2b15b0e8db6b2074fbef1831e98cb5b466173`
> 工作区：209 项变更（含 TopK/GLA/FP8 等未跟踪任务目录）；任务目录与 perf_opt 均未纳入
> Git，HEAD 无法定位这些产物。本报告依赖的未跟踪文件按下方路径与哈希持久归档。

## 0. 范围与口径

- **范围**：甲方任务表的 11 个算子；`SSDChunkCumsumFwdOp`、`MinPMaskFwdOp` 不纳入。
- **统计范围**：每个任务的 tune 用例；smoke 单列，不进入 Σt/MFU/MBU 汇总。
- **计时协议**：优先使用各任务已确认的协议（设备忙碌区间并集 / 协议 B′ burst / 完整 Op），
  每张表注明；不同协议的绝对数不直接相减。
- **公式**：
  - `MFU = Σflops / (Σt · 378e12)`；`MBU = Σbytes / (Σt · 1.6e12)`；`t` 为对应协议的设备时间。
  - 总时延降幅 `(Σt_base − Σt_cand) / Σt_base`；加速比 `Σt_base / Σt_cand`。
  - 378 TFLOPS / 1.6 TB/s 为历史报告口径，来源 `reports_11ops/00_COMMON.md` / `REPORT_11ops_20261204.md`；
    适用条件是该报告声明的设备忙碌并集与 roofline 字节模型。
- **历史材料**：`REPORT_11ops_20261204.md`、`reports_11ops/00_INDEX.md`、`00_COMMON.md`、
  `gen_reports_11ops.py` 只作历史来源；优先用 `perf_records.jsonl`/`summary.json` 复算。
- **设备**：本轮只做静态核对，未占用任何在用卡；需要真机补测的项列在缺口清单，
  等出现 Health=OK 且无进程的 0–3 卡再按最小用例补。

## 1. 总表 A：指标与瓶颈（历史总表口径，便于汇报）

| # | Ops | 类型 | MFU 初始（历史值*） | MFU 优化后 | MBU 初始（历史值*） | MBU 优化后 | 优化瓶颈（具体到路径/阶段） |
|---:|---|---|---:|---:|---:|---:|---|
| 1 | GQADenseFwdOp | cv（图示访存型；实测 AIV 指令受限） | 0.059% | **0.418%** | 1.5% | **11.12%** | `prefill-rope`/`chunked` 两档 97% 时间在 SIMT-VF 子管道；PV 占临界路径 54%，Cube <1%；AIV 等效天花板 ≈2.8% |
| 2 | IndexedExpertMLPFwdOp | cv / 访存 | 0.806% | **0.811%** | 94.8% | **96.5%** | 已贴带宽地板：实测 1522–1574 GB/s（峰值 1600 的 95–98%）；剩余是逐核速率与尾波 |
| 3 | MLAVarlenFwdOp | cv / 计算（Cube） | 0.051% | **57.23%** | 0.0% | **7.28%** | `(BM,BN)=(128,128)` 为 L0 唯一满配点；每 chunk 一次 QK→fixpipe→VF→P→PV 跨核握手是主链；再往上需改设计（split-K/双层 L0/每核双链） |
| 4 | FusedMoESharedExpertFwdOp | cv（图示访存型；实际 GEMM+访存混合） | 14.40% | **17.52%** | 62.8% | **82.1%** | t4096 为 compute-bound（MFU 34.6%、922 GB/s）；shared expert GEMM 57% @t4096、48% @kimi；t32 的 MBU 142% 是 roofline 把全部路由权重计入分母的伪值 |
| 5 | MoEPostPermuteFwdOp | cv / 访存（gather/scatter） | 0.110% | **0.229%** | 29.3% | **60.9%**（r3 旧窗口；r5 同窗口 union 68.7%） | 逐核访存速率上限：465 GB/s ÷ 28 核 ≈ 16.6 GB/s/核；blocks 减半即 +109%，瓶颈是逐核速率而非聚合带宽 |
| 6 | FP8QuantPerTokenGroupFwdOp | vec / 访存（极小 kernel） | 0.033% | **0.095%** | 7.3% | **19.5%** | kernel 仅 4.3–6.0 µs，发射+尾波占大半；MBU 90% 需 <1 µs，物理上不可达（数据量 0.16–0.53 MB） |
| 7 | DeltaNetFwdOp | vec（图示访存型；实测 AIV 指令受限） | 0.055% | **0.5099%**（r8 聚合/历史；映射待对账 G-07） | 0.4% | **2.43%**（历史） | `block-solve` 占 campaign 34.5%，每 block ≈10 212 条动态语句只做 417 k MAC（≈4.4 AIV cycle/语句）；四个 Cube kernel 串行、每 chunk-head 27–44 次握手 |
| 8 | TopKMaskFwdOp | vec / 访存 | 0.074% | **0.092%** | 41.7% | **53.7%**（7 例报告；9 例 index 49.8%；r5 burst 记录 79.25%） | 大 batch/qwen 档行内并行度不足、写不连续；b256 仅 238–277 GB/s、qwen3-235b 454 GB/s；kernel 26–107 µs 发射/尾波敏感 |
| 9 | GLAFwdOp | vec（图示访存型；实测 AIV 指令受限） | 0.228% | **1.421%**（主工程 r5） | 1.3% | **8.618%**（主工程 r5） | 每 chunk-head 18–25 个顺序访存/同步操作；Cube <8% 忙、AIV 最好 22 lane-ops/cycle；r6 的 1.539%/9.33% 为未采纳实验 |
| 10 | SSDRecurrentFwdOp | vec / 访存 | 0.121% | **0.402%** | 30.1% | **93–95%**（实测 GB/s） | 已贴 HBM 读写墙；grouped 档仅 34.5%（552 GB/s），形状太小（2.4 µs），并行度/尾波主导 |
| 11 | TopKTopPMaskFwdOp | vec / 访存（逐行重扫） | 0.002% | **0.036%** | 1.0% | **19.6%**（r2 旧窗口；r3 burst 22.69%） | 大 batch 每行只处理 B×V 很短一段，写掩码极不连续；一行一 block 限制行内并行；kernel 26–107 µs |

> 指标口径说明：
> - **初始列（带 *）是历史报告值**，原始样本/版本文件待对账，不是本轮实测。
> - 表内 MFU/MBU 为历史总表口径（设备忙碌并集 + 378/1.6 口径），来自
>   `reports_11ops/00_INDEX.md`/`REPORT_11ops_20261204.md`；**初始列是历史报告值，
>   原始样本未逐项重新定位**，见缺口 G-00。
> - 第 5/8/11 行存在同代码不同窗口/协议的历史值，附录分别列出：
>   MoEPost r5 union 68.7% / burst 77.3%；TopKMask 7 例 53.7% / 9 例 49.8% / r5 burst 79.25%；
>   TopKTopP r2 19.6% / r3 burst 22.69%。**这三项的官方 MBU 验收均标“待确认”**（G-05/G-08/G-10）。
> - 第 2 行用结构化 final 记录复算为 0.820%/96.40%（8 例），与历史 0.811%/96.5% 差在舍入/窗口。

## 2. 总表 B：主工程生效版本、正确性、采纳与验收

| # | Ops | 主工程生效版本（Op → 生效 kernel） | 正确性 | 采纳 / 验收状态 | 证据 |
|---:|---|---|---|---|---|
| 1 | GQADenseFwdOp | `attention/gqa_dense.py` → `gqa_dense.py` 的 perf_opt 三文件：`_gqa_dense_rope_qk_kernel.py` `2b233af7…`、`_gqa_dense_ws_kernel.py` `45cb68ce…`、`_gqa_sw_fwd_wgmma_pipelined_kernel.py` `04e65096…`（= r5 per-file 哈希） | task 精度通过（逐轮 L0 日志）；**无单份最终汇总日志/通过数** | r5 已采纳；AIV 天花板 ≈2.8%，未达 90% MFU；任务 DONE | E01 |
| 2 | IndexedExpertMLPFwdOp | `moe/indexed_expert_mlp.py` → perf_opt 三文件 `_indexed_expert_gemm.py` `7ea9e16e…`、`_route_stats.py` `2b914ad8…`、`_weighted_reduce.py` `a98efab…` | `perf_opt/logs/final_checks.log` `[PRECISION_PASS]` | r2 已采纳；MBU 96.4% ≥90% **达标**；任务 DONE | E02 |
| 3 | MLAVarlenFwdOp | `attention/mla_varlen.py` → perf_opt `_mla_varlen_fwd_kernel.py` `0cf788c3…`（= r12/r15 同一字节） | `logs/r15/final_precision_all_r12.log` `[PRECISION_PASS]`，boundary 12 cases | r15 未取得加速（同字节复测）；主工程 = r12 版；MFU 57.23% <80%，需改设计 | E03 |
| 4 | FusedMoESharedExpertFwdOp | 复合：routed `moe_grouped_gemm` perf_opt `_moe_grouped_gemm_mma_kernel.py` `51d8e4e8…`；shared `shared_expert_mlp` **baseline** `_gemm_basic_kernel.py` `2681aa9e…` + `_silu_mul_fused_kernel.py` `9f87ecda…`；composite `fused_moe_shared_expert.py` | `round3/cert_L0_boundary_L2.log` L2 PASS；`conductor_regression/L1.log` L1 PASS（shared/routed 均 PASS） | r2 已采纳；3 个 tune 中 2 达标（t32/kimi），t4096 未达；任务 DONE | E04 |
| 5 | MoEPostPermuteFwdOp | `moe/moe_post_permute.py` → perf_opt `moe_post_permute_fwd.py` `e6e27289…`（= r3 final；r5 沿用） | `logs/final/precision_all.log` `[PRECISION_PASS]` | r3 已采纳；r5 结构性轮**无新采纳**；**官方 MBU 验收：待确认**（60.9% 旧 / 68.7% r5 union / 77.4% burst） | E05 |
| 6 | FP8QuantPerTokenGroupFwdOp | `quantization/fp8_quant.py` → perf_opt `_fp8_quant_kernel.py` `c63f42b7…`（= r2 final） | 个人主工程 `test_fp8_quant.py` **10 passed**（卡 1）；最小分组用例 scale/code 0 差异 | r2 已采纳；MBU 19.5% <90%；契约仅确认 4D 预切组，flat group_size/尾组待确认 | E06 |
| 7 | DeltaNetFwdOp | `linear_attention/deltanet_fwd.py` → wrapper **直接导入 9 个 perf_opt 模块**（`_build_fused_chunk_gdr_fwd_kernel.py` `0431738e…`、`_build_partition_states_kernel.py` `cbce2917…`、`_build_prefill_fwd_kernel.py` `34a682c8…`、`_build_prepare_h_kernel.py` `41f67bc5…`、`_partition_scan_kernel.py` `56ea430b…`、`_prefill_blocksolve_A_bthd_tl.py` `ce94a282…`、`chunk_prepare_program.py` `4a28ab6b…`、`chunk_scan_program.py` `f4ac70cf…`、`delta_decode_tl.py` `7333783b…`）；目录共 12 个 .py = 9 + `__init__.py` + `chunk_output_program.py` + `chunk_state_program.py` | task opt_log 记录 L0/L1/L2/boundary 通过；**最终汇总日志未定位** | r8 已采纳；MFU 0.5099% <AIV 天花板，设计层已冻结；**r8 指标按历史聚合数据引用；9 个直接导入已定位，另外 2 个 builder 的活跃/逐文件映射与最终精度证据待核验（G-07）** | E07 |
| 8 | TopKMaskFwdOp | `sampling/top_k_mask.py` → perf_opt `_top_k_mask_kernel.py` `dfb7978b…`（= r5 final；r6 final 同字节） | r6 `l0_ns2_all.log` 97/97（候选）；r5 任务 L0/L1 记录 | r5 已采纳；**r6 = no_gain**，保留 r5；**官方 MBU 验收：待确认**（53.7% 7 例 / 49.8% 9 例 / 79.25% r5 burst） | E08 |
| 9 | GLAFwdOp | `linear_attention/gla_fwd.py` → **baseline** 五模块（`_gla_fwd_h0_scan_kernel.py` `4cf5d5ca…`、`_gla_fwd_h_summary_kernel.py` `22d1ea68…`、`_gla_fwd_partitioned_replay_kernel.py` `345d4360…`、`gla_fwd_a_kernel.py` `19051572…`、`gla_precompute_g_kernel.py` `8ec13cd9…`） | 个人主工程 `test_gla.py` **13 passed**（基线）；r6 候选 13 passed；回退后 13 passed | **r6 未采纳**（整轮 1.17× 未达；8 tune +8.37%，9 例 +8.70%）；主工程 r5；MFU 1.421%/MBU 8.618% <90% | E09 |
| 10 | SSDRecurrentFwdOp | `mamba/ssd_recurrent.py` → perf_opt `_ssd_decode_kernel.py` `6dbf9364…`（= r2 final） | `conductor_regression/level_all.log` `[PRECISION_PASS]`，boundary 13 cases | r2 已采纳；MBU 93–95% **达标**；780m `no_gain`；任务 DONE | E10 |
| 11 | TopKTopPMaskFwdOp | `sampling/top_k_top_p_mask.py` → perf_opt `_top_k_top_p_mask_kernel.py` `f143d149…`（= r3 final） | 个人主工程：候选 92/92（L0 61/L1 11/L2 5/boundary 15）；`test_top_k_top_p_mask.py` **31 passed** | r3 已采纳；达到 3% 采纳线（8 tune +3.268%/+3.353%），6% 目标未达；**官方 MBU 验收：待确认**（19.6% r2 busy-union / 22.69% r3 burst，版本/协议不同，不是同口径增益）；完整 Op +0.709% 单列 | E11 |

## 3. 证据附录（每个算子固定六项）

### E01 GQADenseFwdOp

1. **生效调用链与哈希**：`ops/attention/gqa_dense.py` → `kernels/attention/gqa_dense/gqa_dense.py`；
   活跃 import 为 perf_opt 三文件，哈希 `2b233af7…` / `45cb68ce…` / `04e65096…`，与
   `gqa_opt_r5/perf_opt/` 同名文件逐字节一致；任务聚合 `GQADenseFwdOp.py` 为 `c48c8f13…`。
2. **正确性**：任务逐轮 `perf_opt/logs/*/precision_L0_*.log`；最终三文件与 r5 per-file 哈希一致。
   缺一份“最终聚合精度汇总 + 通过数”，见 G-01。
3. **比较对象**：初始 = 历史总表（`00_INDEX` 0.059%/1.5%）；本轮起点 = r5 任务 baseline
   （`perf_records` 13 tune，Σ 14 281.0 µs）；主工程 = r5 三文件。
4. **性能原始记录和算法**：`gqa_opt_r5/perf_opt/perf_records.jsonl`（49 行，13 final）；
   final Σ 13 850.5 vs base 14 281.0 = **+3.01%**；MFU/MBU 按 13 final 的 flops/bytes/duration
   复算 = **0.418% / 11.12%**（与历史表一致）。
5. **采纳及验收**：r5 已采纳；相对初始 0.059%→0.418%（约 7.1×），但 AIV 天花板 ≈2.8%，
   未达 90% MFU；任务 DONE。
6. **待补证据**：最终聚合精度日志/通过数；初始 MFU/MBU 的原始样本；初始实现的版本文件。

### E02 IndexedExpertMLPFwdOp

1. **生效调用链与哈希**：`ops/moe/indexed_expert_mlp.py` → `kernels/moe/indexed_expert_mlp/indexed_expert_mlp.py`；
   perf_opt 三文件 `7ea9e16e…` / `2b914ad8…` / `a98efab…`；任务最终聚合 `IndexedExpertMLPFwdOp.py`
   为 `cd3cb6ec…`（= `round3_merged.py`）。
2. **正确性**：`perf_opt/logs/final_checks.log` `[PRECISION_PASS]`；`l0/` 有 round0/round1/round2 的 L0；
   8 tune + smoke 精度通过（见 final_checks）。
3. **比较对象**：初始 = 历史 0.806%/94.8%；本轮起点 = r0 baseline（`00087791…`）；
   主工程 = r2 三文件（聚合 `cd3cb6ec…`）。
4. **性能原始记录和算法**：`perf_records.jsonl` 112 行；8 final（`merged_best`，`cd3cb6ec…`）；
   Σ 50 340.0 vs baseline 51 094.75 = **+1.48%**；按 final flops/bytes 复算
   **MFU 0.820% / MBU 96.40%**（历史 0.811%/96.5%，差异在窗口/舍入）。
5. **采纳及验收**：r2 已采纳；MBU 96.4% ≥90% **达标**；MFU 0.820% 是算术强度决定，
   不是实现问题；任务 DONE。
6. **待补证据**：~~聚合→三文件映射~~ **已闭合**：`perf_opt/dropin_pkg/` 三文件与主工程三文件逐字节一致；仅剩初始原始样本待对账。

### E03 MLAVarlenFwdOp

1. **生效调用链与哈希**：`ops/attention/mla_varlen.py` → `kernels/attention/mla_varlen/mla_varlen.py`；
   perf_opt `_mla_varlen_fwd_kernel.py` `0cf788c3…` = r12 final = r15 final（同字节）。
2. **正确性**：`mla_varlen_opt_r15/perf_opt/logs/r15/final_precision_all_r12.log`
   `[PRECISION_PASS]`，boundary 12 cases；r15 的候选失败日志（L1 NaN）也保留在 `logs/r15/`。
3. **比较对象**：初始 = 历史 0.051%/0.0%；r12 = 本轮主体（4 workload，
   base 144 966 → final 145 158.25，−0.13%）；r15 = 同字节复测（147 974.5 → 147 758.75，
   +0.15%，加权 MFU 56.136→56.218%）；主工程 = r12/r15 同字节。
4. **性能原始记录和算法**：`mla_varlen_opt_r12/perf_opt/perf_records.jsonl`（8 行）与
   `r15`（20 行）；历史总表 57.23% 来自 r12 报告的 4 例加权；r15 同窗口为 56.218%，
   属窗口漂移。MBU 7.28%（历史）。
5. **采纳及验收**：r15 **未取得可采纳加速**（最终交付件 = r12 body 逐字节）；主工程保留
   r12 版；57.23% <80% MFU，瓶颈是 L0 满配与跨核 handoff，需改设计；任务 DONE。
6. **待补证据**：r12 报告 57.23% 与 r15 56.218% 的官方口径选择；初始原始样本；
   split-K/双链设计的实测证据（未做）。

### E04 FusedMoESharedExpertFwdOp

1. **生效调用链与哈希**：`ops/moe/fused_moe_shared_expert.py` = `FusedMoEFwdOp`（routed）
   + `SharedExpertMLPFwdOp`（shared）。
   - routed：`moe_grouped_gemm` perf_opt `_moe_grouped_gemm_mma_kernel.py` `51d8e4e8…`；
   - shared：`shared_expert_mlp` **baseline** `_gemm_basic_kernel.py` `2681aa9e…` +
     `_silu_mul_fused_kernel.py` `9f87ecda…`（perf_opt import 被注释）。
2. **正确性**：`fused_moe_opt_r2/perf_opt/logs/round3/cert_L0_boundary_L2.log` L2 PASS；
   `conductor_regression/L1.log` L1 PASS（shared/routed 均 PASS）；smoke 精度在 `round1/artifact_L0.log`。
3. **比较对象**：初始 = 历史 14.40%/62.8%；本轮起点 = `round0_baseline.py`（`9342fcef…`）；
   主工程 = routed perf_opt + shared baseline；任务聚合 `FusedMoESharedExpertFwdOp.py` `5d4845c3…`。
4. **性能原始记录和算法**：`fused_moe_opt_r2/perf_opt/perf_records.jsonl` 9 行；
   3 final（`r1_persist_l2`，`5d4845c3…`）；Σ 61 015.25 vs 74 242.0 = **+17.82%**；
   历史总表 **MFU 17.52% / MBU 82.1%**；t32 的 MBU 142.41% 是 roofline 伪值。
5. **采纳及验收**：r2 已采纳；3 个 tune 中 t32/kimi 达标（MBU 142.4%/82.4%），
   t4096 未达（MFU 34.644%）；复合算子的 shared 路径仍 baseline，符合 r2 结论；
   任务 DONE。
6. **待补证据**：~~routed/shared 映射~~ **已闭合**：`cand/gg_final.py` 与主工程 routed kernel 逐字节一致；shared baseline 两文件即 r2 的 shared 路径。仅剩 t4096 的进一步优化证据（未做）与聚合文件其余测试段的逐字节对照。

### E05 MoEPostPermuteFwdOp

1. **生效调用链与哈希**：`ops/moe/moe_post_permute.py` → `kernels/moe/moe_post_permute/moe_post_permute.py`；
   perf_opt `moe_post_permute_fwd.py` `e6e27289…` = r3 final = r5 final（同字节）。
2. **正确性**：`moe_post_permute_opt_r5/perf_opt/logs/final/precision_all.log`
   `[PRECISION_PASS]`（含 boundary）；r3 的 `logs/` 也有 L0。
3. **比较对象**：初始 = 历史 0.110%/29.3%；r3 起点 = `lib_stage3`（`ba9ee10c…`）；
   r5 起点 = r3 final（`e6e27289…`）；主工程 = r3/r5 同字节。
4. **性能原始记录和算法**：`moe_post_permute_opt_r5/perf_opt/perf_records.jsonl` 4 行；
   final burst 10.435 vs baseline 23.626 = **+55.83%**；同窗口 union 11.75 µs，
   **MBU 68.7%（union）/ 77.4%（burst）**；历史表 60.9% 来自更早的 r3 窗口（13.25 µs）。
5. **采纳及验收**：r3 已采纳；r5 是结构性轮，S1/S2/S3/S5 纸面否决、S4 无 +4% ⇒
   **不安装/不切换**；主工程保持 e6e27289；MBU 68.7%（union）<90%；任务 DONE。
6. **待补证据**：官方 MBU 口径选择（60.9 旧窗口 / 68.7 r5 union / 77.4 burst）；
   r5 `STRUCT_PLAN_R5.md` 与最终窗口的对账；初始原始样本。

### E06 FP8QuantPerTokenGroupFwdOp

1. **生效调用链与哈希**：`ops/quantization/fp8_quant.py` → `kernels/quantization/fp8_quant/fp8_quant.py`
   → perf_opt `_fp8_quant_kernel.py` `c63f42b7…` = `examples/fp8_opt_r2/perf_opt/FP8QuantFwdOp.py`。
   类名映射：GPU `FP8QuantFwdOp` + `AscendFP8QuantPerTokenGroupKernel`（commit `2362d1e9…`）。
2. **正确性**：个人主工程 `pytest tests/ops/test_fp8_quant.py -q` → **10 passed**（4.12s，卡 1）；
   最小同 token 两组用例 scale = `1/448` / `8/448`，code 0 差异；
   `CONTRACT_REVIEW.md` 记录完整公式与 4D 预切组边界。
3. **比较对象**：初始 = 历史 0.033%/7.3%；本轮起点 = Stage 3 baseline `2ded3075…`；
   主工程 = r2 final `c63f42b7…`。
4. **性能原始记录和算法**：`fp8_opt_r2/perf_opt/perf_records.jsonl` 82 行；5 final
   （`r3_auto`，`c63f42b7…`）；Σ 26.39 vs 72.012 = **+63.35%**；
   final MBU 16.87/17.03/27.81/17.29/17.29%（逐例），历史加权 19.5%；
   MFU 0.094–0.097%（manifest flops 决定，无参考意义）。
5. **采纳及验收**：r2 已采纳；MBU 19.5% <90%，kernel 4.3–6.0 µs 的固定开销是物理下限；
   契约仅确认 4D 预切组，flat `group_size`/非整除尾组待确认；任务 DONE。
6. **待补证据**：若项目要求 flat+group_size/尾组，需提供参考版本；初始原始样本；
   历史性能只覆盖已验证的 5 个 shape。

### E07 DeltaNetFwdOp

1. **生效调用链与哈希**：`ops/linear_attention/deltanet_fwd.py` → `deltanet_fwd.py`；
   wrapper **直接导入 9 个 perf_opt 模块**：`_build_fused_chunk_gdr_fwd_kernel.py` `0431738e…`、
   `_build_partition_states_kernel.py` `cbce2917…`、`_build_prefill_fwd_kernel.py` `34a682c8…`、
   `_build_prepare_h_kernel.py` `41f67bc5…`、`_partition_scan_kernel.py` `56ea430b…`、
   `_prefill_blocksolve_A_bthd_tl.py` `ce94a282…`、`chunk_prepare_program.py` `4a28ab6b…`、
   `chunk_scan_program.py` `f4ac70cf…`、`delta_decode_tl.py` `7333783b…`。
   目录另有 `__init__.py`、`chunk_output_program.py`、`chunk_state_program.py`（共 12 个 .py）；
   `__init__.py` re-export 11 个工厂；`chunk_output_program.py` 通过
   `_sibling("chunk_state_program", ...)` 引用 `chunk_state_program`。这两个 builder **不是
   wrapper 直接导入**，其在本 Op 路径中的活跃/测量映射仍待逐文件核验（G-07）；不能据此推断
   它们永不执行。任务最终聚合 `DeltaNetFwdOp.py` 为 `d0b3c915…`。
2. **正确性**：task opt_log 记录 L0/L1/L2/boundary 通过；`logs/l0/` 有各候选 L0；
   **未定位最终聚合精度汇总日志**，见 G-07。
3. **比较对象**：初始 = 历史 0.055%/0.4%；本轮起点 = r7 采纳版（wrapper 直接导入 9 个；
   目录 12 个 .py；块解 `ce94a282…`）；主工程 = r8 同一 9 个直接导入 + 目录内 2 个 builder。
4. **性能原始记录和算法**：`deltanet_fwd_opt_r8/perf_opt/perf_records.jsonl` 44 行；
   18 final（`r8_c5_all`，`d0b3c915…`）；Σ 15 951.5 vs 16 326.5 = **+2.30%**；
   MFU 按 final flops 复算 **0.510%**（历史 0.5099%）；MBU 历史 2.43%。
5. **采纳及验收**：r8 已采纳（r7→r8 仅 +2.30%，但 r7/r8 均为设计层收束）；
   MFU 0.51% 远低于 AIV 天花板 ≈2.8%，block-solve 语句数/串行 Cube 是设计层限制；
   任务 DONE。
6. **待补证据**：9 个直接导入已定位；`chunk_output_program.py`/`chunk_state_program.py` 非
   wrapper 直接导入（后者由前者 `_sibling` 引用），其活跃/逐文件映射仍待核验。聚合
   `d0b3c915…` 只声明 `TUNED_NAMES`（9 个）与 `TUNED_PACKAGE`，未内嵌逐文件哈希；
   r8 指标按历史聚合数据引用。最终精度汇总日志/通过数、MBU 的 bytes 原始记录（final 记录
   缺 bytes）也待补。

### E08 TopKMaskFwdOp

1. **生效调用链与哈希**：`ops/sampling/top_k_mask.py` → `kernels/sampling/top_k_mask/top_k_mask.py`
   → perf_opt `_top_k_mask_kernel.py` `dfb7978b…` = r5 final = r6 final（同字节）。
2. **正确性**：r6 `perf_opt/logs/l0_ns2_all.log` L0 69/69、L1 12/12、L2 4/4、boundary 12/12
   （候选 ns2）；r5 任务 L0/L1 记录；r6 `CLOSING.md` 记录 recon 68/69 的 L0-13 失败。
3. **比较对象**：初始 = 历史 0.074%/41.7%；r5 起点 = `eb7fac4c…`；r6 起点 = r5 final
   `dfb7978b…`；主工程 = r5 final。
4. **性能原始记录和算法**：`top_k_mask_opt_r5/perf_opt/perf_records.jsonl` 36 行；
   9 final（`r5_final_round2_fulltile`，`dfb7978b…`）；Σ 172.303 vs 188.988 = **+8.83%**
   （同窗口配对 +8.62%）；r5 busy-union 映射 MBU per-case 最高 124.2%、主要饱和档 82%；
   历史 7 例报告 53.7%、9 例 index 49.8%、r5 burst 记录 79.25% 是三种不同口径。
   r6：9 tune Σ 172.470→172.941（−0.273%），qwen −1.618%、deepseek −1.562%，**no_gain**。
5. **采纳及验收**：r5 已采纳；**r6 no_gain，保留 r5**；MBU 口径未统一（53.7/49.8/79.25），
   按历史 53.7/49.8 均 <90%；任务 DONE。
6. **待补证据**：官方 MBU 口径（7 例 vs 9 例 vs burst）；初始原始样本；r6 的 A/B 窗口
   缺窗口内哨兵（`CLOSING.md` 已记录）。

### E09 GLAFwdOp

1. **生效调用链与哈希**：`ops/linear_attention/gla_fwd.py` → `gla_fwd.py`（wrapper）；
   当前 **baseline** 五模块（`4cf5d5ca…` / `22d1ea68…` / `345d4360…` / `19051572…` / `8ec13cd9…`）；
   r6 bundle `b7884f33…` 只在 `perf_opt/`，未被导入；wrapper 回退哈希 `7e5cf06c…`。
2. **正确性**：个人主工程 `pytest tests/ops/test_gla.py -q`：基线 **13 passed**（402.25s）、
   r6 **13 passed**（392.17s）、回退后 **13 passed**（339.86s）；日志在
   `gla_fwd_opt_r6/perf_opt/logs/`。
3. **比较对象**：初始 = 历史 0.228%/1.3%；r5 = 主工程生效（2 746 µs，MFU 1.421%/MBU 8.618%）；
   r6 = 未采纳候选（8 tune 2 759.25→2 528.25 µs，+8.37%；9 例含 smoke +8.70%）。
4. **性能原始记录和算法**：`gla_fwd_opt_r6/perf_opt/perf_records.jsonl`（32 行，8 final）；
   历史 r6 8 tune Σ 2 746.0→2 550.5 = **+7.12%**；个人 A/B 8 tune **+8.37%**、
   9 例 **+8.70%**；kernel union 与 host events 分开；events 的 2k/4k 有离群值。
5. **采纳及验收**：r6 整轮 1.17× / MFU 1.66% / MBU 10.1% **未达**；O2b `a`+`replay`
   1.342–1.562× 来自历史子阶段，本轮无法独立复核；**r6 不采纳，主工程 r5**；
   r6 的 14–21% bf16 提升作为未采纳实验附注；任务 DONE（r6 任务本身）。
6. **待补证据**：r6 的 `a+replay` 子指标独立复测；r6 窗口内哨兵；初始原始样本；
   r5 的官方 MFU/MBU 口径与 r6 1.539/9.33 的版本对照（已注明）。

### E10 SSDRecurrentFwdOp

1. **生效调用链与哈希**：`ops/mamba/ssd_recurrent.py` → `kernels/mamba/ssd_recurrent/ssd_recurrent.py`
   → perf_opt `_ssd_decode_kernel.py` `6dbf9364…` = r2 final。
2. **正确性**：`ssd_recurrent_opt_r2/perf_opt/logs/conductor_regression/level_all.log`
   `[PRECISION_PASS]`，L0/L1/L2/boundary 全过，boundary 13 cases。
3. **比较对象**：初始 = 历史 0.121%/30.1%；本轮起点 = Stage 3 baseline（`9b8375eb…`）；
   主工程 = r2 final `6dbf9364…`。
4. **性能原始记录和算法**：`ssd_recurrent_opt_r2/perf_opt/perf_records.jsonl` 33 行；
   6 final（`final`，`6dbf9364…`）；Σ 102.325 vs 120.426 = **+15.03%**；
   MBU 93–95%（实测 1494/1517/2242 GB/s）；**2p7b 的 140% 单列为 roofline 模型估算异常**，L2 驻留是**可能解释**，尚无硬件计数器证据；
   MFU 0.402%。
5. **采纳及验收**：r2 已采纳；MBU 93–95% ≥90% **达标**；`mamba2-780m` 为 `no_gain`
   （已贴本机 HBM 墙）；任务 DONE。
6. **待补证据**：780m 的 `perf_feedback.md` 与后续优化方向；初始原始样本；
   2p7b 的 MBU>100% 已在交付表单列为 roofline 模型估算异常，L2 驻留需硬件计数器证据才能定论。

### E11 TopKTopPMaskFwdOp

1. **生效调用链与哈希**：`ops/sampling/top_k_top_p_mask.py` → `kernels/sampling/top_k_top_p_mask/top_k_top_p_mask.py`
   → perf_opt `_top_k_top_p_mask_kernel.py` `f143d149…` = r3 final。
2. **正确性**：个人主工程候选 92/92（L0 61/L1 11/L2 5/boundary 15）；
   `pytest tests/ops/test_top_k_top_p_mask.py -q` **31 passed**（10.96s，卡 1）；
   日志在 `top_k_top_p_mask_opt_r3/perf_opt/logs/`。
3. **比较对象**：初始 = 历史 0.002%/1.0%；r2 = 上一版（`4be77e72…`，8 final，Σ 632.5）；
   r3 起点 = r2 final；主工程 = r3 final `f143d149…`。
4. **性能原始记录和算法**：`top_k_top_p_mask_opt_r3/perf_opt/perf_records.jsonl` 24 行；
   8 final（`r3_maskvalue`，`f143d149…`）；**w3 的 8 tune A=541.5885 µs、B=523.8899 µs，
   降幅 (A−B)/A = +3.268%**（`w3_personal_1fe4f64d/summary.json`，按 `kind=tune` 过滤 8 行）。
   另：`perf_records.jsonl` 的 8 条 `phase=baseline` 合计 **541.575 µs**，是 Final 表使用的
   另一窗口基线，**不作为 w3 的 A 腿**。
   个人复核 kernel 窗口 Σ 510.858 vs 528.584 = **+3.353%**（8 tune）；
   两轮都覆盖 8 tune + 3 smoke，但 **8.70% 是 GLA r6 的数据，不属于 TopKTopP**；
   TopKTopP 的完整 Op 口径为 **+0.709%**，单列，不与 kernel 口径相加。
   MBU：19.6% 是 r2 busy-union 历史值；22.69% 是 r3 burst 复算值；两者版本/协议不同，
   **不是同口径增益**。
5. **采纳及验收**：r3 已采纳；**达到 3% 采纳线（+3.268%/+3.353%），6% 目标未达**；
   单例最大回退 −0.317%（`llama-8b-b1-f32`）<1.5%；**官方 MBU 验收：待确认**
   （19.6% r2 busy-union / 22.69% r3 burst，版本/协议不同）；任务 DONE。
6. **待补证据**：官方 MBU 口径（busy-union 19.6% vs burst 22.69%）；初始原始样本；
   r3 的 w2 历史窗口无候选哈希（已用 w3/review 替代，保留记录）。

## 4. 验收缺口清单（按影响排序）

| ID | 缺什么 | 影响哪个结论 | 最小补齐办法 |
|---|---|---|---|
| G-00 | 初始 MFU/MBU 的原始样本/版本文件（历史报告值） | 总表“初始”列只能标历史值 | 在各任务 `perf_records` 找对应 baseline；找不到则在交付表标“历史值待复核” |
| G-01 | GQA 最终聚合精度日志/通过数 | GQA“正确性”不能给出通过数 | 用最终三文件跑一次 `tests/ops/test_gqa.py`，或找 `gqa_opt_r5` 最终 precision 汇总 |
| G-02 | **已闭合（2026-12-09 静态对账）**：IEM `perf_opt/dropin_pkg/` 三文件与主工程三文件逐字节一致（`7ea9e16e…`/`2b914ad8…`/`a98efab…`） | 无 | 保留 `check_dropin_pkg.py` 作为复跑证据 |
| G-03 | MLA 57.23%（r12 报告）vs 56.218%（r15 同窗口）的官方口径 | “优化后 MFU”二选一 | 用 r12 报告值作主表，r15 标注同字节复测漂移；或项目方指定 |
| G-04 | **已闭合（2026-12-09 静态对账）**：r2 的 `cand/gg_final.py` 与主工程 routed `_moe_grouped_gemm_mma_kernel.py` 逐字节一致（`51d8e4e8…`）；shared 仍走 baseline 两文件（`2681aa9e…`/`9f87ecda…`），与 `build_artifact.py` 的“tuned routed + Stage 3 shared”一致 | 无 | 保留 `build_artifact.py`/L1 日志作复跑证据 |
| G-05 | MoEPost 官方 MBU 口径（60.9 旧 / 68.7 union / 77.4 burst） | “优化后 MBU”取值 | 项目方指定；主表按历史 60.9，附录列 r5 union 68.7/burst 77.4 |
| G-06 | FP8 flat `group_size`/非整除尾组参考版本 | 契约是否只到 4D 预切组 | 提供 vLLM 参考版本/字段；否则交付表写“4D 预切组等价，flat/尾组待确认” |
| G-07 | DeltaNet **9 个直接导入**已定位；12 个目录文件中 `chunk_output_program.py`/`chunk_state_program.py` **非 wrapper 直接导入**（`chunk_output_program` 通过 `_sibling` 引用 `chunk_state_program`），其活跃/测量映射待核验；最终精度汇总日志/通过数待补。聚合只声明 `TUNED_NAMES` 9 个与 `TUNED_PACKAGE`，未内嵌逐文件哈希 | 正确性通过数、主工程精确版本；r8 指标按历史聚合引用 | 跑最终文件 `--level all`；按 `TUNED_NAMES` 与主工程 9 个直接导入逐工厂 diff；对 2 个非直接 builder 做调用链核验 |
| G-08 | TopKMask 官方 MBU 口径（7 例 53.7 / 9 例 49.8 / r5 burst 79.25） | “优化后 MBU”三选一 | 项目方指定；主表按历史 53.7，附录列 49.8/79.25 |
| G-09 | GLA r6 `a+replay` 子指标独立复测；r6 窗口内哨兵 | **仅影响未采纳 r6 实验附注，不影响当前生效 r5 的项目验收** | 用 r5/r6 的 per-launch 分解重跑；或保留历史子阶段值并标注“未独立复核” |
| G-10 | TopKTopP 官方 MBU 口径（19.6 busy-union vs 22.69 burst） | “优化后 MBU”二选一 | 项目方指定；主表按历史 19.6，附录列 r3 burst 22.69 |
| G-11 | SSD 2p7b MBU 140% 的 roofline 模型估算异常 | 交付表 MBU 可能 >100% | 已单列标注；L2 驻留写成“可能解释”，补充硬件计数器证据后才能定论 |
| G-12 | 各任务目录/日志未纳入 Git，**待持久归档** | 影响：接手人仅凭 HEAD 无法定位未跟踪产物；报告交付需随附归档目录或哈希清单 | 交付时打包任务目录，或把关键文件哈希写入本报告/提交说明 |

## 5. 反查结果

- 11 个算子齐全，名称与原任务表一致；FP8 类名映射已在 E06 注明。
- 主工程生效版本：GQA/IEM/MLA/FusedMoE(routed)/MoEPost/FP8/DeltaNet/TopKMask/SSD/TopKTopP
  走 perf_opt；GLA 走 baseline（r6 未采纳）；FusedMoE shared 走 baseline。
- 候选测试/候选指标与生效版本分开：GLA r6、TopKMask r6、MoEPost r5、TopKTopP w2/w3、
  FP8 flat 契约均单列。
- 百分比/加速倍数/时间单位一致：总表用 µs；MFU/MBU 用 %；降幅公式已注明。
- 缺证据项均给出“缺什么/影响哪个结论/最小补齐办法”。

---

### 附：报告依赖的关键未跟踪文件（持久归档位置）

| 文件 | SHA-256 / 说明 |
|---|---|
| 本报告 | `examples/TileOPs/reports/DELIVERY_11OPS_20261209.md`（本轮新增） |
| TopKTopP 收尾 | `examples/top_k_top_p_mask_opt_r3/perf_opt/CLOSING.md` |
| TopKTopP 复核原始 | `examples/top_k_top_p_mask_opt_r3/perf_opt/profiles/op_ab_review/op_review_card3/summary.json` |
| TopKMask r6 收尾 | `examples/top_k_mask_opt_r6/perf_opt/CLOSING.md` |
| GLA 集成记录 | `examples/gla_fwd_opt_r6/perf_opt/PERSONAL_INTEGRATION.md` |
| FP8 契约记录 | `examples/fp8_opt_r2/perf_opt/CONTRACT_REVIEW.md` |
| 各任务 perf_records | `examples/<task>/perf_opt/perf_records.jsonl`（路径见各附录） |

## 6. 交付摘要（修正串项后）

- **TopKTopP r3**：两轮都覆盖 8 tune + 3 smoke；8 个 tune 的 kernel 总时延分别下降
  **3.268%** 和 **3.353%**；完整 Op 时延下降 **0.709%**，单列，不与 kernel 口径相加。
  **8.70% 是 GLA r6 的数据，不属于 TopKTopP。**
- **GLA r6**：8 tune 下降 **8.37%**；含 smoke 的 9 例下降 **8.70%**；两组都是 r6 候选数据，
  主工程生效版本仍是 **r5**（r6 未采纳）。
- 官方 MBU 验收：MoEPost / TopKMask / TopKTopP 均标 **待确认**；历史值、union、burst
  各自保留版本/协议标签，确认前不当作同口径增益。
- 本轮结论：**交付报告完成，项目验收缺口已登记**。
