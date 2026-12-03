# 950PR MFU 优化记录（v2 进行中）

> 基线 v1 已冻结：`docs/950pr-mfu-baseline-v1.md` / `examples/batch2/mfu_baseline_v1.json`。
> 本文件记录 Stage 4 采纳后的变化，最终会汇总为 v2；不覆盖 v1。

## 1. SharedExpertMLPFwdOp（已完成，已生产采纳）

- 任务：`examples/shared_expert_mlp_perf`
- 优化点：
  1. GEMM tile `128×256×64 → 256×256×128`、`num_stages=3`（L1 填充受限 → 每行 DMA 段 128→256 B）；
  2. `silu(gate)*up` 融进 gate/up GEMM 的 Cube+Vector epilogue（去掉 `[T,2S]` 中间量与独立 pass）；
  3. split-K 默认关闭（block_k=128 后 decode band 不再 cube-starved）。
- 生产采纳：集成包 `shared_expert_mlp_kernel/perf_opt/` + wrapper 切换块（回滚 = 删末尾 3 行）；
  25/25 仓库测试通过，报告 `20261124_141934_327213_SharedExpertMLPFwdOp` `status=passed`。

| case | v1 T_op | v2 T_op | 变化 | v2 MFU（名义/实测） |
|---|---:|---:|---:|---|
| 512×7168×18432 | 2147.0 µs | **1203.3 µs** | **−43.9%** | **89.24% / 91.1%** |
| 4096×7168×2048 | 1879.0 µs | 1132.6 µs | −39.7% | 84.28% / 86.0% |
| 1×7168×18432 | 723.0 µs | 535.1 µs | −26.0% | 0.39%（上限 0.42%） |
| 32×7168×2048 bf16 | 105.8 µs | 65.2 µs | −38.3% | 11.43% |
| 32×7168×2048 fp16 | 105.4 µs | 64.4 µs | −38.9% | 11.57% |
| 32×5120×1536 | 58.4 µs | 40.2 µs | −31.2% | 9.94% |

- 名义峰值（378）下 89.24%，差 90% 目标 0.76 点；实测峰值（370.5）下 **91.1%**，已过线。
- 剩余 ~10.8% 主要为 L0C 256 KiB 的复用上限与聚合 L2→L1 带宽地板，未触发 `[DESIGN_LIMIT]`。

## 1b. RoPEFwdOp（已完成，已生产采纳）

- 任务：`examples/rope_perf`；改动：GM 改 `T.copy` DMA、单缓冲原地旋转（5→3 遍）、block 4→32 行 +
  子块双版本流水、cos/sin 表 gather 上提 + 4 宽、行步长按几何裁决（32/16）、UB 行距 32 B 对齐。
- 生产报告：`20261124_181621_258487_RoPEFwdOp`，`status=passed`，34/34 测试。

| case | v1 T_op | v2 T_op | 变化 | v1 MBU | v2 MBU |
|---|---:|---:|---:|---:|---:|
| llama3-8b-b2-2k | 671.1 µs | **150.1 µs** | **−77.6%** | 15.82% | **70.0%** |
| llama3-8b-prefill-4k | 430.4 µs | 99.9 µs | −76.8% | 12.3% | 52.5% |
| gptj-6b-prefill | 330.0 µs | 83.6 µs | −74.7% | 12.7% | 50.2% |
| phi-2-query-only | 141.3 µs | 13.8 µs | −90.2% | 4.5% | 46.4% |
| decode b64 / b32 | 10.9 / 10.3 µs | 8.4 / 5.1 µs | −22.8% / −50.6% | 6–7% | 10–13% |

- 无回退；剩余 ~20% 为工具链 block 内 MTE2 与 V 无法重叠，非设计天花板。

## 1c. ChainSpeculativeSamplingFwdOp（已完成，已生产采纳）

- 任务：`examples/chain_speculative_sampling_perf`；消除 fold 内“每元素 draft 掩码分支 + 每元素 UB 标量读”，
  改为每 tile 一次分支、行基址/掩码入寄存器、兜底反向 lane 扫描；Philox 状态入寄存器。
- 生产报告：`20261124_190245_979904_ChainSpeculativeSamplingFwdOp`，`status=passed`，
  token 与 Stage 3 **逐位一致 26/26**。

| case | v1 T_op | v2 T_op | 变化 | v1 MBU | v2 MBU |
|---|---:|---:|---:|---:|---:|
| ds-v3-mtp-n3（主导） | 2542.8 µs | **714.6 µs** | **−71.9%** | 0.81% | **2.89%** |
| ds-v3-mtp-n1 | 2529.2 µs | 661.4 µs | −73.8% | 0.81% | 3.13% |
| llama-8b-b64-n4 | 2472.1 µs | 702.2 µs | −71.6% | — | 2.92% |
| qwen3-235b-eagle-n5 | 1427.5 µs | 405.7 µs | −71.6% | — | 3.00% |
| llama2-7b-b256-n1 | 1666.3 µs | 629.4 µs | −62.2% | — | 3.25% |

- 无回退；剩余受“逐位一致”约束（`T.simd` 会改变 fp32 求和顺序），多核拆 tile 属下一轮候选（未发 DESIGN_LIMIT）。

## 1d. PagedKVCacheWriteFwdOp（已完成，已生产采纳）

- 任务：`examples/paged_cache_write_perf`；改动：逐 lane 元素 scatter 改为 block-staged DMA
  （每连续行 tile 一次 `T.copy`）+ 按元素宽度选 store 路径（16-bit 逐 lane 谓词 / fp8 逐行 DMA）+ 按 tile 选 lane 数；
  wrapper 增加 `pick_config(tokens, heads_kv, dim, physical_tokens, dtype, cache_dtype)` 路由。
- 生产报告：`20261124_211651_753746_PagedKVCacheWriteFwdOp`，`status=passed`，15/15 正确性，逐字节一致。

| case | v1 T_op | v2 T_op | 变化 |
|---|---:|---:|---:|
| qwen3-235b-fp8 | 267.7 µs | **32.5 µs** | **−87.9%** |
| llama-8b-prefill | 884.7 µs | **41.8 µs** | **−95.3%**（1.40 TB/s） |
| qwen3-235b-fp8-fp16 | 78.9 µs | 13.3 µs | −83.1% |
| decode bf16/fp16 | 15.2 / 15.4 µs | 3.1 / 3.0 µs | −80% |

- **口径更新**：模型字节/T_op 可以超过 1.6 TB/s（输入跨 launch 驻 L2），不再判 `invalid`，
  改记 `bandwidth-above-hbm: L2-resident`；`invalid` 只保留给“算力超过峰值”（grid 截断类）。
  该规则已加测试（37 passed）。

## 1e. EngramGateConvFwdOp（已完成，已生产采纳）

- 任务：`examples/engram_gate_conv_perf`；改动：整窗 `(rc+3,d)` 批量 copy 取代行循环内 27 条单行 DMA、
  输出行整块 2-D 落盘、`r_v` 直用去掉每行 `mem_bar`。
- 生产报告：`20261124_222322_139293_EngramGateConvFwdOp`，`status=passed`，13/13。

| case | v1 T_op | v2 T_op | 变化 |
|---|---:|---:|---:|
| train-s96（主导） | 11.0 µs | **8.8 µs** | **−20%** |
| train-s64 | 8.2 µs | 6.6 µs | −20% |
| train-s128 | 7.6 µs | 5.6 µs | −26% |

- 该量级（~9 µs）的 launch 地板实测 2.7 µs，剩余空间有限；未触发 `[DESIGN_LIMIT]`。
- 顺带修了 `make_mfu_table` 的跨算子污染：共享测试文件会让一个算子的报告带出其他算子 case，
  旧逻辑用 `setdefault` 会让旧 case 抢先；现在只接受 `operator` 与报告一致的 case。

## 1f. EngramGateConvBwdOp（已完成，已生产采纳）

- 任务：`examples/engram_gate_conv_bwd_perf`；改动：60 条逐行 DMA → 8 条整窗 2-D copy、reduce kernel 重新分块；
  两次 launch 合并被 API 证据否决。
- 生产报告：`20261124_231932_732777_EngramGateConvBwdOp`，`status=passed`，17/17，逐位不变。

| case | v1 T_op | v2 T_op | 变化 |
|---|---:|---:|---:|
| train-s96（主导，2 launch 求和） | 15.0 µs | **12.4 µs** | **−18.3%** |
| train-s64 | 10.3 µs | 8.8 µs | −14.8% |
| train-s128 | 8.7 µs | 7.1 µs | −18.1% |

- 未达 −20%（launch 地板 ~2.5 µs + reduce launch ~1.3 µs 为硬底），未触发 `[DESIGN_LIMIT]`；
- 边界：整窗暂存使 `d` 较大时 `seq_len` 上界下降（d=768 → 336），manifest/bench 全在包络内。

## 1g. EngramDecodeFwdOp（已完成，已生产采纳）

- 任务：`examples/engram_decode_perf`；改动：cache shift 从“每块对全部 batch 串行 gm2ub→sync→ub2gm”
  改为 batch>n_tiles 时每 batch 行一个块、一条整行窗口 copy。
- 生产报告：`20261125_005026_893589_EngramDecodeFwdOp`，`status=passed`，16/16。

| case | v1 T_op | v2 T_op | 变化 |
|---|---:|---:|---:|
| serving-b8 | 9.5 µs | **6.1 µs** | **−35%** |
| serving-b4（主导） | 8.2 µs | 8.2 µs | 持平（device 码逐字节未变） |
| serving-b1 | 5.7 µs | 5.7 µs | 持平 |
| decode-partial-cache | 8.9 µs | 8.9 µs | 持平 |

- 主导 b4 的 69% 是两次 launch 固定地板（实测 2.7/2.9/2.9 µs），已到设计地板；
  其余 case 的 device 代码与基线逐字节相同（构造性保证不回退）。

## 1h. MoEPermuteAlignFwdOp（已完成，已生产采纳）

- 任务：`examples/moe_permute_align_perf`；改动：scatter 的“每路由一次 GM 原子”→ 可推导槽位
  （每核直方图 + 排他偏移 + UB 游标）、`expert_ids` 改 expert 侧展开、直方图改每路由一次 UB 原子、
  partial 归并整窗 copy（g≥16）、g==1 几何合并 launch。
- 生产报告：`20261125_023838_308793_MoEPermuteAlignFwdOp`，`status=passed`，30/30，35 例逐位一致。

| case | v1 T_op | v2 T_op | 变化 |
|---|---:|---:|---:|
| kimi-k2-t4096（主导） | 650.7 µs | **29.7 µs** | **−95.4%（21.9×）** |
| ds-v3-t4096 | 934.3 µs | 27.7 µs | −97.0% |
| qwen3-235b-t4096 | 1732.5 µs | 27.4 µs | −98.4% |
| t512 组 | 130–250 µs | 16.8–19.2 µs | −86~−93% |
| t32 组 | 38–43 µs | 12.9–14.1 µs | −65~−68% |
| t1 组 | 15–27 µs | 11.6–12.5 µs | −22~−52% |

- 12/12 提升，无回退；GM 原子 ≈1465 cyc/路由 vs UB ≈5 cyc，是本次结构性收益来源。

## 2. SSDChunkCouplingFwdOp（已完成，已生产采纳）

- 任务：`examples/ssd_chunk_coupling_perf`
- 基线：`mamba2-grouped-prefill` 171.0 µs / MFU 30.06%（vector）/ MBU 27.59%；roofline ≈ 51.4 µs。
- 改动：每 tile 一块 → 每 chunk 一个 `(b,c,g)` 行面板（1152→288 块）、C/B 整 panel 一次进 L1、
  双 L0C 累加器交替覆盖 GEMM/AIV epilogue、tile 类分派 epilogue（严格下/上三角/对角分开）、
  上三角零块用 `BL/8` 零缓冲 `dual_copy`。
- 生产报告：`20261124_151020_937387_SSDChunkCouplingFwdOp`，`status=passed`，8/8 正确性。

| case | v1 T_op | v2 T_op | 变化 | v1 MFU | v2 MFU |
|---|---:|---:|---:|---:|---:|
| mamba2-grouped-prefill | 171.0 µs | **83.2 µs** | **−51.3%** | 30.06% | **61.79%** |
| mamba2-2p7b | 22.9 µs | 16.0 µs | −30.0% | 24.9% | 35.61% |
| mamba2-780m | 12.6 µs | 8.5 µs | −32.7% | 22.6% | 33.58% |

- roofline 达成 30.1% → 62.0%；GM 流量 93.0 → 74.6 MB（0.54 → 0.90 TB/s）。
- **`[DESIGN_LIMIT]`**：剩余 ~38% 为设计/带宽地板（L0C/行面板复用上限），已生成
  `perf_opt/perf_feedback.md`。处置：**暂按附录补记归档**（不改写 DESIGN），是否回设计修订待定。
- 已知非本次问题：`SSDChunkScanFwdOp` 的 `PassConfigKey.TL_ENABLE_PLAN_AND_UPDATE_BUFFER_ALLOCATION`
  在 tilelang 0.1.15 不存在，导致 `tests/ops/test_mamba.py` 整文件 4 个 scan 用例失败（A/B 已证与本采纳无关）。

## 3. MLA dense / varlen（排队，需设计修订）

- 当前 MFU：dense 67.01%、varlen 47.05%（vector）；换 Cube 的理论空间约 8×。
- 这不是 Stage 4 参数调优能拿到的，需 Stage 1 设计修订；等 SSD 释放设备后开始。

## 4. 其他算子

- RoPE / Paged / ChainSpec / Engram / MoE：按“双低”诊断（T_op 与 roofline 差 6–2900×）后续再做；
  小 shape 的收益受 launch 地板限制，优先考虑融合/减少 launch。

## 口径提醒

- MFU 分母：Cube 378 / Vector 47（bf16/fp16），目标 90%；实测峰值为 370.5 / 1.424（附表）。
- `T_op` = 一次算子调用内所有 kernel 之和；多 launch 采集必须“一次采集只跑一次调用”。
- 逐 case 数据：`examples/batch2/MFU_ALL.md`、`mfu_cases.csv`；v1 冻结件在 `mfu_baseline_v1.json`。

## 5. 处置记录（2026-11-24）

- **SharedExpert**：接受 89.24%（名义）/ 91.1%（实测）为结果，不再追 0.76 点名义差距；
  生产已采纳，回滚点见 wrapper 末尾的 re-export。
- **SSDChunkCoupling**：`[DESIGN_LIMIT]` 按**归档**处理（保留 61.79%）；`perf_feedback.md` 留档，
  不回设计修订。若后续要做，需换行面板/数据布局，属新任务。
- **其余算子**：按 `rope → chain_spec → paged_cache_write → engram_fwd → engram_bwd → engram_decode → moe`
  顺序连续做 Stage 4；每个完成后生产采纳并刷新报告。
- **MLA dense/varlen**：Stage 4 参数调优空间有限（已在 Vector 上 47–67%），换 Cube 属设计修订，
  待上面 7 个完成后再单独排期。

## 6. MLADenseBwdOp（Cube 设计修订，已完成）

- 任务：`examples/mla_dense_bwd/_bwd_kernel` v3 设计 + Stage 3/5；
- 根因：向量侧跨步转置 scatter 占 63%，Cube 8.3% 在等；tile 64 只用 62.5% L0C；
- 改动：5 GEMM 全显式 L0、`trans_A` 复用单份 `dS`、`Nk=96`、2-tile 合并写、`num_stages=2`、
  **4-D batch 视图**（修 B1 的 dk/dv 跨 request 写）、`is_causal` 守卫、grid≤65535 断言；
- 生产报告：`20261125_044632_077346_MLADenseBwdOp`，`status=passed`，10/10。

| case | v1 T_op | v2 T_op | 变化 | v1 MFU | v2 MFU |
|---|---:|---:|---:|---:|---:|
| ds-v3-b2-8k | 455.3 ms | **154.4 ms** | **2.95×** | 67.0%（vector） | **24.6%（cube）** |
| kimi-k2-8k | 113.8 ms | 38.4 ms | 2.96× | 67.0% | 24.7% |
| ds-v3-4k | 58.3 ms | 20.6 ms | 2.83× | 65.5% | 23.1% |
| ds-v2-lite-3k | 16.6 ms | 6.3 ms | 2.64× | 64.5% | 21.2% |

- 口径变化：MFU 分母由 Vector 47 改为 Cube 378（93 TFLOP/s 已超 Vector 峰值，只可能在 Cube 上）；
  cube 实测占用 8.3%→25.1%。Cube roofline 37.9 ms，后续 Stage 4 目标 ≤115 ms / cube ≥40%。
- H=128/B=2/S=8192 首次大 shape 验证：逐切片 0 超差；B=2/S=512 因果/非因果各 5 次通过。

## 7. MLAVarlenBwdOp（设计修订中）

- 复用 dense 的 Cube 核心，适配 packed（cu_seqlens/head slab/tail guards）；基线 47.05%（mixed）/62.2%（8x4k）。

## 8. MLAVarlenBwdOp（Cube 设计修订，已完成；性能未达投影）

- 任务：`examples/mla_varlen_bwd/_bwd_kernel` v4 设计 + Stage 3/5；复用 dense C2 + packed 适配；
- 生产报告：`20261125_061941_018389_MLAVarlenBwdOp`，`status=passed`，12/12；
- 实测：mixed **689.1 ms（2.51×）**、8x4k **203.6 ms（2.43×）**、kimi 194.3 ms；cube pipe 20.1–20.6%、
  harness MFU（378）14.68% / 18.64% / 19.53%；
- **未达设计投影（4.0–4.3×）**，根因（开发期 A/B 定位）：
  1. `T.dynamic` packed extent → DMA 长度运行期化，AIC mte2 118.5→80.5 GB/s；
  2. 变长负载异质：等长 3.96 µs/迭代（91%）vs mixed 5.06（71%），22–30% 损失。
- **Stage 4 已做**：`num_stages=2→3`，四 workload −17.2~−18.2%；生产报告 `20261125_083436_168731`：
  mixed **563.7 ms（3.07×）** / 8x4k **168.5 ms（2.91×）** / kimi 159.0 ms；MFU 17.94% / 22.53% / 23.85%；
  cube pipe 25.6–26.3%、vector 44.8%；
- `[DESIGN_LIMIT]`（归档）：mixed 距 500 ms 差 13%；残差为“逐迭代单价随 request 长度分层”
  （16384 长请求 4.26 vs 4096 的 3.14 µs/迭代），需任务映射层修订，暂不改设计。

## 9. MLADenseBwd Stage 4（仅 +1%，按 [DESIGN_LIMIT] 归档，不采纳）

- 任务：`examples/mla_dense_bwd_perf`；基线 154.4 ms / cube 24.60%；
- 唯一正向：`annotate_buffer_versions({pT_s:2, dsT_s:2}) + _STAGES=4`，**−0.95~−1.03%**（其余 13 个分支均回退）；
- `block_n` 112/128/80 被 nd2nz 行数 / L0B / L0C 容量封死；
- 根因：墙钟由**迭代内跨核依赖链**决定（mad→fixpipe→AIV epilogue→scatter→mte1→mad），AIC 五管道和 2.822 µs 近乎全串行，`mad` 忙时已达 98.7%；
  与 DESIGN §1.6.4 的 `MTE1 ≤0.20 µs` 假设矛盾（实测下界 0.62），结构性差距 2.43×；
- `[DESIGN_LIMIT]`：按**附录补记归档**；1% 在噪声内，**不翻转 wrapper**（保留 154.4 ms 的生产版本），`perf_opt` 工件留档。

## 10. 补差轮（能达标的先做）

### SharedExpert 第二轮（已采纳）
- `SFU` epilogue：`T.simd.vexp/vdiv` 的 `precision="ftz_true"`（裸 SFU），三个 kernel 统一；
- 512 主导 **1203.3 → 1176.0 µs（−2.27%）**，MFU **89.24% → 91.32%**（实测 93.2%），报告 `20261125_103948_515964` `Acceptance PASS`；
- 4096 case 1107.2 µs / 86.2%；小 shape 噪声内；25/25 测试。

### RoPE 第二轮（已采纳）
- 旋转遍改 `T.SimdVF` 向量寄存器（lo/hi 半区 1 个 256B 寄存器）、cos/sin 行每 (row,chunk) 载一次供 8 head 复用、stages 2→3；
- 主导 **150.1 → 120.1 µs（−20%）**，MBU **70.7% → 88.41%**；prefill-4k 69.8/70.5%、decode 改善；
- 90% MBU 需 1.44 TB/s = 实测峰值（1.42–1.49）的 97–101% → **硬件边界**，不是设计假设被推翻；34/34。

### MLAVarlen 第二轮（未采纳）
- 6 分支 + 3 探针：q2s2/q2s3nt 更差、slab 8/4 噪声、去原子更慢、单掩码 epilogue 更慢；
- 残差改判为「块内 AIC↔AIV 串行」（单版本 epilogue 缓冲），设计下界 1.47 µs/迭代（mixed 198 ms）；
- 冻结结构内无可行改法，mixed 563.8 ms（差 11.3%），`[DESIGN_LIMIT]` 归档；
- 要达标需 Stage 1 重做 §3.3/§6.3 的**多缓冲 epilogue**（两份 body、UB/L1 余量足够，源 ~30K→~60KB）。

## 11. 第三轮：分区域优化（按 shape 区域，而非单 workload）

> 结论先行：大 shape 普遍已到 roofline/硬件边界，空间集中在中/小 shape。
> 本轮 6 个算子、11 个任务目录，**采纳 3 个（PagedKV fp8、ChainSpec 小 B、SharedExpert decode），3 个无收益归档（SSD 中 shape、RoPE 中/16-bit、MLADense 4k/lite）**。
> 汇总见 `docs/950pr-mfu-v3.md`。

### 11.1 PagedKV fp8 量化区域（已采纳，最大收益）
- 任务：`examples/paged_cache_write_perf3`（3 轮 28 分支）。
- 归因：fp8 19.6 µs 与 fp8-fp16 7.3 µs **不是 dtype 分支差异**，是转换（4.16 µs/block）+ 标量管（3.50）串成的 load→convert→store 链。
- 采纳：双 pool 装载提前（−18.8%）、转换通道 1024→2048（issue-bound，−19%）、单描述符 slot staging（−16.5%）、整波次重排（40×512 / 24×512）。
- 结果：fp8 **19.62 → 14.78 µs（−24.7%，MBU 40.2→53.3%）**、fp8-fp16 **7.32 → 5.66 µs（34.9%）**；prefill 43.4（96.8%）、decode/odd/gpt-oss 的 CCE 与上一版**逐字节相同**。
- 残差：14 µs 目标差 5.6%，全部来自精确 fp8 clamp（2.56 µs）——`__ASC_SATFINITE` 与 `min/max` 的 NaN 语义都不满足 torch 契约（`TRAP-950-fp8-clamp-semantics`）。

### 11.2 ChainSpec 小 B / prime ntile（已采纳）
- 任务：`examples/chain_speculative_sampling_perf3`（9 分支）。
- 采纳：`batch ≤ 40` 走 **persistent fold grid**（(row,tile) 扁平、≈56 块铺满 vector 核、strided 任务序共享 HBM 页）；`batch > 40` 保持 `parts` 路径（逐字节不变）。
- 结果：qwen3-n5 **375.6 → 355.8 µs**、b16 **141.6 → 132.7**、b17 **154.3 → 139.2（−10.4%）**；n1/n3/b64/b256 全部 ≤0.5% 无回退；**26/26 bit-exact**。
- 目标（≤250/≤90/≤100 µs）未达：fold 占 60–84% 且 vector 管 0.99 饱和，逐位契约冻结了元素→lane 映射 ⇒ 无法加宽向量或改线程数。

### 11.3 SharedExpert 按 M 分三区（部分采纳）
- 任务：`examples/shared_expert_mlp_perf3`（8 参数候选 + 2 地板推导）。
- 采纳：decode 区（`32×5120×1536`）gate/up N tile 切到「一波填满」（12→24 块）+ K 步长 128→512 ⇒ **40.2 → 37.3 µs（MBU 74.5→80.3–82.0%）**。
- 未采纳：`4096×7168×2048` 的 ≤950 µs 目标**低于硬件地板**（实测 366 TF/s ⇒ 986 µs；L0C 把每块 AI 钉在 128 FLOP/B）。
- 其余 5 例编译产物逐字节相同（`harness/identity_check.py` 静态证明）。
- 遗留：`down` GEMM `nsub=4` 探针 down launch −2.7%（输出逐位相同），整算子 −0.5% 在噪声内，未采纳。

### 11.4 SSD 中 shape（无收益，`[DESIGN_LIMIT]` 归档）
- 任务：`examples/ssd_chunk_coupling_perf3`（4 区域候选）。
- 实测：2p7b 32 面板 / 780m 16 面板，均不足 28 核；拆块后单块固定开销上升，整体更差；hoist 与 baseline 交错 A/B 判平局。
- 结果：2p7b 11.66→11.29 µs、780m 6.08→6.11 µs（无有效收益）；grouped-prefill 不回退。
- 结论：需**设计层** split-K / 面板拆分，`perf_feedback.md` 已归档。

### 11.5 RoPE 中 shape + 16-bit（两轮无收益）
- 任务：`examples/rope_perf3`（8 候选）、`examples/rope_perf4`（16-bit 路径 8 候选）。
- 实测：宽列块、双布局、16-bit 双半区单指令、q/k 表共享等候选在 prefill-4k / gptj / phi-2 上全部 +0.3~+4%（更差）。
- 结论：gptj 走**非 NeoX 的 SIMT 路径**、phi-2 的 `half=16` 指令开销导致收益不可得；b2-2k 已到实测 HBM 99.4%，90% 名义需 1.44 TB/s（> 实测 1.424）。

### 11.6 MLADense 中/小 shape（无收益，能力缺口归档）
- 任务：`examples/mla_dense_bwd_perf3`（2 轮 5 分支 + 3 探针）。
- 归因：`wall/it = 1.784 µs + 6.6 µs × blocks/it`；4k 每块固定成本占 10.5%（8k 5.8%）⇒ 区域差距来自「每块 fill/drain/tail + k/v/kT 首装」，不是 drain 分支（每块 1 次、总量 <1%）。
- 天花板探针：删 epilogue 算术 ⇒ 4k 11.12 ms（−15.5%）、3k 3.36 ms（−9.2%）；但 SIMD 向量化被三个能力缺口堵死：
  ① Python SIMD 面缺 fp32→bf16 窄化打包（`vpack` 无 bf16 重载）；
  ② SIMT VF 向量宽度在 codegen 固定 8 B，`coalesced_width` 注解无效；
  ③ cast 只能在 VF 块内（`BLOCK_N>96` 又受 L0A/L0B/L0C 容量夹住）。
- 结果：5 例全部 ≤0.15% 无回退、无提升；`dk/dv` 与生产**逐位相同**。
- 遗留：`_dq_land` 纯逐元素 cast+scale 可再得 3k −1.7% / 4k −1.3% / 8k −0.7%（另一 kernel，未做）。

## 12. 第四轮：SIMD epilogue + 区域收尾

> 触发：第三轮（§11）之后仍有 3 个真实缺口（MLADense epilogue、MLAVarlen epilogue、RoPE 非 NeoX/16-bit）。
> 结果：三个全部拿到收益，MLADense 从 40.3% → **49.10% MFU**、RoPE 中区从 54–70% → 70–88% MBU。
> 汇总见 `docs/950pr-mfu-v4.md`。

### 12.1 先证伪「SIMD 窄化不可表达」（决定性一步）
- 上一轮结论：`T.simd.vexp ≡ expf`，但「fp32→bf16 窄化打包在 Python SIMD 面不可表达（`vpack` 无 bf16 重载）」⇒ 整条 SIMD 路线放弃。
- 反例在仓库内：`_dq_land_kernel` 一直用 **`vcvt(part=0)` + `vsts(mask=pset(32,"PAT_ALL"), dist="PK_B32")`** 做 fp32→bf16 逐元素窄化（逐位正确）。
- 于是把该形态搬进 dense epilogue，并把「删算术」探针（−15.5~−17.6%）兑现成真实收益。
- **教训**：「某个 API 不支持」不等于「该能力不可表达」；先找同语义的既存实现，再判死。

### 12.2 第二个坑：标量参照被收缩成 fma
- 标量 `T.exp(st*scale - lse)` 被 CCE 收缩成 fma；`vmuls`+`vsub` 拼参数在 786 432 元素里差 4 149 个 1 ulp（整算 44 654 cells 越界）。
- 改用 **`vaxpy(acc=-lse, st, scale)`** 生成同一条 fma → 786 432/786 432 逐位相同；`vexp` 与 `expf` 也 786 432/786 432 逐位。
- 固化为 `TRAP-950-fma-contract-simt-ref`（含 99 行自包含 repro，自带断言）。

### 12.3 MLADense（已采纳）
- 8k **94.08 → 77.27 ms（−17.9%）**、kimi −18.2%、4k −16.0%、3k −9.4%；MFU 40.32 → **49.10%**。
- `aiv_vec_ratio` 87.9→27.9%（8k）；**新墙 = AIC `copy→mad`**（cube 0.537 / mte1 0.500 / mte2 0.490 / fixpipe 0.402）。
- 最终版本比上一轮「删掉全部 epilogue 算术」的探针还快（11 067 vs 11 116 µs）。
- `dk/dv` 逐位；L0 33/33；报告 `20261126_182101_207362`。

### 12.4 MLAVarlen（已采纳，收益打折）
- 同配方移植 fast 臂：mixed **402.65 → 384.71 ms（−4.5%）**、8x4k −1.7%、kimi −1.9%；`dk/dv` 全几何逐位；L0 29/29、L1 8/8。
- `aiv_vec_share` 0.83→0.17，**新墙 = `aic_mte2` 0.94**（A5 旋转早已把 AIC 放临界路径）。
- **规则**：移植类任务先看 baseline 的 `aiv_vec_share` 与第一忙 AIC 管道；`aic_mte2 ≥ 0.88` 时预期收益 < 2%。
- 报告 `20261126_202658_105653`。

### 12.5 MLA `_dq_land`（已采纳，dense/varlen 共用）
- tile：1 head × 64 行（GM run 768 B）→ **16 个相邻 head × 6 行（run 12 KB）**；
- 9 个 workload 的 `_dq_land` launch 全部 −2.2~−3.8%（1.447→1.51 TB/s）；`dq` 与 golden 逐位；
- 实测地板：纯读探针 1.53 TB/s、平坦流探针 1.512 TB/s ⇒ 距地板 0.2%；
- 整算子 −0.014~−0.139%（`_bwd_main` 抖动淹没），属「顺手收益」。

### 12.6 RoPE 非 NeoX / 16-bit（已采纳）
- 先诊断：生成码显示 gptj/phi 走 **SIMT 回落**（per-pair 6 次 UB 标量读写 + 2×`asc_syncthreads()`）；去表 ablation 定量出表 gather 占 26%。
- 手段：`vselr` 交换相邻 lane（`y = x·[c,c,…] + swap(x)·[-s,+s,…]`，每 head 7 条）、phi 用移位掩码、16-bit NeoX 子块 8→16 行 + 2048 列 chunk。
- 结果：gptj **78.58 → 60.44 µs（−23.1%，MBU 69.7%）**、phi **12.65 → 10.52（−16.9%，61.7%）**、
  prefill-4k bf16 **75.70 → 60.5（−18.1%，87.7%）**、fp16 75.19 → 65.8（80.7%）、gptj-decode −18.3%。
- b2-2k 设备码逐字节相同（120.44 µs / 88.17%，实测 HBM 99%）。
- 附带发现：**`T.SimdVF` 调用固定开销 0.3–0.6 µs**（phi 单独寄存器化 +14% 的负收益来源）。
- 报告 `20261126_215741_695505`。

## 13. 第五轮：RoPE MBU 达标（主导 case ≥ 90%）

> 目标：把 RoPE 主导 case `llama3-8b-b2-2k` 的 MBU 拉过 90%（验收硬指标）。
> 结果：**88.17% → 91.88%**（114.19 µs，两次独立 report 91.90/91.85），34/34 通过。

### 13.1 先证可达（避免又一次盲调）
用 RoPE 自己的形态（同 shape/tiling/dtype、纯 `T.copy` GM→UB→GM）测流式地板：

| 形态 | T_floor | eff | MBU 上限 |
|---|---:|---:|---:|
| b2-2k fp32（行跨度 16 KB） | 112.26–112.43 µs | 1.492–1.494 TB/s | **93.3%** |
| prefill-4k 16-bit（8 KB） | 56.3–56.5 µs | 1.485–1.489 | 92.8% |
| gptj-prefill 16-bit | 49.07 µs | 1.368 | **85.5% ⇒ 90% 不可达** |

结论：90% 需 1.44 TB/s，b2-2k 余量 4–5%；gptj 形态的 90% 低于其地板，直接排除。

### 13.2 诊断：表 gather 重复份数
- b2-2k baseline 是 mte2 带宽型（0.688），但**每次 launch 多读 10.1 MB 表字节（6.3%）**：`nch=5` 个列 chunk 各 gather 一遍 cos/sin；
- `_SKIP_TBL` ablation 121.30 → **112.57 µs（−7.2%）**，与纯拷贝地板重合 ⇒ 表重复 gather = 全部差距。

### 13.3 改法：列 chunk 加宽到整行
- 列 chunk = 整行（fp32 4096 元素 = 16 KB）⇒ tile 成为**连续 GM 区**、表读 10.1 MB → 4.1 MB（2.6%）；
- 16-bit prefill 同法（`_HPC_ELEMS_PRE=4096`）；gptj 用 `step=4` 形态（整行会让 decode-b32 掉到 8 块、+24%）；
- 知识回写：`knowledge/{constants,patterns-950pr-verified-forms,INDEX}` + `repro/PL-950-rope-whole-row-chunk.py`（本机 124.5→113.8 µs，+8.6%）。

### 13.4 结果（生产口径，两次 report）
| case | 前 | 后 | Δ | MBU |
|---|---:|---:|---:|---|
| **b2-2k fp32** | 120.44 | **114.19** | **−5.2%** | 88.17 → **91.88%** ✅ |
| prefill-4k bf16 | 59.9–66.2（跨 session 漂移） | 61.2 | A/B −5~−7% | 86.83% |
| prefill-4k fp16 | 65.8 | 61.1 | −5.1% | 86.97% |
| gptj-prefill | 60.5 | 57.7 | −5.6% | 73.02% |
| phi-2 | 10.4 | 10.4 | 噪声（设备码逐字节相同） | 62.06% |
| decode b64 / b32 | 5.8 / 3.7 | 5.9 / 3.7 | 持平 | — |

报告 `20261127_043436_065994` / `20261127_043800_295820`，`status=passed`、correctness 34/34、`invalid_*=0`。

### 13.5 否证的旧结论
- 「fp16 与 bf16 的 RoPE 指令序列不同」→ 生成码 diff 否证，只有类型拼写不同；两者差距来自 vec 管占用（0.862）。
- 「RoPE 实测 HBM 峰值 1.424 TB/s，90% 不可达」→ 该数值来自旧口径探针；同形态纯拷贝地板 1.492 TB/s，90% 可达。

## 14. 第五轮：RoPE 达标扩面 + MLADense AIC 装载重排（+ 一个被证否的方向）

> 汇总见 `docs/950pr-mfu-v5.md`。本轮：RoPE prefill-4k 两档跨过 90%、MLADense 全 case −4~−6%、
> 辅助 launch 区（ZerosLike）证否并留证。

### 14.1 RoPE 中区（第七轮，已采纳）
- **机制 1：`nsub == num_stages`** —— 块内子 tile 数就是流水深度（npuir transform 只做多缓冲）：
  prefill 512→342 块、mte2 占空 45.1%→53.5%；nsub 2/4/5 全回退。
- **机制 2：cos/sin lane pattern 在寄存器里构造**（`vselr` + 符号向量）取代标量 staging 遍：phi scalar 0.237→0.187。
- **机制 3：phi 块数拉到一波**（112→50，−13%）；并定位「phi `bt=step` L0 失败」真因：
  ILV/small-half 路径未强制 `step == bt·nsub` ⇒ 钳过的 `bt` 让相邻块重叠、旋转两次（12/13 → 13/13）。
- 结果：prefill bf16 61.86→**57.31（91.52%）**、fp16 61.74→**57.64（91.00%）**、gptj 57.95→**51.61（81.28%）**、
  phi 10.19→**8.33（76.91%）**、b2-2k 设备码逐字节不变（91.64%）。
- 同时否证：`vcvt(part=0/1)` 不能拆 16-bit 整寄存器高低半；fp16 与 bf16 指令序列相同；
  prefill 的 fma "优化"是 no-op（CCE `-ffp-contract=on` 已收缩，设备码相同）。

### 14.2 RoPE 双变体分派（消除 decode 取舍，已采纳）
- `_STEP_PRE=24`（大 shape 优）/ `16`（decode 优）编**两份**，调用期按 token 数选，阈值实测 **384**（交叉点）；
- 中间扫描（128/256/512/1024）确认分派件本身没有「中间更慢」；
- decode-b64 6.54 → **5.76 µs**（恢复），同时 prefill 保持 91.5/91.0%。
- 原则：**「同一旋钮的取舍」若能把常量推迟到调用期，就不是真取舍。**

### 14.3 MLADense AIC 装载重排（已采纳，−4.3~−6.3%）
- 唯一改动：GEMM 组顺序 **dQ→dK→dV**，并把 `kT_s→b_hi`（36 864 B，唯一与迭代无关的操作数）挪进 `_scores` 的 `s` MAD 窗口；
- 8k 77 265→**73 928（cube 0.537→0.562 / MFU 51.31%）**、kimi −6.32%、4k −5.8%、3k −6.08%；`dk/dv` 全逐位；
- **地板量化**：`cube 0.784 + B 118 784 B ÷ 284 GB/s = 0.418 + 不可隐藏 A 36 864 B = 0.130` ⇒ 1.317 µs/迭代
  （cube ≤0.595，8k ≈70.0 ms）；实测 1.393（残差 5.8%）。再降需 L0B 双缓冲（`2×36 864 > 65 536`）或 `kT` 常驻 ⇒ 容量锁死。
- 消融结论：预取深度**不是**约束（`q/do` 提前 ±0.01%、`pT/dsT` 提前回退 0.6–1.4%）；mte2/fixpipe 占比高**不是**瓶颈；
  按工作量重排 grid 换 L2 复用面在 3k 上慢 **57%**。

### 14.4 被证否：消 `ZerosLike`（辅助 launch 区）
- 方案：`_bwd_main` 对「首次写回」用普通 store、其余原子加；`torch.empty` 分配，launch 6→5。
- **性能成立**：8k 77 309 → 76 326（−983 µs，−1.27%），`ZerosLike` 确实消失；
- **语义不成立**：dq 的每个 (行块, head) 有 **1–86 个并发 CTA**（8k 均值 43.3）各写一次，"首个写回"非时间上先到
  ⇒ 8k **85.43%**、4k **77.26%** cell 越界；`dk/dv` 不受影响；
- **契约阻塞**：`L0-14 store-atomic-prefilled`（P5，对调用方预填缓冲做加）12288/12288 不符 ⇒ 与冻结测试集互斥；
- 合并 `_delta` 亦被数据流阻塞（全 key 轴归约 + 无 `o` 入参；内联重算多读 22.7 GB ≥8.4 ms 换 0.715 ms）。
- 回写：`CONST-950-zeroslike-write-bw`（更正 2.7→1.67/1.84/2.61 TB/s）、`TRAP-950-cross-cta-first-write-owns`。

### 14.5 口径修正
生产 `dq` **run-to-run 不逐位复现**（原子顺序抖动：4k 6 485 cell / max 4.9e-4；8k 38 561 / 9.8e-4）。
「dq 逐位相同」应改述为「同一求和结构、仅原子顺序抖动」；`dk/dv` 仍是逐位契约。

## 15. 第六轮：SSD persistent grid + 执行单元口径修正

> 汇总见 `docs/950pr-mfu-v6.md`。本轮由设计层探针产出、Stage 4 用生产口径验证并采纳。

### 15.1 设计层探针（四候选，只有 P3 成立）
| 探针 | 结构 | grouped | 2p7b | 780m |
|---|---|---:|---:|---:|
| A 基线 | 1 块/面板（288/32/16 块） | 54.9 | 11.0–11.5 | 6.1 |
| P1 | `d_state` split-K + 归约 kernel | +273% | +208% | +325% |
| P2 | 输出列轴拆分 | +37.0% | +4.9% | +29.7% |
| **P3** | **persistent 28 块 + 轮转取号** | **−23%** | **−15%** | +4.1% |
| P4 | 行带拆分（Stage 4 旧法，对照） | +49.8% | +15.4% | +43.3% |

- P1 失败主因：输出 128 KB → **800 KB（6.25×）** + 多一个 kernel（+2.7 µs 地板），对 4–6 µs 的 shape 致命；
- P3 结构上界：2p7b 的 wall = 第 1 面板链 5.8 + 第 2 面板链（4 核 ~3.0）≥ 8.8 µs（≤21%）⇒ 25% 门槛在该并行族不可达，但 −15% 仍值得采纳。

### 15.2 生产口径验证（三重核查）
- 搬运字节逐项相同（基线 288 块 读 36.14/写 36.00 MB vs persistent 28 块 读 36.01/写 36.00 MB）；
- profiler-free 墙钟同向且更大（grouped 45.55→31.20 µs，−31.5%）；
- roofline 参数（2.4159e9 FLOPs / 75.50 MB）重算一致。
⇒ 提速真实。10.5 万行级的 L0-6/L2-3 数值全过。

### 15.3 采纳结果与分派
- grouped **54.49 → 42.53 / 45.17 µs（−22.0% / −17.1%）**、2p7b **11.18 → 9.50 / 10.46（−15.0% / −6.4%）**、780m 持平（同二进制）；
- 分派：`panels > 28` ⇒ persistent 28 块 + 轮转，否则原 row-panel（780m 16 面板按构造无效且 +4%）；
- 生产抓到 grid：grouped 28、2p7b 28、780m 16。

### 15.4 执行单元口径修正（重要）
persistent 后 grouped 达成 **56.35 TFLOP/s > Vector 峰值 47** ⇒ 按 `vector` 分母算得 **119.88% MFU** ⇒ `acceptance.py` 判 `invalid`。
按与 MLA 相同的规则（达成的 TFLOP/s 超 Vector 峰值 ⇒ 工作在 Cube 上），把 `compute_units.json` 的 `SSDChunkCouplingFwdOp` 改为 **`cube`**：

| 口径 | grouped MFU | MBU | 报告 |
|---|---:|---:|---|
| 旧 vector | 94.03%（54.66 µs）→ 119.88%（42.88 µs） | — | 提速后必 `invalid` |
| **新 cube** | **15.03% / 14.15%** | **110.9 / 104.5%（L2 常驻）** | **`passed`、`invalid=0`** |

⇒ 旧的「94.03% MFU」是分母错配的产物；SSD 的真实画像是 **1.694 TB/s、超过名义 HBM 1.6 的 L2 常驻访存受限算子**。

### 15.5 流程教训（新增）
1. **性能 A/B 基线必须是 wrapper 生效文件的 sha**（本轮前 MLADense v5 因拿冻结旧版当基线，Stage 3 报 −4%、生产实际 +28.7% 被拒收）；
2. **pipe share 高 ≠ 关键路径**（varlen 的 `aic_mte2 0.94` 实测一半是等待）；
3. CLI 单算子报告必须加 `--pytest-arg=-k --pytest-arg=<op>`，否则无关算子的既有失败会阻断 benchmark（SSD 的 `ssd_chunk_scan_fwd` 即 4 例既有失败，与采纳无关）。

## 16. MLAVarlen：累加方案探针（三个方向全部实测判死）

> 背景：诊断（`examples/mla_varlen_bwd_perf6/perf_opt/diagnosis.md`）把 AIC 64% 空闲拆成
> **`dq` store-atomic 33.6% + L0 单版本 operand floor 58.6% + 等 AIV 1.3%**；删 dq 原子实测 mixed −21.2%。
> 本轮用 Stage 1 探针检验三条「既保精度又能消原子」的路。基线：部署 sha `53967036…`，同 session A/B/B/A，8 个 A 回合 main 离散 0.12%。

### 16.1 P1 query-stationary —— **+17.22%**
- dq 在 L0C 跨 KV 累加、每块一次写；代价是 dk/dv 转原子：**122 880 B/迭代 = dq 的 2.500×**（mixed 863 GiB RMW vs 现状 345 GiB）；
- 实测 main 377 831 → **442 882 µs（+17.2%）**，cube 0.358→0.334，fixpipe 0.459→0.852；
- L0C 容量**够**（`st_c+dpt_c+dq_c+dk_c+dv_c` = 221 184 B = 84.4%，与现状逐字节相同）⇒ 障碍是字节不是容量。

### 16.2 P2 两遍 dq —— 主侧 −14.56%，总账更贵且装不下
- main 377 570 → **322 578 µs（−14.6%）**（普通 store 取代原子）；
- 但归约要读回 **172.6 GiB**：按实测 land 速率 0.94 GiB/ms ⇒ **+123~184 ms**，总账 **445–507 ms > 384**；
- **显存不成立**：mixed 需 172.6 GiB fp32 > 128 GiB（bf16 变体 86.3 GiB 可装但仍亏 +92 ms）；
- 机制：**原子有效带宽 4.24 GiB/ms（≈4.55 TB/s，L2 热）是流式往返的 3×** ⇒ 任何「大 scratch 再归约」在字节上就输。

### 16.3 P3 `_BN=128` —— 容量闭式封闭
- `L0C = 1792·BN + 49 152 ≤ 262 144 ⇒ BN ≤ 118.9`；配 16 倍数半 tile ⇒ **只能 96 或 128**；
- `bn128a` 被 Z3 拒绝（`l0c capacity 49152 insufficient for minimum buffer usage 65536`）；`bn128b`（合并 `st_c/dpt_c`，L0C 245 760 = 93.75%）编译通过但**发射期拒绝**（`dyn_ubuf_bytes 256 256 > 253 952`）；
- 实测上界仅 **−9.5%**，扣分块开销净 **−6~−8% < 10% 门槛**；
- 交办的三条替代：L0C 串行复用 ✗（生命周期重叠，拆两遍 FLOPs 38.61→54.05 T）、L0B 分时复用 ✅（`b_hi`→(192,64)，L0B 112.5%→75.0%，但 L0C 仍 106.2%）、`96+32` 非对称 ✗（不省 L0C）。
- 唯一可能拿 16.6% 的「每 CTA 管 2 key 块」⇒ **L0C 131.2% / L1 98.4%** ✗。

### 16.4 上界校准（诊断用，故意破数值）
按 head 奇偶跳过一半原子 ⇒ **−16.59%**（cube 0.356→0.458，fixpipe 0.459→0.230）；成本曲线
`0× 296 155 / 0.5× 314 917 / 1×纯写 322 578 / 1×原子 377 663 / 2.5× 442 882 µs`
⇒ 半量化回收 77%（非纯字节线性）。**该 16.6% 是上界、不可实现**（已写入 DESIGN §9.1 风险 24）。

### 16.5 结论
MLAVarlen 的**三个可达方向全部被实测封闭**，且 `_bwd_kernel.py` 保持 `53967036…` 未动。
加上 MLADense（结构地板 70 ms，v5 与 qT/doT+V3 两次修订均被否），**MLA 两算子的剩余空间已无可行路径**：
真正的绑定是 **L0 容量**（`BN ≤ 118.9`）与 **GM 原子 58× 放大**，两者都不是参数或调度能解决的。

## 17. MLADense 残差收尾（块尾 SIMD 窄化）

> 8k 实测 1.393 µs/迭代 vs AIC 地板 1.317，差 5.8%。本轮先做**逐块回归**再改：
> `块时长(aiv_time) = 1.2651·n_it + 6.78 µs`（4k，5504 块，残差 std 0.278）
> ⇒ **每迭代斜率已低于 1.317 的串行地板**（mte2 与 cube 有重叠），5.8% 全部落在**每块固定开销 X=6.78 µs**。

| 残差项 | µs/块 | 结论 |
|---|---:|---|
| 块首 k/v/kT 装载 | 0.82 | 部分可削 |
| 末迭代 drain（GB 无 EP 可叠） | 0.91 | 不可 |
| **块尾 dk/dv cast+GM 写回** | **2.23 → 0.67** | **本轮 SIMD 化（唯一有效项）** |
| 块尾 L0C→UB dual_copy(122 880 B) | 0.84 | 不可（fixpipe 146 GB/s） |
| dq 原子 | 0.03 | 可忽略 |
| ramp+dispatch+管线等待 | ~1.95 | 不可（均衡已 0.06%） |

- 采纳：块尾 `dk/dv` 由 SIMT `T.Parallel` 改为 SIMD `vmuls → vcvt(part=0) → vsts(PK_B32)`；`diff` 仅 27 行，tile/GEMM/L0 映射/A5 旋转均未动；
- 结果：8k **73 972 → 72 996 µs（−1.32%，MFU 51.28→51.97%）**、4k −2.9%、kimi −1.66%、3k −3.8%；`dk/dv` 逐位；
- 已证伪的方向：`set_atomic` 推迟（0.03 µs/块）、grid 重排/换小 grid（均衡已 0.06%）、`asc_sync_wait` 删减（85 对均为 AIC↔AIV 必需握手）。

### 流程事故与处理
本轮 optimizer 首次把工件写进了**集成包目录**而非任务目录，`gate 4` 报 `S4-EXISTS / S4-OPTLOG / S4-WORKLOAD-INVENTORY` 三项失败。
按门禁流程 `fail 4 → start 4` 重调度，要求工件归位并从集成包删除副本；复核后 `gate 4 pass`，集成包恢复为「仅 4 个原有 .py」。

## 18. MLADense 残差收尾 → 尾块 NaN → 回滚（正确性优先）

### 18.1 做了什么
按逐块回归（`块时长 = 1.2651·n_it + 6.78 µs`）判定残差是**每块固定开销**，把块尾 `dk/dv` 的 cast+写回
（2.23 µs/块，占 X 的 33%）改为 SIMD `vmuls → vcvt(part=0) → vsts(PK_B32)`。当时实测：
8k −1.32%、4k −2.9%、kimi −1.66%、3k −3.8%，`dk/dv` 逐位、L0 33/33、生产报告 `passed`、`invalid=0`。

### 18.2 探针抓到 P0
- 复现 `S_kv ∈ {1000,1008,1032,1040,1056}`（B=1,H=1–4）：`dk` 出现 **9216 个非有限 cell**，全部同一 bit pattern `0x7fff`（fp32 `0x7fffffff` 截断）⇒ 未初始化 fp32 暂存；
- **非确定**、只污染 `dk`；**生产几何 3k/4k/8k 全干净**（所以 pytest 10/10 与门禁都没抓到）；
- 根因：SIMD 块尾**间接**扰动 UB 分配计划（`out_v` 79,872→104,448 B、`lse/dlt` +24,576 B），
  在特定 `S` 下让末 key block 的 dK 暂存读到期残留；语句顺序、同步计数（85 notify/85 wait）、event id **逐条一致**；
- **源码守卫无效**：`if n0+_BN < seq_kv` 后仍同一坏区、crc 与未守卫版相同 ⇒ 垃圾在 cast 之前就在 `tail_u/dk_c`；
- 触发集与"整块"无关（1056=11×96 失败、2016=21×96 干净）⇒ "n == 块行数"不是充分条件。

### 18.3 处置与代价
- 回滚到 `51dc0e81…`；复现几何 0 非有限 cell、两次逐位一致；L0 33/33；2 次生产报告 `passed`；
- **退还 1.7–3.9%**：8k 72 996 → **74 315 µs**（MFU 51.97 → **51.04%**）、4k 10 104 → 10,412、kimi 17 915 → 18,217、3k 3 015 → 3,133。
- 取舍依据：`dk` 是权重梯度，**静默 NaN 比 2% 严重**；且该缺陷在 planner 层，源码级无法规避。

### 18.4 两条流程规则（新增）
1. **"生产 10/10 + report passed" 不能作为尾路径正确性的证据**——任何只改尾块/边界的优化，必须先过
   **尾几何扫描**（`S_kv` = 块大小整数倍 ± {8,16,32,64} × B/H 两档 × 2 seed），断言非有限 cell 为 0 且与上一版逐位对拍；
2. 性能改动若与"分配计划/布局"相关（UB/L1 buffer 计划变化），要额外核对**跨 `S` 的确定性**，不能只看单一几何。

## 19. SharedExpert 持久化：4096 进 90%，512 到 94.6%

> 思路：把两个 GEMM 的 `grid = tiles` 改成 **28 块持久化 + 轮转取号**（`pid = bid + w*28`），L1/L0C/epilogue buffer 提到 task 循环外
> ⇒ 每 tile 的固定开销（首 step 填充 + epilogue + 派发）被跨任务的软件流水摊掉。

拟合 `T = waves·(steps·s + c)`：**down 的 `c` 2.95→1.62 µs**（16 task/块）、**gate/up 的 `c` 2.90→≈0**（9–10 task/块）；
`mte2_ratio` 0.685→0.827 / 0.880→0.960（字节数不变）。

| case | 前 | 后 | Δ | 指标 |
|---|---:|---:|---:|---|
| **4096×7168×2048** | 1116.8 µs | **1057.5** | **−5.3%** | MFU 85.47 → **90.26%** ✅ |
| **512×7168×18432** | 1176.1 | **1135.3** | −3.5% | MFU 91.31 → **94.59%** ✅ |
| 1×7168×18432 | 532.0 | 530.1 | −0.4% | MBU 93.48% |
| 32×7168×2048 | 64.6 / 65.5 | 64.7 / 64.6 | 持平 | MBU 86.0% |
| 32×5120×1536 | 37.3 | 38.3 | 报告路径双态噪声（生成码逐字节相同） | MBU 78.1% |

- 编译级隔离：`1x` / `32x7168` / `32x5120` 的 kernel source **byte-identical**；只有 512/4096 代码改变；
- 精度 25/25；`status=passed`、`invalid=0`；两次报告一致（1056.5/1057.5、1135.0/1135.3）；
- 失败方向：t32 的 `gu_ns/down_ns` 分组（64.663/64.667/65.164 vs 64.260）；down 的 L0C→UB 暂存被 `dual_copy` 无转类型 +
  DMA no-cast 双拒（登记 `GAP-950-dualcopy-l0c-cast`）。

### 19.1 剩余差距（定量）
- **4096 的 81.6 µs（8.4%）**：gate/up **尾波 60.3 µs**（256 tile / 28 = 9.143 → 10 波，末波仅 4 块；均匀 tile 下块数只能 256/512，凑不出 252/224）
  + down **累加器排空 25.9 µs**（16×1.62，L0C 无空间做双缓冲）。两者都需改数值路径的 split-K 或异构 grid 双份 epilogue（3.3% 收益），本轮按约束未做。
- **t32 的 61 µs 目标不可达**：必须搬 89.26 MB 权重、设备 HBM 实测顶 1.48 TB/s ⇒ 纯流式地板 60.3 µs，加两次依赖强制的 launch；
  可达区间 **63.5–65 µs**（当前 64.3）。

### 19.2 新规则
「每 tile 固定开销 ≫ 每 step 开销」的 GEMM（K 短、tile 多）应优先试 **持久化 + 轮转取号**：
`c` 可下降 45–100%，代价只有 host 侧 grid 常量，不改数值路径。

## 20. 持久化 grid 移植到 MLADense：只在中块数有效（4k −4.5%）

> 由 SharedExpert 的成功（`c` 降 45–100%）驱动，把 `grid = tiles` 改成 28 块持久化 + 轮转取号。

| case | tile/核 | 前 | 后 | Δ | MFU |
|---|---:|---:|---:|---:|---|
| **ds-v3-4k（bf16/fp16）** | 196.6 | 10 412 / 10 409 µs | **9 944 / 9 944** | **−4.5%** | 45.55 → **47.69%** |
| kimi-k2-8k | 196.6 | 18 217 | **18 129** | −0.49% | 52.06 → **52.31%** |
| ds-v3-b2-8k | **786.3** | 74 315 | 74 262 | −0.07%（平局） | 51.04 → 51.11% |
| ds-v2-lite-3k | 73.1 | 3 133 | 3 148 | **+0.48%（回退）** | 42.58 → 42.38% |

### 20.1 为什么 8k 反向（第一性定位）
逐块回归（先复现基线 `1.2652·n_it + 6.7904`）：持久化后
- 4k **6.79 → 4.21 µs/任务（−38%）**、kimi 5.17（−24%）、3k 4.63（−32%）；
- **8k 反向 6.79 → 7.67（+13%）**，整核 +1.09%。

关键对照：8k 两侧 **cube 累计时间完全相同（38 359 µs）**、AIV 反而 −2.2%，唯一上升的是 **AIC MTE2（GM→L1）40 868 → 44 718 µs（+9.4%），active_bw 100.7 → 88.3 GB/s**——**字节不变**，是装载效率/错峰丢失。
⇒ 交付件用**实测区间门控**：`128 ≤ tile/核 ≤ 200` 才启用持久化，8k/3k 保留 `grid = tiles`。
（副产物：v5 遗留的「单 GEMM 收益不能外推到 5 GEMM + dq 原子 + lag-1」得到了机制解释。）

### 20.2 新规则
持久化的收益 = `(每核任务数 − 1) × Δc`，但要扣掉 **MTE2 错峰损失**（高任务数时为负）。
判据：先测 `tile/核` 与 MTE2 active_bw，**只在 128–200 区间启用**，并把区间做成编译期常量、A/B 复核。

### 20.3 3k 的 +0.48%
来源不是持久化（3k 在 band 外走原 `grid=tiles`），而是本轮引入的 `T.serial(1)` 非持久化包装路径。
清零方案：把非持久化分支展开成字面基线体（两套 `@T.prim_func`，代价是代码重复）——留作后续。

### 20.4 尾几何扫描（新规则首次强制执行）
`S_kv ∈ {1000,1008,1032,1056,2016,2048}` × B{1,2} × H{1,4} × 2 seed = **48/48 PASS**：
非有限 cell = 0、候选两次逐位一致、与基线 `dk/dv` 逐位一致。全部落在**非持久化路径**（tile/核 0.4–6.3），
正是上一轮 NaN 所在的路径，未复现。

## 21. 12-01 收尾轮：正确性加固 → 能力缺口 → 剩余优化 → 验收模型

### 21.1 正确性加固（边界几何扫描）
129 个边界几何 × 2 seed，断言「无 NaN/Inf + 两次逐位 + golden」。9/11 算子全过；2 个 MLA 反向算子发现同类缺陷：
`dk` 整 head NaN（masked epilogue 补齐 lane 上 `0 × 未定义 delta`，1D GM→UB 部分拷贝无 OOB 零填充）。
修复后 40/40 复现几何干净、生产 `dk/dv` 逐位、性能 +0.18~0.66%。详细见 §18 与 `examples/batch2/verify_edges/RESULT.md`。

### 21.2 能力缺口与流程规则（4 条 Tier 2 全部合入）
- `CG-950-msopprof-dbi-sigsegv` / `CG-950-plan-update-pass-absent` / `CG-950-ub-alloc-shift-tail-residue` 入知识库；
- `VP-2026-0187`（能力级否定须枚举路线集 + 三处语义检索）、`0190`（A/B 基线绑生效文件 sha）、`0191`（profiler 三形态判定）— commit `93a8b4f`；
- `VP-2026-0180`（能力缺口发现当轮登记）— commit `14c44ef`，已反映到 `AGENTS.md` 第 2 条。
- 老化集 41 条结清（merged 35 / rejected 6）：`1c862cc`（batch1 14 条）、`bf6a86d`（batch2 9 条）、`c17ea44`（batch3 5 条 + 拒绝 6 条）。
  `gate 1` 在 22 个任务目录上改前改后逐字节一致（`gate_lint.py` 正则改动无副作用）。

### 21.3 剩余优化
| 项 | 前 | 后 | Δ |
|---|---:|---:|---:|
| **RoPE gptj** | 51.7 µs | **44.1 µs** | **−14.7%**（MBU 81.8 → **95.4%**） |
| **SSD 2p7b** | 9.71 µs | **8.24 µs** | **−15.1%**（MBU 54.0 → **63.6%**） |
| RoPE phi | 7.28 | 7.28 | 0（12 候选全在噪声内；同 tiling DMA 地板 6.65 = 96.3%） |
- RoPE gptj 的机制：行跨度 6→12 + host 双变体分派；顺带证伪「表 gather 16.7%」是旧 4-chunk 形态的数字（当前 0.3%）。
- SSD 2p7b 的机制：32 面板切 64 个 band 半任务按字节平衡装箱到 28 块，最重块 512→384 KB（下确界）。
- **新规则**：持久化收益 = `(每核任务数−1)×Δc` 减去 MTE2 错峰损失 ⇒ 只在 128–200 tile/核 区间启用。

### 21.4 验收模型定稿
`docs/950pr-acceptance-model.md`：口径定义（T_op / MFU / MBU + 执行单元选择规则）+ **三态分类**
（达标 9 case / 近实测地板 / 结构受限）+ 每算子的「为什么不能再快」与证伪清单 + 未验证项。
