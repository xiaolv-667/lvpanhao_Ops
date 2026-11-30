# 950PR MFU v3（第三轮：分区域优化后，11/11）

> **已被 `docs/950pr-mfu-v4.md` 取代（第四轮 SIMD epilogue + 区域收尾）。** 本文件保留第三轮记录。

> 前置：`docs/950pr-mfu-baseline-v1.md`（v1 冻结基线）、`docs/950pr-mfu-v2.md`（v2：Stage 4 + MLA Cube 化 + A5 多缓冲）。
> 本文件记录**第三轮“分区域优化”**（按 shape 区域而非单 workload）的结果，并给出当前唯一权威数字。
> 日期：2026-11-26。硬件：Ascend950PR_9579（28 Cube / 56 Vector / 128 GiB，HBM 1.6 TB/s 名义、1.424 实测）。

## 1. 总览（v1 → v3，按用户指定顺序）

| # | 算子 | 主导 case | v1 T_op | **v3 T_op** | 加速 | **v3 指标** |
|--:|---|---|---:|---:|---:|---|
| 1 | **MLADenseBwdOp** | ds-v3-b2-8k | 455.3 ms | **94.13 ms** | **4.84×** | MFU 40.30%（cube） |
| 2 | **MLAVarlenBwdOp** | ds-v3-mixed | 1728.7 ms | **402.65 ms** | **4.29×** | MFU 25.12%（cube；8x4k 28.23%） |
| 3 | **MoEPermuteAlignFwdOp** | kimi-k2-t4096 | 650.7 µs | **27.34 µs** | **24.08×** | FLOPs=0，MBU 0.83% |
| 4 | **SharedExpertMLPFwdOp** | 512×7168×18432 | 2147.0 µs | **1176.06 µs** | 1.83× | **MFU 91.31%** ✅ |
| 5 | **EngramGateConvFwdOp** | train-s96 | 11.0 µs | **8.83 µs** | 1.25× | MBU 15.75% |
| 6 | **PagedKVCacheWriteFwdOp** | qwen3-235b-fp8 | 267.7 µs | **14.78 µs** | **18.11×** | MBU **53.34%** |
| 7 | **RoPEFwdOp** | llama3-8b-b2-2k | 671.1 µs | **120.11 µs** | 5.59× | MBU **88.41%**（实测边界） |
| 8 | **EngramDecodeFwdOp** | serving-b4 | 8.7 µs | **8.17 µs** | 1.07× | MBU 17.48%（b8 6.1 µs） |
| 9 | **EngramGateConvBwdOp** | train-s96 | 15.0 µs | **12.39 µs** | 1.21× | MBU 18.01% |
| 10 | **SSDChunkCouplingFwdOp** | mamba2-grouped-prefill | 171.0 µs | **54.66 µs** | 3.13× | **MFU 94.03%** ✅ / MBU 86.32% |
| 11 | **ChainSpeculativeSamplingFwdOp** | ds-v3-mtp-n3 | 2542.8 µs | **345.36 µs** | **7.36×** | MBU 5.99% |

- **11/11** 单算子报告 `status=passed`、`invalid_*` = 0；
- **2/11 达到 90% MFU**：SSD 94.03%、SharedExpert 91.31%；
- 逐算子加速 1.07×–24.08×，**几何平均 3.93×**（按各自主导 case）。
- 相对 v2 的本轮变化：PagedKV fp8 **19.62 → 14.78 µs**；ChainSpec n3 **346.1 → 345.4 µs**（小 shape 降 5–10%）；
  SharedExpert `32×5120×1536` **40.2 → 37.3 µs**；其余算子内核逐字节未变。

## 2. 第三轮：分区域优化（本轮实际做了什么）

指导思想：**大 shape 大多已到 roofline/硬件边界，空间在中/小 shape**。按区域（而非单 workload）分派配置或特化内核，且不得让大 shape 回退。

| 算子 | 区域 | 前 | 后 | 结论 |
|---|---|---:|---:|---|
| **PagedKV** | fp8 量化（qwen3-235b-fp8） | 19.62 µs / MBU 40.2% | **14.78 µs / 53.3%** | ✅ **−24.7%**：双 pool 装载提前、转换通道 1024→2048、单描述符 slot staging、按整波次重排 tile（40×512） |
| PagedKV | fp8-fp16 | 7.32 µs / 27.0% | **5.66 µs / 34.9%** | ✅ −22.7%（24×512） |
| PagedKV | prefill / decode / odd | 43.2 / 3.1–3.4 / 2.2 µs | 43.4 / 3.2 / 1.9 µs | 持平（16-bit 生成 CCE 与上一版**逐字节相同**） |
| **ChainSpec** | 小 B + prime ntile（qwen3-n5 / b16 / b17） | 374.3 / 140.2 / 155.4 µs | **355.8 / 132.7 / 139.2 µs** | ✅ −4.9% / −5.4% / −10.4%：`batch ≤ 40` 走 **persistent fold grid**（(row,tile) 扁平、≈56 块、strided 任务序）；`parts` 路径不变 |
| ChainSpec | n1 / n3 / b64 / b256 | 313 / 346 / 394 / 400 µs | 315 / 345 / 395 / 402 µs | 持平（≤0.5%，无回退） |
| **SharedExpert** | decode（`32×5120×1536`） | 40.2 µs / MBU 74.5% | **37.3 µs / 80.3–82.0%** | ✅ −7.3~−8.7%：gate/up N tile 切到「一波填满」12→24 块 + K 步长 128→512 |
| SharedExpert | 1 / 32×7168×2048 / 512 / 4096 | — | — | 编译产物逐字节相同；4096 的 ≤950 µs 目标**低于硬件地板**（实测峰值 366 TF/s → 986 µs） |
| **SSD** | 中 shape（2p7b / 780m） | 11.8 / 6.2 µs（48.4 / 46.4%） | 11.3 / 6.1 µs | ❌ 无有效收益：面板数 32/16 < 28 核，拆块/hoist 实测更差或平局 → `[DESIGN_LIMIT]` 归档（需设计层 split-K/面板拆分） |
| **RoPE** | 中 shape + 16-bit（prefill-4k / gptj / phi-2） | 76.1 / 78.3 / 12.5 µs（69.8 / 53.8 / 51.4%） | 同左 | ❌ 两轮尝试无收益：gptj 走非 NeoX SIMT 路径、phi 的 16-bit 指令开销；候选均 +0.3~+4% |
| RoPE | 大 shape b2-2k | 120.11 µs / MBU 88.41% | 120.11 µs | 保持：1.415 TB/s = 实测峰值 1.424 的 **99.4%**，90% 名义需 1.44 TB/s（超出硬件） |
| **MLADense** | 中/小 shape（4k / lite-3k） | 13.16 / 3.70 ms（36.0%） | 同左 | ❌ 无收益：拟合 `wall/it = 1.784 µs + 6.6 µs × blocks/it`，4k 每块固定成本占 **10.5%**（8k 仅 5.8%）；天花板探针（删 epilogue 算术）4k 可到 11.12 ms，但 epilogue 向量化被工具链缺口堵死 |
| MLADense | 大 shape b2-8k / kimi | 94.13 / 23.78 ms | 同左 | 持平（40.30 / 39.89%） |

### 本轮暴露的两个能力缺口（已登记 capability_gap）

1. **Python SIMD 面缺 fp32→bf16 窄化打包**（`vpack` 无 bf16 重载）⇒ MLADense epilogue 无法向量化，4k/lite 区域 +12–15% 的可达收益拿不到。
   `T.vexp` 与 `expf` 已实测逐位相同，说明瓶颈只在打包。
2. **SIMT VF 向量宽度在 codegen 固定 8 B 且 `coalesced_width` 注解无效** ⇒ 逐元素 epilogue 的宽度无法按区域调整。

另有一条 fp8 数值语义陷阱（`TRAP-950-fp8-clamp-semantics`）：`__ASC_SATFINITE` 把有限溢出与 ±inf 都映射成 NaN、`min/max` 把 NaN 映射成 ±448，
只有 torch 语义的 `T.clamp` 既精确又可负担——它固定花 2.56 µs，是 fp8 档 14.78 vs 目标 14 µs 的唯一残差。

## 3. 逐区域明细（当前全部 case）

### 3.1 计算受限（MFU 口径）

| 算子 | 大 | 中 | 小 |
|---|---|---|---|
| MLADense | b2-8k **40.30%** / kimi 39.89% | 4k 36.04%（bf16/fp16 同） | lite-3k 36.02% |
| MLAVarlen | 8x4k **28.23%** | mixed 25.12% / kimi 27.07% | — |
| SharedExpert | 512 **91.31%** | 4096 **85.47%** | — |
| SSD | grouped-prefill **94.03%** | 2p7b 48.37% / 780m 46.36% | — |

### 3.2 访存受限（MBU 口径）

| 算子 | case | MBU |
|---|---|---|
| SharedExpert | 1×7168×18432 | **93.14%**（1.49 TB/s） |
| SharedExpert | 32×7168×2048 | 86.05 / 84.93% |
| SharedExpert | 32×5120×1536 | **80.26%**（↑ 74.47%） |
| PagedKV | prefill-4k | **96.81%** |
| PagedKV | qwen3-fp8 / fp8-fp16 | **53.34%** / 34.86% |
| RoPE | b2-2k | **88.41%** |
| RoPE | prefill-4k | 69.82 / 70.50% |
| RoPE | gptj / phi-2 | 53.76 / 51.35% |

### 3.3 时延/launch 受限（MBU 数字不代表空间）

| 算子 | case | T_op |
|---|---|---|
| MoE | t4096 / t512 / t32 / t1 | 25.4–27.3 / 16.8–17.2 / 10.5–12.0 / 10.1–11.5 µs |
| Engram Fwd | s96 / s64 / s128 | 8.83 / 6.6 / 5.6 µs |
| Engram Bwd | s96 / s64 / s128 | 12.39 / 8.8 / 7.1 µs |
| Engram Decode | b4 / b8 / b1 | 8.17 / 6.1 / 5.7 µs |
| PagedKV | decode / odd | 3.2 / 1.9 µs |
| RoPE | decode b64 / b32 | 6.1 / 5.0 µs |
| ChainSpec | b16 / b17 / qwen3-n5 | 132.7 / 139.2 / 355.8 µs（采样链本身串行） |

## 4. 验收三态（替代单一 90% 门槛）

| 状态 | 判据 | 算子 |
|---|---|---|
| **达标** | 计算型 MFU ≥ 90% 或访存型 MBU ≥ 90%（名义），或实测已达硬件边界的 ≥95% | SSD（94.03%）、SharedExpert（91.31%）、RoPE b2-2k（88.41% = 实测峰值 99.4%） |
| **物理受限** | 目标值超过已实测硬件边界 | SharedExpert 1x/32x（MBU 86–93%）、PagedKV prefill（96.81%）、MoE/Engram/PagedKV-decode/RoPE-decode（launch 地板） |
| **设计/工具链受限** | 收益已量化可达但被容量、逐位契约或工具链缺口挡住 | MLADense（AIC 地板 84.4 ms、AIV 1.63 µs/it、epilogue 打包缺口）、MLAVarlen（MTE2 88–94%、L0B 剩 4 KiB）、SSD 中 shape（面板数 < 28 核）、PagedKV fp8（精确 clamp 2.56 µs）、ChainSpec（逐位冻结元素→lane 映射） |

## 5. 剩余空间（按可拿到的确定性排序）

| 项 | 预期 | 阻塞 |
|---|---|---|
| MLADense `_dq_land` 纯逐元素 cast+scale | 3k −1.7% / 4k −1.3% / 8k −0.7% | 无（未做，属另一个 kernel 的调优） |
| MLADense epilogue 向量化 | 4k 13.16→11.12 ms（−15.5%）、3k −9.2% | **工具链**：缺 fp32→bf16 打包；BLOCK_N>96 受 L0A/L0B/L0C 容量夹住；16 列窄条破坏 dk/dv 逐位 |
| MLAVarlen 填充效率（`lse/delta` 合并、V=3） | mixed 402.6 → ~390 ms | L0B 剩 4 KiB；自然操作数 GEMM 更慢 |
| SharedExpert `down` GEMM `nsub=4` | 整算子 −0.5%（down launch −2.7%，输出逐位相同） | 噪声带内，未采纳；代码在 `shared_expert_mlp_perf3/perf_opt/SharedExpertMLPFwdOp_round1_probe_nsub.py` |
| SSD 中 shape split-K / 面板拆分 | 11.8→~6.0、6.2→~3.1 µs | 需**设计层**（任务映射），Stage 4 参数面已穷举 |
| ChainSpec fold 的 `T.copy` 区域搬入 | 未验证 | DESIGN R2③ 备选，需单独立项 |

## 6. 产物索引

| 产物 | 路径 |
|---|---|
| 逐 case（69 行） | `examples/batch2/mfu_cases.csv` |
| 算子级（11 行） | `examples/batch2/mfu_operators.csv` |
| 完整表 | `examples/batch2/MFU_ALL.md` |
| v1 冻结基线 | `examples/batch2/mfu_baseline_v1.json` / `docs/950pr-mfu-baseline-v1.md` |
| 本轮任务目录 | `examples/{ssd_chunk_coupling,rope,chain_speculative_sampling,shared_expert_mlp,mla_dense_bwd,paged_cache_write}_perf{3,4}/perf_opt/` |
| 本轮 `[DESIGN_LIMIT]` | `examples/ssd_chunk_coupling_perf3/perf_opt/perf_feedback.md` |
| 逐轮日志 | `docs/950pr-mfu-optimization-log.md`（本轮追加 §Region） |
| 生产报告 | `examples/TileOPs/reports/tileops/20261126_*`（本轮 6 个 run-id 见各 `opt_log.md` §生产采纳） |
