# 950PR MFU v4（第四轮：SIMD epilogue + 区域化收尾，11/11）

> **已被 `docs/950pr-mfu-v5.md` 取代。** 本文件保留第四轮记录。

> 前置：`docs/950pr-mfu-baseline-v1.md`（v1 基线）、`docs/950pr-mfu-v2.md`（Stage 4 + MLA Cube 化 + A5）、
> `docs/950pr-mfu-v3.md`（第三轮分区域优化）。**本文件是当前唯一权威数字。**
> 日期：2026-11-26。硬件：Ascend950PR_9579（28 Cube / 56 Vector / 128 GiB，HBM 1.6 TB/s 名义、1.424 实测）。

## 1. 总览（v1 → v4，按指定顺序）

| # | 算子 | 主导 case | v1 T_op | **v4 T_op** | 加速 | **v4 指标** |
|--:|---|---|---:|---:|---:|---|
| 1 | **MLADenseBwdOp** | ds-v3-b2-8k | 455.3 ms | **77.27 ms** | **5.89×** | **MFU 49.10%（cube）** |
| 2 | **MLAVarlenBwdOp** | ds-v3-mixed | 1728.7 ms | **384.71 ms** | **4.49×** | MFU 26.29%（cube；8x4k 28.73%） |
| 3 | **MoEPermuteAlignFwdOp** | kimi-k2-t4096 | 650.7 µs | **27.34 µs** | **24.08×** | FLOPs=0，MBU 0.83% |
| 4 | **SharedExpertMLPFwdOp** | 512×7168×18432 | 2147 µs | **1176.06 µs** | 1.83× | **MFU 91.31%** ✅ |
| 5 | **EngramGateConvFwdOp** | train-s96 | 11.0 µs | **8.83 µs** | 1.25× | MBU 15.75% |
| 6 | **PagedKVCacheWriteFwdOp** | qwen3-235b-fp8 | 267.7 µs | **14.78 µs** | **18.11×** | MBU **53.34%** |
| 7 | **RoPEFwdOp** | llama3-8b-b2-2k | 671.1 µs | **114.19 µs** | 5.88× | **MBU 91.88%**（report 口径）/ 93.00%（表口径）✅ |
| 8 | **EngramDecodeFwdOp** | serving-b4 | 8.7 µs | **8.17 µs** | 1.07× | MBU 17.48% |
| 9 | **EngramGateConvBwdOp** | train-s96 | 15.0 µs | **12.39 µs** | 1.21× | MBU 18.01% |
| 10 | **SSDChunkCouplingFwdOp** | grouped-prefill | 171.0 µs | **54.66 µs** | 3.13× | **MFU 94.03%** ✅ / MBU 86.32% |
| 11 | **ChainSpeculativeSamplingFwdOp** | ds-v3-mtp-n3 | 2542.8 µs | **345.36 µs** | **7.36×** | MBU 5.99% |

- **11/11** 单算子报告 `status=passed`、`invalid_*` = 0；
- 2/11 达 90% MFU（SSD 94.03%、SharedExpert 91.31%）+ RoPE 主导 case **MBU 91.88% ≥ 90%**（第 6 轮达标）；
  MLADense MFU 49.10%；其余为访存/时延/结构受限；
- **几何平均加速 4.04×**（按各自主导 case）。

## 2. 第四轮做了什么（相对 v3）

### 2.1 MLADense epilogue SIMD 化（最大单项，−17.9%）
**推翻了上一轮「SIMD 路线堵死」的结论。** 窄化打包不需要 `vpack`：

```python
m = T.simd.pset(32, "PAT_ALL")
v = T.simd.vcvt(T.simd.vmuls(x, scale), dtype, part=0, sat=False)   # 结果留在每 32 位字低半
T.simd.vsts(out, v, m, "PK_B32", extent=…)                          # 稠密落盘
```

关键坑（已固化为 `TRAP-950-fma-contract-simt-ref`）：标量参照 `T.exp(st*scale - lse)` 被 CCE **收缩成 fma**；
用 `vmuls`+`vsub` 拼参数在 786 432 元素里差 4 149 个 1 ulp。必须用 **`vaxpy(acc=-lse, st, scale)`** 生成同一条 fma，
随后 `vexp` 与 `expf` **786 432/786 432 逐位相同**。

| case | v3 | **v4** | Δ | MFU |
|---|---:|---:|---:|---|
| ds-v3-b2-8k | 94.08 ms | **77.27 ms** | **−17.9%** | 40.32 → **49.10%** |
| kimi-k2-8k | 23.80 ms | **19.46 ms** | −18.2% | 39.85 → 48.74% |
| ds-v3-4k（bf16/fp16） | 13.16 ms | **11.05 ms** | −16.0% | 36.0 → 42.9% |
| ds-v2-lite-3k | 3.70 ms | **3.35 ms** | −9.4% | 36.1 → 39.8% |

`aiv_vec_ratio` 84.9→31.6%（4k）/ 87.9→27.9%（8k）；**新墙 = AIC 的 copy→mad 串行**（`aic_cube_share` 0.537）。
最终版本甚至快于上一轮「删掉全部 epilogue 算术」的探针（11 067 vs 11 116 µs；77 275 vs 77 493 µs）。
`dk/dv` 与上一版**逐位相同**。

### 2.2 MLAVarlen 同配方移植（−4.5% mixed）
同一 SIMD epilogue 移植到 varlen fast 臂：mixed **402.65 → 384.71 ms（−4.5%）**、8x4k −1.7%、kimi −1.9%。
`aiv_vec_share` 0.83→0.17；**新墙 = AIC MTE2 填充**（0.90→0.94）。

> 为什么不是 dense 的 −18%：dense 的 `aic_mte2≈0.43`，削 AIV 直接释放临界路径；
> varlen 的 A5 旋转早已把 AIC 放到临界路径（`aic_mte2` 0.88–0.95），削 AIV 只释放非临界一侧。
> **规则：移植类任务先看 baseline 的 `aiv_vec_share` 与第一忙 AIC 管道。**

### 2.3 MLA `_dq_land` 逐元素 kernel（−2.2~−3.8%，dense/varlen 共用）
tile 从「1 head × 64 行（GM run 768 B）」改为「16 个相邻 head × 6 行（run 12 KB）」，
9 个 workload 的 `_dq_land` launch 全部下降 **2.2–3.8%**（有效带宽 1.447→1.51 TB/s），`dq` 与 golden **逐位一致**。
探测到聚合访存地板 **1.53 TB/s**（纯读探针），最终实现仅差 0.2%。整算子影响 −0.014~−0.139%（`_bwd_main` 抖动淹没）。

### 2.4 RoPE 非 NeoX / 16-bit 区域（gptj −23.1%、phi −16.9%、prefill −15~−18%）
先做管道画像 + 生成码 dump，确认 gptj/phi 走 **SIMT 回落**（per-pair 6 次 UB 标量读写 + 2×`asc_syncthreads()`），
去表 ablation 定量出 **表 gather 单项占 26%**。然后：

| case | v3 | **v4** | Δ | MBU |
|---|---:|---:|---:|---|
| gptj-6b-prefill fp16 | 78.58 µs | **60.44 µs** | **−23.1%** | 53.8 → **69.7%** |
| phi-2-query-only bf16 | 12.65 µs | **10.52 µs** | **−16.9%** | 51.4 → 61.7% |
| prefill-4k bf16 | 75.70 µs | **60.5 µs** | **−18.1%** | 69.8 → **87.7%** |
| prefill-4k fp16 | 75.19 µs | **65.8 µs** | −15.0% | 70.5 → 80.7% |
| gptj-decode-b32 | 4.69 µs | **3.73 µs** | −18.3% | 13.5 → 18.3% |
| llama3-8b-b2-2k fp32 | 120.31 µs | 120.44 µs | −0.06%（设备码逐字节相同） | 88.17% |

手段：`vselr` 交换相邻 lane ⇒ `y = x·[c,c,…] + swap(x)·[-s,+s,…]`（gptj 每 head 7 条指令）；
phi 用移位 `half` + `update_mask(2*half,32)`；16-bit NeoX 子块 8→16 行/块 + 2048 列 chunk。
另发现 **`T.SimdVF` 调用固定开销 0.3–0.6 µs**（解释了 phi 单独寄存器化 +14% 的负收益）。

### 2.5 第三轮成果（保留）
PagedKV fp8 19.62→14.78 µs（MBU 53.3%）；ChainSpec 小 B −4.9~−10.4%（26/26 逐位）；
SharedExpert decode 40.2→37.3 µs（MBU 80.3%）。详见 `docs/950pr-mfu-v3.md`。

### 2.6 RoPE MBU 达标（第六轮，主导 case ≥90%）

**先证可达性，再改代码。** 用 RoPE 自己的访问形态（同 shape / 同 tiling / 同 dtype、纯 `T.copy` GM→UB→GM）测流式地板：

| 形态 | 地板 T | eff | MBU 上限 |
|---|---:|---:|---:|
| b2-2k fp32（行跨度 16 KB） | 112.3 µs | 1.492 TB/s | **93.3%** |
| prefill-4k 16-bit（行跨度 8 KB） | 56.4 µs | 1.485–1.489 | 92.8% |
| gptj-prefill 16-bit | 49.1 µs | 1.368 | **85.5%（< 90%，该形态不可达）** |

⇒ b2-2k 的 90%（1.44 TB/s）物理可达；**gptj 的 90%（46.8 µs）低于其地板 49.1 µs ⇒ 不可达**（先算上限再定目标的又一案例）。

**诊断**：b2-2k baseline 是 mte2 带宽型（0.688），但**每次 launch 多读 10.1 MB 表字节（6.3%）**——`nch=5` 个列 chunk 各 gather 一遍 cos/sin；
`_SKIP_TBL` ablation 121.3→**112.6 µs（−7.2%）**，与纯拷贝地板重合 ⇒ 表重复 gather 就是全部差距。

**改法**：列 chunk 加宽到**整行**（fp32 4096 元素 = 16 KB），tile 变成连续 GM 区、表读降到 4.1 MB（2.6%）；表 gather 份数 ∝ chunk 数。

| case | 前 | **后** | Δ | MBU |
|---|---:|---:|---:|---|
| **llama3-8b-b2-2k fp32** | 120.44 µs | **114.19 µs** | **−5.2%** | 88.17 → **91.88%** ✅ |
| prefill-4k bf16 | 59.9–66.2（跨 session 漂移） | **61.2 µs** | A/B −5~−7% | 86.8% |
| prefill-4k fp16 | 65.8 | **61.1 µs** | −5.1% | 87.0% |
| gptj-prefill fp16 | 60.5 | **57.7 µs** | −5.6% | 73.0%（上限 85.5%） |
| phi-2 | 10.4 | 10.4 | 噪声（设备码逐字节相同） | 62.1% |
| decode b64 / b32 | 5.8 / 3.7 | 5.9 / 3.7 | 持平 | — |

- 生产口径两次独立 report：**114.117 / 114.183 µs → MBU 91.90% / 91.85%**，均 ≥ 90%；距地板 1.6%；
- 34/34 通过；prefill 的残差在 **vec 管（0.862）** 而非 DMA（0.451），其上限受「10 条/head-row 的 fp32 精确旋转指令」约束；
- 副产品：旧结论「fp16 与 bf16 指令序列不同」被生成码 diff 否证（只有类型拼写不同）。

## 3. 逐区明细（当前全部 case）

### 3.1 计算受限（MFU）

| 算子 | 大 | 中 | 小 |
|---|---|---|---|
| MLADense | b2-8k **49.10%** / kimi 48.74% | 4k 42.9% | lite-3k 39.8% |
| MLAVarlen | 8x4k **28.73%** | mixed 26.29% / kimi 27.60% | — |
| SharedExpert | 512 **91.31%** | 4096 85.47% | — |
| SSD | grouped **94.03%** | 2p7b 48.37% / 780m 46.36% | — |

### 3.2 访存受限（MBU）

| 算子 | case | MBU |
|---|---|---|
| PagedKV | prefill-4k | **96.81%** |
| SharedExpert | 1×7168×18432 | **93.14%** |
| **RoPE** | **b2-2k** | **91.88%（report）/ 93.00%（表）** ✅ |
| RoPE | prefill-4k bf16 / fp16 | **86.83 / 86.97%** |
| SharedExpert | 32×7168×2048 | 86.05 / 84.93% |
| RoPE | gptj-prefill | **73.02%**（形态上限 85.5%） |
| RoPE | phi-2 | 62.06% |
| PagedKV | qwen3-fp8 / fp8-fp16 | **53.34%** / 34.86% |

### 3.3 时延/launch 受限

| 算子 | case | T_op |
|---|---|---|
| MoE | t4096 / t512 / t32 / t1 | 25.4–27.3 / 16.8–17.2 / 10.5–12.0 / 10.1–11.5 µs |
| Engram Fwd / Bwd / Decode | s96 / s96 / b4 | 8.83 / 12.39 / 8.17 µs |
| PagedKV | decode / odd | 3.2 / 1.9 µs |
| RoPE | decode b64 / b32 | 5.7 / 3.7 µs |
| ChainSpec | b16 / b17 / qwen3-n5 / n3 | 132.7 / 139.2 / 355.8 / 345.4 µs |

## 4. 三态验收

| 状态 | 算子 |
|---|---|
| **达标** | SSD（94.03% MFU）、SharedExpert（91.31% MFU）、**RoPE b2-2k（91.88% MBU）** |
| **物理受限** | SharedExpert 1x/32x（MBU 86–93%）、PagedKV prefill（96.81%）、RoPE prefill-4k（86.8/87.0%，vec 管 0.862）、RoPE gptj（形态地板 1.368 TB/s ⇒ 上限 85.5%）、MoE/Engram/PagedKV-decode/RoPE-decode（launch 地板） |
| **设计/结构受限** | MLADense（新墙 AIC `copy→mad`，cube 0.537）、MLAVarlen（AIC MTE2 0.94 饱和；L0B 剩 4 KiB）、SSD 中 shape（面板 < 28 核）、PagedKV fp8（精确 clamp 2.56 µs）、ChainSpec（逐位冻结元素→lane 映射） |

## 5. 剩余空间

| 项 | 预期 | 阻塞 |
|---|---|---|
| MLADense AIC 流水（`copy` 与 `mad` 的重叠） | 8k 77.3 → ~70 ms（cube 0.54→0.60） | 需改 tile/预取深度；L1 已 79%，V=3 会占满；改 tile 可能破坏 `dk/dv` 逐位 |
| MLAVarlen 填充效率 | mixed 384.7 → ~375 ms | `aic_mte2` 0.94；L0B 4 KiB；自然操作数 GEMM 已实测更慢 |
| SharedExpert `down` 的 `nsub=4` | 整算子 −0.5%（噪声内） | 探针已留，未采纳 |
| SSD 中 shape split-K | 11.8→~6.0、6.2→~3.1 µs | 需设计层任务映射 |
| ChainSpec fold 的 `T.copy` 区域搬入 | 未验证 | 设计 R2③ 备选 |
| RoPE prefill-4k（86.8/87.0%） | ~3 µs 到 90% | 残差在 vec 管（0.862）：10 条/head-row 的 fp32 精确旋转指令；DMA 只有 0.451 |
| RoPE gptj（73.0%） | 无 | 该形态流式地板 1.368 TB/s ⇒ MBU 上限 85.5% < 90% |

## 6. 产物索引

| 产物 | 路径 |
|---|---|
| 逐 case（69 行）/ 算子级（11 行） | `examples/batch2/mfu_cases.csv` / `mfu_operators.csv` |
| 完整表 | `examples/batch2/MFU_ALL.md` |
| v1 冻结基线 | `examples/batch2/mfu_baseline_v1.json` / `docs/950pr-mfu-baseline-v1.md` |
| 第三轮汇总 | `docs/950pr-mfu-v3.md` |
| 逐轮日志 | `docs/950pr-mfu-optimization-log.md`（§11 第三轮、§12 第四轮） |
| 本轮任务目录 | `examples/{mla_dense_bwd_perf4, mla_varlen_bwd_perf5, mla_dense_bwd_dqland_perf1, rope_perf5}/perf_opt/` |
| 生产报告 | `20261126_182101_207362`（dense）、`20261126_202658_105653`（varlen）、`20261126_215741_695505`（RoPE）、`20261126_165810_364926`（varlen `_dq_land`） |
