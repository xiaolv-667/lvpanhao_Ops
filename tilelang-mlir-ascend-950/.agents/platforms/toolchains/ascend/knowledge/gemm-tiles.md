---
id: PL-950-gemm-tiles
kind: pattern
status: verified
origin_task: 20261119-ascend950-knowledge-extended
toolchain: TileLang ascend 0.1.15; CANN 9.2.0 SDK / 9.1.0 simulator; 2026-11-19
toolchain_stamp: fad39935f627e0ea6f2dca0d681f3682cf53972ef4bb0d74193fc820c1362d3d
toolchain_id: ascend
hardware_id: ascend-950dt-9582
repro: repro/PL-950-gemm-tiles.py
---

# GEMM 输入布局、K 分块与尾块

FP16/BF16 输入、FP32 输出，分别验证 B 按 (K,N) 和 (N,K) 存放。每种组合运行两组 M/N/K：
- (16,16,64)：K 切成两个 32 元素块，单阶段配置。
- (17,19,35)：M/N 分成 16×16 tile，K 切成 32+3；两阶段配置和显式两版本 L1/L0 操作数。

共八项，阈值 atol=rtol=1e-4，参考为量化输入转 FP32 后的矩阵乘。随机种子 2。

B=(N,K) 时按 region 搬入；B=(K,N) 时 GM→L1 copy 使用 transpose=True，使后续 B 缓冲保持 (N,K) 布局。L0 GEMM 使用 transpose_B=True。A 保持 (M,K)，本例没有测试 transpose_A=True。

每次 copy 和 gemm 的 region 使用当前有效 M/N/K；物理分配仍按 16×32 操作数与 16×16 L0C。clear_accum 仅在第一个 K 块为 True；输出只写当前有效 M/N。跨 K 块保留累加器，避免每块清零丢失前面的部分和。

两阶段配置通过正确性验证，不代表发生了理想重叠或性能提升。配置参数与最终调度结果是不同证据。本条目不覆盖量化 GEMM、FP32 Cube 输入及所有分块组合。

适用环境与启动方法见 [核验来源](../references/evidence.md)。此条目的正确性结论限定于所列用例，不包含真机性能。

---
id: PL-950-gemm-l1-fill
kind: pattern
status: verified
origin_task: shared_expert_mlp-SharedExpertMLPFwdOp-20261124T132107Z (Stage 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-24
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-gemm-l1-fill.py
---

# L1 操作数 GEMM 的填充带宽判据：先加长 block_k，再把 tile 顶到 L0C 上限

判据：`PipeUtilization` 里 `aic_mte2_ratio ≈ 1` 而 `aic_cube_ratio ≈ 0.5` 时，GEMM 受
**GM→L1 填充**限制，此时每 K 步的每字节复用是

    reuse(FLOP/B) = 2·bm·bn·bk / ((bm+bn)·bk·2) = bm·bn/(bm+bn)

测得的效率上限 = `reuse × 聚合 L1 填充带宽`（本平台 ≈ 2.7–2.9 TB/s，见
[CONST-950-gemm-mte2-burst](constants.md)）。128×256 → 85.3 FLOP/B → ~196 TF/s ≈ 52% MFU，
与 Stage 3 基线实测 50.1% 吻合。

**两把杠杆，顺序重要**：

1. `block_k` 64 → 128（每行 DMA 段 128 B → 256 B）：单核 MTE2 有效带宽 70 → 101–105 GB/s，
   kimi-k2-t512 gate/up 1201.6 → 811.8 µs（−32%）。L1 预算
   `(bm+bn)·bk·2·ns ≤ 512 KiB` 要求 `ns ≤ 3`（bk=128、256×256）。再抬到 bk=256 需 ns=2，
   收益为 0（818.9 µs）。
2. tile 顶到 L0C 上限（`bm·bn·4 ≤ 256 KiB` → **256×256**，reuse 128 FLOP/B）：同样在
   bk=64 下只值 −13%（1382.9 → 1201.6 µs）。窄 N（256×128、128×256）无收益；128×512
   （reuse 102.4）在 bk=128 时与 256×256 基本并列（816.3 vs 811.8），是无 256×256 时
   （例如 `bm` 被 M 夹小）的次选。

**同族衍生形态**：把一个 tile 拆成两个 fp32 L0C 累加器（`bm·bn` 减半）可以做 Cube+Vector
epilogue（本例把 `silu(gate)*up` 融进 gate/up GEMM），reuse 只取决于 `1/bm + 1/(2·bn)`，
取 `bm=256, bn=128` 时与 256×256 持平（128 FLOP/B），并省掉独立激活 pass（t512 −1.9%、
decode 段 −11%）。前提：N tile 必须是 64 的倍数（epilogue 按 64 车道块遍历，无尾掩码），
且 `dual_copy` 要求 M/S tile 精确。反例见 repro 的 bn=96 拒绝断言。

边界：结论限于 bf16/fp16 NT（`transpose_B=True`）L1 操作数路径、`ascend_gemm_l1` 模板、
本工具链；未覆盖 fp32 输入、L0 操作数路径与 `T.Persistent`。

---
id: PL-950-decode-one-wave
kind: pattern
status: verified
origin_task: shared_expert_mlp-SharedExpertMLPFwdOp-20261126T105015Z (Stage 4, M-region round)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-26
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-decode-one-wave.py
apis: [T.Kernel, T.Pipelined, T.gemm, T.dual_copy]
dtype: [bfloat16, float16]
---

# decode band（M ≤ 32）的 N 分块准则：把一波填满，但绝不越过核数

形态：`mt = 1`（M 被夹到 16 的倍数）、权重按 `(rows, k)` 流式读一遍的 GEMM /
融合 gate/up kernel。此时**每一条权重行只被读一次，与 N tile 宽窄无关**，所以
N 分块只改变「常驻块数」而不改变 HBM 流量——块数不足 28 时聚合流率被每核 DMA 限住。

实测（fused gated gate/up，m=32，bf16，msopprof Task Duration）：

| case | bn_acc | 块数 | 每核流率 | kernel |
|---|---:|---:|---:|---:|
| glm45-t32（S=1536, k=5120） | 128 | 12 | 116 GB/s（1.39 TB/s 聚合） | 26.97 µs |
| glm45-t32 | **64** | **24** | 74 GB/s（1.78 TB/s 聚合） | **24.66 µs（−8.6%）** |
| glm45-t32 + bk 512/ns2 | 64 | 24 | 75 GB/s | **23.71 µs（−12.1%）** |
| ds-v3-t32（S=2048, k=7168） | **128** | **16** | 96 GB/s | **43.81 µs** |
| ds-v3-t32 | 64 | 32（**2 波**） | — | 56.8 µs（wall clock **+24%**） |

**规则**：`bn = 最小的 64 倍数使 n/bn <= 28`（`n` 相同时块数不越界）。
越界即进入第二波，makespan 翻倍，比少用 16 个核还差。

**配套**：N 变细后每块 K 循环变短，`block_k` 可放到 L1 预算允许的最宽值
（`(bm+2·bn)·bk·2·ns ≤ 512 KiB`，且 `k % bk == 0`），glm45 上再省 3%
（128→512，40→10 步）；同一改动在保持 bn=128 的 ds-v3-t32 上是 +0.9%（噪声内偏负），
故只在 N 已经细分时启用。

边界：结论限于 `mt=1` 的 decode 形态与 28 核；M ≥ 128 时 mt > 1，块数由 `mt·nt` 决定，
不适用；HBM 已饱和的形状（如 kimi-k2-t1，144 块 / 1.48 TB/s）无收益。

---
id: PL-950-prefill-dual-bound
kind: pattern
status: verified
origin_task: shared_expert_mlp-SharedExpertMLPFwdOp-20261126T105015Z (Stage 4, M-region round)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-26
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-prefill-dual-bound.py
apis: [T.Pipelined, T.gemm, T.alloc_l1, T.alloc_l0c, T.dual_copy]
dtype: [bfloat16]
---

# prefill 的 tile 台阶：L0C 把 AI 钉在 128 FLOP/B = 机器双管平衡点

每块算术强度 `AI = bm·bn/(bm+bn)` FLOP/B；L0C 256 KiB（fp32 累加器）给出
`bm·bn ≤ 65536`（单累加器）或 `≤ 32768`（双累加器的融合 gated epilogue），
故 **AI 的上限恒为 128 FLOP/B**。平台 L1 填充 2.87 TB/s × 128 = **367 TF/s**，
与实测 Cube 峰值 **366 TF/s** 相等 → **填充与算力同时到顶**，tile 选择不再是杠杆。

实测（fused gate/up，m=4096, S=2048, k=7168, bf16, 256 块 = 9.14 波）：

| tile | AI | 填充量 | 实测 | TF/s |
|---|---:|---:|---:|---:|
| 256×128（fused 双累加器，最优填充） | 128 | 1.88 GB | 739–744 µs | 325 |
| 128×256 | 128 | 2.35 GB | 737 µs | 326 |
| 128×128 | 64 | 2.82 GB | — | 会填充受限 |
| 512×64 | 57 | 2.35 GB | 815 µs（+10%） | 295 |

- 两个 AI=128 的 tile 相差 <1%（同一平衡点），**因此 prefill 的 8 个 tile/ns/bk/nsub
  候选全部落在 ±1.5% 噪声带内**；要再往上只能提高 AI，而 L0C 不允许。
- 该 shape 的 roofline 必须用**块级放大后的填充量**，不能用 ideal 流量
  （ideal 151 MB vs 实测 1.88 GB，12.4x）：`min T = max(flops/366 TF/s, fill/2.87 TB/s)`。
- 再叠加 `CONST-950-gemm-per-tile-floor`（3.3 µs/tile）与波次量化
  （`CONST-950-grid-tail-wave`）才是可达区间，见 origin_task 的 opt_log §3.1。

边界：结论限于 bf16/fp16 NT L1 操作数路径、L0C 256 KiB、本工具链；
未覆盖 L0 操作数路径、fp32 输入与能容纳更大累加器的其它型号。
