# 950 案例索引（batch2 迁移）

本文件是算子目录级案例索引：只记录路径、一句话与触发条件，不复制内容。索引项对应的实现与
复盘仍留在其任务目录（`origin_task` 记录归属），条目讨论的事实已内嵌在各主题文件中。

---
id: CASE-batch2-moe-permute-align
kind: case
status: verified
origin_task: batch2-20261123 (moe_permute_align, 3 kernels)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: none
family: moe
mode: simt
dtype: [int32, float16, bfloat16]
provenance: 溯源见 origin_task；目录含 3 个逐函数 RETROSPECTIVE（整数路由/前缀扫描/小批融合）、5 个 repro 与 12 条 manifest workload
---

# moe_permute_align（SIMT 整数路由三 kernel 正例）

路径 `examples/moe_permute_align`（`_make_align_kernel` / `_make_scatter_kernel` /
`_make_small_batch_kernel`）：无 scatter-add / 无 warp shuffle / 无跨核 barrier 平台上，用
「expert-lane 比较累加 + 局部直方图 GM 归并」与「原子 bump allocator」实现 permute-align，全部
整数算子 `max|diff| = 0`。

触发：MoE permute-align、直方图 + 前缀 + 散射类迁移；需要「双 buffer 零 halo 前缀扫描」或
「SIMT 线程宽度上限」的可用形态时。反例价值：同一目录记录了 UB→UB 移位 copy 与每核越界读两类
静默错（TRAP-950-shared-shift-copy / TRAP-950-core-slice-overread）。

---
id: CASE-batch2-engram-gate-conv
kind: case
status: verified
origin_task: batch2-20261123 (engram_gate_conv + engram_gate_conv_bwd)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: none
family: sequence_modeling
mode: simd
dtype: [float16, bfloat16]
provenance: 溯源见 origin_task；同族前向/反向各 1 个函数目录，Stage 5 均为 0 次修复 attempt，含 `repro/TRAP-950-simd-ub-store-load.py` 与 `TRAP-950-simd-strip-pitch.py`
---

# engram gate-conv 前向/反向（SIMD 滚动窗口 + 确定性归约正例）

路径 `examples/engram_gate_conv/_engram_gate_conv_fwd_kernel` 与
`examples/engram_gate_conv_bwd/_engram_gate_conv_bwd_kernel`：单 launch 融合（`RC+3` 行仿射窗口 +
3 行 halo 重算）与「per-core fp32 部分和 + 第二 launch 按核号有序求和」的确定性权重梯度归约，
方向 25 例 / 前向 15 例真机全过且 repeat 逐位一致。

触发：带跨行窗口依赖的卷积类迁移、需要避开跨核原子而保持确定性的归约设计、SUB 32 B 行距的
标量条带暂存。反例价值：同目录固化 `TRAP-950-simd-ub-store-load`（VST→VLD 非确定性）与
`TRAP-950-simd-strip-pitch`（507035 行距）。

---
id: CASE-batch2-shared-expert-mlp
kind: case
status: verified
origin_task: batch2-20261123 (shared_expert_mlp, 3 kernels)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: none
family: moe
mode: cube
dtype: [float16, bfloat16]
provenance: 溯源见 origin_task；目录含 `_gemm_basic_kernel`（L1 操作数 GEMM 1.21 ms ≈ 198 TF/s）、`splitk_reduce_kernel` 与 `_silu_mul_fused_kernel`，3 个 repro
---

# shared_expert_mlp（Cube GEMM 分解 + host 契约夹取正例）

路径 `examples/shared_expert_mlp`：一个 Op 分解为 gate/up GEMM + gated activation + down GEMM 的
多个 TileLang 子 kernel；host 侧按「`block_m := min(block_m, align16(m))`、split-K 精确 tile 前置
断言、`block_k` 64/32/16 阶梯 + 零 pad K」夹取，使 GPU 时代默认配置在 decode 段（`T=1/32`）可用。

触发：MoE MLP / 多级 GEMM 分解迁移、wrapper 需按子 kernel 构建期前置条件翻译配置、需要
「L1 操作数 GEMM + fixpipe 量化」性能锚点时。反例价值：Stage 5 的 5 次集成修复（配置前置条件、
两级/一级工厂、重复选择块、`block_k | k`）均源自此处。

---
id: CASE-batch2-mla-varlen-reuse
kind: case
status: verified
origin_task: batch2-20261123 (mla_varlen_bwd / _bwd_kernel)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: none
family: attention
mode: hybrid
dtype: [float16, bfloat16]
provenance: 溯源见 origin_task；§0.8 复用/差异分区、R1–R7 运行期探针与 packed 三件套（融合前缀解码 / head-major 统计量 / dk/dv 双分支）记录在 mla_varlen_bwd/_bwd_kernel/RETROSPECTIVE.md
---

# mla_varlen_bwd packed（同源工厂复用 dense 已验证核心正例）

路径 `examples/mla_varlen_bwd/_bwd_kernel`：与 dense 版共用工厂，只重推三处 packed 差异
（融合式 running-prefix decode 取代 warp-shuffle 前缀扫描、head-major `lse/delta` 保持 256 B 连续段、
逐 request 边界收口）；动态 grid `(total_kv//64 + B) * H` 在混合 kernel 上真机成立（9 / 2 / 8160 /
16640 块），OOB 哨兵 0 次触碰。

触发：同源 dense/packed 双变体迁移、动态 grid + `__mix__` 混合结构、request 级 `dk/dv`（赋值型）
与 `dq`（累加型）语义分家。反例价值：平台 OOB clamp 只认张量 extent，request 边界必须自己收口。

---
id: CASE-batch2-paged-cache-write
kind: case
status: verified
origin_task: batch2-20261123 (paged_cache_write / _paged_cache_write_kernel)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: none
family: attention
mode: simt
dtype: [float16, bfloat16, fp8_e4m3]
provenance: 溯源见 origin_task；两次 repro（fp8 标量 store、NaN 符号位）与「未命中行逐字节不变」集合断言记录在 paged_cache_write/_paged_cache_write_kernel/RETROSPECTIVE.md Stage 3
---

# paged_cache_write（逐元素 scatter 写 + fp8 路径正例/反例）

路径 `examples/paged_cache_write/_paged_cache_write_kernel`：行索引 × 列段折叠进一维
`T.Kernel(nblocks)`、`slot == -1` 用 lane 级谓词跳过、fp8 路径 K/V 拆两个 `T.Parallel` 并加
`per_thread >= 2` 编译期 guard；L0 10/10、L1 2/2、L2 3/3、boundary 10/10 逐字节通过。

触发：分页 KV 写 / 稀疏行列 scatter / fp8 GM 直写路径；需要「原地写算子的精确验证套路」
（`atol=rtol=0` + 原始字节比对 + 未命中行不变）时。反例价值：单循环双 fp8 store 与每线程 <2 元素
都会退化为标量 e4m3 store 并写 0（见 TRAP-950-fp8-scalar-store）。

---
id: CASE-round3-region-optimisation
kind: case
status: verified
origin_task: round3-region-opt 聚合蒸馏（paged_cache_write / chain_speculative_sampling / shared_expert_mlp / mla_dense_bwd / ssd_chunk_coupling / rope，2026-11-26）
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-26
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: none
family: mixed
mode: mixed
dtype: [bfloat16, float16, fp8_e4m3]
provenance: 溯源见 origin_task；逐任务 opt_log / perf_records 在各自 `examples/{op}_perf{3,4}/perf_opt/`，汇总见 docs/950pr-mfu-v3.md
---

# 第三轮「分区域优化」参考集：3 采纳 / 3 无收益 / 1 `[DESIGN_LIMIT]`

同一轮里按 shape 区域（而非单 workload）分派的 7 个 Stage 4 任务，其**取舍结构**本身就是参考：
大 shape 多已贴在 roofline 或实测硬件边界，收益只在达成率最低的区域。

| 任务目录 | 区域 | 结果 | 可复用判据 |
|---|---|---|---|
| `examples/paged_cache_write_perf3`（工作区） | fp8 量化 | **采纳** 19.62→14.78 µs（MBU 40.2→53.3%） | 逐 block 管道分解把「fp8 慢」拆成三个有序问题（见 PL-950-quantised-scatter-staging） |
| `examples/chain_speculative_sampling_perf3`（工作区） | 小 B / 质数 ntile | **采纳** qwen3 −4.9% / b16 −5.4% / b17 −10.4%（26/26 逐位） | 块数 < 核数时用 persistent fold grid，而不是加 `parts` |
| `examples/shared_expert_mlp_perf3`（工作区） | decode（M≤32） | **部分采纳** 40.2→37.3 µs（MBU 80.3%） | 「一波填满 + 宽 K 步长」；prefill 8 候选全在 ±1.5% 因双管平衡 |
| `examples/mla_dense_bwd_perf3`（工作区） | 4k / lite-3k | 无收益（0.15% 内） | `wall/it = a + c·blocks/it` 定位每块固定成本；删算术天花板 4k −15.5% 但被 SIMD 打包缺口堵死 |
| `examples/ssd_chunk_coupling_perf3`（工作区） | 面板数 < 28 核 | 无收益，`[DESIGN_LIMIT]` 归档 | 受限量是波次覆盖能力而非带宽；拆块 −10~−48% |
| `examples/rope_perf3` / `rope_perf4`（工作区） | 中 shape + 16-bit | 两轮无收益 | b2-2k 已到实测 HBM 99.4%；gptj 非 NeoX SIMT 路径、phi 16-bit 指令开销 |

触发：一个算子的 workload 跨大/中/小 shape、需要决定「哪个区域值得投实验预算」时；或需要
「区域差距的量化归因模板」（达成率排序 → `a + c·blocks/it` 回归 → 删算术/解析地板 → 按 `vec` 占比选形态，
流程见 PL-950-region-roofline-triage）。反例价值：同轮 3 个无收益任务各自给出了结构层而非参数层的结论，
可作为「何时停止参数扫描、转 DESIGN_LIMIT 或能力缺口」的先例。

---
id: CASE-round4-simd-epilogue-region
kind: case
status: verified
origin_task: round4-simd-epilogue 聚合蒸馏（mla_dense_bwd_perf4 / mla_varlen_bwd_perf5 / mla_dense_bwd_dqland_perf1 / rope_perf5，2026-11-26）
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-26
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: none
family: mixed
mode: mixed
dtype: [bfloat16, float16]
provenance: 溯源见 origin_task；逐任务 opt_log / perf_records 在各自 `examples/{op}_perf{n}/perf_opt/`，汇总见 docs/950pr-mfu-v4.md
---

# 第四轮「SIMD epilogue + 区域收尾」参考集：4 任务全采纳，收益 4.5%–23%

同一轮的 4 个 Stage 4 任务都围绕「把逐元素段从 SIMT 回落到寄存器 SIMD」展开，**收益差 5 倍**的
原因不在配方而在 baseline 的管道份额——这是本轮最可迁移的结构。

| 任务目录 | 区域 | 结果 | 可复用判据 |
|---|---|---|---|
| `examples/mla_dense_bwd_perf4`（工作区） | cube GEMM 的向量 epilogue | **采纳** 8k 94.08→77.27 ms（−17.9%，MFU 40.32→49.10%）、4k −15.9%、kimi −18.1%；`aiv_vec_ratio` 84.9→31.6%；`dk/dv` 逐位 | 窄化落盘用 `vcvt(part=0)+vsts(PK_B32)`（`vpack` 不是唯一路线）；逐位契约先对齐 fma 拼法（TRAP-950-fma-contract-simt-ref） |
| `examples/mla_varlen_bwd_perf5`（工作区） | packed 变长 A5 kernel 的同名 epilogue | **采纳** mixed 402.65→384.71 ms（−4.5%）、8x4k −1.6%、kimi −1.4%；`aiv_vec_share` 0.83→0.17，新墙 `aic_mte2` 0.90→0.94 | 同一配方的收益上界 ≈ baseline 中该管道位于临界路径的份额（dense `aic_mte2` 0.43 → −18%，varlen 0.89 → −4.5%）；运行期 `if fast:` 内放 `T.SimdVF` 合法 |
| `examples/mla_dense_bwd_dqland_perf1`（工作区） | 纯 4B读+2B写 逐元素 `_dq_land` | **采纳** 9 workload launch −2.2~−3.8%（有效带宽 1.447→1.51 TB/s，纯读地板 1.53）；整算子 −0.014~−0.139% | 先定标聚合地板再改 tiling：head 分组 `hp=16`（GM run 768 B→12 KB）；多 launch 算子的 `T_op` 差分被未改 launch 抖动淹没时按解析计算给整算子影响 |
| `examples/rope_perf5`（工作区） | 非 NeoX / 16-bit 旋转（SIMT 回落） | **采纳** gptj −23.1%、phi −16.9%、prefill-4k bf16 −18.1% / fp16 −15.0%、decode −18.3%；b2-2k 设备码逐字节不变 | 先 dump 生成码 + 单点 ablation 定位（表 gather 单项占 gptj 26%），再换形态（`vselr` 配对旋转）；小 tile 先付 `SimdVF` 调用固定开销 0.3–0.6 µs 的账 |

触发：逐元素 / epilogue 段仍走 SIMT、`aiv_vec_ratio` 高而 `T_op` 不动时；或要把一个已验证的
SIMD 配方移植到同族算子、需要先估收益上界时。反例价值：`mla_dense_bwd_perf3` 曾用一条失败 API
路线（`vpack`）否证整个方向并把 −16% 推迟一轮（见 capability-gaps.md 的 CG-950-simd-narrow-pack-bf16
撤销记录）；`rope_perf5` 的 b2-2k 已贴实测 HBM 边界，设备码逐字节相同、无可移植增益。

---
id: CASE-mla-dense-bwd-perf9-direction-closure
kind: case
status: verified
origin_task: mla_dense_bwd-MLADenseBwdOp-20261207T025656Z (Stage 4 perf9)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-12-07
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: none
family: attention
mode: mixed
dtype: [bfloat16, float16]
provenance: 溯源见 origin_task；逐轮实验在 `examples/mla_dense_bwd_perf9/perf_opt/opt_log.md`（工作区，允许失效），性能行在 perf_records.jsonl，profile 在 profiles/
---

# mla_dense_bwd perf9：两条结构方向各以机制闭合后被否决（反例档案）

对象是 MLA dense 反向的 `_bwd_main`（5 条 GEMM、每迭代 81 920 B 的 q/qT/do/doT 重复装载、L2 放大 43×，
8k T_op 75.9 ms）。本轮试了两个结构方向，都被实测否决，但**都把机制闭到可复算**——这比「试了没赚」
可迁移，也是本档案的主要用途。

| 方向 | 实测 | 判据 / 结论 |
|---|---|---|
| 持久化轴（grid → 28 块轮转取号） | 8k 786.3 tile/核 **+0.92%**；字节 −0.005%、DMA 指令 −0.38%，但 L2 close-hit 97.73→93.07%、MTE2 达成带宽 103.8→94.4 GB/s | 回退与 tile/核 同向（73 轻 / 196 −4.49% / 786 回退）、与 S_kv 无关 ⇒ q/do 复用窗口被轮转 stride 打散（`CONST-950-persistent-l2-window-loss`） |
| Nk 96→128（L0 重排） | 三级容量全溢出（L0A 81 920 / L0B 73 728 / L0C 278 528 B vs 65 536 / 65 536 / 262 144）；唯一可编译重排 **+11.13%**，`cube_share` 0.5583→0.4833、非 cube 忙时 38.6→70.1 µs/块 | 想赚必须保留五条原始 GEMM 形态，而它要求 L0C 再多 32 768 B ⇒ 容量墙（`TRAP-950-l0-region-zero-origin`、queue VP-2026-0193） |

可复用判据：

- **先闭机制再关方向**：否决结构方向时给出「字节/指令不变而某达成率下降」这类可复算归因；只记「A/B 回退
  X%」会让下一轮重开同一方向（perf5→perf6→perf9 三代才把持久化的符号翻转条件测全）。
- **同一轴的结论随几何翻转**：每 tile 固定开销摊薄（4k 32 迭代/tile，−4.49%）与复用窗口损失（8k 64 迭代/tile）
  符号相反，不能跨几何外推。
- **结构重排的代价要逐管道核账**：单位工作量代价（MTE1/MTE2/fixpipe 每块）全下降而总时变差 ⇒ 变差的是重叠；
  本例三处强制复用（st/dP 共累加器 ⇒ fixpipe→MAD 依赖、dV 走 `a_k` ⇒ dK→dV WAR、dQ 拆两段 ⇒ 两次载入）
  把 AIC 流水串行化，吃掉 25% 迭代数本该带来的全部收益。
- **诊断类改动也要留账**：持久化臂只作机制诊断（band 全开、不采纳）时仍同日采集——「不采纳」与「不看机制」是两件事。

流程侧教训（触发两条 Tier 2 提案）：final 记录 append-only + 「每 workload 恰一条 final」使其成为不可逆的
候选锁——先写 final 再试小收益候选，后者结构上不可采纳（VP-2026-0195）；小收益候选的验收成本（216 cell
尾扫 ≈103 min）须与收益上界（+1.3%）量级匹配后再决定是否启动（VP-2026-0196）。
