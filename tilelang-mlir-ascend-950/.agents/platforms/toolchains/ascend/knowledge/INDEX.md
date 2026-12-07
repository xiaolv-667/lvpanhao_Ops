# Ascend 950 知识索引

条目规范见 [.agents/skills/_shared/standards/knowledge-entry-schema.md](../../../../skills/_shared/standards/knowledge-entry-schema.md)。

适用于 Ascend950DT_9582 与 ascend 工具链。阶段技能按此索引读取已有条目，并核对来源及任务工具链版本。

- [PL-950-vector-execution：950 向量执行和尾块](PL-950-vector-execution.md)

- [PL-950-row-primitives：单行转换、归约与广播](PL-950-row-primitives.md)
- [PL-950-cube-tile：显式 L0 操作数的单 tile GEMM](PL-950-cube-tile.md)
- [ALG-950-formulas：CPU 数学参考，非 950 kernel 认证](ALG-950-formulas.md)
- [接口与资源规则](../references/programming.md)
- [迁移与诊断](../references/migration-diagnostics.md)
- [核验来源与范围](../references/evidence.md)

- [算法候选](algorithm-candidates.md)
- [瓶颈模式](bottlenecks.md)
- [能力缺口](capability-gaps.md)
- [PL-950-normalization：带权重的 LayerNorm 与 RMSNorm](operator-patterns.md)
- [PL-950-attention：单头 dense attention 的 SIMT 正确性参考](operator-patterns.md)
- [PL-950-gemm-tiles：GEMM 输入布局、K 分块与尾块](gemm-tiles.md)
- [PL-950-gemm-l1-fill：L1 填充带宽判据（block_k burst + tile 顶 L0C 上限）](gemm-tiles.md)
- [PL-950-prefill-dual-bound：L0C 把 prefill 的 AI 钉在 128 FLOP/B = 双管平衡点](gemm-tiles.md)
- [PL-950-decode-one-wave：decode band 的 N 分块「填满一波、不越核数」准则](gemm-tiles.md)
- [CONST-950-gemm-mte2-burst：MTE2/L2/HBM/Cube 实测常数](constants.md)
- [CONST-950-gemm-per-tile-floor：每个输出 tile 固定开销 ≈3.3 µs（与 K 无关、不可摊薄）](constants.md)
- [CONST-950-simdvf-call-floor：`SimdVF` 调用固定开销 ≈0.3–0.6 µs（小 tile 时比算术贵）](constants.md)
- [CONST-950-rope-table-gather-share：RoPE 表 gather 按列 chunk 重复，gptj 单项占 26%](constants.md)
- [CONST-950-cube-queryloop-stages3-knee：Cube 查询块循环的 `num_stages` 拐点 = 3](constants.md)
- [CONST-950-packed-unitprice-vs-request-length：packed 变长注意力每迭代单价按 request 长度分层](constants.md)
- [CONST-950-grid-tail-wave：28 核尾波代价（+6%）](constants.md)
- [CONST-950-zeroslike-write-bw：`torch.zeros`(ZerosLike) 写-only 带宽 1.67–1.89 TB/s（≥400 MB），2.61 TB/s（<1.2×L2）](constants.md)
- [TRAP-950-dualcopy-no-cast：L0C fp32 累加器不能经 UB 暂存再窄化（cc→ub 无转换、DMA 不转类型）](traps-950pr-store-copy.md)
- [TRAP-950-cross-cta-first-write-owns：「首个写回块写非原子」在跨 CTA 归约上不成立（并发写者 1–86，plain store 晚到 4.6–85.6 µs；且破坏 store-atomic 契约）](traps-950pr-store-copy.md)
- [CONST-950-simt-lane-vec-8b：SIMT VF per-lane 上限 8 B，`vectorized`/`coalesced_width` 注解均不改宽度](patterns-950pr-verified-forms.md)
- [PL-950-region-roofline-triage：分区域调优的判据与顺序（达成率排序 → 每块成本回归 → 删算术天花板 → 按 vec 选形态）](../../../../skills/tilelang-op-optimize/references/iteration-diagnosis.md)
- [PL-950-silu-sfu-epilogue：混合 epilogue 的超越函数选 SFU](execution-patterns.md)
- [PL-950-mixed-epilogue：Cube GEMM 与 Vector ReLU 的混合 kernel](execution-patterns.md)
- [PL-950-manual-sync：关闭自动调度后的单 tile Cube 管线同步](execution-patterns.md)
- [PL-950-atomic-splitk：两个 Cube 核的 split-K 原子累加](execution-patterns.md)
- [PL-950-persistent-grid-round-robin：独立输出面板轴的 persistent 28 块 + 轮转取号（仅 panels > 核数）](execution-patterns.md)
- [PL-950-persistent-gemm-tile-loop：dense GEMM 的 tile 循环持久化到 28 块 + 轮转取号（每 tile 固定开销摊薄 45–100%）](execution-patterns.md)
- [PL-950-conversion-layout：SIMT 转换特殊值与带广播的转置](numerical-boundaries.md)
- [PL-950-simd-reduce：显式 SIMD 寄存器行归约](numerical-boundaries.md)
- [PL-950-softmax-boundaries：FP32 softmax 的有限极值与非有限输入](numerical-boundaries.md)
- [TRAP-950-simd-shared-reduce：高层 SIMD 二维 shared→shared 归约的输出差异](numerical-boundaries.md)

## batch2 实测集群（2026-11-23，11 算子 harness 迁移）

- [GM↔UB 存储与搬运陷阱](traps-950pr-store-copy.md)：**TRAP-950-rowload-dma-chain（逐行 GM→UB copy 链按描述符数计费，
  27 条单行 6.0 µs vs 6 条整窗 3.2 µs；行级预取反向 +16.5%）** / TRAP-950-fp8-scalar-store（标量 e4m3 写 0）/
  TRAP-950-rowstore-mte3-drain（落盘侧对偶） /
  CONST-950-vcvt-narrow-store-pack-b32（窄化落盘 PK_B32）/ TRAP-950-shared-shift-copy（UB→UB 移位丢项）/
  TRAP-950-l0c2ub-single-aiv（整 tile 只落一个 AIV）/ TRAP-950-l0c-region-store-stride（源截断行距）/
  TRAP-950-partial-gm2ub-load（32 B 上取整覆盖）/ TRAP-950-simd-strip-pitch（2D 行距 32 B → 507035）/
  TRAP-950-simd-ub-store-load（VST→VLD 需 mem_bar）/ TRAP-950-rowstore-mte3-drain（散写逐行
  `T.copy` 每行排空 MTE3 → 16-bit 走逐 lane 落盘，实测 80.4→48.2 µs；目的行互不相同时
  可改手动同步，fp8 37.6→20.0 µs，见 repro/PL-950-scatter-manual-sync.py）
- [kernel 结构与执行陷阱](traps-950pr-execution.md)：TRAP-950-simt-thread-cap（threads ≤ 2048）/
  TRAP-950-grid-over-65535（grid 上限）/ TRAP-950-aiv-sid-vector-frame（`T.Vector as sid` 值错）/
  TRAP-950-prim-func-helper-body（body 不可抽 helper）/ TRAP-950-scatter-eid-upper-bound（自动守卫按 extent）/
  TRAP-950-core-slice-overread（chunk 双夹紧）
- [转换/舍入语义](numerics-950pr-conversion.md)：CONST-950-vcvt-rs-disable-ieee（sat 无效且 IEEE）/
  CONST-950-vcvt-sat-false-overflow-inf（128/128 位等价）/ CONST-950-fp8-nan-sign（NaN 符号位规范化）/
  CONST-950-silu-mul-a1-one-ulp（5 算符等价 0 ulp）
- [已实测可用形态](patterns-950pr-verified-forms.md)：**PL-950-simd-rope-pair-rotate（`vselr` 相邻对/移位 half 的 RoPE 寄存器旋转，每 head 7 条指令；gptj −23%、phi-2 −17%）** / **PL-950-window-bulk-copy（整窗 2-D copy 取代逐行装载，-19.9%）** /
  CONST-950-kernel-launch-floor-48blk（48 块 1-D grid 的 launch 地板 ≈2.7 µs）/ CONST-950-aiv-sid-capture /
  CONST-950-ub-value-as-gm-row-index / PL-950-simt-scalar-broadcast / PL-950-dynamic-pipeline-2versions /
  CONST-950-mmad-ktail-nonaligned / CONST-950-clear-pad-all-versions / CONST-950-tail-no-multibuffer /
  CONST-950-dma-vs-lane-gm / CONST-950-simt-lane-vec-8b / CONST-950-simd-vs-simt-elementwise
- [engram_decode 实测集群（2026-11-24，EngramDecodeFwdOp Stage 4）](constants.md)：
  **CONST-950-launch-floor-grid-sweep（grid 4/8/16 地板 2.69/2.96/2.89 µs → 两次 launch 地板 5.4–5.9 µs；
  mix(AIC+AIV) 提升代价 ≈0.49 µs）**；对应形态条目
  [PL-950-serial-copy-chain-hoist](patterns-950pr-verified-forms.md)（按 batch 串行化的 GM↔UB 搬运链
  → 每 batch 行一个块的整行窗口 copy，`engram_decode` project launch −50% / T_op −32.5%；
  反向边界：`batch ≤ n_tiles` 与按列切分均无收益）
- [moe_permute_align Stage 4 实测集群（2026-11-25，MoEPermuteAlignFwdOp Stage 4）](constants.md)：
  **CONST-950-atomic-tier-cost（GM 原子 ≈1465 cyc/路由 vs UB 原子 ≈5 cyc；散写仅 +14 cyc；
  直方图 UB 原子 3.79 µs vs 比较累加 29.08 µs）**；形态
  [PL-950-deterministic-slot-alloc](execution-patterns.md)（计数散射槽位改为「上游直方图 +
  每核排他偏移 + UB 游标」，586.0 → 7.2 µs/launch，T_op 650.7 → 29.6 µs）；陷阱
  [TRAP-950-ub-atomic-vf-scope](traps-950pr-execution.md)（per-lane UB 原子必须用 header 形式的
  `T.SimtVF`；两处编译失败消息 + 「msprof 无 CSV」的误判形态）
- [案例索引](cases.md)：CASE-batch2-moe-permute-align / CASE-batch2-engram-gate-conv /
  CASE-batch2-shared-expert-mlp / CASE-batch2-mla-varlen-reuse / CASE-batch2-paged-cache-write

## 第三轮「分区域优化」实测集群（2026-11-26，6 算子 / 7 任务）

- [量化 scatter 形态](patterns-950pr-verified-forms.md)：**PL-950-quantised-scatter-staging（两池 load 提前 −18.8%、
  转换 lane 1024→2048、slot 单描述符 −16.5%、整波 tile 族；19.4→14.7 µs）**；
  配套陷阱 [TRAP-950-fp8-clamp-semantics](numerics-950pr-conversion.md)（`__ASC_SATFINITE` 把 ±inf 与有限溢出
  都落 NaN、`min/max` 把 NaN 变 ±448；只有 torch 语义 `T.clamp` 逐字节正确，代价 2.56 µs）
- [decode/prefill GEMM 分界](gemm-tiles.md)：PL-950-decode-one-wave（一波填满、不越核数）/
  PL-950-prefill-dual-bound（L0C 把 AI 钉在 128 FLOP/B）；常数
  [CONST-950-gemm-per-tile-floor](constants.md)（每输出 tile 固定开销 ≈3.3 µs，与 K 无关）
- [能力缺口](capability-gaps.md)：CG-950-simd-narrow-pack-bf16（**已撤销 2026-11-26**：稠密窄化用
  `vcvt(part=0)` + `vsts(dist="PK_B32")` + 32 位掩码即可，MLADense epilogue 向量化实测 −15.9%/−18.0%）/
  CG-950-simt-vf-width-fixed（SIMT VF 宽度在 codegen 固定 8 B，注解无效）
- [数值边界](numerical-boundaries.md)：TRAP-950-fma-contract-simt-ref（标量参照的 `(a*s)-b` 被 fma 收缩，
  逐位改写须用 `vaxpy` 复现；`vexp`≡`expf` 同参数逐位）
- [案例索引](cases.md)：CASE-round3-region-optimisation（3 采纳 / 3 无收益 / 1 `[DESIGN_LIMIT]` 区域参考集）

## 第四轮「SIMD epilogue + 区域收尾」实测集群（2026-11-26，4 任务）

- [已实测可用形态](patterns-950pr-verified-forms.md)：**PL-950-simd-rope-pair-rotate（`vselr` 相邻对/移位 half
  的 RoPE 寄存器旋转；gptj −23.1%、phi −16.9%、prefill-4k bf16 −18.1%）**；常数
  [CONST-950-simdvf-call-floor](constants.md)（`SimdVF` 调用固定开销 0.3–0.6 µs，小 tile 时比算术贵）/
  [CONST-950-rope-table-gather-share](constants.md)（cos/sin gather 按列 chunk 重复，gptj 单项 26%）
- [数值边界](numerical-boundaries.md)：**TRAP-950-fma-contract-simt-ref 已泛化**——任何「标量参照 vs
  SIMD/寄存器重写」的逐位契约都会在 `a*b±c` 处被 fma 收缩，非融合拼法差 1 ulp（dense perf4 / varlen perf5 双复现）
- [能力缺口](capability-gaps.md)：CG-950-simd-narrow-pack-bf16 撤销的通用教训——**一条 API 路线失败 ≠ 能力不可表达**
  （`vpack` 缺 bf16 重载，而同语义的 `vcvt(part=0)+vsts(PK_B32)` 早已在 `_dq_land` 实现并逐位通过）
- [案例索引](cases.md)：CASE-round4-simd-epilogue-region（4 任务全采纳，收益 4.5%–23%——差在 baseline 管道份额）

## 第五轮「整行 chunk + 流式地板」实测集群（2026-11-27，RoPE round 6）

- [已实测可用形态](patterns-950pr-verified-forms.md)：**PL-950-rope-whole-row-chunk（列 chunk = 整行 ⇒ tile 连续 +
  表 gather 减份；b2-2k 119.5→114.6 µs、MBU 87.8%→91.5%，prefill/gptj/decode 各 −5%）**
- [常数](constants.md)：**CONST-950-rope-stream-floor**（RoPE 三形态读一写一流式地板 1.492/1.485/1.368 TB/s
  ⇒ MBU 上限 93.3/92.8/85.5%——先算上限再定目标）/ **CONST-950-rope-table-gather-share-r6**
  （表 gather 字节 ∝ 列 chunk 数；fp32 b2-2k 7.2%、gptj 16.7%；`_TAB_VEC` 加宽是负向 +10%）
- 通用教训：run 长度 ≥4 KB 后纯拷贝已饱和，**RoPE 的整行收益来自「少 gather 几遍表」**；
  动态 tokens 下块步长必须按最小 tokens 用例定（否则 decode 掉到 4 块、+30%）

## 2026-11-27 · RoPE round-7 追加（中区二次提速 / 小 shape 一波 / 分块不变量）

- [已实测可用形态](patterns-950pr-verified-forms.md)：**PL-950-pipeline-nsub-equals-stages**（`T.Pipelined` 的每块子块数
  必须等于 `num_stages`；prefill 512→342 块 −6.7%、gptj 1024→684 块 −9.3%，偏离即回退）/
  **PL-950-rope-register-lane-pattern**（按 lane 的 cos/sin 形态在寄存器里用 `vselr`+符号向量拼，phi −19.5%、gptj −11.2%）
- [陷阱](traps-950pr-execution.md)：**TRAP-950-row-step-ne-bt-times-nsub**（复合分块 `step` 必须回写 `bt·nsub`，
  否则块行范围重叠⇒同一行被旋转两次；这是 round-5「phi bt=step L0 失败」的真因，1 行修法 + 自包含 repro）
- [常数](constants.md)：**CONST-950-rope-r7-tiling-and-mbu**（各形态生效 tiling / 块数 / T_op / MBU@1.6 / 块内 vec-mte2-mte3 占空）
- 负向实证：`vmul/vsub → fma` 在 16-bit RoPE 上是 **no-op**（CCE `-ffp-contract=on` 已收缩，生成码相同），
  见 `TRAP-950-fma-contract-simt-ref` 的机制说明。
- [已实测可用形态](patterns-950pr-verified-forms.md)：**PL-950-runtime-variant-dispatch**（「编译期常量 × 运行期符号」
  冲突时双编译 + 调用期按 host 事实分派：RoPE decode-b64 6.54 → 5.80 µs 且 prefill 保持 91.4%，阈值实测 384 tokens）

## 2026-12-01 · MLA bwd `dk` NaN 轮 + profiler/pass 能力缺口

- [能力缺口](capability-gaps.md)：**CG-950-msopprof-dbi-sigsegv**（DBI 插桩在 packed 反向 case 上 `exit -11`
  ⇒ 只能交 events 口径，sub-1% 判定失效）/ **CG-950-plan-update-pass-absent**（0.1.15 wheel 的 `PassConfigKey`
  无该成员、`ascend/pipeline.py` 无该 pass，dev root 有且默认开启 ⇒ 仓内 5 处「已关闭 planner」前提按运行解释器重判）/
  **CG-950-ub-alloc-shift-tail-residue**（无关改动使 UB 分配计划平移，末 key block 读到 `0x7fffffff` 残留）
- [陷阱](traps-950pr-execution.md)：**TRAP-950-passconfig-key-absent**（两套 tilelang 的 pass 集合不同：wheel 上取该
  key 硬 AttributeError、dev root 上默认开启——「写了 `…: False`」不等于「planner 已关」）
- [陷阱](traps-950pr-store-copy.md)：**TRAP-950-partial-gm2ub-load** 第二证（1D 部分长度拷贝的尾 lane 不写 0、
  `T.fill`+copy 也无效；`0 × 未定义 = NaN` 只污染沿补齐轴收缩的 `dk`，消费侧 `if_then_else` 修法）

## 2026-12-07 · MLA dense bwd perf9（持久化 L2 窗口 / Nk=128 L0 墙 / PipeTimeline 缺口）

- [常数](execution-patterns.md)：**CONST-950-persistent-l2-window-loss**（786.3 tile/核 时 28 块轮转持久化使
  L2 close-hit 97.73%→93.07%、far-hit 0→1.11%，MTE2 达成带宽 103.8→94.4 GB/s，而字节 −0.005%、指令 −0.38%；
  机制 = 同余类取号 × `n_it` 随 n0 变化 ⇒ 核间相位漂移打散 q/do 复用窗口；判据 = 字节不变而
  `aic_mte2_active_bw` 掉 >5% 即不开持久化）
- [陷阱](traps-950pr-execution.md)：**TRAP-950-l0-region-zero-origin**（L0 buffer 单 layout、`T.gemm` 的 L0
  region 与 L0C→UB `dual_copy` 均须零原点、Z3 per-scope 与 CANN `dyn_ubuf` 两道内存门——`_BN` 96→128 的重排
  代价只在撞上后才可见）
- [能力缺口](capability-gaps.md)：**CG-950-pipetimeline-no-csv**（`--aic-metrics=PipeTimeline` 只落
  `dump/DeviceProf*.bin` 不落 CSV；时间结构改由逐块 `PipeUtilization` 行回归反解）
- [案例索引](cases.md)：CASE-mla-dense-bwd-perf9-direction-closure（两条结构方向各以机制闭合后否决：持久化轴
  perf6 三档 + 本轮 8k 机制；Nk=128 的 L0 三级全溢出 + 唯一可编译形态 +11.13%；可复用判据 = 先闭机制再关方向）
