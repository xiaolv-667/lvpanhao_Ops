# ascend 能力缺口

## CG-950-batch-barrier

工具链锁记录的未认证功能为 ascend.batch_schedule 的跨 block barrier 依赖。需要该依赖的设计在取得独立验证前应选择已有支持路径。

## CG-950-simd-shared-reduce

锁定 TileLang ascend 0.1.15 / CANN 9.2.0 SDK + 9.1.0 DT 仿真器上，高层 SIMD 的二维 shared→shared 归约出现输出差异：FP32 输入 (2,64)、输出 (2,)，第二行 sum 与 CPU 参考不一致。两组输入独立确认；生成代码的统计量写入间隔与 GM 拷出布局不一致。

本次工具链戳：fad39935f627e0ea6f2dca0d681f3682cf53972ef4bb0d74193fc820c1362d3d。来源为 20261119-ascend950-knowledge-extended，型号 ascend-950dt-9582。

完整证据与自包含反例为 [TRAP-950-simd-shared-reduce](numerical-boundaries.md)。已经验证的替代路径为同页 PL-950-simd-reduce 的显式寄存器归约，以及 [SIMT reducer](PL-950-row-primitives.md)。该结论限定于反例中的高层路径，不表示所有 SIMD 归约不支持。本次未修改工具链或主流程。

## CG-950-simd-narrow-pack-bf16 —— 已撤销（2026-11-26，task perf4 实测证伪）

**结论（更正后）：这不是能力缺口。** `tilelang.ascend.language.simd` **可以**从 Python 侧表达
「fp32 向量寄存器 → 连续 bf16/fp16 lane」的稠密窄化落盘，路线是
`T.simd.vsts(dst, T.simd.vcvt(v, dtype, part=0, sat=False, mask=pset(16,"PAT_ALL")),
mask=pset(32,"PAT_ALL"), dist="PK_B32", extent=lanes/2)`——`PK_B32` 的 dist 语义本身就是
「把每个 32 位字的低半拼成稠密 16 位」，掩码必须是 **32 位 lane**（16 位掩码只写一半槽，可编译、可静默错）。
逐位等于 C 侧的 `__float22bfloat162_rn` / `(half)x`：3072/3072（合成）与 786 432/786 432（`dsT`，真实分布）；
sentinel 预填充检查确认 **无未写槽**（dense）。fp16 与 bf16 同一路径，只有 `vcvt<half>` / `vcvt<bfloat16_t>` 之差。

- 历史（撤销前的主张，保留 provenance）：来源任务 mla_dense_bwd-MLADenseBwdOp-20261126T113742Z（Stage 4 round 3）
  曾据 `vpack` 路线失败（`simd_inst.h:960 no matching function for call to 'asc_pack_to_low'`，bf16 不在
  `pack_map`）判定「Python SIMD 面不可表达」，并把 MLA-dense-bwd epilogue 的 4k −15.5% 上限记为不可达。
- 证伪：任务 mla_dense_bwd-MLADenseBwdOp-20261126T170838Z（Stage 4 round 4）
  `perf_opt/probe_simd_epilogue.py`（窄化可表达性 + sentinel + 逐位）与 `probe_stage_isolation.py`
  （786 432 元素逐段隔离）。据此把 epilogue fast 臂改为 SIMD，实测 ds-v3-4k **−15.9%**、
  ds-v2-lite-3k **−9.7%**、ds-v3-b2-8k **−18.0%**，`dk/dv` 五个 case 逐位相同、L0 33/33。
- 复现：`repro/CONST-950-vcvt-narrow-store-pack-b32.py`（本域内已有，稠密性断言）；
  同源任务的 session-local 探针 `examples/mla_dense_bwd_perf4/perf_opt/probe_simd_epilogue.py`（溯源用，不保证存活）。
- 工具链戳：TileLang ascend 0.1.15 + CANN 9.2.1 / Ascend950PR_9579 /
  `7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa`。
- 边界：`vpack`（`asc_pack_to_low`）确实没有 bf16 重载——**这条是事实**，但它不是唯一路线；
  `dist="PK_B16"` 仍会把 fp32 字节原样写出（非窄化）。`PK_B32` + 32 位掩码的形态已在 950PR 实测；
  工具链变更后需重验。
- 教训：负面能力结论必须写成「已枚举路线 X/Y/Z 都失败 + 每条的失败点」，并先在**同仓已采纳实现**里
  检索等价用法，再下结论。

## CG-950-simt-vf-width-fixed

SIMT VF（`T.SimtVF` / `T.Parallel`）的 per-lane 向量宽度在 codegen 中是 8 B 常量：`T.vectorized(4)`
仍降为两次 `float2`；`T.Parallel(..., coalesced_width=T.int32(8))` 注解编译通过、结果逐位不变，
但生成的 `simt_vf_0` 与不加注解的版本逐行相同。逐元素遍无法按 shape 区域把宽度调到 16/32 B。

- 层：TileLang ascend codegen（SIMT VF 的向量化宽度）。
- 工具链戳：同 CG-950-simd-narrow-pack-bf16（0.1.15 / CANN 9.2.1 / 950PR）。
- 证据（两个独立任务，故记为 recurring）：rope-RoPEFwdOp-20261124T171256Z（`T.vectorized(4)` 形态，
  已合入 CONST-950-simt-lane-vec-8b）；mla_dense_bwd-MLADenseBwdOp-20261126T113742Z
  （`coalesced_width` 注解形态，该任务 `perf_opt/opt_log.md` §3.1 c1，生成码逐行相同）。
- 绕法：更宽的搬运走 `T.copy` 描述符或 `T.SimdVF`（256 B 寄存器向量）。
- 边界：不覆盖 SIMD 路径的 256 B 寄存器宽度，也不覆盖 `T.copy` 描述符路径。
- proposal（recurring，待用户批准后向工具链侧提出）：在 `T.SimtVF` / `T.Parallel` 上提供
  生效的 per-lane 向量宽度（≥16 B）或至少让 `coalesced_width` 参与 codegen；若宽度不可配置，
  则在文档与 `kb_lint` 侧显式声明「SIMT VF 恒 8 B/lane」，避免设计阶段把它当可调参数。
  预期收益：逐元素 epilogue 类区域的指令数按宽度线性下降（MLA-dense 4k 区域上限 −15.5% 的一部分
  即来自此）。外部 issue 发布须用户批准。

## CG-950-l0-transpose-slice-epoch

两条与 **L1→L0 转置拷贝 / 多缓冲展开** 有关的事实，实测于 950PR，来源任务
mla_dense_bwd-_bwd_kernel-20261129T170207Z（Stage 1 设计探针）。

**(a) 可用（正面结论，不是缺口）**：`T.copy(l1_src, l0b_region, transpose=True)` 可以写进 **L0B 的切片目的区**
（如 `b_hi[0:dim_qk, 0:_BM]`，`b_hi` 为 `(192,96)`），编译通过且 `dk/dv` 与物化转置副本**逐位一致**。
这与 varlen 探针的 `asc_copy_l12l0b_transpose` 结论一致，**推翻**「转置只能在 GM→L1 做」的旧前提。

**(b) 缺口（V≥3 的 3/4 半体静态展开不可编译，几何相关，未 bisect）**：

- `B=1/S=4096/H=128`：`prepare_multi_buffer.cc:1143 MaterializeCounterProtocol` —
  `Check failed: (active_guard.same_as(guard.value())) is false: Shared counter storages must use one canonical epoch guard`；
- `B=4/S=3072/H=16` 与 `B=1/S=384/H=1`：
  `Ascend transposed L1->L0 copy writes T.FloorDiv(96,16)xT.FloorDiv(64,16) fractals, but destination region a_t only covers 6x4.
  Pad the L0 allocation and copy destination region to cover the physical write; use the effective K only in T.gemm.`；
- 可编过：`S=96/128/288/480`、`B=2/S=512/H=4`（因果+非因果）、`B=2/S=8192/H=128`、`B=1/S=8192/H=64`。

**范围**：本条只说明「3 半体 + 切片转置 L0B 的组合」在这些几何上被编译器 pass 拒绝，**不影响已采纳设计**
（部署体 V=2，全部几何均编过）。缺口的修复建议：`prepare_multi_buffer` 的 epoch guard 归一化，
以及转置 L0 拷贝的 extent 证明考虑目的区切片。**未做最小反例缩减**（任务内无此预算），复现用
`examples/mla_dense_bwd/_bwd_kernel/history_version/design_probe_norep_p3.py`（sha256 `ba314ef3…`）。
工具链戳：TileLang ascend 0.1.15 + CANN 9.2.1 / Ascend950PR_9579。

## GAP-950-dualcopy-l0c-cast —— L0C→UB 不能做 dtype 窄化（2026-11-30）

来源任务 `shared_expert_mlp-SharedExpertMLPFwdOp-20261130T060342Z`（Stage 4 round 4）。想要
「L0C fp32 累加器先暂存到 UB、让 GM 写回与下一个 tile 的 K 循环重叠」，两条路都被拒：

1. 直接以**目标 dtype** 暂存：`dual_copy: src dtype (float32) != dst dtype (bfloat16). Type conversion
   during cc->ub dual-destination copy is NOT supported on dav-950. Use a separate copy or cast inside
   a VF block instead.`
2. 以 **fp32** 暂存（`dual_copy` 接受），再让写回窄化：`[TileLang Semantic Check] T.copy() from dtype
   'float32' to dtype 'bfloat16' outside a VF block is not allowed. DMA copies cannot perform type
   casting — perform the cast inside a VF block (T.SimdVF() or T.SimtVF()) instead.`

存活的窄化形态只有两种：直接 `T.copy(L0C fp32, GM bf16)`（fixpipe，本文档所有生产 GEMM 用的就是它），
或 UB→UB 在 `T.SimdVF()` 内 `vcvt` 后再 `dual_copy` 出（gate/up 的门控 epilogue 付的就是这笔向量开销）。
fp32 暂存本身也装不下 256×256（256 KiB > UB 248 KiB）。

- 边界：**不**否定同 dtype 的 `dual_copy`（fp32 L0C→fp32 UB，各门控 epilogue 都在用），**不**否定直接
  L0C→GM 落盘（repro 里 `direct` / `vfcast` 两形态都构建成功并逐位正确）。
- repro：[repro/TRAP-950-dualcopy-no-cast.py](repro/TRAP-950-dualcopy-no-cast.py)（两侧断言 + 两种可用形态，已跑）。
- 工具链戳：`7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa`；硬件 `ascend-950pr-9579`。

## CG-950-msopprof-dbi-sigsegv —— DBI 插桩在大 packed 反向 case 上 SIGSEGV（2026-12-01）

- **层**：msopprof（CANN profiler 的 DBI 二进制插桩阶段）。不是 TileLang、不是 kernel。
- **形态一（SIGSEGV）**：只要插桩落到 `_bwd_main_kernel` / `_dq_land_main_kernel` 即崩。日志在
  `[INFO] Start profiling … kernel: _dq_land_main_kernel` 之后给出 `BinaryInstrumentation.cpp: dump probe symbols failed`
  / `generate link ordering file failed` / `New function context get failed, dbi mode 7`，随后 `exit -11`。
  单 case `-k 8x4k-bfloat16` **3/3** 复现；`TILEOPS_MSPROF_LAUNCH_COUNT=4`（正好一整次调用的 4 个 launch）同样崩。
- **形态二（残采，看起来"成功"）**：`TILEOPS_MSPROF_LAUNCH_COUNT=2` 时 `captured_op_count=2`
  （只有 `ZerosLike`、`_delta_main_kernel`）、`t_op_us` 3 365 µs（应 ≈132 000）⇒ `--launch-count` 是**全局**
  launch 计数，调小只会少采，不会绕开插桩。
- **形态三（超时）**：`ds-v3-mixed` 约 19 s 写完 6.7 GB dump 后卡死，被框架硬编码
  `subprocess.run(..., timeout=600)`（`tileops/benchmark/msprof.py:569`）杀掉；2/2 次全量 attempt 均 600 s。
- **对照（排除工具/算子/环境）**：同机 dense `kimi-k2-8k` msprof 成功；同算子 `-m smoke`（小 packed case）
  msprof 成功（5.2 / 4.86 ms）；环境 152 G 磁盘可用、inode 1%、NPU 空闲。
- **判别实验（证明与内核改动无关）**：不改文件，`importlib` 载入修复前内核
  `history_version/_bwd_kernel_pre_dkfix.py`（`53967036…`）替换 wrapper 全局工厂，跑同一条 msprof 路径
  ⇒ **同样 `exit -11`**（34 s，回退 events `latency_us` 140 934.9）；修复后 `1053425b` 同样 `exit -11`。
- **影响**：该算子只能交 events 口径（host 事件、含 launch 开销）。同一批 case 相对 msprof kernel-only 高 ~2–7%
  （8x4k 141 520 vs 132 053 / mixed 393 809 vs 384 707 / kimi 143 090 vs 137 447 µs）；events 的 run-to-run 噪声
  实测 ±1–1.5%（同 case 同内核两次差 1.1%，反序对照 +0.58% 反向）⇒ **sub-1% 的回归判定在该算子上失效**，
  +1.0…+3.0% 的「delta」全在噪声内。
- **绕法与验收口径**：性能基线沿用 2026-11-26 的 msprof 报告；「修复无回退」只用 msprof 有效子集
  （8x4k bf16 +0.18% / fp16 −0.15%）作证据；events 报告仅作「4 case 都有数、无非有限」的完整性证明；
  pre/post A/B 至少两次且正反序各一次。
- **工具链戳**：TileLang ascend 0.1.15 + CANN 9.2.1 / Ascend950PR_9579（dav-3510）/ driver 25.7.rc1.10，2026-12-01。
- **occurrences = 1（未达 recurring）**：`8x4k`/`kimi`/`mixed` 是同一任务内的 workload，dense 与 varlen 同属
  一个算子族、同一工具链实例——按「同一任务反复命中只计 1」记为单次，但影响面覆盖所有「大 packed case +
  多 launch」的长序列反向算子。
- **proposal（单次登记，影响面大，建议内部再复现一次后对外提，须用户批准）**：目标层 msopprof（DBI 插桩）。
  诉求一句话：**DBI 插桩在 >100 ms / 多 launch 的大 kernel 上不崩，或 `msopprof op` 提供关闭 DBI 的采样开关**。
  证据：上面三形态 + 判别实验（两版内核同崩）；影响：MLA-varlen-bwd 的 sub-1% 回归门禁失效、
  `ds-v3-mixed` 整 case FAILED；建议上游动作 ① 修 `BinaryInstrumentation` 在超大 kernel 上的 symbol dump /
  function-context 分配；② 暴露 DBI 开关（当前 `msopprof op --help` 无该旋钮）并把 600 s 超时变成可配置；
  ③ 让「插桩失败」与「kernel 失败」在报告层可区分（当前一个判 FAILED、一个回退 events 仍记 valid）。
  外部 issue 发布须用户批准。

## CG-950-plan-update-pass-absent —— 0.1.15 wheel 没有 `PlanAndUpdateBufferAllocationLocation` 及其 pass key（2026-12-01，纠正性事实）

- **层**：TileLang 前端（`PassConfigKey` 枚举）+ npuir pipeline（pass 是否在链上）。平台 lock 记录的
  **0.1.15 wheel**（`/workspace/venv-ascend950/lib/python3.12/site-packages/tilelang`）与仓库 dev root 源码树
  （`tilelang/`）**不是同一套 pass 集合**。
- **静态核验（本次逐项枚举/grep，非推演）**：0.1.15 wheel 的 `PassConfigKey` 共 **59** 个成员，
  `TL_ENABLE_PLAN_AND_UPDATE_BUFFER_ALLOCATION` **不存在**（含 `PLAN` 的只有 `TL_ENABLE_REDUCER_PLAN_VERBOSE`
  与 `TL_ENABLE_VECTORIZE_PLANNER_VERBOSE`），`NPUIR_ENABLE_AUTO_MULTI_BUFFER` 同样不在该 wheel 中；
  wheel 的 `tilelang/ascend/pipeline.py` **没有** `PlanAndUpdateBufferAllocationLocation`（只有 `LowerOpaqueBlock` 等）。
  对照 dev root：`tilelang/transform/pass_config.py:45` 定义该 key，`tilelang/engine/phase.py:151` 在
  `pass_ctx.config.get("tl.enable_plan_and_update_buffer_allocation", True)` 下调用该 pass —— **默认开启**。
- **运行期硬证据**：0.1.15 解释器下取该 key 直接
  `AttributeError: type object 'PassConfigKey' has no attribute 'TL_ENABLE_PLAN_AND_UPDATE_BUFFER_ALLOCATION'`；
  溯源 `examples/TileOPs/reports/tileops/2026112{3,4,9}_*_SSDChunkCouplingFwdOp/` 的 `run.json`+`report.md`
  逐次记录（工作区归档，允许失效；同一 case 4 例全失败）。所以这个 pass_config 在 wheel 上**不是「关掉了
  planner」，而是「写不出来」**；在 dev root 上它则是**默认开着**的开关。
- **受影响的仓库内写点（5 处 .py = 2 个 kernel × 双镜像 + 1 个 example，均为 `…: False`）**：
  `examples/TileOPs/tileops/kernels/mamba/ssd_chunk_scan/ssd_chunk_scan_kernel/_ssd_chunk_scan_fwd_kernel.py:194`、
  同目录 `perf_opt/_ssd_chunk_scan_fwd_kernel.py:213`、
  `examples/TileOPs/tileops/kernels/attention/multi_head_attention/multi_head_attention_kernel/_gqa_prefill_fwd_kernel.py:236`、
  同目录 `perf_opt/_gqa_prefill_fwd_kernel.py:354`、
  `examples/deepseek_v4/example_sparse_attn_kernel_highperf.py:16`。
- **为什么这条要上报**：上述 kernel 的 DESIGN/opt_log 里「planner / auto-multi-buffer 已关闭，所以显式
  workspace 安全」（PL-1.16 / Expert 硬边界族）的表述，其**运行前提只在 dev root 成立**。任何以「该 pass 已关」
  为前提的性能或正确性结论，须先声明跑的是哪套 tilelang（`tilelang.__file__`）、该 key 是否存在。
- **附带负向结果（同轮实测）**：`TL_DISABLE_SHARED_MEMORY_REUSE=True` 对 MLA `dk` NaN **无影响**
  （输出与默认设置逐位相同）⇒ 该 NaN 不是 shared-memory 复用别名冲突，不要沿这个方向排查。
- **边界**：本条不否定该 pass 在 dev root 上的存在与效果，也不否定 `NPUIR_ENABLE_AUTO_MULTI_BUFFER` 在 Expert
  形态的用途；只陈述「哪套实现里有它、wheel 上没有」以及由此产生的证据链缺口。
- **工具链戳**：TileLang ascend 0.1.15 wheel（59 成员）vs dev root 源码树，CANN 9.2.1 / Ascend950PR_9579，2026-12-01。
- **occurrences = 1**（同一轮核验 + 同一算子族的报告记录），但**影响 3 个算子已发表结论的适用域**，按高优先级处理。
- **proposal（recurring 判据不足但影响面大，须用户先确认口径再定是否对外）**：目标层 TileLang 发布/文档。
  诉求一句话：**`PassConfigKey` 成员表跨实现一致（或在文档/发布说明里冻结 0.1.15 的成员表），并给 npuir pass
  清单一份版本化说明**。证据：wheel 59 成员且无该 key；`ascend/pipeline.py` 无该 pass；SSDChunkCoupling 报告
  的 AttributeError。影响：kernel 侧「关闭 planner」写法在 wheel 上不可用、在 dev root 上默认开启，同一份 kernel
  在两条链路上语义不同。建议上游动作 ① 文档明确「0.1.15 无此 key」；② 或补齐开关并保持向后兼容；
  ③ 发布说明列出 pass 集差异。外部 issue 发布须用户批准。

## CG-950-ub-alloc-shift-tail-residue —— UB 分配计划随无关改动平移，末 key block 读到 `0x7fffffff` 残留（planner 层，未定位到具体 pass）

- **缺什么能力**：无法固定或查询 UB 分配计划。UB buffer 的落位（byte offset 与复用重叠）会因**源码中无关的
  指令形态变化**（本例：epilogue 改成 SIMD 块尾 cast）整体平移，源码侧没有固定手段；平移后某个 buffer 的初值来自
  残留，算子不可控。
- **实测（dense，`S_kv ∈ 993…1056` 尾几何）**：坏值**不是算术 NaN**而是**单一 bit pattern 的残留字**——9 216 个
  cell 只有 1 种取值，bf16 `0x7fff` = fp32 `0x7fffffff`；相邻正常 tile 数值正常 ⇒ 末 key block 的 dK 暂存拿到
  未初始化 fp32。与输入无关（seed 1/2/3 坏 cell 数相同）、同进程两次逐位相同、跨进程/跨几何位置不同。
- **生成码逐条否证**：extent 常量越界（否证——块尾是行内常量 48 行，写回才带运行期行数）、`vcvt/vsts` 语义/越界
  （否证——`dv` 同形指令逐位正确）、事件 id/同步缺失（否证——85 notify / 85 wait 与 intra-core event id 逐条一致）、
  UB 容量溢出（否证——≈155 KB < 248 KB）。**唯一真实码级差异 = UB 分配计划平移 +24,576 B**：`out_v`
  79 872 → 104 448、`st_u1/dp_u1` 移到 79 872..104 448、`lse_u/dlt_u` 129 536 → 154 112。
- **源码守卫无效**：把最后一个 key tile 整块回落到原 SIMT cast 后，生成码确实是 `if (block_idx==10) simt`，
  但结果**仍**是同一坏区、`dk` crc 与未守卫版**完全相同** ⇒ 垃圾在 cast **之前**已在 `tail_u`/`dk_c` 里，
  块尾 cast 只是如实窄化。「仅严格内部块走 SIMD」的更严守卫在 `S=1008` 仍 9 216 非有限 cell（gate 不过）。
- **判据补充**：末块即使是**整块**也不安全（`S_kv=1056=11*96` 失败、`2016=21*96` 干净）⇒ 不是「是否整除」。
- **当前唯一绕法**：整体回滚到 SIMD 块尾之前（`51dc0e81…`；回滚后同几何 0 非有限、两进程 crc 相同），
  并把尾几何扫描（`S=992/1000/1008/1016/1024/1032/1056…`）作为采纳门禁。
- **同类条目合并**：与 legacy 登记簿 `.agents/evolution/capability-gaps.md` 的 **CG-2026-0008**（BishengIR per-AIV
  UB 分配差、无逐 buffer 分配清单查询）属同一能力类——「UB 分配计划不可见、不可固定」；那条是 910B2C 上的
  **差值**形态（×1.10–1.12），本条是 950PR 上的**平移**形态。两者合并到本条 proposal。尾 lane 未定义这一旁证机制
  见 [TRAP-950-partial-gm2ub-load](traps-950pr-store-copy.md)。
- **工具链戳**：TileLang ascend 0.1.15 + CANN 9.2.1 / Ascend950PR_9579，
  `7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa`，2026-11-30。
- **occurrences**：本条形态 **1**（dense 单任务、多几何）；能力类按 legacy CG-2026-0008 的 2 任务判据已 recurring
  ⇒ 合并后按 **recurring** 处理。
- **proposal（recurring 类，须用户批准后对外）**：目标层 BishengIR（UB 分配计划可见性与可固定性）。诉求一句话：
  **提供逐 buffer 的 UB 分配清单（名/偏移/尺寸/复用关系）与冻结分配计划的开关，使无关改动不再静默平移落位**。
  证据：本条 +24 576 B 平移与 `0x7fffffff` 残留（三版生成码对照）+ legacy CG-2026-0008 的差值与「预算表 ≠
  可编译证明」。影响：一个已采纳的 −15% 级 SIMD epilogue 优化因此整轮回滚，且无源码级绕法。建议上游动作
  ① `--dump-ub-allocation` 逐 buffer 清单；② 冻结分配计划选项（供 A/B 与回归用）；③ debug 模式把 UB 预填
  sentinel，使残留可检测。issue 草稿（`[npuir]` 前缀，须用户批准后建）：`[npuir] UB 分配计划随无关改动平移、
  末块残留学 0x7fffffff；无逐 buffer 清单、无固定分配选项`。

## CG-950-simd-16bit-vselr-and-vreg-footprint —— 16-bit SIMD 寄存器「模型 128 元素 / 搬运 64 元素」，且 16-bit `vselr` 索引语义未建立

- **缺什么能力**：无法在 16-bit dtype 上做**跨 lane 重排**（`vselr`）或按 128 元素（256 B）搬移，因而无法实现
  「一个 16-bit 寄存器覆盖两个头/一次转两次乘法」或「去掉 fp32↔16-bit 两次 `vcvt`」这类减指令方案。
- **实测（rope / phi-2 几何：head_size=80, rotary_dim=32, bf16）**：
  - `T.simd.vld(buf_bf16[..], dist="NORM_B16")` 的 DSL 类型是 `bfloat16x128`（按 256 B 建模），但
    **实际 footprint 是 64 元素 / 128 B**（用它覆盖 128 列时第 64..127 列不被写回，实测 cols 64..127 保持原值）；
    `T.reinterpret("uint16x64", x)` 因此被拒：`Reinterpret requires size match uint16x64 vs bfloat16x128`。
  - `vselr` 无 bf16 256 B 重载（`asc_gather` 无 `__bf16 ext_vector_type(128)` 匹配）；改用
    `reinterpret<uint16x128>` + u16 元素索引（e±half）时**编译通过**，但输出等价于「没有重排」
    （结果 = `x*cos ± x*sin`，误差随 sin(k) 衰减）；换成 `reinterpret<uint32x64>` + pair-lane 索引（j±half/2，
    即 f32 路径已验证的形式）后**逐位相同** ⇒ 16-bit 下索引到底按什么单位解释无法确定，不能作为优化手段。
- **影响**：phi-2 路径的 vec 管道占 `aiv_vec_time` 88%（每头 7 条指令，约 2.1 cycles/指令），
  半 rotate 的诊断证明减指令可直接换成 wall（−0.33 µs）；两条减指令路径都被上述边界挡住。
- **另证**：`vcvt(part=0/1)` 不能拆 16-bit 整寄存器的高低半（round-5 已否证，与本条一致）。
- **工具链戳**：TileLang ascend 0.1.15 + CANN 9.2.1 / Ascend950PR_9579，
  `7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa`，2026-12-01。
- **occurrences**：1（rope round 9）；repro：`examples/rope_perf9/perf_opt/experiments/mkpair.py`、`mkb16.py`
  （生成器 + 诊断脚本 `probe_pair.py`）。
- **proposal（判据不足，先记录）**：目标层 TileLang ascend SIMD 模板 + CANN `reg_gather.h`。诉求一句话：
  **16-bit 向量的寄存器宽度与 `vld/vsts` footprint 对齐并写入文档，`vselr` 的 16-bit 索引单位（元素/32-bit lane/字节）
  明确化（或提供 element-granular 变体）**。影响：任何「16-bit 双 lane 复用 / 免转换」的减指令优化在当前组合不可实现。

## CG-950-tileop-fill-scalar —— `T.fill` 在 ascend 目标无 lowering，退化为逐元素标量循环（常数 ~4 µs）

- **缺什么能力**：`T.fill(buf, value)` → `tl.tileop.fill` 在 ascend 链路里**没有**处理：`src/transform/lower_tile_op.cc`
  无 fill 分支、`src/target/codegen_npuir*.cc` 无 `tl.tileop.fill` case，安装的 `tilelang.ascend.language`
  也没有对应的 `npuir_fill`。因此它落到逐元素标量路径，代价 **按 buffer 元素数计、与 block 数/shape 无关**。
- **实测（moe_permute_align / MoE 路由对齐，950PR）**：`FILL_TILE = 2048` int32 的 `T.fill` 在每个 block 恒定产生
  **3.95–4.18 µs `aiv_scalar_time`**，在 12 个 manifest workload 上不变（block 数 2…56、`E_pad` 128/256/384、
  `numel` 8…32768、`P` 8135…57023）——该 launch 的耗时 6.2–9.6 µs 里它占 38–72%。
- **绕法**：用同一 launch 已在用的 SIMT lane 形式填充，元素数为线程数整数倍时无需 lane 守卫：
  `with T.SimtVF(threads=_THREADS): for k in T.serial(TILE // _THREADS): for j in T.Parallel(_THREADS): buf[k*_THREADS+j] = value`。
  实测该 launch 的 scalar 降到 0.35–0.56 µs、launch 时长 6.2→2.1 / 9.6→4.3 µs；算子 T_op 改善 16.4–45.6%（12/12 workload）。
  UB→MTE3 的可见性无需额外 barrier（以「`sorted_token_ids[total:]` 全等于 sentinel」全长度断言验证）。
- **工具链戳**：TileLang ascend 0.1.15 + CANN 9.2.1 / Ascend950PR_9579，
  `7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa`，2026-12-02。
- **occurrences**：1（moe_permute_align-MoEPermuteAlignFwdOp-20261202T010125Z，Stage 4 round 1）。
- **repro**：repro-missing（待补最小自包含脚本：2048 元素 `T.fill` 单 launch 的 `aiv_scalar_time` 与 SIMT 版对照）。
  溯源（工作区，不保证存活）：`examples/moe_permute_align_perf4/perf_opt/MoEPermuteAlignFwdOp_round1_m1.py` 的 diff、同目录 `moe_pipe.py` 逐 launch 表。
- **边界**：只覆盖 `T.fill`。`T.clear` 走同一 tileop，按同一路径推断（**未单独实测**）。`T.copy` 描述符路径与 `T.SimdVF` 不受影响。
- **proposal（判据充分，recurring 前置）**：目标层 TileLang ascend lowering。诉求一句话：
  **为 `tl.tileop.fill` 提供 ascend 向量化 lowering（或在文档/`kb_lint` 中把 `T.fill` 标为标量路径）**，
  避免每个用 `T.fill` 预填 buffer 的算子静默付 4 µs 级的常数代价。

**追加证据（2026-12-02，engram_gate_conv_bwd Stage 4 launch-merge round）**：本轮把「跨 block barrier 不可用」从
文档条款落实为三条实测：
1. `T.sync_grid()` 在 `target="ascend"` **不 lower**——`COMPILE_FAIL / InternalError: Unresolved call ir.Op(... name="tl.sync_grid" ...)`；
   它只存在于 CUDA cooperative-launch 路径（`tilelang/contrib/cutedsl/grid_sync.py`）。
2. `T.block_barrier` / `T.rs` / `sync_block_set` / `sync_block_wait` **在运行时包里不存在**：它们只在**源码树**
   `tilelang/language/customize_npuir.py` 中；实际运行的 `site-packages/tilelang/ascend/language/` 属性检查全为 False。
   即源码树领先于安装包，从源码树读到的可行性不构成对运行工具链的证据。
3. 唯一暴露的跨核 flag `T.ascend_sync_inter_arrive/wait`（= `AscendC::CrossCoreSetFlag<0>/WaitFlag<0>`，AIC↔AIV 配对）
   **不是 grid barrier**：8 block 各写 sentinel 后全体读全体的探针，两次运行分别 `non_conforming_runs = 19/20`
   与 `16/20`（输出为部分可见，如 `[7,8,8,8,8,8,8,8]`、`[2,3,7,5,8,8,8,8]`）。它约每 20 次有 1–4 次**静默正确**，
   因此不能靠「跑通几次」判定可用。
- 工具链戳同上；实例（溯源，工作区，不保证存活）：`examples/engram_gate_conv_bwd_perf4/perf_opt/probe_barrier.py`（三个 probe 的选择器）
  与同目录 `logs/probe/probe_{sync_grid,cross_core}.log`。
- 边界：不覆盖 CANN 侧 `AscendC::SyncAll<>`（`asc/include/basic_api/kernel_operator_block_sync_intf.h` 存在、且
  `__NPU_ARCH__ == 3510` 有重载），它**不由 TileLang 暴露**；本条只断言当前 TileLang ascend 链路没有可用的 grid barrier。

## CG-950-tvm-simplifier-itersumexpr —— 某些 build-time 常量组合让 TVM CanonicalSimplifier 崩在 `arith.IterSumExpr`（2026-12-04，Stage 4 M2 探针发现）

- 层：TileLang 0.1.15 的 `tvm::arith::CanonicalSimplifier`（编译期，`tilelang.compile` 阶段）。
- 现象：同一份 `@T.prim_func` 只改一个 build-time 常量（placement 核数 `g_place`）就编译失败：
  `tvm.error.InternalError: Check failed: (can_dispatch(n)) is false: NodeFunctor calls un-registered
  function on type arith.IterSumExpr`，栈在 `arith::RewriteSimplifier::Impl::VisitExpr_(FloorDivNode*)`
  ← `VisitExpr_(EQNode*)`。相邻取值可正常编译，因此不是 UB/launch-bound 之类的资源上限。
- 证据（本任务）：`MoEPermuteAlignFwdOp` 的 align+place 融合 kernel（`numel=32768, E=384, B=64`）在
  `g_place ∈ {6, 10, 14, 18, 21}` 编译失败，而 `{8, 12, 16, 20, 28, 56}` 全部编译并跑通
  （`examples/moe_permute_align_probe_m2/opt_log.md` §5 的 `g_place` 扫描表；被改动的常量只有
  `tpc=ceil(numel/g_place)`、`epc=ceil(E/g_place)`、`blkpc=ceil(nb/g_place)` 三个）。
- 证据（2026-12-04 落地复核，同一融合 kernel，逐值全扫 `g_place=2..21`）：
  `(numel=4096, E=384)` 与 `(numel=32768, E=1100)` 两个 shape 给出一致结论 ——
  **只有 `g_place ∈ {2,3}` 或 `g_place % 4 == 0` 能编译**，`{5,6,7,9,10,11,13,14,15,17,18,19,21}` 全部崩在
  `arith.IterSumExpr`。触发条件是 `g_place % 4 != 0` 时的「merge 主链 + 尾部链」形态（`g_place<=3` 时主链为空、
  只剩尾链，可编译）。落地用 `g_place = min(plan,16)` 再向下取整到 4 的倍数（`<=3` 保持原值）绕开。
  （证据：`examples/moe_permute_align_probe_m2/logs/landing/` 落地章节的扫描表。）
- 绕法（已用）：把 `g_place` 固定在能编译的取值（本任务取 16），失败取值写进扫描表并跳过；
  不要用「让常量整除」之类猜测性修补去逼近崩溃点。
- 边界：未定位到触发集合的数学条件（只到「`g_place % 4`」这一层经验规律），也未验证其它算子/shape 是否同源；
  工具链变更后需重验。另有一条相邻但不同的上限：`T.SimtVF(threads=blk)` 在 `blk=2752` 时
  `bisheng` 报 `Ascend device compilation failed`，`blk=2048` 可编译（B=1、32768 路由时触发）。
- 备注：这是编译器崩溃而非能力缺失，尚未在第二个任务独立复现（不计 recurring）。

## CG-950-pipetimeline-no-csv —— `--aic-metrics=PipeTimeline` 只落二进制 dump，不落可解析 CSV（2026-12-07，mla_dense_bwd Stage 4 perf9 发现）

- 层：CANN 9.2.1 `msopprof`（profiler 适配器）+ TileLang ascend 采集链路（不是 TileLang 编译器）。
- 现象：`msopprof --aic-metrics=PipeTimeline --kernel-name=_bwd_main_kernel ...` 正常返回 rc=0，
  但输出目录里只有 `dump/{DeviceProf1..6.bin, duration.bin, aicore_binary.o, pc_start_addr.txt}` 与
  `OpBasicInfo.csv`，**没有 `PipeTimeline*.csv`**（同一命令若加 `PipeUtilization,L2Cache,Memory`
  则每个指标都落 CSV）。故「按指令级时间线看 burst/gap」这条诊断路径在本工具链上**无法用 CSV 复现**。
- 证据（本任务）：8k 主 pass，base 侧 dump 50.8 MB、28 块持久化侧 0.1 MB；溯源（工作区，允许失效）目录 `examples/mla_dense_bwd_perf9/perf_opt/profiles/diag/p0b_{base,persist}8k_tl/`（`find -name '*.csv'` 只有 OpBasicInfo.csv）；命令与 stdout 在同目录 `logs/diag/p0b_*_tl.log`。
- 绕法（已用）：时间结构改由**逐块 `PipeUtilization` 行**反解（每 block 一行，8k 为 22 016 行 /
  持久化 28 行），做 `pipe_time = a + b·n_it` 回归或用全局字节/指令/命中类占比做差分；本任务据此
  把 8k 的 MTE2 回退定性为 L2 复用窗口丢失（见 execution-patterns.md 的
  `CONST-950-persistent-l2-window-loss`）。
- 边界：未尝试用 `msprof` 的 `--export` 把 bin 转 CSV（本轮预算外）；未验证其它 `--replay-mode`
  或 `TimelineDetail` 是否会落 CSV。工具链变更后需重验。
