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
