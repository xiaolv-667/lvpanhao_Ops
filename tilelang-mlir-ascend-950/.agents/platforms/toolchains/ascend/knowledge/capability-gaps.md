# ascend 能力缺口

## CG-950-batch-barrier

工具链锁记录的未认证功能为 ascend.batch_schedule 的跨 block barrier 依赖。需要该依赖的设计在取得独立验证前应选择已有支持路径。

## CG-950-simd-shared-reduce

锁定 TileLang ascend 0.1.15 / CANN 9.2.0 SDK + 9.1.0 DT 仿真器上，高层 SIMD 的二维 shared→shared 归约出现输出差异：FP32 输入 (2,64)、输出 (2,)，第二行 sum 与 CPU 参考不一致。两组输入独立确认；生成代码的统计量写入间隔与 GM 拷出布局不一致。

本次工具链戳：fad39935f627e0ea6f2dca0d681f3682cf53972ef4bb0d74193fc820c1362d3d。来源为 20261119-ascend950-knowledge-extended，型号 ascend-950dt-9582。

完整证据与自包含反例为 [TRAP-950-simd-shared-reduce](numerical-boundaries.md)。已经验证的替代路径为同页 PL-950-simd-reduce 的显式寄存器归约，以及 [SIMT reducer](PL-950-row-primitives.md)。该结论限定于反例中的高层路径，不表示所有 SIMD 归约不支持。本次未修改工具链或主流程。

## CG-950-simd-narrow-pack-bf16

`tilelang.ascend.language.simd` 无法从 Python 侧表达「fp32 向量寄存器 → 连续 bf16 lane」的窄化打包：
`vcvt` 的 `PART_EVEN` 结果落在偶 lane（`[x0,0,x1,0,…]`），后续 `vpack` 按 src dtype 推目标 dtype，
`bfloat16` 不在 `pack_map` 里，编译报 `simd_inst.h:960 no matching function for call to 'asc_pack_to_low'`；
`vsts(dist="PK_B16")` 会把 fp32 的字节原样写出（非窄化）。C++ 模板层已具备同一能力
（`V::vpack<uint16_t>((V::vec_t<uint32_t>&)castReg, LOWER)` 与 `nd2nz_copy.h` 的
`ascend_nd2nz_scatter<float, bfloat16_t>` 融合 cast+scatter），缺口只在 Python 前端的 dtype 推导。

- 层：TileLang ascend Python SIMD 前端（`vpack`/`vcvt` 的 dtype 推导与重载集）。
- 工具链戳：TileLang ascend 0.1.15 + CANN 9.2.1 / Ascend950PR_9579 /
  `7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa`（2026-11-26）。
- 证据：来源任务 mla_dense_bwd-MLADenseBwdOp-20261126T113742Z（Stage 4 round 3）
  `perf_opt/probe_cvt_bf16.py` 的 A/B/C 三变体（全部错位或编译失败），逐变体结果在该任务
  `perf_opt/opt_log.md` §3.2。
- 影响：MLA-dense-bwd 的 epilogue 与 block tail cast 无法向量化；同一任务的删算术上限探针显示
  该路径可再得 ds-v3-4k −15.5% / ds-v2-lite-3k −9.2%，当前工具链版本上不可实现。
- 绕法：SIMT VF 的 8 B 逐元素路径（现行实现）；或把窄化下放到 C++ 模板层（需前端先暴露入口）。
- 边界：不表示所有 SIMD 窄化不支持——`PK_B32` + 32-bit 掩码的 16-bit/e4m3 落盘路径可用
  （CONST-950-vcvt-narrow-store-pack-b32）。工具链变更后需重验。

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
  即来自此，与 CG-950-simd-narrow-pack-bf16 共同阻塞）。外部 issue 发布须用户批准。
