---
name: tilelang-error-fixer
description: TileLang npuir 错误诊断与修复技能。用户提及编译失败、运行错误、pass 异常、结果错误、性能回退、Core Dump、段错误、BishengIR 编译报错、sync 死锁、load/store 维度不一致时必须使用本技能。
---

# TileLang Error Fixer (npuir)

## Mandatory routing rule

Before answering, follow AGENTS.md section "Docs Auto Routing Rules (Mandatory)".

## Scope

- compile errors in npuir path
- runtime failures and invalid results
- pass pipeline divergence
- performance regressions

## Diagnosis workflow

1. Confirm environment and target setting
2. Reproduce with smallest kernel
3. Classify issue type: compile, runtime, pass, precision, performance
4. Capture evidence: logs, IR snapshot, failing stage
5. Propose minimal patch and validate

## Precision failure triage order

For a precision-class failure, run this order before touching partitioning,
tiling or memory-level structure — it is what separates a rounding-path
property from a structural defect (cost in the source task: an entire
investigation pass over the wrong axis):

1. **dtype isolation** — record which dtype fails and which pass bit-exact.
   All dtypes failing points to a structural / synchronization defect
   (tiling, flags, memory level); a single sub-fp32 dtype failing points to
   the statistics of the rounding path.
2. **Independence check** — if the violation rate is invariant across shape /
   `block_size` / core count, the defect is a pure rounding-path property and
   tiling, core split and synchronization are excluded from the search.
3. **golden opmath domain probe** — a few lines of script establish the actual
   compute domain of the golden (e.g. a torch CPU op is commonly fp32 opmath +
   a single round-back for fp16); only then choose kernel-native domain vs
   fp32 transit (`pattern-library` PL-1.17).

Practice evidence (merged 2026-12-01 with user exemption, evidence 1/2,
`tier: 1-exempt (user-approved 2026-12-01)`; originally queued as
VP-2026-0006, target this section's skill): lerp_tensor Stage 3 —
fp16 ≈0.125 % violations, bf16 bit-exact, fp32 all pass, violation rate
independent of shape, while the initial suspicion was the partitioning /
core-split path. Source: task
`lerp_tensor-_make_lerp_tensor_kernel-20260907T010433Z`; toolchain
tilelang-mlir-dev dev root build (2026-09-07) / Ascend910B2C / CANN 8.5.0.

## Staged intermediate-dump localization

For a precision failure whose root cause is a specific instruction rather than
tiling or synchronization, dump the statistic-chain intermediates (S1 / mean /
d / S2 / var / rstd) to GM through `out_idx` multi-output and compare each
level against the fp64 exact value -- one run localizes the error to a single
instruction segment (ada_layer_norm evidence: mean/d exact to 1.1e-7 while
rstd off by 1.57e-3, so the error is exclusive to `vrsqrt`).

Fingerprint criterion (predict the root-cause class before probing): the
violation-rate-vs-tolerance dtype distribution -- bf16 all pass / fp16 ~6% /
fp32 ~87% implies a constant relative error of ~1e-3, i.e. an approximate
instruction (not data-dependent, not a synchronization bug). This complements
the element-wise fp64 comparison used by the triage order above: classify by
distribution first, then drill into the element level to find the deviating
side.

Practice evidence (merged 2026-12-07 with user exemption, evidence 1/2,
`tier: 1-exempt (user-approved 2026-12-07)`; originally queued as
VP-2026-0052, re-targeted from the non-existent
`references/precision-patterns.md` to this skill -- same precedent as
VP-2026-0006): task
`ada_layer_norm-_ada_layer_norm_kernel-20260910T132324Z`; toolchain
tilelang 0.1.2+a83118285a / Ascend910B2C / CANN 8.5.0 / torch 2.9.0+cpu
(2026-09-10).

## NPUIR-specific checks

- verify default vector API style uses v-prefix ops
- verify alias callsites are semantically equivalent
- verify load_nd2nz and store_fixpipe size/layout consistency
- verify sync_block_set and sync_block_wait pairing

## Official docs to consult

- docs/Tilelang算子调试指南.md
- docs/开发指南.md
- docs/developer/EnvironmentVariables.md
- docs/Tilelang.language/内存操作/T.load_nd2nz.md
- docs/Tilelang.language/内存操作/T.store_fixpipe.md

## Output template

## TileLang JIT Issue Report

### Summary
- Symptom:
- Repro script:
- Impact:

### Root Cause
- Layer: frontend or pass or codegen or runtime
- Fault pattern:

### Fix
- Minimal change:
- Why this fixes it:

### Verification
- Repro after fix:
- Numerical check:
- Regression risk:
