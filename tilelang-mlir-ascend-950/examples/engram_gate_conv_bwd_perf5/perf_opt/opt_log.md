# opt_log.md — `EngramGateConvBwdOp` Stage-4 scalarisation audit (perf5)

- Task: `examples/engram_gate_conv_bwd_perf5` (scenario=optimize, mode=full, platform `ascend-950pr-9579` / `ascend`, single card).
- Baseline (read-only, = deployed Stage-4 file):
  `examples/TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py`
  sha256 `65c3133c38ec86ba26db72e90d620c2c4cac8c079b04e1a211fde0b11668ec81`.
- Output: `perf_opt/EngramGateConvBwdOp.py` — **byte-identical** to the baseline: the audit found no removable scalarised builtin, so the deployed best is unchanged (zero regression).
- Measurement protocol: task-platform `msopprof` kernel-only **Task Duration(us)**; adjudicated with the production report (`run --op EngramGateConvBwdOp --prof-mode msprof`). Launch decomposition via `perf_opt/diagnose.py` (`msopprof --launch-count=2`, one operator call = two launches).

---

## 1. Performance Test Data

| kernel_id | workload_id | dtype | Task Duration(us) — conductor baseline | prior report (same sha) | this session (production, T_op = launch1+launch2) |
|---|---|---:|---:|---:|---:|
| `…/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py::_engram_gate_conv_bwd_kernel::main` | train-s96 | bf16 | 12.39 | 13.215 (`20261202_011441`) | **13.119** (`20261202_035737`; L1 10.159 + L2 2.960) |
| 同上 | train-s64 | fp16 | – | 8.766 | **8.882** (L1 6.170 + L2 2.712) |
| 同上 | train-s128 | bf16 | – | 7.433 | **7.156** (L1 4.883 + L2 2.273) |

- smoke: `train-s32` (fp16) — precision only. L0-1 PASS.
- skip: none.

---

## 2. Scalarisation audit

### 2.1 Source scan

| candidate form | present? | evidence |
|---|---|---|
| `T.fill` | **no** | `grep T.fill` = 0 |
| `T.clear` | **no** — zeroing is `vsts(vdup(0))` | generated `main_kernel_simd_vf_0/3/4/6` use `simd_inst::vsts_norm(zero, …)` |
| small-extent `T.Parallel` | **no** | `grep T.Parallel` = 0 |
| `T.serial` element-wise scalar arithmetic | **no** | every `T.serial` body is `simd_inst::v*`; the only scalar expressions are loop counters, `i/3` guards and `floormod(i,KS)` slot keying |
| `T.copy` → element-wise substitute | **no** | 8 bulk window descriptors + 3 output 2-D copies + `PART` stores, all `asc_copy_*_align` |
| dynamic-extent `T.copy` → element-wise | **no** | the two dynamic-length copies (`147456 - (block_idx&15)*9216`) remain single `asc_copy_gm2ub_align` descriptors |

So the MoE `T.fill`/`T.clear` finding is already absorbed (the bwd zero fill is vectorised). Remaining scalar is structural.

### 2.2 Launch decomposition (s96, `PipeUtilization` max across blocks)

| launch | Task Duration(us) | vec | **scalar** | mte2 | mte3 | reading |
|---|---:|---:|---:|---:|---:|---|
| L1 fused (48 blocks) | 10.429 | 6.228 | **2.304** | 2.042 | 0.728 | vector dominates; scalar = loop/address + `mem_bar(VST_VLD)` round trips + MTE2 waits |
| L2 ordered reduce (36 blocks) | 2.701 | 0.150 | **0.771** | 0.840 | 0.179 | scalar = the 48-row **ascending-core** summation loop control; vector work tiny |

Generated device code: `perf_opt/profiles/codegen/bwd_s96.cpp`. The L2 row loop (`for row in 0..48: run += vld(part[row])`) *is* the determinism contract (bitwise-stable ascending-core order); unrolling keeps the same 48-deep dependent-add chain and a tree/pairwise reduction would change the summation order (forbidden by “不许改输出顺序/数值口径”). The L1 scalar is the same structural wait/address profile proven on the fwd by the `minbody` ablation (row arithmetic removed, scalar stays ~2.7 µs) — the two kernels share the identical code shape (all `T.simd.*`, vectorised zeroing, `mem_bar` per row).

No hit with cost ≥0.3 µs that is equivalently vectorisable without changing the numerical contract → nothing changed.

---

## 3. Iteration log — candidate vs current best

**Current best** = deployed `65c3133c…` (production Task Duration s96 = 13.119).

| branch | single optimisation point | workload | Task Duration(us) | vs current best | L0 | outcome |
|---|---|---|---:|---:|---|---|
| (analysis) | unroll L2 48-row loop | s96 L2 | not implemented | – | – | **rejected by contract**: unroll preserves order but not the dependent-add latency; no scalar saving |
| (analysis) | tree/pairwise L2 reduce | s96 L2 | – | est. <0.4 µs | – | **rejected by contract**: changes summation order / bitwise determinism |
| (analysis) | fuse L2 into L1 (one launch) | s96 | – | – | – | **blocked**: needs a cross-block barrier; `T.sync_grid` does not lower on `target=ascend` and the only AIC↔AIV flag is not a grid barrier (recorded in `capability-gaps.md`) |
| (fwd-family ablation) | strip row arithmetic (analogue of fwd `minbody`) | s96 | – | – | – | shows scalar is structural wait, not removable arithmetic |

No valid branch improved on current best. Stop reason: **plateau / contract-blocked** for this operator under the audit scope. No `[DESIGN_LIMIT]` (>2× structural speedup not indicated; ceiling not a DESIGN algorithm assumption).

---

## Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py::_engram_gate_conv_bwd_kernel::main | train-s64-float16 | 8.882 | 8.882 | final-unchanged |
| tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py::_engram_gate_conv_bwd_kernel::main | train-s128-bfloat16 | 7.156 | 7.156 | final-unchanged |
| tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py::_engram_gate_conv_bwd_kernel::main | train-s96-bfloat16 | 13.119 | 13.119 | final-unchanged |
## 5. Skill Retrospective

| # | finding | vp_type |
|---|---|---|
| 1 | The backward's L2 reduce scalar (0.77 µs) is bounded by the **bitwise-determinism contract** (ascending-core summation), so the usual scalar-loop levers (unroll/tree) are contract-blocked, not toolchain-blocked. Audits must check the numerical contract before proposing reduce rewrites. | R (process) |
| 2 | Launch1 scalar (2.30 µs) matches the fwd structural profile; the same `minbody` conclusion applies. Two-launch Engram pair should be audited together. | C (case) |
| 3 | Cross-block barrier remains a capability gap for folding L2 into L1 (already in `capability-gaps.md`), re-confirmed here. | D |

Evidence: `perf_opt/profiles/codegen/bwd_s96.cpp`, production reports `20261202_011441` (prior) and `20261202_035737` (this session).
