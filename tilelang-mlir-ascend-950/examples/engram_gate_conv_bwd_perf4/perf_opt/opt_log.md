# EngramGateConvBwdOp — Stage 4: launch-merge round

Task dir: `examples/engram_gate_conv_bwd_perf4`
Deployed artifact under test (`inspect.getsourcefile` + sha256, resolved in the task
venv): `examples/TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py`
sha256 `65c3133c38ec86ba26db72e90d620c2c4cac8c079b04e1a211fde0b11668ec81`
(this is the file the frozen wrapper's `perf_opt` import block actually loads; the copy
delivered at `perf_opt/EngramGateConvBwdOp.py` is byte-identical, sha verified).

## 0. Round scope and verdict

Scope of this round: **consume the fixed cost of the operator's launches**. The operator
issues two launches per call; the question was whether they can be collapsed into one.

**Verdict: the two launches cannot be merged, and merging would not reach the round's
target anyway. Zero change delivered.**

Two independent reasons, each measured or source-verified (§2):

1. The second launch's input (`PART[6, grid, dw]`) must be complete across *all* blocks of
   the first launch. Collapsing them requires a grid-wide barrier with GM visibility. The
   selected toolchain has none: `T.sync_grid()` does not lower on `target="ascend"`, the
   installed `tilelang.ascend.language` has no `block_barrier`/`rs`/`sync_block_*`, and the
   only exposed cross-core flag (`CrossCoreSetFlag<0>`) was measured **not** to be
   grid-wide (19 of 20 runs non-conforming).
2. Even with a perfect barrier the reduction *work* still executes inside the merged
   kernel. Measured per-block time of launch #2 is 1.715 µs against a 2.760 µs launch, so
   the merge can only recover the ~1.0 µs dispatch ramp: `9.986 + 1.715 = 11.70 µs`, which
   is **above the s96 target of 11.0 µs**. The target is therefore not reachable by launch
   merging even in the best case.

T_op is unchanged (§4): no candidate branch was admitted.

## 1. Performance Test Data

### 1.1 Measurement protocol

Platform metric only (`measurement` in the platform config: `scope = kernel`,
`unit = us`, `raw_evidence_field = msprof_raw_path`): msprof kernel-only
`Task Duration(us)`, summed over the two launches of **one** operator call
(`t_op = sum of every kernel launch of one operator call`).
No NPU-event timing and no end-to-end timing is used anywhere in this log.

Two instruments, both on that metric:

- **Verdict instrument (task requirement): the production report**
  `tileops-report run --op EngramGateConvBwdOp --prof-mode msprof`, run 3× (each run is
  one capture per workload). The report keeps both launches as separate
  `.../<op>/0` and `.../<op>/1` msprof artifact sub-directories, which is what makes the
  per-launch split in §1.3 possible without any extra instrumentation.
- **Cross-check / record instrument:** `perf_opt/experiments/bench_one.py`
  (msopprof, `--launch-count=2 --warm-up=0`, one operator call per capture, median of 3
  independent capture processes). Used for the `perf_records.jsonl` rows because it keeps
  the raw `samples_us` and the per-launch list.

Run directories of the three production-report runs:
`reports/tileops/20261202_010504_707088_EngramGateConvBwdOp`,
`reports/tileops/20261202_011138_302840_EngramGateConvBwdOp`,
`reports/tileops/20261202_011441_728448_EngramGateConvBwdOp` (cwd `examples/TileOPs`).

Workload classification (from `bench_engram.py`: `marks = pytest.mark.smoke if idx == 0
else pytest.mark.full`): `train-s32` = **smoke** (precision only, never measured),
`train-s64` / `train-s128` / `train-s96` = **tune**. Full inventory in
`perf_opt/workload_inventory.json`.

### 1.2 Baseline, three production-report runs

| workload | T_op run1 | T_op run2 | T_op run3 | **median T_op** | launch #1 | launch #2 | launch #2 share |
|---|---:|---:|---:|---:|---:|---:|---:|
| train-s64  | 8.298 | 8.327 | 8.766 | **8.327** | 5.940 | 2.413 | 29.0% |
| train-s128 | 6.884 | 7.585 | 7.433 | **7.433** | 5.113 | 2.304 | 31.0% |
| train-s96  | 12.746 | 13.466 | 13.215 | **13.215** | 10.280 | 2.907 | 22.0% |

Per-launch columns are the median of that launch's three `Task Duration(us)` readings.
The operator is small enough that single-capture noise is 3–5% (s128 spans 6.884–7.585),
which is why every number here is a 3-run median.

Cross-check arm (`bench_one.py`, 3 capture processes, median):

| workload | median T_op | samples | launches (us) |
|---|---:|---|---|
| train-s64  | 9.074 | 9.074 / 8.638 / 9.200 | 6.634 + 2.440 |
| train-s128 | 7.550 | 7.221 / 7.550 / 7.790 | 4.967 + 2.254 |
| train-s96  | 12.884 | 13.213 / 12.820 / 12.884 | 10.375 + 2.838 |

The two instruments agree within 1–2% on s96/s128; s64 differs by 8.9% (9.074 vs 8.327),
which is the same order as the run-to-run spread of that shape, so the s64 arm is treated
as a ±9% band rather than a precise number.

### 1.3 What launch #2 actually costs (fixed vs work)

From the retained msprof artifacts of run 1
(`artifacts/msprof/main_kernel_c8xflbgz/.../main_kernel/{0,1}/`), median over that
launch's blocks:

| | launch #1 (fused, Block Dim 48) | launch #2 (reduce, Block Dim 36) |
|---|---:|---:|
| launch `Task Duration(us)` | 9.986 | 2.760 |
| `aiv_time(us)` per block | 8.546 (block 1: 9.061) | **1.715** |
| `aiv_vec_time(us)` | 6.148 | 0.150 |
| `aiv_scalar_time(us)` | 1.930 | **0.822** (48% of block) |
| `aiv_mte2_time(us)` | 1.266 | 0.556 @ 41.4 GB/s |
| `aiv_mte3_time(us)` | 0.568 | 0.185 |
| implied dispatch ramp (duration − block) | ~0.93 | **~1.05** |

So launch #2 decomposes as **~1.0–1.2 µs launch/dispatch ramp + ~1.7 µs of real block
work**, the latter being the strided read of `PART[g, :, off:off+width]` (48 rows × 512 B
per block) followed by an ascending-core sum that is 48% scalar. Percent of s96 T_op:
launch #2 total 22.0%, of which the *removable* (ramp) part is ~8%.

### 1.4 Which launches are dependent

```
launch #1  fused  : grid = M·nch blocks (<= 56); writes DH, DK, DV (dtype) and
                    PART[2+KS, grid, dw] (fp32) -- one partial row per block
                     |
                     |  ALL grid blocks must have published their PART row
                     v
launch #2  reduce  : grid = (2+KS)·tiles blocks (36 at s96); reads the whole PART,
                     sums over cores in ascending core id, writes
                     DWH, DWV, DCW (fp32)
```

The dependency is a **producer-consumer over the full grid**, not a per-block pairing: the
reduce of one output column needs all 48 core partials of that column. There is no
block-local reformulation, because `PART` is a reduction over tokens and launch #1 is
token-partitioned.

## 2. Merge feasibility, candidate by candidate

### 2.a Fold the reduction into the fused kernel's tail (grid-internal collaboration)

Blocked by the toolchain, with four independent pieces of evidence:

1. `T.sync_grid()` — the generic grid barrier — **does not lower on the ascend target**.
   Probe `perf_opt/probe_barrier.py --probe sync_grid`:
   `COMPILE_FAIL / InternalError: Unresolved call ir.Op(..., name="tl.sync_grid", ...)`.
   `sync_grid` exists in `tilelang/language/builtin.py` only for the CUDA cooperative-launch
   path (`tilelang/contrib/cutedsl/grid_sync.py`).
2. `T.block_barrier(id)` / `T.rs(...)` / `T.sync_block_set` / `T.sync_block_wait` **are not
   present in the runtime package**. Runtime is
   `/workspace/venv-ascend950/lib/python3.12/site-packages/tilelang` (tilelang 0.1.15, libs
   from `build/`); attribute check:
   `{'rs': False, 'block_barrier': False, 'subblock_barrier': False, 'sync_block_set': False,
   'sync_block_wait': False, 'Scope': False, 'SimdVF': True, 'SimtVF': True,
   'sync_grid': True}`. Those names exist only in the *repo source tree*
   `tilelang/language/customize_npuir.py`, which is not what runs. (Recorded as a capability
   gap: repo source is ahead of the installed package.)
3. The only exposed cross-core flag is **not grid-wide**. `T.ascend_sync_inter_arrive/wait`
   lowers to `AscendC::CrossCoreSetFlag<0>/CrossCoreWaitFlag<0>` — the AIC↔AIV pairing of one
   AI core. Probe `--probe cross_core --grid 8 --run`: 8 blocks each publish a sentinel, then
   all read all 8 slots. Run 1: `OUT = [7.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0]`,
   `GRID_WIDE_VISIBLE = False`, `non_conforming_runs = 19 / 20`. Repeat run (saved as
   `perf_opt/logs/probe/probe_cross_core.log`):
   `OUT = [2.0, 3.0, 7.0, 5.0, 8.0, 8.0, 8.0, 8.0]`, `non_conforming_runs = 16 / 20`.
   It is a pairing flag, not a barrier — and it is *silently* wrong roughly one run in twenty.
   Raw output for the `sync_grid` probe is in `perf_opt/logs/probe/probe_sync_grid.log`.
4. Platform ruleset `.agents/platforms/toolchains/ascend/workflow.md` already states the
   cross-block barrier dependency is not certified by this toolchain.

Even if a barrier existed, the arithmetic in §1.3 shows the merged kernel would be
`10.280 + ~1.7 ≈ 12.0 µs` at s96 (best case `9.986 + 1.715 = 11.70 µs` on run 1), above the
11.0 µs target, because the reduction work itself does not disappear.

### 2.b Cross-block combine with fp32 atomics

Rejected on the operator contract, not on availability. `tilelang.ascend.language` does
expose `atomic_add` / `atomic_addx2` / `atomic_addx4` / `atomic_load` / `atomic_store`
(API-surface enumeration; not compiled in this round — explicitly an unverified
assumption). But the kernel's own L0 asserts **run-to-run bitwise reproducibility**
(`_engram_gate_conv_bwd_kernel.py` lines 1126–1136: `if not torch.equal(got[idx], again[idx])`
→ "not bitwise reproducible across runs"), and the module documents the ordered reduction as
the determinism contract ("No atomics, no zero launch", "deterministic"). An atomic
accumulation changes the summation order per run, so it fails the operator's own L0 and the
"do not change semantics" rule of this round.

### 2.c Remove the cross-block reduction by re-partitioning the weight gradients by column

Considered and rejected on the mathematics, not on the toolchain. `dconv_w` and `drms_w_v`
are column-local, but `drms_w_h` is not: it needs the per-token gate gradient
`ddot` (`ph[j] = Σ_t ddot·kn·hf·rh + ddot·hn·kf·rk`), and `ddot` is the gradient of
`dot = Σ_d h_norm·k_norm`, a **full-row reduction produced inside launch #1** by a
token-partitioned block. A column-tile block never sees the whole row, so it cannot form
`ddot`; partitioning the other way (by token) reintroduces exactly the cross-block sum this
candidate was meant to remove. There is no token/column partition in which all three weight
gradients are block-local.

**Conclusion: candidates 2.a–2.c are all infeasible; the two-launch structure is forced.**

## 3. Candidate vs current best

No candidate branch was run to a performance measurement, because §2 rules out every merge
mechanism before any code could be built; building a merged kernel would have required an
API the toolchain does not have. For traceability the comparison table is therefore
one-row: the current best *is* the shipped artifact.

| candidate | optimisation point (single) | workload | platform T_op (us) | vs best | vec / scalar / mte2 per block | L0 | outcome |
|---|---|---|---:|---:|---|---|---|
| `engram_baseline` (current best, sha `65c3133c`) | — (reference) | s96 | 13.215 (report median) | 0.0% | L1 6.148 / 1.930 / 1.266; L2 0.150 / 0.822 / 0.556 | PASS (30/30) | retained |
| `2.a` grid barrier + in-kernel reduce | launch merge | s96 | not buildable | — | — | — | **blocked** — `sync_grid` unresolved; `block_barrier` absent; `CrossCoreFlag` not grid-wide (19/20) |
| `2.b` fp32 atomic accumulate | launch merge | s96 | not admissible | — | — | would fail | **blocked** — breaks L0 run-to-run `torch.equal` |
| `2.c` column-partitioned weight grads | launch merge | s96 | not viable | — | — | — | **blocked** — `drms_w_h` needs full-row `ddot` |

Reported for completeness: even the hypothetical merged kernel (`2.a` with an ideal
barrier) measures out at ≥11.70 µs at s96, i.e. it would still miss the 11.0 µs target.

## 4. Final Summary

`perf_opt/EngramGateConvBwdOp.py` is the deployed Stage-4 kernel, byte-identical
(sha256 `65c3133c38ec86ba…`, verified with `sha256sum` on both paths). No source edit was
made this round: the round's optimisation direction was disproved, and shipping anything
else would have been a change with no measured justification.

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel::_engram_gate_conv_bwd_kernel::main | train-s64-float16 | 9.074 | 9.103 | engram_final |
| tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel::_engram_gate_conv_bwd_kernel::main | train-s128-bfloat16 | 7.550 | 7.326 | engram_final |
| tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel::_engram_gate_conv_bwd_kernel::main | train-s96-bfloat16 | 12.884 | 12.872 | engram_final |

Deltas: s64 +0.3%, s128 −3.0%, s96 −0.1%.
Final samples: s64 9.040 / 9.103 / 9.356; s128 7.258 / 7.467 / 7.326; s96 12.806 / 13.255 / 12.872.
Baseline and final are the **same bytes** (sha `65c3133c` on both paths), so those three
deltas are pure measurement noise: the s128 −3.0% is the size of this operator's noise band on
that shape (its baseline samples span 7.221–7.790, 7.4%), not an improvement. The honest
statement is that nothing changed.

(the bench_one arm; the production-report arm gives 8.327 / 7.433 / 13.215 for the same
bytes — see §1.2.)

Baseline `l0_pass` note: the baseline rows were first written with `l0_pass = null`; because the
record contract requires a boolean, the file was **regenerated once inside this round** keeping
exactly the same measured values (durations, `samples_us`, `launches_us`, artifact paths and
sha256 unchanged) and setting `l0_pass = true`, justified by the three production-report runs
each reporting `Pass Rate 100.0%` with 0 failed cases against `tests/ops/test_engram.py`. The
provenance is carried in each row's `note` field. No measurement was altered or re-timed by
that regeneration.

Smoke (`train-s32-float16`, precision only): **PASS** — the production report's correctness
stage reports `Pass Rate 100.0%` with 0 failed cases in each of the three runs (operator row:
`100.0% (30/30)`), and the final artifact is byte-identical to the version that passed.

Tune-workload status: all three are `merge_blocked` — a merge was investigated to a
conclusive negative (§2), no local winner could be merged, and the file is unchanged.

**Target outcome, reported honestly:** the round's s96 target (≤ 11.0 µs) is **not met**;
s96 is 13.215 µs on the verdict instrument. The gap is not a parameter that can be tuned: it
is the second launch, which the toolchain cannot fold in and which would not fit the budget
even if it could.

Non-regression: no workload changed, so no workload regressed.

## 5. Skill Retrospective

### What the round established

- **V-1 (D, measured).** For this operator the per-launch *dispatch* ramp is ~0.93–1.05 µs,
  but only 8% of s96's T_op; the other 14% of launch #2 is real block work that a merge
  moves rather than removes. Consequence for the skill: a "≥2 launches with ≥10% in the
  second launch" gate is necessary but **not sufficient** to promise a merge win — the
  second launch's `aiv_time` must be compared with the target gap *before* committing an
  experiment. Recorded with repro `perf_opt/probe_barrier.py` and the artifact paths in §1.3.
- **V-2 (D, measured).** `AscendC::CrossCoreSetFlag<0>` is a pairing flag, not a barrier:
  8-block probe non-conforming 19/20. Any future design that assumes a cross-core barrier
  from this primitive would be silently wrong (it "works" 1 run in 20). The probe is the
  reusable artefact.
- **V-3 (R, process).** The repo source tree and the installed runtime package disagree on
  the ascend language surface (`block_barrier`/`rs` present in `tilelang/`,
  absent from `site-packages/`). A feasibility claim read off the source tree is not
  evidence for the running toolchain. Should be a standing Phase-0 check:
  enumerate the primitive on the *installed* module, not the checkout.

### Value point proposals

| id | vp_type | claim | evidence | repro | toolchain_stamp |
|---|---|---|---|---|---|
| BP_mergebudget | D | A launch-merge direction only pays if `second_launch_aiv_time < target_gap`; dispatch ramp alone is ~1 µs here | §1.3 table (1.715 µs block vs 2.760 µs launch) | `perf_opt/probe_barrier.py`, artifacts `main_kernel_c8xflbgz` | tilelang 0.1.15 / CANN 9.2.1 |
| BP_crosscore_not_barrier | D | `CrossCoreSetFlag<0>` must not be used as a grid barrier | 19/20 non-conforming, `OUT=[7,8,...]` | `perf_opt/probe_barrier.py --probe cross_core --grid 8 --run` | tilelang 0.1.15 / CANN 9.2.1 |
| BP_runtime_vs_source | R | Feasibility must be probed on the installed module; the checkout can be ahead | attribute map: `rs` False / `block_barrier` False in site-packages, present in `tilelang/` | `python -c` attribute dump quoted in §2.a.2 | tilelang 0.1.15 |
