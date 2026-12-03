# MoEPermuteAlignFwdOp — Stage 4 round 5: the align launch

Task dir: `examples/moe_permute_align_perf5`
Deployed artifact under test (`inspect.getsourcefile` of `_make_align_kernel`
resolves to the perf_opt module, then sha256): `437bc89a2c3dac257c1f39ceedc634dcf5b69709c0ee4df19566bb0d4e2cf89c`
(= the round-4 vectorised-fill winner). Delivered: `perf_opt/MoEPermuteAlignFwdOp.py`,
sha256 `3dc5d1a0136e1de62a8bffcd170f6e2967a900b234d34845e1cc41de0f5e7a42`.

## 0. Round scope and verdict

The round was scoped by the conductor as: "the middle launch (align) only uses
10–14 blocks of 28/56 cores; raise its grid to ≥28." Measured, that premise does
not hold — **the align launch is not parallelism-limited; it is bound by
replicated serial chains inside every block.** Raising `g_align` 14→28 makes the
launch *slower* (§2.2). The real cost was two `range(g_place)` loops (the
histogram-column merge and the per-row cursor running-sum), each a 56-deep
dependent add chain measured at ~2.5 µs and ~3.3 µs at `g_place=56`. Rewriting
them broke the chains and cut the align launch for the t4096 family by ~3.3 µs:

| case | align launch base → final | T_op base → final | target |
|---|---:|---:|---:|
| kimi-k2-t4096 | 10.235 → **6.942 µs** | 21.775 → **18.366** (−15.7%) | ≤ 18.5 ✅ |
| ds-v3-t4096 | 10.133 → **6.399 µs** | 21.456 → **17.687** (−17.6%) | 同比例 ✅ |
| qwen3-235b-t4096 | 9.742 → **6.937 µs** | 19.966 → **17.314** (−13.3%) | 同比例 ✅ |

The `t512`/`t1` targets (11.0 / 5.6 µs) are **not** met: those shapes' align
launch is already at its floor (3.5–4.6 µs) and moving it is irrelevant to their
total — they are bound by launch **count** (3 and 2 launches × ~1.3 µs of
dispatch), not by align parallelism (§6). They did not regress (§5.2,
interleaved A/B). No case regressed relative to the same-shape current best.

**Verdict: `TUNING_COMPLETED`** (headline t4096 target met, ds/qwen3
proportional met; small-shape targets are a launch-count problem, reported).

## 1. Performance test data

### 1.1 Measurement protocol (platform metric only)

`measurement`: `scope = kernel`, `unit = us`, `raw_evidence_field = msprof_raw_path`.
The adjudicating figure is the **production report**:
`tileops-report run --op MoEPermuteAlignFwdOp --prof-mode msprof` (cwd
`examples/TileOPs`, `TILEOPS_TASK_DIR=examples/moe_permute_align`), **median of 3
independent report runs** for the candidate and 2 for the baseline (the deployed
sha is unchanged from round 4, whose 2 production runs are the additional
baseline samples). Each case's `t_op_us` is the sum of its launches' kernel-only
`Task Duration(us)`.

Exploration and the per-launch pipe decomposition use `moe_bench_one.py`, which
wraps one operator call in `msopprof --aic-metrics=Roofline` and patches the
three factory globals in a child process (the frozen wrapper and the integration
package are never modified). Interleaved A/B for the small shapes alternates the
two variants capture-by-capture (`ab_interleave.py`) so both arms share one
thermal/contention window.

Workload classification: `bench_moe_permute_align.py` carries **no pytest
marks**, so all 12 manifest rows are `tune`; there is no smoke case.
`perf_opt/workload_inventory.json`.

Retained production runs:
- baseline: `reports/tileops/20261202_070940_857235_…`, `…071432_788826_…`
- candidate: `…071836_045306_…`, `…072224_414424_…`, `…072613_509634_…`

### 1.2 The align launch's geometry and per-block cost structure

`g_align` is set in `_align_plan`:

```python
g_align = max(1, min(VECTOR_CORES, (P + _FILL_TARGET_ENTRIES - 1) // _FILL_TARGET_ENTRIES))
```

with `P = numel + (E+1)(B-1)` and `_FILL_TARGET_ENTRIES = 4096`, i.e.
`g_align = ceil(P/4096)` capped at 56. It is a **volume heuristic inherited from
when the sentinel fill lived in this launch** (the fill has since moved to
launch #0, `_compile_hist_fill`). For the t4096 rows `P ≈ 40895…57023` →
`g_align = 10…14`.

Inside `_compile_align_split` (`T.Kernel(g_align)`), only *some* of the work is
partitioned by the block id `a`:

| stage | partitioned by `a`? | per-block cost driver |
|---|---|---|
| `T.copy(partial, s_all)` | no (every block copies the whole `g_place·e_pad` window) | `g_place·e_pad` bytes (mte2) |
| merge `Σ_r partial[r,e]` | **no — replicated** | `g_place` (serial add chain) |
| pad + Hillis-Steele scan over experts | **no — replicated** | `e_pad`, `log2(e_pad)` |
| cursor `cursor[r,e]=s_pref+Σ_{r'<r}` | stores partitioned, the running sum **replicated** | `g_place` (serial add chain) |
| `expert_ids` (tail + per-expert expansion) | yes | `ceil(nb/g_align)`, `ceil(E/g_align)` |

Per-block `PipeUtilization` (median over blocks, from the retained baseline
artifacts) confirms the replicated loops dominate and that they scale with
`g_place`, not with the lane width `e_pad`:

| workload | `g_place` | `e_pad` | align `aiv` | align **`vec`** | align `mte2` |
|---|---:|---:|---:|---:|---:|
| kimi-t1 | 1 | 384 | 2.532 | 1.969 | 0.493 |
| kimi-t512 | 8 | 384 | 2.816 | 2.061 | 0.549 |
| kimi-t4096 | 56 | 384 | 9.193 | **7.827** | 1.124 |
| ds-t4096 | 56 | 256 | 9.254 | **7.790** | 1.155 |
| qwen3-t4096 | 56 | 128 | 8.548 | **7.605** | 0.696 |

`vec` is ~7.6–7.8 µs for **all three** t4096 rows although `e_pad` runs 128→384,
while `g_place=8` is 2.1 µs and `g_place=1` is 2.0 µs. The cost is the count of
`range(g_place)` iterations (each a dependent add), not the number of lanes. So
more blocks cannot help: every block redoes the full `g_place` chain.

### 1.3 Diagnosis by subtraction (timing probes, not delivered)

Ablations on the round-4 baseline (`_diag_*`, not delivered; affected
downstream launches are ignored because their inputs become wrong):

| probe | align launch | Δ vs 7.68 µs (m4) |
|---|---:|---|
| m4 (both ILP'd, §3) | 7.677 | reference |
| merge → 1 row | 7.266 | merge residual ≈ **0.41 µs** |
| cursor prefix → 1 row | 5.979 | cursor prefix ≈ **1.70 µs** |
| `expert_ids` removed | 7.224 | expert_ids ≈ 0.45 µs |
| scan steps 9 → 3 | 7.314 | scan ≈ 0.05 µs/step |

Pre-rewrite (round-4 baseline, serial chains) the same subtraction gave merge
≈ **2.5 µs** and cursor running-sum ≈ **3.3 µs**. Those two serial chains were
~70% of the align launch; the copy (mte2 ≈ 1.1 µs), the expert scan (≈ 0.5 µs)
and `expert_ids` (≈ 0.45 µs) are the rest.

## 2. Why raising `g_align` is the wrong lever

### 2.1 Current best and candidate

| candidate | change | kimi-t4096 align (us) | align `vec`/`mte2` | T_op |
|---|---|---:|---|---:|
| `moe_baseline` (sha `437bc89a`) | — | 9.879–10.235 @ **14** | 7.83 / 1.12 | 21.775 |
| `moe_r5_m1` | `_FILL_TARGET_ENTRIES` 4096→2048, `g_align` 14→**28** | **10.931 @ 28** | **8.12 / 1.54** | 22.829 |
| `moe_r5_m2` | 1024 → `g_align` 56 (not measured to completion) | — | — | — |

### 2.2 The measurement

`g_align` 14→28 **increased** the align launch from 10.2 to 10.9 µs: `vec` rose
7.83→8.12 (the replicated merge/scan/cursor are re-executed on twice as many
blocks) and `mte2` rose 1.12→1.54 (the whole histogram window is re-copied per
block: 28 × 86 KB instead of 14 × 86 KB). The only partitioned terms
(`expert_ids`, the cursor *stores*) are ~0.45 µs and shrink by ~0.2 µs. Net
loss. The align launch runs one block per vector core; its wall-clock is the
per-block time, which more blocks cannot reduce because the per-block body is
mostly replicated.

**Conclusion: `g_align` cannot usefully reach ≥28.** The parallelism the
conductor looked for is not there. The lever that *does* move the launch is
shrinking the replicated per-block body (§3).

## 3. Round iteration — one main point per branch, from the same base

All branches derive from the deployed sha `437bc89a`; each changes one thing.
Metric = align launch `Task Duration(us)` and its `aiv`/`vec`/`mte2` (median
over blocks) at kimi-k2-t4096; correctness = project L0 (`moe_bench_one --l0`).

| branch | single optimisation point | align us | aiv | vec | mte2 | L0 | decision |
|---|---|---:|---:|---:|---:|---|---|
| baseline | — | 10.108 | 9.169 | 7.782 | 1.182 | PASS | reference |
| m1 | raise `g_align` 14→28 | 10.931 | 9.941 | 8.115 | 1.542 | PASS | **rejected** (slower) |
| m3 | merge: 4 independent accumulator chains (ILP) | 8.550 | 7.705 | 6.341 | 1.201 | PASS | accept (merge −1.44 µs) |
| m4 | m3 + cursor prefix: ILP-4 + branch-free, only `rpc` serial stores | 7.677 | 6.588 | 5.276 | 1.150 | PASS (30/30) | accept |
| m5 | m4 with 8-way instead of 4-way ILP | 7.956 | — | — | — | not run | **rejected** (register pressure) |
| m6 | m4 + cursor prefix grouped by `rpc` (1 predicate per group, not per row) | 6.705 | 5.835 | 4.388 | 1.115 | PASS | accept |
| m7 | m6 + raise `g_align` so `rpc ≤ 4` (bounds the serialised store walk) | 6.942 | 5.774 | 4.384 | 1.151 | PASS (30/30) | **winner** |

Mechanism notes:
- **m3** replaces `tot[0] += s_all[r]` (a 56-deep dependent chain) with four
  independent accumulators over `g_place//4` rounds. Same arithmetic, latency
  hidden. merge 2.5 → 0.41 µs.
- **m4** splits the cursor running sum into an ILP-4 prefix over `[0, r_lo)`
  (masked, build-time indices) plus only the `rpc` owned rows of serial store.
  cursor 3.3 → 1.70 µs.
- **m6** removes the per-element mask: since `r_lo = a·rpc`, the row boundary is
  a boundary of `rpc`-sized groups, so each group is summed with pipelined adds
  and kept/dropped with **one** predicate per group. 1.70 → ~0.5 µs.
- **m7** raises `g_align` only as far as needed to make `rpc = ceil(g_place/g_align) ≤ 4`
  (14 for `g_place=56`; ds 12→14, qwen3 10→14, kimi already 14). Each extra
  cursor store row is a *runtime* UB row index, which serialises (~+0.5 µs per
  row at `g_place=56`); capping `rpc` at 4 removes that. This is the one place
  more blocks help — bounded, and only because it shrinks a serialised walk.

m7 dominates m6 everywhere: kimi identical (already rpc=4), ds 19.56→17.49,
qwen3 18.35→17.14, small shapes unchanged (rpc already ≤ 2).

## 4. Correctness

- **Project L0** (`tests/ops/test_moe_permute_align.py`) on the exact delivered
  file: **30 passed** (`moe_bench_one --variant perf_opt/MoEPermuteAlignFwdOp.py --l0`).
- **Tail-region semantic check** (`moe_full_check.py`, the assertion the project
  L0 does not make — `sorted_token_ids[total:] == numel` at full length, plus
  exact `num_tokens_post_pad`, exact `expert_ids[:total//B]`, tail outside
  `[0,E)`, and routed slots a permutation of the route indices): **ALL PASS**,
  12/12 workloads. The cursor restructure changes which physical slot each route
  takes within an expert; the operator contract explicitly leaves that order
  unspecified (the test sorts each expert's slots), and the full set/multiset
  checks confirm every route still lands exactly once.
- The three production report runs each ran the op's pytest gate and the
  benchmark: **status=passed, invalid 0** every time.

## 5. Final summary

`perf_opt/MoEPermuteAlignFwdOp.py` = m7, sha256 `3dc5d1a0…`.

Production report, median of 3 candidate runs vs 2 baseline runs. Δ (final vs
baseline): kimi-t4096 −15.7%, ds-t4096 −17.6%, qwen3-t4096 −13.3%; the
small-shape rows are functionally identical between the arms and their ±1–6% is
cross-session capture drift (interleaved A/B in §5.2 ≈ 0). Per-launch
decomposition per workload is in `perf_opt/perf_records.jsonl` (`launches[]`
with `us` + `block_dim`).

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | kimi-k2-t1 | 6.588 | 6.869 | moe_r5_m7 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | kimi-k2-t32 | 6.872 | 6.933 | moe_r5_m7 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | kimi-k2-t512 | 12.297 | 12.652 | moe_r5_m7 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | kimi-k2-t4096 | 21.775 | 18.366 | moe_r5_m7 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | ds-v3-t1 | 6.169 | 6.490 | moe_r5_m7 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | ds-v3-t32 | 6.481 | 6.530 | moe_r5_m7 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | ds-v3-t512 | 12.148 | 12.118 | moe_r5_m7 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | ds-v3-t4096 | 21.456 | 17.687 | moe_r5_m7 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | qwen3-235b-t1 | 5.744 | 5.678 | moe_r5_m7 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | qwen3-235b-t32 | 6.000 | 6.388 | moe_r5_m7 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | qwen3-235b-t512 | 12.605 | 12.054 | moe_r5_m7 |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | qwen3-235b-t4096 | 19.966 | 17.314 | moe_r5_m7 |

### 5.2 Interleaved A/B (small shapes, baseline vs candidate back-to-back)

| workload | base median | candidate median | Δ |
|---|---:|---:|---:|
| kimi-k2-t1 | 6.055 | 6.245 | +3.1% |
| qwen3-235b-t32 | 6.176 | 5.826 | −5.7% |
| ds-v3-t1 | 6.067 | 6.103 | +0.6% |
| kimi-k2-t512 | 12.798 | 12.882 | +0.7% |

Average ≈ 0; individual 5–7 µs captures swing ±5–7%. **No real regression.**
Source: `perf_opt/logs/round5/ab_interleave.log`, `perf_opt/profiles/ab_interleave.json`.

### 5.3 Targets

| target | result | met |
|---|---|---|
| kimi-t4096 ≤ 18.5 | 18.366 | ✅ |
| ds / qwen3 t4096 同比例 | −17.6% / −13.3% | ✅ |
| t512 ≤ 11.0 | 12.65 / 12.12 / 12.05 | ❌ (unchanged; launch-bound) |
| t1 ≤ 5.6 | ~5.7–6.9 | ❌ (unchanged; launch-bound) |
| no regression t1/t32 | interleaved ≈ 0 | ✅ |
| align grid ≥ 28 | 14 (kimi), 14 (ds/qwen3) | ❌ by design — §2 |

## 6. Why t512 / t1 stay where they are (launch-count bound, not align)

For these shapes the align launch is already at its floor and is a minority of
the total:

| case | launches | launch #0 (hist+fill) | **align** | placement | total |
|---|---:|---:|---:|---:|---:|
| kimi-t512 | 3 | 3.04 @8 | **3.65 @7** | 4.94 @8 | 12.30 |
| kimi-t1 | 2 | 2.32 @6 | **4.32 @6** (align+place fused) | — | 6.59 |

- t512: the biggest launch is **placement** (4.9 µs) at only `g_place=8` blocks;
  56 cores are idle. The align launch is 3.65 µs and moving it changes nothing.
- t1/t32: `g_place=1`, so placement is already fused into the align launch and
  the operator is the minimum 2 launches. ~1.1 µs/launch of dispatch/ramp is the
  floor; the align work itself (`aiv` 0.96 µs) is tiny.
- The only lever to the t512/t1 targets is **removing a launch** (fuse
  hist+align for `g_place==1`; fuse align+placement for `g_place>1`) or raising
  `g_place` for t512 so placement uses more cores. Both are launch-count /
  placement-partitioning changes, outside this round's align-parallelism scope
  and each a new code path; recorded as the concrete follow-up rather than
  shipped unvalidated. The align launch itself is not the problem for these
  shapes.

## 7. Skill Retrospective

### What the round established

- **V-1 (D, measured).** The align launch is **replicated-work-bound, not
  parallelism-bound**. Its wall-clock equals the per-block time; the per-block
  body (merge over `g_place` rows, expert scan, cursor running-sum) is identical
  on every block, so `g_align` only re-runs it. 14→28 made it 7% slower. Any
  "this launch uses 14 of 56 cores, raise the grid" instinct must first check
  whether the block body is partitioned or replicated.
- **V-2 (D, measured).** A `range(N)` loop that accumulates into a single local
  (`tot[0] += s[...]`) on the SIMT lane form is a **dependency chain** worth
  ~0.045 µs/iteration at `N=56` (~2.5 µs). Splitting into 4 independent
  accumulators (ILP) collapses it to ~0.4 µs. 8-way is worse than 4-way
  (register pressure). This generalises to every serial reduce written as
  `T.Parallel(lanes)` × `range(rows)`.
- **V-3 (D, measured).** A **runtime UB row index** inside a `T.SimtVF` loop
  serialises (~+0.5 µs per row at `e_pad=384`). Keep loop indices build-time;
  when a boundary is `block_id * k`, group the rows in `k`-sized groups and mask
  **once per group** instead of per row (1.7 → 0.5 µs), and cap the number of
  runtime-indexed rows (`rpc`) even at the cost of more blocks.
- **V-4 (R, process).** The production report is one capture per case per run;
  its per-case variance at 5–12 µs is ±5–7%. Cross-session baseline-vs-candidate
  deltas of that size on **functionally identical** paths are noise — use
  interleaved capture-by-capture A/B (`ab_interleave.py`) before calling a
  regression.
- **V-5 (R, process).** A timed-out `moe_bench_one`/`msopprof` shell leaves the
  device-using child alive; a later capture then measures through contention
  (observed: launch #0 4.1→6.7 µs). Always confirm `npu-smi` process list is
  empty between captures, not just clean `/tmp/tileops_msprof_*`.

### Value point proposals

| id | vp_type | claim | evidence | repro | toolchain_stamp |
|---|---|---|---|---|---|
| BP-align-replicated-not-parallel | D | An N-core-per-block SIMT launch whose per-block body is replicated is latency-bound by that body, not by block count; raising the grid duplicates the work | g_align 14→28: align 10.2→10.9 µs, vec 7.83→8.12, mte2 1.12→1.54; vec ~7.7 µs for e_pad 128/256/384 at g_place=56 | §2, `perf_records.jsonl` exploration rows | tilelang 0.1.15 / CANN 9.2.1 |
| BP-serial-chain-to-ilp | D | `T.Parallel(lanes) × range(rows)` single-accumulator reductions are dependency chains (~0.045 µs/iter); 4-way ILP cuts them ~6×, 8-way regresses | align 10.1→8.55 (merge) →7.68 (cursor); m5 8-way 7.96 | §3, m3/m4/m5 | tilelang 0.1.15 |
| BP-runtime-ub-index-serialises | P | A runtime row index into a UB tile inside a SimtVF loop serialises; group rows and mask once per group, cap runtime-indexed rows | cursor 3.3→1.7 (ILP) →0.5 (grouped) µs; m7 rpc≤4 fixes ds/qwen 19.6/18.4 → 17.5/17.1 | §3, m4/m6/m7 | tilelang 0.1.15 |
| BP-interleaved-ab-small-shapes | R | Judge small-shape regressions (>3%) only with interleaved capture-by-capture A/B | production +5–6.5% on identical paths; interleaved ≈0 | §5.2, `ab_interleave.py` | tilelang 0.1.15 |
| BP-kill-stray-msprof | R | A timed-out bench leaves a live msopprof child; verify `npu-smi` is clear between captures | launch0 4.1→6.7 µs under a stray `_diag3_copy1` process | §7 V-5 | — |

## 8. Production adoption (完成)

交付件已覆盖集成包内的实际生效文件：

| 项 | 值 |
|---|---|
| 部署文件 | `/workspace/tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/moe_permute_align.py` |
| 覆盖前 sha256 | `437bc89a2c3dac257c1f39ceedc634dcf5b69709c0ee4df19566bb0d4e2cf89c`（= 基线） |
| 备份 | `…/moe_permute_align_kernel/history_version/moe_permute_align_pre_ilp.py`（sha256 与覆盖前一致） |
| 覆盖后 sha256 | `3dc5d1a0136e1de62a8bffcd170f6e2967a900b234d34845e1cc41de0f5e7a42`（= 交付件，逐字节相同） |
| 工厂签名核对 | `inspect.signature`：`_make_align_kernel`/`_make_scatter_kernel`/`_make_small_batch_kernel` 均为 `(numel: int, num_experts: int, block_size: int)`，`__module__` 指向 `…perf_opt.moe_permute_align`；`MoEPermuteAlignKernel.__init__(self, numel, num_experts, block_size, config=None, *, device_index=None)`、`.forward(self, topk_ids)` 与覆盖前逐字相同 |
| `perf_opt` 再导出 | `_THREADS=128`、`_UB_PARTIAL_BUDGET=98304`、`_BULK_MERGE_MIN_CORES=16` 及三个工厂仍可导入 |

### 8.1 回归（部署后）

- `pytest tests/ops/test_moe_permute_align.py -q` → **30 passed**（4.00 s）。
- **尾部 sentinel 全长度校验**（`moe_full_check.py`，覆盖 12 个 workload，含
  `sorted_token_ids[total:] == numel`、`num_tokens_post_pad` 精确、`expert_ids[:total//B]`
  精确、tail 落在 `[0,E)` 外、路由槽为 route index 的置换）→ **ALL PASS 12/12**。

### 8.2 生产报告（部署后 2 次，msprof）

命令（cwd `examples/TileOPs`）：`tileops-report run --op MoEPermuteAlignFwdOp --prof-mode msprof`。

| run-id | status | 保留路径 |
|---|---|---|
| `20261202_075006_174648` | passed（12 case，invalid 0） | `examples/TileOPs/reports/tileops/20261202_075006_174648_MoEPermuteAlignFwdOp/` |
| `20261202_075356_688255` | passed（12 case，invalid 0） | `examples/TileOPs/reports/tileops/20261202_075356_688255_MoEPermuteAlignFwdOp/` |

逐 case（两次 `t_op_us` 与中位；launch 分解取 run-1）：

| case | run1 | run2 | 中位 T_op | launches (us @ Block Dim) |
|---|---:|---:|---:|---|
| kimi-k2-t1 | 5.847 | 6.943 | **6.395** | 1.786@6 + 4.061@6 |
| kimi-k2-t32 | 6.735 | 6.637 | **6.686** | 2.052@6 + 4.683@6 |
| kimi-k2-t512 | 12.039 | 12.189 | **12.114** | 3.237@8 + 3.766@7 + 5.036@8 |
| kimi-k2-t4096 | 18.693 | 18.275 | **18.484** | 4.211@56 + **6.932@14** + 7.550@56 |
| ds-v3-t1 | 5.996 | 6.232 | **6.114** | 1.881@4 + 4.115@4 |
| ds-v3-t32 | 6.379 | 6.310 | **6.345** | 2.015@5 + 4.364@5 |
| ds-v3-t512 | 12.573 | 12.178 | **12.376** | 3.475@8 + 3.810@5 + 5.288@8 |
| ds-v3-t4096 | 17.456 | 18.053 | **17.755** | 4.258@56 + **6.356@14** + 6.842@56 |
| qwen3-235b-t1 | 5.926 | 5.585 | **5.755** | 2.001@2 + 3.925@2 |
| qwen3-235b-t32 | 6.127 | 6.304 | **6.216** | 2.001@3 + 4.126@3 |
| qwen3-235b-t512 | 11.915 | 11.774 | **11.845** | 3.138@8 + 3.228@3 + 5.549@8 |
| qwen3-235b-t4096 | 17.629 | 17.205 | **17.417** | 4.286@56 + **6.612@14** + 6.731@56 |

### 8.3 是否回退

**不回退。** t4096 三例对齐预期（kimi ≈18.4 ≤18.5、ds ≈17.7、qwen3 ≈17.4）；
t512 落在 11.8–12.4、t1 落在 5.8–6.4（相对基线持平，交错 A/B 已证无真实回退）。
两次生产报告 `status=passed`、`invalid_*`=0。生产确认记录已按 `phase="merged"`、
`candidate_id="moe_r5_production"`、`note` 含 `kept-for-delivery` 追加到
`perf_records.jsonl`（append-only，既有 24 行未改；`final` 每 workload 仍恰一条，
gate 对账不受影响）。

