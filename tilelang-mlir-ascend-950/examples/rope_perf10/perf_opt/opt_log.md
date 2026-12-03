# RoPEFwdOp — Stage 4 round 10 (phi-2-query-only target)

**Task dir** `examples/rope_perf10` · **baseline (frozen)** `perf_opt/_rope_positions_kernel.py`
sha256 `9d97a054984161a6ab40645941a459d4a6da23c83640debed8d571ce470adc53`
(= `perf_opt/RoPEFwdOp_baseline.py`, confirmed with `inspect.getsourcefile` → the module the
installed package imports).

**Scope of this round**: only `phi-2-query-only-bfloat16` (7.28 µs / 87.9% MBU) against the
7.15 µs / 90% MBU goal. The other six manifest cases were **not** re-tuned; their device code
is byte-identical to the baseline (verified with `cmp`, §4).

**Outcome (up front)**: the target was **not reached**. Five legal candidates were spliced from
the baseline (one main change each) and three structural directions beyond round 9 were tried;
none produced a change that survives the measurement noise (±2%). The delivered artefact is
therefore the **baseline bytes** (`perf_opt/RoPEFwdOp.py`, sha `9d97a054…`), per the round
constraint "keep the baseline bytes when there is no gain".

---

## 1. Measurement protocol and its noise floor (established first)

| instrument | what it is | samples / arm | spread of the *baseline* arm's `Task Duration(us)` |
|---|---|---|---|
| `ab_prod.py --filter "-k dtype6 or phi"` | phi-only production report (`tileops.reporting.cli run --op RoPEFwdOp --prof-mode msprof`), arms alternated, order flipped per pair | 6 | 7.239 – 7.625 (σ ≈ 1.8%, median 7.348) |
| `ab_prod.py --filter ""` | **all 7 cases**, same report | 5 | phi 7.246 – 7.490 (median 7.426), individual cases ±1.7% |
| `ab_pipe.py` | one `msopprof --launch-count=10 --warm-up=5` window + `PipeUtilization` per arm, rounds rotated | 3–4 windows | 7.267 – 7.598 (median 7.392) |

**Noise finding (round-10 value point).** A single production report is the median of 10
launches, yet report-to-report σ on this 7 µs case is **≈1.5–1.8%**; with 5 reports per arm the
median and the mean can already disagree in sign for the same pair of artifacts (§3, tg96).
The deliverable threshold used here is therefore **≥3% with ≥6 interleaved samples and device-code
evidence** for any claimed win — a 1–2% claim is not resolvable on this platform.

Baseline state in this session (5 full reports, all `34/34`, `max_abs_err=4.77e-07`,
`avg_max_abs_err=5.02e-08`): phi **7.246 – 7.490**, median **7.426 µs / 86.2% MBU**. An earlier
cold run read 7.683 and a later warm one 7.292, which is the same spread — the "7.28 µs" of
round 9 and this round's numbers are the same state within noise.

---

## 2. Where phi-2's 0.77 µs of overhead sits (diagnostics, not candidates)

`PipeUtilization`, per block, 56 blocks = exactly one 56-core wave:

| arm | aiv_time | vec | scalar | mte2 | wall (median) |
|---|---:|---:|---:|---:|---:|
| baseline | 6.02 | 5.03 | 0.73 | 3.00 | 7.39 |
| `r10-notbl` (`_SKIP_TBL=1`, table gather → constants) | 4.58 | **2.15** | 0.65 | 3.09 | — (round 9: −0.57) |
| `r10-tg96` | 6.01 | 5.42 | 0.36 | 2.57 | 7.33 |
| `r10-peel` | 5.86 | 4.95 | 0.58 | 3.11 | 7.39 |

Reading: the tile is **DMA-bound at 6.65 µs** (round-9 copy-only ablation, 96% MBU) and the wall
sits 0.7–0.8 µs above it. Of that, the cos/sin gather is the largest single item — it costs
**2.9 µs of vector-pipe time** (5.03 → 2.15) but only ≈0.5 µs of wall, i.e. most of it already
overlaps the DMA; the rotate's exposed part is ≈0.2–0.3 µs. The gather is 144 GM accesses of
8 B per block (36 lanes × 2 tables × 2 unrolled reads) and the SIMT backend caps a lane at 8 B,
so its access count cannot be reduced by widening a lane (§3, `tv8w`).

Device-code facts read off the emitted CCE (they close two of the four directions the round
was asked to explore):

* the query-only program contains **no key branch and no predicate for it** — `main_kernel`
  takes `query/query_out` only, `out_idx=[4]`. *Direction 3 (compile-time q-only
  specialisation) is already satisfied by the factory and offers nothing.*
* the rotate already does **one load per head plus `vselr`**: `x_ub[i, h*80]` reads the 64-column
  window that holds both halves and `vselr(xv, idx)` brings the partner into place. *Direction 2
  ("merge the two x reads") is already the implemented form*; the `dhalf` ablation's 0.175 µs is
  the arithmetic+store of the second head, not a second load.
* the emitted loop is `wait(MTE2→V,s) → rotate(s) → wait(V→MTE3,s) → copy-out(s)`, i.e. the
  `T.Pipelined(nsub=3, num_stages=3)` produced multi-buffering but **no software pipelining**:
  each sub-tile's read sits in front of its own rotate. That is what §3's `peel` and `full`
  attack.

---

## 3. Rounds: candidates vs current best

Current best throughout = the baseline (`9d97a054`, phi 7.426 µs / 86.2% MBU in this session;
its per-run samples 7.246/7.292/7.426/7.428/7.490). One main change per branch.

### Round 1 — `r10-tg96`: prologue SimtVF region at 96 threads instead of 256

Mechanism (device code): the baseline launches `main_kernel_simt_vf_0` with `dim3(256)` for a
72-lane gather (`threadIdx.x < 36`, 2-unrolled) — 8 warps execute the region, 5 of them fully
masked. 96 threads = 3 warps, one round, `threadIdx.x < 72`.

| arm | phi µs (median) | MBU@1.6 | vec µs | scalar µs | L0 | verdict |
|---|---:|---:|---:|---:|---|---|
| baseline | 7.348 (6×phi-report) / 7.392 (3×window) | 87.1 / 86.5 | 5.03 | 0.73 | 13/13 | current best |
| `tg96` | **7.301 / 7.331** | 87.7 / 87.3 | 5.42 | 0.36 | 13/13 | −0.63% / −0.83%; 4/6 pairs · 1/3 rounds |

Full-report confirmation (5 reports/arm): median 7.426 → 7.316 (−1.48%), **mean 7.376 → 7.416
(+0.54%)** ⇒ **no resolvable difference**; kept as an artifact, not adopted.

### Round 2 — `r10-peel`: issue sub-tile 0's DMA before the table gather

Adds `x0_ub` (30 KB) and issues `copy_gm2ub` for sub-tile 0 first, then the gather VF call, then
the peeled rotate/write, then a 2-iteration pipelined loop. The emitted order is exactly
`copy → notify → vf_call(gather) → wait → rotate`, so the gather *does* ride the DMA.

| arm | phi µs | MBU@1.6 | aiv | vec | L0 | verdict |
|---|---:|---:|---:|---:|---|---|
| baseline | 7.217 (4×phi-report) | 88.7 | 6.02 | 5.03 | 13/13 | current best |
| `r10-peel` | 7.318 | 87.5 | 5.86 | 4.95 | 13/13 | +1.40% (2/4 pairs) |

Second independent A/B (4 pairs): +3.06% (1/4 pairs). Net: **neutral to worse**. Conclusion:
the gather's cost is *vector-pipe throughput and GM/L2 contention with the streams*, not exposed
latency — hiding it behind a DMA does not remove it, and the second VF function + extra events
cost more than it saves.

### Round 3 — `r10-full`: hold the block's whole tile, issue all three reads up front

`x_ub` becomes `(nsub*bt, cols_pad)` = 18 × 2560 bf16 = 90 KB, all three `copy_gm2ub` are issued
before the gather, then straight-line rotate+write per sub-tile (no `T.Pipelined` on this path).

| arm | phi µs | MBU@1.6 | aiv | vec | mte2 | L0 | verdict |
|---|---:|---:|---:|---:|---:|---|---|
| baseline | 7.428 (4×window) | 86.2 | 6.07 | 4.77 | 1.93 | 13/13 | current best |
| `r10-full` | 7.627 | 84.0 | 5.81 | 4.79 | 2.57 | 13/13 | **+2.68%** (1/4 rounds) |

aiv drops 0.26 µs but the wall rises: the write-backs bunch at the tail (each `wait(V→MTE3)`
sits right behind its rotate), so the store drain no longer overlaps the next read. Rejected.

### Round 4 — `r10-tv8w`: 16 B gather lane (`_TAB_VEC_SHIFT=8`)

| arm | phi µs | MBU@1.6 | L0 | verdict |
|---|---:|---:|---|---|
| baseline | 7.392 (3×window) | 86.6 | 13/13 | current best |
| `r10-tv8w` | 7.465 | 85.8 | 13/13 | +0.99% |

Mechanism check on the emitted code: `T.vectorized(8)` over bfloat16 was **split back into
2 × 8 B** and the lane count fell to 18 (the SIMT backend caps a lane at 8 B), so the access
count stayed at 72 per table while parallelism halved. Rejected; this also closes the
"widen the gather lane" family (`gmin`, `tv8`, `tv16`, `tv8w` all land here).

### Direction 4 (block count 56 → 28) — rejected on arithmetic, not measured

56 blocks = exactly one 56-vector-core wave and `step=18` is the smallest span that keeps
`ceil(1000/18) = 56`; 28 blocks halves the core count and doubles each core's bytes (DMA is the
binding pipe at 96% MBU in the copy-only ablation), and any `step < 18` needs 59+ blocks = a
second wave. Not run.

---

## 4. Device-code / precision evidence

`cmp` of the generated CCE source, final artefact vs the round-9 baseline:

| workload | device code |
|---|---|
| gptj-6b-prefill-float16 | **IDENTICAL** (`sha16 8838073fbc3b3b23`) |
| gptj-6b-decode-b32-float16 | **IDENTICAL** (same) |
| llama3-8b-prefill-4k-bfloat16 | **IDENTICAL** (`23bc5f8f1357c4a7`) |
| llama3-8b-decode-b64-bfloat16 | **IDENTICAL** (same) |
| llama3-8b-prefill-4k-float16 | **IDENTICAL** (`7c693c817dd27e9a`) |
| llama3-8b-b2-2k-float32 | **IDENTICAL** (`07be669b69acf419`) |
| phi-2-query-only-bfloat16 | final = baseline bytes ⇒ identical |

Every non-phi arm (`tg96`, `peel`, `tv8w`, `full`) was also `cmp`-checked to leave those six
files byte-identical (the changes are gated on `simd_shift`), e.g. `profiles/src/*_r10_*` vs
`*_baseline_*`.

Precision on the delivered file, `--level all`: **L0 13/13, L1 7/7, L2 3/3, boundary 11/11**,
`[PRECISION_PASS] max_diff=4.76837e-07`. Production report (5 runs): **34/34**,
`max_abs_err=4.77e-07`, `avg_max_abs_err=5.0158e-08`.

---

## 5. Final Summary (per kernel / workload; one final candidate `r10-final-9d97a054`)

All numbers are the production report (`--op RoPEFwdOp --prof-mode msprof`), median of the
**same 5 interleaved runs**
(`20261201_121039_366024`, `20261201_121740_260413`, `20261201_122243_310582`,
`20261201_122912_849877`, `20261201_123121_425115` — the `msprof_raw_path` of both the baseline
and the final rows in `perf_records.jsonl`). Final = baseline bytes, so baseline and final are
the same artefact and the same measurements — that is this round's real conclusion, not a
missing measurement.

| kernel_id + workload_id | baseline µs | final µs | Δ | MBU@1.6 (base→final) | evidence |
|---|---:|---:|---:|---|---|
| `…_rope_positions_kernel.py::_rope_positions_kernel::main` + phi-2-query-only-bfloat16 | 7.426 | 7.426 | 0% | 86.2 → 86.2% | 5 full reports + 6 phi-only interleaved + 3 windows |
| 同上 + gptj-6b-prefill-float16 | 44.535 | 44.535 | 0% | 93.4 → 93.4% | device code IDENTICAL |
| 同上 + llama3-8b-prefill-4k-bfloat16 | 57.825 | 57.825 | 0% | 91.1 → 91.1% | device code IDENTICAL |
| 同上 + llama3-8b-prefill-4k-float16 | 56.972 | 56.972 | 0% | 91.8 → 91.8% | device code IDENTICAL |
| 同上 + llama3-8b-b2-2k-float32 | 114.091 | 114.091 | 0% | 91.9 → 91.9% | device code IDENTICAL |
| 同上 + llama3-8b-decode-b64-bfloat16 | 5.731 | 5.731 | 0% | 15.6 → 15.6% | device code IDENTICAL |
| 同上 + gptj-6b-decode-b32-float16 | 3.578 | 3.578 | 0% | 20.9 → 20.9% | device code IDENTICAL |

phi progress against the goal: **7.426 µs / 86.2% MBU** vs the **7.15 µs / 90%** target —
0.28 µs (≈1.9× the measurement σ) short, with the same-tiling pure-DMA floor at **6.652 µs
(96.2%)**.

## Final Performance Test Data

`Task Duration(us)` = production report (`tileops.reporting.cli run --op RoPEFwdOp --prof-mode
msprof`), median of the same 5 interleaved runs per workload. `final` = the delivered
`perf_opt/RoPEFwdOp.py` (sha `9d97a054…`, = baseline bytes), so the two columns are the same
measurement set; the candidate id is the single final version recorded for every workload in
`perf_records.jsonl`.

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | phi-2-query-only-bfloat16 | 7.426 | 7.426 | r10-final-9d97a054 |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | gptj-6b-prefill-float16 | 44.535 | 44.535 | r10-final-9d97a054 |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-prefill-4k-bfloat16 | 57.825 | 57.825 | r10-final-9d97a054 |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-prefill-4k-float16 | 56.972 | 56.972 | r10-final-9d97a054 |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-b2-2k-float32 | 114.091 | 114.091 | r10-final-9d97a054 |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-decode-b64-bfloat16 | 5.731 | 5.731 | r10-final-9d97a054 |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | gptj-6b-decode-b32-float16 | 3.578 | 3.578 | r10-final-9d97a054 |

smoke/skip: none — all 7 manifest cases are `kind=tune`. Precision is carried by
`RoPEFwdOp.py --level all` (L0 13/13, L1 7/7, L2 3/3, boundary 11/11).

### candidate arms, one table (phi-2 `Task Duration(us)` vs current best)

| candidate | main change | phi µs | vs current best | instrument | L0 |
|---|---|---:|---:|---|---|
| baseline `9d97a054` | — | 7.426 | — | 5 full reports | 13/13 |
| `r10-tg96` | gather region 256→96 threads (8→3 warps) | 7.316 | −1.48% median / **+0.54% mean** | 5 full reports | 13/13 |
| `r10-tg96` | same | 7.301 | −0.63% (4/6 pairs) | 6 phi-only reports | 13/13 |
| `r10-peel` | sub-tile 0's DMA before the gather | 7.318 | +1.40% (2/4) / +3.06% (1/4) | 4+4 phi-only | 13/13 |
| `r10-full` | whole block tile, all 3 reads up front | 7.627 | +2.68% | 4 windows | 13/13 |
| `r10-tv8w` | 16 B gather lane | 7.465 | +0.99% | 3 windows | 13/13 |

Non-phi arms were never carried past the device-code check (all six files byte-identical), so
no non-phi latency was accepted or rejected on a measurement.

**Stop reason: plateau** (5 legal candidates + 4 structural directions, no branch clearing the
3% / ≥6-sample bar; the two remaining ideas in the family — 16-bit double-head registers and
`vselr` 16-bit reordering — were already shown unreachable on this toolchain in round 9).

---

## 6. Skill Retrospective

| item | note |
|---|---|
| Process (worked) | Measuring the *instrument's* noise before any candidate (5 identical-artifact reports, 3 windows on the same binary) turned "7.28 vs 7.15" into "1.9× σ", which is why no candidate was adopted on a 1% median. Round 9 lost two iterations to the opposite ordering. |
| Process (worked) | Reading the emitted CCE **first** closed two of the four requested directions in minutes (the query-only program has no key predicate; the rotate is already one load + `vselr`) instead of spending an arm on each. |
| Process (failed) | `ab_prod.py`'s per-pair sampling gives 1 sample/report; for a sub-2% effect on a 7 µs kernel this needs ≥15 pairs, i.e. ~20 min per decision. Should have gone to `--launch-count` windows with ≥20 launches per window instead of 10 (within-window drift was the reason round 9 distrusts the harness). |
| Trap (toolchain) | `T.Pipelined(n, num_stages=k)` on this backend produces **multi-buffering only**: the emitted body is `wait(in,s) → compute(s) → wait(out,s) → copy-out(s)`, with no hoisted copy. Every "overlap the prologue with the DMA" idea must therefore be hand-rolled, and the hand-rolled version then loses the store/load overlap the buffered loop did have (`r10-full`). |
| Trap (toolchain) | The SIMT lane is capped at **8 B**: `T.vectorized(8)` over bf16 is re-split into 2 × `uint2`, and the lane count drops (18 instead of 36), so "wider gather lanes" always trades access count for parallelism and loses. |
| Trap (measurement) | On a 7 µs kernel the production report's own median-of-10 is not enough: report-to-report σ is 1.5–1.8% and median/mean of 5 reports can carry opposite signs for the same two artifacts (tg96: −1.48% median, +0.54% mean). |
| Trap (workspace) | The full 7-case report costs 130–230 s and its *absolute* phi reading moves by 5% between cold and warm sessions (7.683 vs 7.292). Only interleaved A/B numbers are usable; absolute MBU claims must quote the session's baseline arm alongside. |

## 7. Value Point Proposals

| ID | vp_type | conclusion | evidence | repro |
|---|---|---|---|---|
| VP-R10-1 | D | **`T.Pipelined(nsub, num_stages=k)` on ascend emits multi-buffering but no copy hoisting**: the loop body is `wait(MTE2→V,s) → vf(s) → wait(V→MTE3,s) → copy-out`, so per sub-tile `read + rotate + write` are serial in the instruction stream and the wall is their sum minus the store/next-read overlap. | `profiles/src/RoPEFwdOp_baseline_phi-2-query-only-bfloat16.cce` lines 108–122; `r10-full` (+2.7%) and `r10-peel` (±0) both follow from it | `python perf_opt/experiments/mkvar10.py full; python perf_opt/experiments/bench_one.py --module RoPEFwdOp_r10_full.py --workload phi-2-query-only-bfloat16 --dump-src` |
| VP-R10-2 | D | **phi-2's cos/sin gather = 2.9 µs of vector-pipe time but only ≈0.5 µs of wall** (5.03 → 2.15 vec with `_SKIP_TBL=1`): it is already mostly hidden, so "hide the gather behind a DMA" cannot pay (measured: peel ±0%, full +2.7%). | §2 table; `r10-notbl` vs baseline `PipeUtilization` | `python perf_opt/experiments/mkvar10.py notbl; python perf_opt/experiments/ab_pipe.py --arms RoPEFwdOp_baseline.py RoPEFwdOp_r10_notbl.py --rounds 1` |
| VP-R10-3 | P | **The SIMT/SimtVF lane is capped at 8 B on this backend**: `T.vectorized(8)` over bf16 is re-split into 2 × `uint2` and the mapping drops to half the lanes. Consequence: a data-dependent gather's access count is fixed at `elements × 2 B / 8 B`, and any "wider lane" variant (`gmin`/`tv8`/`tv16`/`tv8w`) wins nothing. | emitted `RoPEFwdOp_r10_tv8w_phi-*.cce` (`threadIdx.x < 18`, 2 × 2 × `uint2`); `r10-tv8w` +0.99% | `python perf_opt/experiments/mkvar10.py tv8w; ... --dump-src` |
| VP-R10-4 | P (reverse) | **A 7 µs kernel's production report cannot resolve <2%**: report-to-report σ ≈ 1.5–1.8% (median of 10 launches each), so ≥15 interleaved pairs are needed for a 1% claim; with 5 reports the median and mean of the *same* two artifacts can disagree in sign. Quote medians AND means, or raise `TILEOPS_MSPROF_LAUNCH_COUNT`. | §1 noise table; tg96 −1.48% median / +0.54% mean | no code |
| VP-R10-5 | D | **phi-2 rotation is at 7 SIMD ops per head-row** (`vlds_unpack`, `vcvt→f32`, `vselr`, `vmul`, `vmula`, `vcvt→bf16`, `vsts_pack`, ≈2 cycles each ⇒ 8.1 ns/head-row ⇒ 4.7 µs of the 5.0 µs vec time); one instruction removed would be ≈14% of vec. Removing one requires 2 heads per 64-lane register, which needs a packed UB layout that the DMA cannot produce for an 80-column head. | §2 vec breakdown; `PL-950-simd-rope-pair-rotate.py` ("~2 cycles per instruction"); round-9 `pair`/`b16` failures | round-9 `perf_opt/experiments/mkpair.py`, `mkb16.py` |

---

## 8. Deliverables and environment

- `perf_opt/RoPEFwdOp.py` — sha `9d97a054…` (**= baseline bytes**, no adopted change)
- `perf_opt/RoPEFwdOp_baseline.py` — the read-only A/B object
- candidates: `perf_opt/RoPEFwdOp_r10_{tg96,peel,full,tv8w,tv8w96,notbl}.py`, generators
  `perf_opt/experiments/{mkvar10.py,ab_prod.py,ab_pipe.py,bench_prod.py,bench_one.py,pipe.py,msprof_util.py,emit_records10.py}`
- data: `perf_opt/perf_records.jsonl` (20 rows), `perf_opt/workload_inventory.json`,
  `perf_opt/profiles/{ab_*.json,screen_*.json,src/*.cce,experiments/*,prod/*}`
- logs: `perf_opt/logs/report/` (production report stdout), `perf_opt/logs/l0/`
- the installed package kernel `tileops/.../perf_opt/_rope_positions_kernel.py` was restored to
  sha `9d97a054…` after the A/B swaps (verified); `/tmp/tileops_msprof_*` removed.
