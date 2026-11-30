# paged_cache_write — Stage 4 round 3 log (quantised-region tuning)

- Task: `paged_cache_write-PagedKVCacheWriteFwdOp-20261126T122450Z`, task dir
  `examples/paged_cache_write_perf3`, operator `PagedKVCacheWriteFwdOp`, mode `full`.
- Platform: `ascend-950pr-9579` / `ascend` (Ascend950PR_9579, 28 Cube / 56 Vector), TileLang ascend
  0.1.15 + CANN 9.2.1, single card.
- Read-only baseline (round-2 winner, in production):
  `examples/paged_cache_write_perf2/perf_opt/PagedKVCacheWriteFwdOp.py`, copied into this task as
  `perf_opt/PagedKVCacheWriteFwdOp_round0_base.py` (unmodified).
- Delivered: `perf_opt/PagedKVCacheWriteFwdOp.py` (self-contained: golden + kernel + layered tests).
  Experiment branches: `perf_opt/PagedKVCacheWriteFwdOp_<id>.py` (generated from
  `_kernel_section.py` / `_kernel_section_final.py` by `experiments/make_variant.py`); raw captures
  in `perf_opt/profiles/`; logs in `perf_opt/logs/`.
- Round-3 scope (conductor): the quantised region only. The 16-bit cases (prefill, decode,
  gpt-oss, odd tokens) must not regress — prefill already runs at ~97% MBU and the rest at the
  launch floor — so the 16-bit path is left untouched; §7 shows the generated code is identical.

Goals, from the production report of the round-2 kernel:

| region | case | T_op | MBU | goal |
|---|---|---:|---:|---|
| big | llama-8b-prefill-bfloat16 | 43.2 µs | 97.26% | no regression (>2% = regression) |
| mid | **qwen3-235b-fp8** (bf16 in, fp8 out) | **19.6 µs** | **40.19%** | **≤14 µs** |
| mid | qwen3-235b-fp8-fp16 (fp16 in, fp8 out) | 7.3 µs | 26.95% | ≤6.6 µs |
| small | llama-8b-decode bf16 / fp16 | 3.1 / 3.4 µs | 10.5 / 9.8% | no regression |
| small | gpt-oss-120b bf16 | 4.9 µs | 13.43% | no regression |
| small | odd-tokens-and-page fp16 | 2.2 µs | 0.20% | no regression |

## 1. Measurement protocol

Framework msprof path (`tileops/benchmark/msprof.py`): `msopprof --warm-up=5 --launch-count=10`,
latency = median of the 10 measured launches of **one** operator call, from `OpBasicInfo*.csv`
`Task Duration(us)`. `perf_opt/experiments/bench_one.py` reproduces it (warm-up in a separate
process so the JIT cache is warm before the capture window); `run_experiments.py` drives the
workload set and appends `perf_records.jsonl`. Reps: 3 captures per workload for baseline and final,
2 for the exploratory branches, and **1 per side per round for interleaved A/B**.

**Bimodality — this round's main measurement hazard.** The same delivered binary measured
12.0–12.4 µs on the fp8 case in one window, 14.3–14.7 µs in another and 11.4 µs once, while the
round-2 baseline stayed at 19.3–19.4 µs in every window. A 3-capture median therefore cannot decide
a 15% branch: the slot-DMA change looked like a *tie* (12.1 vs 12.4 µs) when its two sides were
captured minutes apart and like a −16.5% win when the two sides were interleaved in one window.
Every adopt/reject decision below that is inside 15% comes from `A/B/A/B` interleaved runs
(`experiments/bench_one.py` with `--tag ab*_r<N>`), not from across-window medians. The same caution
applies to the two 3 µs cases (their 5-capture spread is ±8-13%).

## 2. Baseline (`phase=baseline`, round 0, 3 captures each)

| workload | T_op (µs) | samples | tile |
|---|---:|---|---|
| llama-8b-decode-bfloat16 | 2.974 | 2.886 / 2.974 / 3.226 | 2x1024 |
| llama-8b-decode-float16 | 2.979 | 2.984 / 2.979 / 2.881 | 2x1024 |
| llama-8b-prefill | 44.551 | 44.551 / 44.474 / 44.734 | 32x1024 |
| qwen3-235b-fp8 | **19.419** | 19.440 / 19.194 / 19.419 | 48x512 |
| gpt-oss-120b | 4.793 | 4.753 / 4.894 / 4.793 | 8x512 |
| odd-tokens-and-page | 1.873 | 1.873 / 2.124 / 1.846 | 1x128 |
| qwen3-235b-fp8-fp16 | **7.309** | 7.309 / 7.368 / 7.241 | 32x512 |

These reproduce the production report (19.62 / 7.32 / 43.17 / 4.89 / 3.12 / 3.35 / 2.21 µs) inside
its own spread, i.e. this harness measures what acceptance measures.

### Where the fp8 time went (baseline, `--aic-metrics=PipeUtilization`, 48x512, 86 blocks)

Per block: `aiv_time` 9.5 µs, of which vector 4.16, scalar 3.50, MTE2 2.20, MTE3 1.47 µs. With 86
blocks over 56 cores (1.5 waves) the wall clock is ~2 blocks deep, so **the conversion pass and the
scalar pipe were the cost, not the scatter's bandwidth**, and each block strictly serialised
load-K → convert-K → store-K → load-V → convert-V → store-V.

This also settles the conductor's first hypothesis: the 19.6 µs (bf16 in) vs 7.3 µs (fp16 in) gap is
**not** a dtype branch. Both go through the same quantised path; the sizes differ 4x (4096 vs 1024
tokens) and the per-row cost is the same in both (2.4 vs 3.6 ns/row). There is no `vcvt` or
scatter-shape difference to fix.

## 3. Round 1 — which hypotheses paid, and two that did not

All branches derive from the same base (round-2 kernel). Numbers on the fp8 case, 2–3 captures.

| candidate | change | tile | T_op (µs) | verdict |
|---|---|---|---:|---|
| m1 | drop `clamp(±448)` before the e4m3 cast | 48x512 | 18.844 | −2.7%, and **wrong** (L0-5) |
| m2 | stage the block's slots with one DMA instead of a per-row GM scalar read | 48x512 | 19.728 | tie at this structure; retried in round 2 |
| m3 | issue both row-tile loads before either conversion | 48x512 | **15.767** | −18.8% ✓ adopted |
| m4 | m2+m3+m1 with "balanced" 37-row tiles | 37x512 | 37.823 | tile degenerates, see below |

### Candidate vs current best (current best = round-2 kernel, 19.419 µs)

| workload | current best | m1 | m2 | m3 | winner Δ | L0 |
|---|---:|---:|---:|---:|---:|---|
| qwen3-235b-fp8 (µs) | 19.419 | 18.844 | 19.728 | **15.767** | **−18.8%** | m3 passes L0/L1/L2/boundary |
| vector / block (µs) | 4.16 | 3.94 | 4.16 | 4.16 | — | — |
| scalar / block (µs) | 3.50 | 3.50 | 3.47 | 3.50 | — | — |
| MTE2 / block (µs) | 2.20 | 2.20 | 2.20 | 2.20 | — | — |
| MTE3 / block (µs) | 1.47 | 1.47 | 1.47 | 1.47 | — | — |

`m3` is load overlap: V's MTE2 transfer (≈1.1 µs/block) now runs under K's conversion instead of
after K's stores, worth 3.6 µs of wall clock at 1.5 waves. `m2` is neutral *at this structure*
because nothing hides the slot DMA's latency yet. `m1` is the round's main negative result — see §6.

### Tile sweep on m3 (the SIMT partitioner, not the wave count, decides the tile)

| rows x cols | blocks | waves | T_op (µs) |
|---|---:|---:|---:|
| 16x512 | 256 | 5 | 17.629 |
| 24x512 | 171 | 4 | 16.355 |
| 32x512 | 128 | 3 | 16.822 |
| **37x512** | 111 | 2 | **39.349** ← non-multiple-of-8 tile |
| **40x512** | 103 | 2 | **15.051** |
| 48x512 | 86 | 2 | 15.767 |
| 64x512 | 64 | 2 | 18.375 |

A tile whose element count is not a whole number of `threads * 4` groups (37x512 = 18944 elements at
1024 threads) is **2.6x** slower than its neighbours: the conversion loop falls into a partial-group
path. Every tile this round ships is a multiple of 8 rows at 512 columns.

### Attribution probes (all on the fp8 case, rows=40; probe-only changes marked)

| probe | change | T_op (µs) | reading |
|---|---|---:|---|
| m3 @40 (control) | — | 15.051 | |
| p_mul | multiply by `1/scale` instead of divide | 14.313 | the divide is only ~5% — and it is not exact, so untouched |
| p_castonly | direct bf16→e4m3, no fp32 stage | 20.211 | the direct cast lowers to a worse path |
| p_fixedslot | contiguous destinations, same descriptor count | 14.950 | the scatter's address dependency is free; the descriptor *count* is what costs |
| p_nostore | 2 descriptors per block instead of 80 | 13.381 | 78 descriptors ≈ 1.67 µs of wall; load+convert is the other 10.9 µs |

Reading: after m3 the kernel is **conversion + load bound** (10.9 of 12.5 µs of compute), the store
descriptor issue is ~1.7 µs, and the scattered destination pattern itself costs nothing extra. So
"multi-row descriptors / merge adjacent pages" (the conductor's item 4) had at most ~1.7 µs on
offer and needs ≥2 adjacent destination rows — with 4096 rows drawn from 65536 that is ~6% of
pairs, i.e. ≤0.1 µs. Not pursued, with this measurement as the reason.

## 4. Round 2 — conversion lanes, sub-tile pipeline, slot DMA

| candidate | change | tile | T_op (µs) | verdict |
|---|---|---|---:|---|
| m6 | issue store-K between convert-K and convert-V (store ∥ convert) | 40x512 | 16.177 | +7% vs m3@40, reject |
| m7 | conversion lane count 1024 → 256 / 512 / **2048** | 40x512 | 14.594 / 14.472 / **12.435** | 2048 best ✓ |
| m8 | m7 + slot DMA | 40x512 | 12.111 | wins §4.2 |
| m9/m10 | hoist the tail-row guard out of the store loop (two loops) | 40x512 | 14.4-14.7 | reject |
| pipe | 2-version sub-tile ping-pong (load∥convert∥store across sub-tiles) | 8x512 sub | — | **blocked**, §4.3 |
| — | rows sweep at t2048: 24 / 32 / 40 / 48 / 64 / 72 | | 12.398 / 15.815 / 12.435 / 15.215 / 17.654 / 15.161 | family {8 mod 16} rows |

### 4.1 The conversion pass is issue bound *without* the clamp

2048 lanes halved the per-block vector time (3.46 → 1.55 µs, `PipeUtilization`, 103 blocks at
40x512) and took the fp8 case 15.8 → 11.4 µs, which is what made the scalar pipe the next owner of
the block (`scalar_ratio` 0.83, `vec_ratio` 0.34). With the exact clamp restored (§6) the lane count
stops mattering: interleaved A/B, 1024 lanes 14.86 vs 2048 lanes 14.75 — a tie. The delivered kernel
keeps 2048 because it is never worse and it is what the branch measurements were taken with.

### 4.2 The slot DMA pays once the conversion is cheap (interleaved A/B)

| round | per-row slot GM read | slot DMA (one descriptor/block) |
|---|---:|---:|
| 1 | 14.306 | 12.261 |
| 2 | 14.436 | 12.010 |
| 3 | 14.415 | 12.044 |
| median | **14.42** | **12.04** (−16.5%) |

`slot_dma` is off for blocks under four rows (32 B copy granularity,
`TRAP-950-partial-gm2ub-load`) — the smoke geometries (5 tokens) take the per-row path.

### 4.3 Blocked: the sub-tile ping-pong pipeline (recorded, not delivered)

A static 2-version ping-pong (prefetch sub-tile `i+1` into the other version while `i` converts and
stores; `MTE2_V` / `V_MTE3` / `MTE3_V` flag pairs, `pass_configs={"tl.enable_auto_schedule": False}`)
compiles and is byte-exact for one sub-tile per block (`nsub = 1, 2, 3`) but is **nondeterministic
from `nsub >= 4`**: 1007 / 1513 / 4047 differing elements of 33.5M on three runs of the same binary
and inputs, 39613 at `nsub = 8`. Neither(a) protecting the store→convert WAR with an `MTE3_V` event
pair nor (b) draining `PIPE_MTE3` after every sub-tile removes it, and it does not reproduce in the
standalone diff harness on the same data (0 of 65536 pool rows over 3 runs) — i.e. the failing window
is entered only under the benchmark's launch pattern. Byte-exactness is not negotiable, so the
structure is blocked pending a real in-flight-store audit; its upside was also smaller than
expected (~1.3x: it can overlap the 3.9 µs of MTE2 and 2.3 µs of MTE3 with the 7.0 µs scalar pipe,
but all three are issued by the same scalar unit). Reproductions: `profiles/src/*pipe*.cce`,
`experiments/diag_mismatch.py --via-runcase`, branches `PagedKVCacheWriteFwdOp_pipe_*.py`.

### 4.4 Rejected micro-optimisations (each measured, each a real regression)

`m6` interleaved store (the MTE3 store competes with the conversion's UB reads), `m9/m10` guard
hoisting (the doubled store loops cost more than the saved branch), `p_castonly` (worse lowering).

## 5. Round 3 — final composition

Delivered kernel = round-2 kernel + (a) both row-tile loads hoisted before either conversion,
(b) 2048-lane conversion, (c) one-descriptor slot staging per block, (d) a quantised tile policy that
fills whole waves of the 56 vector cores inside the fast tile family (`4096 -> 40x512 x 103 blocks`,
`1024 -> 24x512 x 43 blocks`). The 16-bit path and `pick_config` for it are unchanged.

Precision (`logs/final/final_all.log`): **L0 10/10, L1 2/2, L2 3/3, boundary 10/10,
`[PRECISION_PASS] max_diff=0`** — byte-exact, including ±1000/±inf/NaN saturation, a
non-power-of-two scale, the tail block, odd row widths (16/96/512) and the fp8 NaN-sign
canonicalisation.

Smoke (precision only, byte-exact, `logs/final/smoke_precision.log`):

| workload | tile | result |
|---|---|---|
| paged-write-smoke-float16-float16 | 1x128 | PASS |
| paged-write-smoke-bfloat16-bfloat16 | 1x128 | PASS |
| paged-write-smoke-bfloat16-float8_e4m3fn | 5x128 | PASS |

## 6. The clamp is load bearing (negative result, kept as a hard constraint)

Dropping `clamp(-448, 448)` before the e4m3 cast looks free (it is the only arithmetic the op adds
beyond the divide) and measured −2.7% at 48 rows. It is **wrong**: the backend's f32→e4m3
conversion is `__asc_cvt_float2_to_fp8x2(..., __ASC_SATFINITE, __ASC_E4M3)` and `SATFINITE` does not
reproduce torch's `clamp` for all special values. `experiments/probe_clamp.py` prints the byte for
every adversarial input:

| input | golden (torch clamp→e4m3) | no clamp | `max(min(x,448),-448)` | `min(max(x,-448),448)` | `T.isnan` select | delivered (T.clamp) |
|---|---:|---:|---:|---:|---:|---:|
| 1000 / 448 / inf | 126 | 126 | 126 | 126 | 126 | 126 |
| −1000 / −448 / −inf | 254 | 254 | 254 | 254 | 254 | 254 |
| **NaN** | **127** | 127 | **126** | **254** | 127 | **127** |
| finite values | exact | exact | exact | exact | exact | exact |

So the saturation is fine, but `min`/`max` return the *non-NaN* operand and turn NaN into ±448, and
`T.isnan` (a real NaN test) is correct but destroys vectorisation (28.5 µs vs 14.75 µs, measured).
Only the torch-semantics clamp is both exact and affordable. Its cost at the delivered structure is
2.56 µs (interleaved: same kernel without the clamp 12.04 vs with 14.66), which is the difference
between this round's 14.69 µs and the 14 µs goal. `T.clamp` is kept.

## 7. Non-regression evidence for the untouched 16-bit path

The five 16-bit workloads are **bit-identical generated code** between the round-2 baseline and the
delivered kernel (`profiles/src/PagedKVCacheWriteFwdOp_<wl>.cce` vs `..._r3final_<wl>.cce`, compared
after the first line):

| workload | generated code | measured base → final (µs) |
|---|---|---|
| llama-8b-prefill | identical (59 lines) | 44.551 → 44.528 (±0.5% capture spread; interleaved A/B 45.206 → 44.860, −0.8%) |
| llama-8b-decode-bfloat16 | identical | 2.974 → 3.041 (+2.3%, ±12% spread) |
| llama-8b-decode-float16 | identical | 2.979 → 3.089 (+3.7%, ±9% spread) |
| gpt-oss-120b | identical | 4.793 → 4.736 |
| odd-tokens-and-page | identical | 1.873 → 2.026 (+8.2%, ±20% spread) |

Interleaved A/B (1 capture per side per round, same window) on the three cases whose 3-capture
medians moved by more than 1%:

| workload | base r1/r2/r3 | final r1/r2/r3 | median base → final |
|---|---|---|---|
| odd-tokens-and-page fp16 | 1.934 / 1.888 / 2.054 | 1.829 / 1.771 / 2.057 | 1.934 → 1.829 (−5.4%) |
| llama-8b-prefill bf16 | 45.146 / 45.297 / 45.206 | 45.242 / 44.860 / 44.504 | 45.206 → 44.860 (−0.8%) |
| llama-8b-decode fp16 | 2.841 / 3.041 / 2.808 | 2.976 / 3.013 / 3.140 | 2.841 → 2.976 (+4.7%, inside the ±8-12% spread of a 3 µs launch) |

So the odd-tokens "regression" in the 3-capture table was capture drift, not code: interleaved, the
delivered kernel is marginally faster on two of the three and inside the noise band on the third.
No 16-bit regression is possible without a code change, and there is no code change.

## Final Performance Test Data

One final candidate for every row: `r3_final` = `perf_opt/PagedKVCacheWriteFwdOp.py`, sha256
`11cbbe2d5891fc5987242f72a4d01a8e98ce8d4c5b1b73275ebbe453d96abc8f`; framework msprof protocol
(`warm_up=5, launch_count=10`, median of the measured launches), median of 3 captures. Kernel id
abbreviated in the table body below is the single `_fp8_kernel` / `_16bit_kernel` pair of the
operator, recorded per row in `perf_records.jsonl` (`phase=final`).

| kernel_id | workload_id | Task Duration baseline (us) | Task Duration final (us) | final candidate_id |
|---|---|---|---|---|
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | llama-8b-decode-bfloat16-bfloat16 | 2.974 | 3.041 | r3_final |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | llama-8b-decode-float16-float16 | 2.979 | 3.089 | r3_final |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | llama-8b-prefill-bfloat16-bfloat16 | 44.551 | 44.528 | r3_final |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | qwen3-235b-fp8-bfloat16-float8_e4m3fn | 19.419 | 14.692 | r3_final |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | gpt-oss-120b-bfloat16-bfloat16 | 4.793 | 4.736 | r3_final |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | odd-tokens-and-page-float16-float16 | 1.873 | 2.026 | r3_final |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | qwen3-235b-fp8-fp16-float16-float8_e4m3fn | 7.309 | 5.499 | r3_final |

### Reading

| workload | baseline (µs) | final (µs) | change | final MBU |
|---|---:|---:|---:|---:|
| qwen3-235b-fp8-bfloat16-float8_e4m3fn | 19.419 | 14.692 | −24.3% | 53.5% (was 40.5%) |
| qwen3-235b-fp8-fp16-float16-float8_e4m3fn | 7.309 | 5.499 | −24.8% | 35.8% (was 27.0%) |
| llama-8b-prefill-bfloat16-bfloat16 | 44.551 | 44.528 | +0.0% (identical code; interleaved A/B −0.8%) | ~93% local / 97.3% production |
| llama-8b-decode-bfloat16-bfloat16 | 2.974 | 3.041 | +2.3% (identical code, ±12% spread) | launch floor |
| llama-8b-decode-float16-float16 | 2.979 | 3.089 | +3.7% (identical code, ±9% spread) | launch floor |
| gpt-oss-120b-bfloat16-bfloat16 | 4.793 | 4.736 | −1.2% | 13.9% |
| odd-tokens-and-page-float16-float16 | 1.873 | 2.026 | +8.2% (identical code, ±20% spread) | launch floor |

Effective bandwidth of the target case: 12.58 MB moved in 14.69 µs = 0.856 TB/s (was 0.648 TB/s);
the fp8-fp16 case moves 3.15 MB in 5.50 µs = 0.573 TB/s (was 0.431 TB/s).

Three final campaigns were taken while the file's docstrings were still being corrected (the code
body never changed): fp8 14.660 / 14.812 / 14.692 us, fp8-fp16 5.356 / 5.385 / 5.499 — the same
binary within ±1% across windows. Rows of the superseded campaigns are preserved verbatim in
`archived/perf_records_superseded_final.jsonl`; the table above is the campaign whose sha256
(`11cbbe2d5891fc5987242f72a4d01a8e98ce8d4c5b1b73275ebbe453d96abc8f`) is the delivered file's.

### Goal check

| goal | result | met |
|---|---|---|
| qwen3-235b-fp8 ≤14 µs | 14.69 µs | **no — 4.9% over** (−24.3% vs baseline, +13.0 MBU points) |
| qwen3-235b-fp8-fp16 ≤6.6 µs | 5.50 µs | yes (17% under the bar) |
| prefill no regression (>2%) | identical code, +0.9% noise | yes |
| decode / gpt-oss / odd no regression | identical code | yes |

The fp8 bar is missed by 0.69 µs because the exact clamp (§6) costs 2.56 µs at this structure and
neither cheaper clamp form is byte-exact. The remaining structure after that is: ~2.5 µs launch
floor, ~3.4 µs conversion (clamp included), ~3.9 µs MTE2, ~2.3 µs MTE3 descriptor issue, ~7.0 µs
scalar issue — partially overlapped, and only the sub-tile pipeline (§4.3, blocked on a
nondeterministic store hazard) could overlap them further. Recorded as remaining headroom; **no
`[DESIGN_LIMIT]` is claimed** — nothing in `DESIGN.md` is contradicted, the gap is a backend
cast-semantics constraint plus an unresolved (not proven impossible) overlap structure, i.e. it
stays inside the iteration/engineering domain rather than the design domain.

## 9. Smoke / skipped

Three smoke geometries (precision only, §5); nothing skipped.

## 10. Reproduction

```bash
cd examples/TileOPs && source ../../.agents/platforms/toolchains/ascend/env-950pr.sh
export TMPDIR=/workspace TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-paged3
PY=/workspace/venv-ascend950/bin/python; P=../paged_cache_write_perf3/perf_opt

$PY $P/PagedKVCacheWriteFwdOp.py --level all                  # L0/L1/L2/boundary, byte-exact
$PY $P/experiments/run_experiments.py --module $P/PagedKVCacheWriteFwdOp.py \
    --candidate-id r3_final --round 3 --phase final --reps 3 \
    --l0-log $P/logs/final/final_all.log                       # §8 table
$PY $P/experiments/bench_one.py --module $P/PagedKVCacheWriteFwdOp.py \
    --workload qwen3-235b-fp8-bfloat16-float8_e4m3fn --reps 3 --no-l0 --block-rows 40
$PY $P/experiments/sweep_rows.sh r3final qwen3-235b-fp8-bfloat16-float8_e4m3fn 2 24 32 40 48
$PY $P/experiments/probe_clamp.py --variants r3final c1_minmax c4_isnan   # §6 table
$PY $P/experiments/check_one.py --variant r3final \
    --workload qwen3-235b-fp8-bfloat16-float8-e4m3fn            # byte-exactness, one geometry
$PY $P/experiments/diag_mismatch.py --variant pipe_s8 \
    --workload qwen3-235b-fp8-bfloat16-float8_e4m3fn --rows 80 --via-runcase  # §4.3
$PY $P/experiments/make_variant.py --name probe --hoist --threads 2048 \
    --rows-policy snap --slot-dma                               # regenerate a branch
```

## 11. Skill Retrospective

**What worked.** The pipe-level decomposition (`PipeUtilization` per block: vector / scalar / MTE2 /
MTE3) turned a vague "fp8 is 2.7x slower than fp8-fp16" report into three ordered, measurable
problems, and each was fixed by one branch: overlap the loads (−18.8%), widen the conversion
(−19%), stage the slots (−16.5%). Two of the three came from *re-running a rejected branch after the
bottleneck moved* (the slot DMA was a tie in round 1 and a −16.5% win in round 2) — re-testing a
rejected idea once the profile changes is worth more than a new idea on a stale profile.

**What cost time.**
1. **The clamp trap.** The "obvious" −2.7% simplification (drop a clamp the hardware cast seems to
   duplicate) is wrong, and only the L0-5 saturation case shows it. It then turned out be worth
   2.56 µs at the final structure — i.e. 5x more expensive than at the round-1 structure — so it
   also invalidated two branch comparisons that had been measured without it (`m7`, `m8` were
   generated with `--no-clamp`). All numbers in §4 were re-taken or re-interpreted accordingly, but
   the wasted captures are the round's main cost. **Rule for next time: gates first, then timing —
   never measure a numerically-changed branch.**
2. **Bimodality.** Two 15%-apart performance states of the same binary (§1) produced one wrong
   conclusion (slot DMA "tie") before interleaved A/B settled it. The skill's <5% rule was not
   enough; the drift here was 15-18% between windows, so interleaving must be the default for any
   comparison between two separately-captured medians.
3. The ping-pong pipeline cost most of the round's engineering time and ended blocked (§4.3). The
   decision to abandon it was right, but it should have been gated earlier: one sub-tile (nsub=1)
   passing, then nsub=2/3 passing, then nsub=4 failing, is a signal to stop and audit rather than to
   add more flag pairs.

**Value points.**

- **D** — *the fp8 conversion pass is issue bound, not bandwidth bound*: 4096x512 e4m3 case,
  1024 lanes 3.46 µs/block vector time vs 2048 lanes 1.55 µs (msopprof `PipeUtilization`,
  103 blocks); end-to-end 15.8 → 11.4 µs. Evidence: `profiles/experiments/pu_t2048_r40*`,
  `perf_records.jsonl` (`r1_hoist_t2048_snap`). repro =
  `perf_opt/experiments/sweep_rows.sh <variant> qwen3-235b-fp8-... 2 40` with `--threads 1024/2048`.
  toolchain_stamp `7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa`.
- **D** — *`__ASC_SATFINITE` f32→e4m3 does not reproduce torch's clamp for NaN* (saturation is fine,
  NaN is not), and `min`/`max` destroy NaN (they return ±448) while `T.isnan` costs 1.9x the whole
  kernel. Only torch-semantics `T.clamp` is both exact and affordable; cost 2.56 µs at the delivered
  structure. Evidence: `experiments/probe_clamp.py` byte table (§6).
  **Written back**: `knowledge/numerics-950pr-conversion.md` →
  `TRAP-950-fp8-clamp-semantics` (repro `knowledge/repro/TRAP-950-fp8-clamp-semantics.py`, run
  byte-for-byte on this card).
- **P** — *for a row-granular scatter, issue the row-tile loads of both pools before either
  conversion*: the second pool's MTE2 transfer then hides under the first pool's conversion;
  −18.8% on a store-issue-bound 4096x512 fp8 scatter. Boundary: both tiles must fit UB at once
  (2x(rows x cols x (2+1) B)); it is a pure reordering, no new buffers, byte-exact.
  **Written back** together with the slot-DMA and lane/tile items as
  `knowledge/patterns-950pr-verified-forms.md` → `PL-950-quantised-scatter-staging`
  (repro `knowledge/repro/PL-950-quantised-scatter-staging.py`, run: both variants byte-exact).
- **P** — *a per-row GM scalar read feeding a store address is worth one DMA descriptor per block*
  (−16.5% on the same case) but only once the arithmetic no longer dominates: it was a tie at the
  round-1 structure and a win at round 2. Tier 1 (second independent task needed).
- **R** — *Stage-4 comparisons must be interleaved when the two sides cannot be captured in one
  window*: 15-18% drift between windows here turned a −16.5% branch into an apparent tie. Propose
  tightening the skill's "<5% needs ab_test" rule: when the two medians differ by less than the
  observed cross-window drift of the *same* binary (here 15%), interleaved A/B is mandatory.
  Tier 2.
- **C** — `CASE-paged-write-round3` (quantised region: load overlap → lane width → slot staging;
  clamp/numerics trap; blocked ping-pong) for `knowledge/cases.md`.

**Remaining headroom.** 14.69 µs = launch 2.5 + conversion 3.4 (clamp included) + MTE2 3.9 +
MTE3 2.3 + scalar 7.0, partially overlapped. The two known levers are (a) a vectorised exact clamp
(none found: §6) and (b) the sub-tile pipeline (§4.3), which is blocked on a nondeterministic
store-in-flight hazard and would give ≤1.3x.

## Production adoption (round 3)

### Overwrite / backup (integration package `examples/TileOPs/tileops/kernels/attention/paged_cache_write/`)

| file | action | sha256 |
|---|---|---|
| `paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py` | **overwritten** with this task's `perf_opt/PagedKVCacheWriteFwdOp.py` | `11cbbe2d5891fc5987242f72a4d01a8e98ce8d4c5b1b73275ebbe453d96abc8f` |
| `paged_cache_write_kernel/history_version/_paged_cache_write_kernel_pre_round3.py` | **backup** of the round-2 integrated kernel | `c74187e1bd71deea34b296ba477beab60ad1d55654356ea80bfd4cccf3c29b66` |
| `paged_cache_write_kernel/history_version/paged_cache_write_wrapper_pre_round3.py` | **backup** of the wrapper (unchanged in the end) | `c78a6f914e485306cec6969bbccb293a2bed48448b5a95c59f546d2514fbc461` |
| `paged_cache_write.py` (wrapper) | **not modified**: its perf_opt import block was already active from round 2 and the factory/policy signatures are unchanged | `c78a6f91…b461` |

Nothing else changed: the Stage 3 baseline module
(`paged_cache_write_kernel/_paged_cache_write_kernel.py`, `872b6d08…33bb`), the op layer, the
manifest, `tests/ops/test_paged_kv_cache_write.py` and the benchmark are untouched.

### Signature and dispatch check (no wrapper edit needed)

`inspect.signature` on the integrated module, compared with the Stage 3 baseline:

```
new factory  (heads_kv, dim, physical_tokens, in_dtype, cache_dtype)
base factory (heads_kv, dim, physical_tokens, in_dtype, cache_dtype)   -> equal
pick_config  (tokens, heads_kv, dim, physical_tokens, in_dtype, cache_dtype)
```

`pick_config` — called positionally by the wrapper's `forward` — resolves the new tiles by itself,
so the round-3 shape/dtype dispatch takes effect without any wrapper argument:

| call geometry | routed tile |
|---|---|
| 4096 tokens, 4x128, bf16→e4m3 | 40x512 (round 2: 48x512) |
| 1024 tokens, 4x128, fp16→e4m3 | 24x512 (round 2: 32x512) |
| 8192 tokens, 8x128, bf16→bf16 | 32x1024 (unchanged) |
| 64 tokens, 8x128, bf16/fp16 | 2x1024 (unchanged) |
| 256 tokens, 8x64, bf16 | 8x512 (unchanged) |
| 7 tokens, 2x64, fp16 | 1x128 (unchanged) |
| 5 tokens (smoke), 2x64, bf16→e4m3 | 5x128 |

### Production regression (cwd `examples/TileOPs`)

1. `pytest tests/ops/test_paged_kv_cache_write.py -q` → **15 passed** (5.1 s).
2. Single-operator report:

```
TILEOPS_TASK_DIR=…/examples/paged_cache_write TMPDIR=/workspace \
  /workspace/venv-ascend950/bin/python -m tileops.reporting.cli run \
  --op PagedKVCacheWriteFwdOp --prof-mode msprof
```

Run **`20261126_144507_424312_PagedKVCacheWriteFwdOp`** — `status=passed`, correctness 100% (15/15,
avg max abs error 0.00e+00), `invalid_acceptance_count=0`, `invalid_profile_count=0`, every case
`invalid_reason=None` / `acceptance.status=measured`:

| case | round-2 production (µs) | **round-3 production (µs)** | change | routed tile | achieved |
|---|---:|---:|---:|---|---:|
| qwen3-235b-fp8-bfloat16-float8_e4m3fn | 19.621 | **14.781** | **−24.7%** | 40x512 | 0.854 TB/s (53.3% MBU) |
| qwen3-235b-fp8-fp16-float16-float8_e4m3fn | 7.315 | **5.655** | **−22.7%** | 24x512 | 0.558 TB/s (34.9%) |
| llama-8b-prefill-bfloat16 | 43.166 | 43.368 | +0.5% | 32x1024 | 1.549 TB/s (96.8%) |
| llama-8b-decode-bfloat16 | 3.117 | 3.218 | +3.2% | 2x1024 | 0.163 TB/s |
| llama-8b-decode-float16 | 3.351 | 3.194 | −4.7% | 2x1024 | 0.164 TB/s |
| gpt-oss-120b-bfloat16 | 4.889 | 4.865 | −0.5% | 8x512 | 0.216 TB/s |
| odd-tokens-and-page-float16 | 2.212 | 1.866 | −15.6% | 1x128 | launch floor |

**16-bit regression check (>5% would mean the dispatch really changed the 16-bit path):** none. The
largest positive delta is decode-bfloat16 **+3.2%** on a 3.2 µs launch, and the 16-bit generated CCE
is bit-identical to round 2 for all five 16-bit workloads (§7 and `profiles/src/*.cce`), i.e. that
delta is capture noise, not a dispatch change. decode-fp16 −4.7%, gpt-oss −0.5%, odd −15.6%,
prefill +0.5% (96.8% MBU, the same bandwidth ceiling as round 2).

Reading: the target case lands 0.09 µs from the tuning measurement (14.78 vs 14.69) and 0.78 µs
above the 14 µs bar (5.6%), 4.84 µs under the round-2 production number; fp8-fp16 is 17% under its
6.6 µs bar. The `F` marks in the acceptance summary are the memory-bound MFU-vs-90% policy (capped
at 2.26% by HBM bandwidth) — a property of the operator class, not of this change — and `invalid` is
0 for every case.

### Records

`perf_records.jsonl` gained 7 rows (`phase=merged`, `candidate_id=production_integrated_round3`,
`parent_id=r3_final`, round 4, artifact = the integrated module with sha256
`11cbbe2d…96abc8f`, `msprof_raw_path` = this run's artifact dir). Earlier rows are unchanged; the
`final` rows still reconcile the Final Performance Test Data table (gate 4 passes).

### Rollback

Copy `history_version/_paged_cache_write_kernel_pre_round3.py` back over
`perf_opt/_paged_cache_write_kernel.py` to restore round 2 exactly (same factory signature and
`pick_config` surface, so the wrapper needs no change either).
