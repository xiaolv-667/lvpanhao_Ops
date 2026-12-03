# MoEPermuteAlignFwdOp — Stage 4: launch-merge round

Task dir: `examples/moe_permute_align_perf4`
Deployed artifact under test (`inspect.getsourcefile` of the three `perf_opt/_make_*_kernel`
re-exports, then sha256 of that file): `examples/TileOPs/tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/moe_permute_align.py`
sha256 `6e20c1a4cbbf38cd5483bbbbf3c0f9d1a3081eaddbb3561e67aad478be68f5f7`.

Delivered: `perf_opt/MoEPermuteAlignFwdOp.py`, sha256
`437bc89a2c3dac257c1f39ceedc634dcf5b69709c0ee4df19566bb0d4e2cf89c`.

## 0. Round scope and verdict

The round was scoped as "consume the fixed cost of a multi-launch operator". Measuring how
many launches each case actually issues and where their time goes changed the diagnosis:

- the operator issues **2 launches** for `g_place == 1` (all `t1`/`t32` cases) and
  **3 launches** for `g_place > 1` (`t512`, `t4096`) — not ~4;
- launch dispatch overhead is only **~1.2–1.4 µs per launch**;
- the real "fixed cost" was **inside launch #1**: `T.fill` has no ascend lowering in this
  toolchain and falls back to a per-element scalar loop, worth a **constant ~4.0 µs of
  `aiv_scalar_time` per block** on all 12 workloads.

Replacing that fill with the SIMT lane form the same launch already uses (round 1, one
change, `T.fill` → vectorised store) **meets every target**:

| case | target | baseline | final | Δ |
|---|---:|---:|---:|---:|
| kimi-k2-t4096 | ≤ 24 µs | 27.324 | **21.574** | −21.0% |
| kimi-k2-t512  | ≤ 14 µs | 16.831 | **11.881** | −29.4% |
| kimi-k2-t1 / t32 | ≤ 9.5 µs | 11.060 / 11.685 | **6.500 / 6.879** | −41.2% / −41.1% |

All 12 manifest workloads improved (16.4%–45.6%), none regressed, L0 is 30/30 and a
tail-region semantic check the project L0 does not perform also passes (§3.2).

**Verdict: `TUNING_COMPLETED`.** Launch *count* was not reduced — §2 shows why it cannot be
for `t512`/`t4096` — but the per-launch fixed cost that the round was really about was found
and removed.

## 1. Performance Test Data

### 1.1 Measurement protocol

Platform metric only (`measurement`: `scope = kernel`, `unit = us`,
`raw_evidence_field = msprof_raw_path`): msprof kernel-only `Task Duration(us)`, summed over
every launch of **one** operator call. No NPU-event and no end-to-end timing.

Driver `perf_opt/moe_bench_one.py`: `msopprof --launch-count=<n> --warm-up=0
--aic-metrics=Roofline` around exactly one operator call, `n` derived from the variant's own
launch count for that geometry, median of 3 independent capture processes. The captured
per-launch `OpBasicInfo` / `PipeUtilization` artifacts are retained under
`perf_opt/profiles/experiments/`.

The deployed wrapper and the integration package were **not** modified: the candidate is
injected by patching the deployed module's three factory globals in a child process, which is
the same source swap the wrapper's `perf_opt` import block performs.

Workload classification: `bench_moe_permute_align.py` carries **no pytest marks**, so all 12
manifest rows are `tune`; there is no smoke case. Inventory: `perf_opt/workload_inventory.json`.

### 1.2 Launch structure (measured, not assumed)

| workload | launches | launch #0 (histogram + sentinel fill) | launch #1 (align; + placement when `g_place==1`) | launch #2 (placement) |
|---|---:|---|---|---|
| kimi-k2-t1 | 2 | 6.210 @ Block Dim 6 | 4.469 @ 6 | — |
| kimi-k2-t32 | 2 | 7.337 @ 6 | 4.348 @ 6 | — |
| kimi-k2-t512 | 3 | 7.764 @ 8 | 3.852 @ 7 | 5.099 @ 8 |
| kimi-k2-t4096 | 3 | 9.575 @ 56 | 9.993 @ 14 | 7.869 @ 56 |
| ds-v3-t1 | 2 | 7.397 @ 4 | 3.962 @ 4 | — |
| ds-v3-t32 | 2 | 7.046 @ 5 | 4.501 @ 5 | — |
| ds-v3-t512 | 3 | 8.409 @ 8 | 3.739 @ 5 | 5.506 @ 8 |
| ds-v3-t4096 | 3 | 9.028 @ 56 | 10.494 @ 12 | 6.736 @ 56 |
| qwen3-235b-t1 | 2 | 7.139 @ 2 | 3.722 @ 2 | — |
| qwen3-235b-t32 | 2 | 6.870 @ 3 | 4.513 @ 3 | — |
| qwen3-235b-t512 | 3 | 7.510 @ 8 | 3.467 @ 3 | 5.433 @ 8 |
| qwen3-235b-t4096 | 3 | 9.027 @ 56 | 9.717 @ 10 | 6.330 @ 56 |

(us, baseline, median of 3 captures; the launch split is read from the retained per-launch
msprof artifacts, not inferred.) `g_place` comes from `_align_plan`: 1 for every `t1`/`t32`
row, 8 for `t512`, 56 for `t4096`.

### 1.3 Diagnosis: launch #1 was 72% scalar, and it was not dispatch overhead

Per-block `PipeUtilization` of the **baseline** launch #0 (`aiv_time` / `vec` / `scalar` /
`mte2`, median over blocks):

| workload | aiv_time | vec | **scalar** | mte2 | launch #0 duration |
|---|---:|---:|---:|---:|---:|
| kimi-k2-t1 | 5.309 | 0.110 | **3.951** | 0.005 | 6.210 |
| kimi-k2-t32 | 5.764 | 0.076 | **4.118** | 0.005 | 7.337 |
| kimi-k2-t512 | 6.829 | 1.473 | **3.956** | 0.005 | 7.764 |
| kimi-k2-t4096 | 8.108 | 1.956 | **4.007** | 0.005 | 9.575 |
| ds-v3-t1 | 6.164 | 0.107 | **4.121** | 0.005 | 7.397 |
| ds-v3-t4096 | 7.706 | 1.978 | **4.024** | 0.005 | 9.028 |
| qwen3-235b-t1 | 5.679 | 0.364 | **4.179** | 0.005 | 7.139 |
| qwen3-235b-t4096 | 7.845 | 1.978 | **3.958** | 0.005 | 9.027 |

The scalar term is **3.95–4.18 µs on all 12 workloads**, invariant to block count (2…56),
`E_pad` (128/256/384), `numel` (8…32768) and `P` (8135…57023). The only per-block constant in
that launch is `T.fill(s_fill, numel)` over `FILL_TILE = 2048` int32: `tl.tileop.fill` has no
handler in `src/transform/lower_tile_op.cc` nor in the ascend codegen, so it lowers to a
per-element scalar loop — 2048 iterations, independent of every geometry. The histogram
rounds loop (1…5 rounds) and the `e_pad` clear (1…3 rounds) vary with the shape, so they do
not explain a constant 4 µs.

So the operator's "fixed overhead" was **in-kernel scalar degeneration**, ~2× larger than
the entire per-launch dispatch cost.

Share of the baseline T_op it represented, and the dispatch share for comparison
(`~1.3 µs × launches`, from `Task Duration − aiv_time` on each launch):

| workload | launches | scalar fill | dispatch | T_op | scalar share | dispatch share |
|---|---:|---:|---:|---:|---:|---:|
| kimi-k2-t1 | 2 | 3.951 | ~2.5 | 11.060 | **35.7%** | 22.6% |
| kimi-k2-t32 | 2 | 4.118 | ~2.4 | 11.685 | **35.2%** | 20.9% |
| kimi-k2-t512 | 3 | 3.956 | ~3.4 | 16.831 | **23.5%** | 20.2% |
| kimi-k2-t4096 | 3 | 4.007 | ~4.1 | 27.324 | **14.7%** | 15.0% |

The premise "t1/t32 are 10–12 µs with ~4 launches, so almost all of it is launch overhead" is
therefore right about the *magnitude* of removable cost but wrong about its location: those
cases issue 2 launches (~2.5 µs of dispatch) plus ~4.0 µs of scalar fill.

## 2. Which launches are dependent, and can they merge

| boundary | what crosses it | can it merge |
|---|---|---|
| #0 → #1 | `partial[g_place · E_pad]`: one histogram row per core; the align stage sums **all** `g_place` rows | only with a grid-wide barrier when `g_place > 1`. **Blocked.** |
| #1 → #2 | `cursor[g_place · E_pad]`: per-core cursor rows, whose values come from the *global* exclusive scan of every expert's padded count | strictly global. **Blocked.** |
| #0 → #2 (fill vs placement) | the sentinel fill must complete before any routed slot is overwritten | satisfiable **inside one block** by filling only `[total, P)` after the scan (§2.1). |

Evidence that no grid barrier exists is the same as measured in the sibling task
`examples/engram_gate_conv_bwd_perf4` (`perf_opt/probe_barrier.py`, quoted there in §2.a):
`T.sync_grid()` fails to lower on `target="ascend"`; `block_barrier` / `T.rs` /
`sync_block_*` are absent from the installed `tilelang.ascend.language`; the only exposed
cross-core flag `CrossCoreSetFlag<0>` was measured **not** grid-wide (8-block probe,
19/20 runs non-conforming). Atomics are excluded by the operator's determinism expectations
(the project's own `torch.equal`-style route comparison in `tests/ops/test_moe_permute_align.py`
pins `num_tokens_post_pad` and every block owner exactly).

### 2.1 The one merge that *is* available (and was not needed)

For `g_place == 1` — every `t1`/`t32` case — the histogram is produced by a single core and
placement is *already* fused into the align launch (`_AlignStageSplit._fused = g_place == 1`),
so the operator is already at 2 launches. The only cross-block relation left is fill-vs-place,
and that one is removable without a barrier: a single-block kernel can compute the scan first,
fill only `[total, P)` with the sentinel, and then place into `[0, total)` — no region is
written twice, so no cross-block ordering is needed at all. That would take `t1`/`t32` from 2
launches to 1.

It was **not implemented**: after round 1 those cases are at 5.85–6.88 µs against a 9.5 µs
target, so the merge would buy margin the target does not ask for, at the cost of a new
single-block code path. Recorded as a measured-feasible follow-up rather than shipped
unverified.

For `t512`/`t4096` the merge is **judged infeasible** (two global boundaries, no barrier).
What remains there is dispatch: after round 1, `t4096` is 4.19 + 9.88 + 7.51 = 21.57 µs over
3 launches, i.e. roughly 3.6–4.2 µs (17–19%) is dispatch ramp.

## 3. Round 1 — one change: vectorised sentinel fill

### 3.1 Branch and result

Single optimisation point: in `_compile_hist_fill`, replace

```python
T.fill(s_fill, numel)                      # no ascend lowering -> 2048-element scalar loop
```

with the SIMT lane form the same launch already uses (no lane guard needed because
`FILL_TILE` is a multiple of `_THREADS`):

```python
with T.SimtVF(threads=_THREADS):
    for k in T.serial(FILL_TILE // _THREADS):
        for j in T.Parallel(_THREADS):
            s_fill[k * _THREADS + j] = numel
```

Nothing else changed; the histogram, the fill loop bounds, the align stage and the placement
are byte-identical to the deployed source.

### 3.2 Correctness

- **Project L0** (`tests/ops/test_moe_permute_align.py`, run against the candidate):
  **30 passed** (exit 0). The deployed baseline also passes 30/30, so the two arms are
  comparable.
- **Tail-region semantic check** (`perf_opt/moe_full_check.py`, written for this round because
  the project L0 deliberately does *not* compare `sorted_token_ids` past
  `num_tokens_post_pad`, which is exactly the region this change touches): for all 12
  workloads — `num_tokens_post_pad` exact, `expert_ids[:total//B]` exact, `expert_ids` tail
  outside `[0, E)`, routed slots a permutation of the route indices, and
  **`sorted_token_ids[total:] == numel` at full length**. Result: `ALL PASS` (12/12).
  This also confirms the SIMT store to UB is visible to the subsequent MTE3 copy.

### 3.3 Candidate vs current best

| candidate | optimisation point (single) | workload | Task Duration(us) | vs current best | aiv / vec / scalar of launch #0 | L0 |
|---|---|---|---:|---:|---|---|
| `moe_baseline` (current best, sha `6e20c1a4`) | — reference | kimi-t4096 | 27.324 | 0.0% | 8.108 / 1.956 / **4.007** | PASS |
| `moe_r1_m1` | `T.fill` → SIMT vectorised fill in launch #0 | kimi-t4096 | **22.011** | **−19.4%** | 2.835 / 2.076 / **0.560** | PASS |
| `moe_baseline` | — reference | kimi-t1 | 11.060 | 0.0% | 5.309 / 0.110 / **3.951** | PASS |
| `moe_r1_m1` | same | kimi-t1 | **6.672** | **−39.7%** | 0.961 / 0.200 / **0.349** | PASS |
| `moe_baseline` | — reference | kimi-t512 | 16.831 | 0.0% | 6.829 / 1.473 / **3.956** | PASS |
| `moe_r1_m1` | same | kimi-t512 | **12.497** | **−25.8%** | 2.255 / 1.532 / **0.391** | PASS |
| `moe_baseline` | — reference | kimi-t32 | 11.685 | 0.0% | 5.764 / 0.076 / **4.118** | PASS |
| `moe_r1_m1` | same | kimi-t32 | **6.787** | **−41.9%** | 0.979 / 0.172 / **0.395** | PASS |

All 12 workloads moved the same way; the per-launch pipe table below is the mechanism check —
only launch #0 changed, and only its scalar term:

| workload | launch #0 duration base → m1 | launch #0 scalar base → m1 | launch #1 base → m1 | launch #2 base → m1 |
|---|---|---|---|---|
| kimi-k2-t1 | 6.210 → 2.183 (−4.03) | 3.951 → 0.349 | 4.469 → 4.519 | — |
| kimi-k2-t32 | 7.337 → 2.157 | 4.118 → 0.395 | 4.348 → 4.630 | — |
| kimi-k2-t512 | 7.764 → 3.581 | 3.956 → 0.391 | 3.852 → 3.820 | 5.099 → 5.096 |
| kimi-k2-t4096 | 9.575 → 4.314 (−5.26) | 4.007 → 0.560 | 9.993 → 10.108 | 7.869 → 7.333 |

Winner: `moe_r1_m1` on every workload (19–42% improvement, all far outside the 3% noise band
and the 3-capture spread), merged into the single kernel; no workload regressed, so no
per-shape conditional path was needed.

## 4. Final Summary

`perf_opt/MoEPermuteAlignFwdOp.py` = the round-1 winner, sha256 `437bc89a…`
(identical to `perf_opt/MoEPermuteAlignFwdOp_round1_m1.py`, the file it was promoted from).

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | kimi-k2-t1 | 11.060 | 6.500 | moe_final |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | kimi-k2-t32 | 11.685 | 6.879 | moe_final |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | kimi-k2-t512 | 16.831 | 11.881 | moe_final |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | kimi-k2-t4096 | 27.324 | 21.574 | moe_final |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | ds-v3-t1 | 11.028 | 6.234 | moe_final |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | ds-v3-t32 | 11.450 | 6.614 | moe_final |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | ds-v3-t512 | 16.262 | 12.854 | moe_final |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | ds-v3-t4096 | 26.258 | 21.961 | moe_final |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | qwen3-235b-t1 | 10.246 | 5.848 | moe_final |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | qwen3-235b-t32 | 11.167 | 6.076 | moe_final |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | qwen3-235b-t512 | 16.965 | 12.360 | moe_final |
| tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward | qwen3-235b-t4096 | 25.209 | 20.166 | moe_final |

Improvement range −16.4% (ds-v3-t4096) … −45.6% (qwen3-235b-t32). No workload regressed.

Targets: **all met** — `t4096` 20.17–21.96 ≤ 24; `t512` 11.88–12.85 ≤ 14;
`t1` 5.85–6.50 ≤ 9.5; `t32` 6.08–6.88 ≤ 9.5.

### 4.1 Cross-check against the production report (baseline arm)

`tileops-report run --op MoEPermuteAlignFwdOp --prof-mode msprof` was run once against the
deployed (baseline) source — the wrapper still imports the pre-round file, so the production
instrument can only measure the baseline arm. Its T_op (`reports/tileops/20261202_023447_269291_MoEPermuteAlignFwdOp`)
versus this round's 3-capture baseline median for the same bytes:

| workload | production report | `moe_bench_one` baseline | diff |
|---|---:|---:|---:|
| kimi-k2-t1 | 10.779 | 11.060 | −2.5% |
| kimi-k2-t32 | 11.217 | 11.685 | −4.0% |
| kimi-k2-t512 | 17.440 | 16.831 | +3.6% |
| kimi-k2-t4096 | 26.317 | 27.324 | −3.7% |
| ds-v3-t1 | 10.646 | 11.028 | −3.5% |
| ds-v3-t32 | 11.215 | 11.450 | −2.1% |
| ds-v3-t512 | 17.382 | 16.262 | +6.9% |
| ds-v3-t4096 | 26.495 | 26.258 | +0.9% |
| qwen3-235b-t1 | 10.520 | 10.246 | +2.7% |
| qwen3-235b-t32 | 10.713 | 11.167 | −4.1% |
| qwen3-235b-t512 | 17.839 | 16.965 | +5.2% |
| qwen3-235b-t4096 | 24.877 | 25.209 | −1.3% |

The two instruments agree within ±7% on identical bytes (the production report takes one
capture per workload, this round's arm takes the median of three). Applying the **worst**
observed instrument bias (+6.9%) to the final numbers still leaves every target met:
`t4096` 21.961 × 1.069 = 23.5 ≤ 24, `t512` 12.854 × 1.069 = 13.7 ≤ 14,
`t1`/`t32` 6.879 × 1.069 = 7.4 ≤ 9.5.

Smoke: none (the benchmark declares no smoke mark). Tune status for all 12:
`winner_merged`.

L0 on the exact delivered file was re-run after promotion:
`moe_bench_one.py --variant perf_opt/MoEPermuteAlignFwdOp.py --l0` → **30 passed**.

## 5. Skill Retrospective

### What the round established

- **V-1 (D, measured).** `T.fill` on the ascend target has no lowering and costs a constant
  ~4.0 µs of `aiv_scalar_time` per block, independent of the buffer's role, block count and
  every geometry constant. It was the single largest cost in a 10–27 µs operator. This is the
  highest-value item of the round and generalises to every kernel using `T.fill`.
- **V-2 (D, measured).** The operator issues 2 launches, not 4, for `g_place == 1`; per-launch
  dispatch is ~1.2–1.4 µs. A launch-count round should therefore start by *counting* launches
  from the retained artifacts instead of trusting a structural description — the round's
  premise (4 launches, fixed cost 1.1–2.7 µs each) was wrong in both directions (fewer
  launches, larger in-kernel cost).
- **V-3 (R, process).** The project's L0 does not compare the padded tail of
  `sorted_token_ids`, which is exactly where a sentinel-fill change lands. A performance
  change to that region passes L0 regardless of whether it works. `moe_full_check.py` is the
  missing assertion and should exist in the op's own test suite.

### Value point proposals

| id | vp_type | claim | evidence | repro | toolchain_stamp |
|---|---|---|---|---|---|
| BP-tfill-scalar | D | `T.fill` lowers to a per-element scalar loop on ascend (~4.0 µs for 2048 int32, constant); replace with a `T.SimtVF`/`T.Parallel` store | scalar 3.95–4.18 µs → 0.35–0.56 µs on 12/12 workloads; T_op −16%…−46% | `perf_opt/MoEPermuteAlignFwdOp_round1_m1.py` diff vs deployed; `moe_pipe.py` table §3.3 | tilelang 0.1.15 / CANN 9.2.1 |
| BP-launch-count-first | R | A launch-overhead round must count launches and measure per-launch `aiv_time` before committing; dispatch is ~1.3 µs, so a 10 µs operator cannot be "mostly launch overhead" | §1.2 (2/3 launches measured vs 4 assumed), §1.3 | `perf_opt/launch_breakdown.py`-style artifact walk; `moe_pipe.py` | tilelang 0.1.15 |
| BP-tests-touch-the-region | C | Performance edits aimed at code a test does not compare must ship with a supplementary assertion | `moe_full_check.py`; project L0 skips the tail | `perf_opt/moe_full_check.py` | tilelang 0.1.15 |

## 6. 生产采纳（Production adoption）

`perf_opt/MoEPermuteAlignFwdOp.py`（sha256 `437bc89a2c3dac257c1f39ceedc634dcf5b69709c0ee4df19566bb0d4e2cf89c`）
已覆盖集成包内的实际生效文件：

| 项 | 值 |
|---|---|
| 部署文件 | `examples/TileOPs/tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel/perf_opt/moe_permute_align.py` |
| 覆盖前 sha256 | `6e20c1a4cbbf38cd5483bbbbf3c0f9d1a3081eaddbb3561e67aad478be68f5f7` |
| 备份 | `…/moe_permute_align_kernel/history_version/moe_permute_align_pre_vecfill.py`（sha256 与覆盖前一致） |
| 覆盖后 sha256 | `437bc89a2c3dac257c1f39ceedc634dcf5b69709c0ee4df19566bb0d4e2cf89c`（= 交付件，逐字节相同） |
| wrapper | 未改；`_make_{align,scatter,small_batch}_kernel` 的 `inspect.getsourcefile` 仍指向该文件（现 sha `437bc89a`） |
| 签名 | 三个工厂 `(numel: int, num_experts: int, block_size: int)`、`MoEPermuteAlignKernel.__init__` / `.forward` 签名与覆盖前逐字相同 |
| `perf_opt/__init__.py` 再导出 | `_BULK_MERGE_MIN_CORES`、`_THREADS`、`_UB_PARTIAL_BUDGET`、三个工厂 —— 全部仍可导入 |

### 6.1 回归

`pytest tests/ops/test_moe_permute_align.py -q` → **30 passed**（3.85 s）。目标文件按实际名称核对：
`tests/ops/` 下与 moe 相关的只有 `test_moe_permute_align.py` 与 `test_fused_moe_shared_expert.py`，
本算子对应前者。

### 6.2 生产报告（2 次，msprof）

`TILEOPS_TASK_DIR=examples/moe_permute_align python -m tileops.reporting.cli run --op MoEPermuteAlignFwdOp --prof-mode msprof`

| run-id | status | 保留路径 |
|---|---|---|
| `20261202_024357_098317` | passed（12 case，invalid 0） | `examples/TileOPs/reports/tileops/20261202_024357_098317_MoEPermuteAlignFwdOp/` |
| `20261202_024737_577064` | passed（12 case，invalid 0） | `examples/TileOPs/reports/tileops/20261202_024737_577064_MoEPermuteAlignFwdOp/` |

逐 case（两次 `t_op_us` 与其中位；launch 分解取 run-1 的保留 artifacts）：

| case | run1 | run2 | 中位 T_op | 派生 MBU | launches (us @ Block Dim) |
|---|---:|---:|---:|---:|---|
| kimi-k2-t1 | 6.014 | 5.965 | **5.989** | 1.03% | 2.092@6 + 3.922@6 |
| kimi-k2-t32 | 6.697 | 6.716 | **6.707** | 0.94% | 2.110@6 + 4.587@6 |
| kimi-k2-t512 | 12.607 | 12.282 | **12.444** | 0.66% | 3.288@8 + 4.061@7 + 5.258@8 |
| kimi-k2-t4096 | 21.919 | 21.958 | **21.938** | 1.03% | 4.157@56 + 10.108@14 + 7.654@56 |
| ds-v3-t1 | 6.343 | 6.571 | **6.457** | 0.64% | 2.258@4 + 4.085@4 |
| ds-v3-t32 | 7.064 | 6.468 | **6.766** | 0.63% | 2.282@5 + 4.782@5 |
| ds-v3-t512 | 12.423 | 11.977 | **12.200** | 0.51% | 3.151@8 + 3.620@5 + 5.652@8 |
| ds-v3-t4096 | 21.754 | 21.558 | **21.656** | 0.95% | 4.372@56 + 10.502@12 + 6.880@56 |
| qwen3-235b-t1 | 5.653 | 5.687 | **5.670** | 0.37% | 2.196@2 + 3.457@2 |
| qwen3-235b-t32 | 5.973 | 6.146 | **6.059** | 0.36% | 2.050@3 + 3.923@3 |
| qwen3-235b-t512 | 12.523 | 12.048 | **12.285** | 0.34% | 3.491@8 + 3.480@3 + 5.552@8 |
| qwen3-235b-t4096 | 20.466 | 20.350 | **20.408** | 0.91% | 4.416@56 + 9.613@10 + 6.437@56 |

**MBU 说明（不臆造指标）**：生产报告对本算子的 acceptance 是 `class="latency"`、`metric="latency"`、
`roofline_bytes=null`（manifest `flops: '0'`，字节项未接入 `eval_roofline`），因此**报告不发布 MBU**。
上表 MBU 是按 manifest 的字节口径 `(numel + padded + blocks + 1) × 4` 除以中位 T_op、再除以 1.6 TB/s
厂商峰值**派生**的量，已在该列标注；它只说明这些是索引数组搬运（<1.1%），不是报告产出字段。

### 6.3 与调优口径的对账，以及是否回退

| case | 调优 `final`（3×median） | 生产中位（2 run） | Δ | 目标 | 达标 |
|---|---:|---:|---:|---:|---|
| kimi-k2-t1 | 6.500 | 5.989 | −7.9% | ≤9.5 | 是 |
| kimi-k2-t32 | 6.879 | 6.707 | −2.5% | ≤9.5 | 是 |
| kimi-k2-t512 | 11.881 | 12.444 | +4.7% | ≤14 | 是 |
| kimi-k2-t4096 | 21.574 | 21.938 | +1.7% | ≤24 | 是 |
| ds-v3-t1 | 6.234 | 6.457 | +3.6% | ≤9.5 | 是 |
| ds-v3-t32 | 6.614 | 6.766 | +2.3% | ≤9.5 | 是 |
| ds-v3-t512 | 12.854 | 12.200 | −5.1% | ≤14 | 是 |
| ds-v3-t4096 | 21.961 | 21.656 | −1.4% | ≤24 | 是 |
| qwen3-235b-t1 | 5.848 | 5.670 | −3.0% | ≤9.5 | 是 |
| qwen3-235b-t32 | 6.076 | 6.059 | −0.3% | ≤9.5 | 是 |
| qwen3-235b-t512 | 12.360 | 12.285 | −0.6% | ≤14 | 是 |
| qwen3-235b-t4096 | 20.166 | 20.408 | +1.2% | ≤24 | 是 |

两个口径在 ±8% 内一致（生产报告每 case 仅 1 次采集，调优臂取 3 次中位），与 §4.1 已量化的
仪器一致性相符。**无回退**：12/12 相对基线（27.324 / 16.831 / 11.060 / 11.685 等，见 §4）
仍在 −16%…−46% 区间；`t1`/`t32` 之外的 `t512`/`t4096` 同样未回退。

生产记录已按 `phase="merged"`、`candidate_id="moe_vecfill_production"`、`note` 含
`kept-for-delivery` 追加到 `perf_opt/perf_records.jsonl`（本任务目录；append-only，
`final` 记录保持各 workload 恰好一条，调优闭环的 gate 判据不受影响）。
