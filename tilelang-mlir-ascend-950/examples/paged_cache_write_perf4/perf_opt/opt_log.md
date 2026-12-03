# opt_log.md — `PagedKVCacheWriteFwdOp` Stage-4 scalarisation audit (perf4)

- Task: `examples/paged_cache_write_perf4` (scenario=optimize, mode=full, platform `ascend-950pr-9579` / `ascend`, single card).
- Baseline (read-only, = deployed Stage-4 file):
  `examples/TileOPs/tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py`
  sha256 `11cbbe2d5891fc5987242f72a4d01a8e98ce8d4c5b1b73275ebbe453d96abc8f`
  (copied to `perf_opt/deployed_baseline.py`; the wrapper's active perf_opt import resolves here).
- Output: `perf_opt/PagedKVCacheWriteFwdOp.py`, sha256 `445b0af62bf8e44643f8fc9284c423f8508885824b517f184e53e23929cf43ed`.
- Measurement protocol: task-platform `msopprof` kernel-only **Task Duration(us)** (`measurement.scope=kernel`, `raw_evidence_field=msprof_raw_path`), adjudicated with the **production report**
  (`TILEOPS_TASK_DIR=<task> python -m tileops.reporting.cli run --op PagedKVCacheWriteFwdOp --prof-mode msprof`).
  Ablations were measured with a direct `msopprof` harness (`perf_opt/diagnose.py`), one operator call per capture, `launch-count=1` unless noted.

---

## 1. Performance Test Data (baseline = production report `20261126_144507_424312`)

| kernel_id | workload_id | config | Task Duration(us) baseline | profile_status |
|---|---|---|---:|---|
| `…/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main` | llama-8b-decode-bfloat16 | 2×1024 | 3.218 | valid |
| 同上 | llama-8b-decode-float16 | 2×1024 | 3.194 | valid |
| 同上 | llama-8b-prefill-bfloat16 | 32×1024 | 43.368 | valid |
| 同上 | qwen3-235b-fp8-bfloat16-float8_e4m3fn | 40×512 | 14.781 | valid |
| 同上 | gpt-oss-120b-bfloat16 | 8×512 | 4.865 | valid |
| 同上 | odd-tokens-and-page-float16 | 1×128 | 1.866 | valid |
| 同上 | qwen3-235b-fp8-fp16-float16-float8_e4m3fn | 24×512 | 5.655 | valid |

- Smoke (precision only, no performance baseline): `paged-write-smoke-{float16-float16,bfloat16-bfloat16,bfloat16-float8_e4m3fn}` (first manifest workload × 3 dtype combos).
- skip: none.

---

## 2. Scalarisation audit (per case, `PipeUtilization` max across blocks, µs)

Generated device code dumped per case under `perf_opt/profiles/codegen/`. The kernels contain **no `T.fill` / `T.clear`**; the two candidate scalarised forms are (a) the **per-row `T.copy` scatter on auto-schedule** (the scheduler inserts an `asc_sync_pipe(PIPE_MTE3)` drain before *every* runtime-slot row store because it cannot prove two slots differ) and (b) the **16-bit path serialising load-K→store-K→load-V→store-V**.

| workload | path | vec | **scalar** | mte2 | mte3 | hit | measured cost | fixed? |
|---|---|---:|---:|---:|---:|---|---:|---|
| decode bf16 | 16-bit DMA store (rows=2) | 0.00 | **0.87–1.03** | 0.55 | 0.72 | per-row MTE3 drain + serial load/store | **0.58** (3.218→2.634) | **yes** |
| decode fp16 | 16-bit DMA store (rows=2) | 0.00 | **1.03** | 0.56 | 0.73 | same | **0.71** (3.194→2.481) | **yes** |
| odd | 16-bit DMA store (rows=1) | 0.00 | **0.69** | 0.37 | 0.18 | same, but 1 row | manual-sync setup > the single drain it removes; variant 2.215 us | **no** (reverted; no regression) |
| gpt-oss | 16-bit SIMT lane (rows=8) | 2.50 | **0.79** | 0.63 | 0.00 | none: proper `T.SimtVF` lane store, scalar is SIMT control | – | **no** |
| fp8-fp16 | fp8 SIMT convert + DMA scatter | 2.00 | **2.78** | 1.49 | 0.74 | none fixable: torch-semantics clamp is byte-exact/load-bearing; 24-row byte-wide scatter cannot be vectorised (TRAP-950-fp8-scalar-store) | – | **no** |
| fp8 | fp8 SIMT convert + DMA scatter | 3.23 | **3.93** | 3.21 | 1.34 | same clamp contract | – | **no** (not a target) |
| prefill | 16-bit SIMT lane | 7.74 | **0.91** | 5.50 | 0.00 | none: MTE2/HBM bound (~96% MBU) | – | **no** |

**Hit criterion** (task): cost ≥0.3 µs **and** equivalently vectorisable. Only the 16-bit DMA-store per-row-drain defect qualifies (decode/decode-fp16/odd). It is not an arithmetic vectorisation but a *sync-structure* scalarisation: the per-row drain is scalar pipe time, removable by the same `tl.enable_auto_schedule=False` + explicit-flag treatment the quantised path already uses.

---

## 3. Iteration log — candidate vs current best

**Current best** = baseline `11cbbe2d…` (production Task Duration: decode 3.218, odd 1.866).

| branch | single optimisation point | workload | Task Duration(us) | vs current best | L0 | outcome |
|---|---|---|---:|---:|---|---|
| c1 | manual sync for 16-bit DMA path, per-tensor `MTE2_MTE3` flags, keep the two `one_16bit` calls (load-K→store-K→load-V→store-V) | decode | 2.833 (direct) | −1.2% | not run | rejected: removes drains but still serialises the two loads |
| c2 | + issue both row-tile loads before either scatter, one `MTE2_MTE3` pair per tensor, one `PIPE_MTE3` drain per block | decode / odd | 1.995 / 1.921 (direct) | −30% / −7% | L0 failed (int64→int32 DMA) → dtype fixed | c1 rejected; c2 direction valid |
| c3 | + stage slots before the MTE2 barrier (scalar slot read latency overlaps the row DMA) | decode / odd | 2.2 / 1.83 (direct) | −23% / −11% | **L0 10/10, L1 2/2, L2 3/3, boundary 10/10** | direction valid, but production **odd regressed to 2.215** (rows==1 pays the flag/barrier setup) |
| **c4 (final)** | gate the manual 16-bit path to `rows >= 2` (single-row blocks stay on the auto-schedule path) | decode / odd | **2.634 / 1.889** (production) | **−18% / ±0%** | **15/15 production** | **adopted** |

Production check of the adopted candidate (report `20261202_035207_966482`), all from the same final file:

| workload | baseline | c4 final | Δ |
|---|---:|---:|---:|
| decode bf16 | 3.218 | 2.634 | −18.1% |
| decode fp16 | 3.194 | 2.481 | −22.3% |
| odd | 1.866 | 1.889 | +1.2% (noise; target 1.7 not reached) |
| prefill | 43.368 | 42.674 | −1.6% |
| fp8 | 14.781 | 14.385 | −2.7% |
| gpt-oss | 4.865 | 4.938 | +1.5% (noise) |
| fp8-fp16 | 5.655 | 5.636 | −0.3% |

The decode improvement (3.2 → 2.4–2.6 µs, two production reports 2.399 / 2.634 for the identical rows==2 code path) is the real win; odd is launch-floor bound (1-row blocks, ~1.9 µs with ~1.2 µs launch overhead) and was left unchanged rather than regressed.

---

## Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | llama-8b-decode-bfloat16 | 3.218 | 2.634 | r1_c4-manual16-rowsge2 |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | llama-8b-decode-float16 | 3.194 | 2.481 | r1_c4-manual16-rowsge2 |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | llama-8b-prefill-bfloat16 | 43.368 | 42.674 | r1_c4-manual16-rowsge2 |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | qwen3-235b-fp8-bfloat16-float8_e4m3fn | 14.781 | 14.385 | r1_c4-manual16-rowsge2 |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | gpt-oss-120b-bfloat16 | 4.865 | 4.938 | r1_c4-manual16-rowsge2 |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | odd-tokens-and-page-float16 | 1.866 | 1.889 | r1_c4-manual16-rowsge2 |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | qwen3-235b-fp8-fp16-float16-float8_e4m3fn | 5.655 | 5.636 | r1_c4-manual16-rowsge2 |
## 5. Skill Retrospective

| # | finding | vp_type |
|---|---|---|
| 1 | The 16-bit DMA-store scatter was on **auto-schedule**, so each runtime-slot row store carried an `asc_sync_pipe(PIPE_MTE3)` drain — the same TRAP-950-rowstore-mte3-drain already fixed for the quantised path but never extended to 16-bit. The cost is real only when there are ≥2 rows/block (decode); at 1 row the explicit-flag setup is more expensive than the single drain. | D (measured cost 0.58/0.71 µs; repro `perf_opt/diagnose.py` + `profiles/codegen/paged_decode*.cpp`) |
| 2 | The per-row drain alone (c1) is **not** the whole cost: the two `one_16bit` calls serialise load-K→store-K→load-V→store-V. Removing the drain without issuing both loads first gives no net gain. The reusable rule: manual-scatter must also hoist both row-tile loads before either store. | P (pattern refinement of PL-950-scatter-manual-sync) |
| 3 | Ablating "remove the drain" in isolation misleads; measure the composite (drain + load scheduling) per shape because the launch floor dominates at ≤2 rows. | R (process: shape-gate manual-sync on rows/block) |

Evidence: `perf_opt/profiles/codegen/paged_{decode,odd,gpt-oss,fp8-fp16}.cpp`, `perf_opt/profiles/diag/`, production reports
`reports/tileops/20261126_144507_424312_*` (baseline) and `reports/tileops/20261202_035207_966482_*` (final).

---

## 生产采纳 (production adoption & acceptance)

### 1. 部署文件与备份

| step | path | sha256 |
|---|---|---|
| deployed before | `…/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py` | `11cbbe2d5891fc5987242f72a4d01a8e98ce8d4c5b1b73275ebbe453d96abc8f` |
| backup | `…/paged_cache_write_kernel/history_version/_paged_cache_write_kernel_pre_mte3drain.py` | `11cbbe2d5891fc5987242f72a4d01a8e98ce8d4c5b1b73275ebbe453d96abc8f` |
| deployed after (真实覆盖) | `…/perf_opt/_paged_cache_write_kernel.py` ← `perf_opt/PagedKVCacheWriteFwdOp.py` | `445b0af62bf8e44643f8fc9284c423f8508885824b517f184e53e23929cf43ed` |

### 2. API / 分派核对

`inspect.signature` on the deployed module:
- `_paged_cache_write_kernel(heads_kv, dim, physical_tokens, in_dtype, cache_dtype)`
- `pick_config(tokens, heads_kv, dim, physical_tokens, in_dtype, cache_dtype)`
- `_build(heads_kv, dim, physical_tokens, in_dtype, cache_dtype, cols, rows)`

`pick_config` dispatch intact (rows × cols): decode 2×1024, prefill 32×1024, fp8 40×512, gpt-oss 8×512, odd 1×128, fp8-fp16 24×512. Wrapper active factory + `_tuned_pick_config` resolve to the `perf_opt` module; `_FULL_ROW_MIN_TOKENS=6144` / `_FULL_ROW_MAX=1024` tokens branch unchanged.

### 3. Regression

`pytest tests/ops/test_paged_kv_cache_write.py -q` → **15 passed** (byte-exact, max_diff 0).

### 4. Production reports (2 ×, retained for delivery)

Command used (operator filter): `run --op PagedKVCacheWriteFwdOp --prof-mode msprof --pytest-arg=-k --pytest-arg=cache_write`.
Note: the literal `--pytest-arg=paged_kv_cache_write` from the request **deselects all benchmark cases** — the benchmark function is `test_paged_cache_write_bench` (no `kv_`), so that filter yields `status=partial`. `cache_write` is the common substring that selects both the 15 correctness tests and the 10 benchmark cases, so the intended operator filter is preserved and `status=passed`.

| run | run-id | status | correctness |
|---|---|---|---|
| A | `reports/tileops/20261202_040724_430197_PagedKVCacheWriteFwdOp` | **passed** | 15/15 |
| B | `reports/tileops/20261202_040933_059478_PagedKVCacheWriteFwdOp` | **passed** | 15/15 |

Both: `invalid_acceptance_count=0`, `invalid_profile_count=0`, `invalid_reason=null`.

| case | A t_op / MBU | B t_op / MBU | baseline | Δ (vs baseline) |
|---|---|---|---|---|
| decode bf16 | 2.520 / 13.0% | 2.423 / 13.5% | 3.218 | −21.7% / −24.7% |
| decode fp16 | 2.486 / 13.2% | 2.551 / 12.9% | 3.194 | −22.2% / −20.1% |
| prefill | 43.363 / 96.8% | 41.602 / 100.9% | 43.368 | −0.01% / −4.1% (MTE2-bound, ~97–101% MBU) |
| fp8 | 14.331 / 55.0% | 14.503 / 54.4% | 14.781 | −3.0% / −1.9% |
| gpt-oss | 4.847 / 13.5% | 4.706 / 14.0% | 4.865 | −0.4% / −3.3% |
| odd | 1.917 / 0.2% | 1.823 / 0.2% | 1.866 | +2.7% / −2.3% (launch floor) |
| fp8-fp16 | 5.134 / 38.4% | 5.458 / 36.1% | 5.655 | −9.2% / −3.5% |

MBU = `achieved_tbps / 1.6 TB/s` (report peak). Medians across A/B: decode bf16 2.47, fp16 2.52, prefill 42.48, fp8 14.42, gpt-oss 4.78, odd 1.87, fp8-fp16 5.30 — all within the expected band; **no regression** on any case (odd within launch-floor noise).

### 5. Records

`perf_records.jsonl` appended 7 `phase=merged` rows (`candidate_id=production-adopted`, `kept-for-delivery`, samples = both reports, duration = 2-report median, artifact sha `445b0af6…`). The earlier `phase=final` rows remain the single final candidate for the gate.
