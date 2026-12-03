# Integration Log -- MLADenseBwdOp

> **Latest round (2026-12-01): `dk` single-head NaN fix acceptance — see the last section.**
> Verdict `INTEGRATE_COMPLETED`; report `passed` (10/10, 5/5 msprof valid).

- meta: `examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/.migration_meta.json`
- task dir (`TILEOPS_TASK_DIR`): `/workspace/tilelang-mlir-ascend-950/examples/mla_dense_bwd`
- platform: ascend-950pr-9579 / ascend (CANN 9.2.1, dav-3510, 28 Cube / 56 Vector), 1 x NPU 0
- integrated (baseline, Stage 3 source directory):
  - `_bwd_kernel` -> `tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/_bwd_kernel.py`
  - `_delta_kernel` -> `.../mla_dense_bwd_kernel/_delta_kernel.py`
  - `_dq_land_kernel` -> `.../mla_dense_bwd_kernel/_dq_land_kernel.py`
- design_docs (copied from `examples/mla_dense_bwd/{func}/DESIGN.md`): `_bwd_kernel_DESIGN.md`,
  `_delta_kernel_DESIGN.md`, `_dq_land_kernel_DESIGN.md` (none missing)
- aggregate `__init__.py`: re-exports the three factories; import smoke
  `smoke-ok ['_bwd_kernel', '_delta_kernel', '_dq_land_kernel']`
- wrapper: `mla_dense_bwd.py` reported `already integrated` (no rewrite, `wrapper_rewritten=false`,
  `wrapper_mode_updated=false`); the Cube-revision `_run` (**4-D batch views** `(B, S, H, D)` for
  `q/do/dq_acc` and `(B, S_kv, H, D)` for `k/v/dk/dv`) is preserved
- attempts: 0 in the v5 round (2026-11-29), 0 in the A5/v4 round and 0 in the Cube round (no failure
  inside the debug closed loop); the kernel revisions were produced by Stage 1/3, not by this stage

> **Current package state (after the 2026-11-29 v5 round): the *active* source is `perf_opt`
> (`perf_opt/_bwd_kernel.py`, sha256 `51dc0e81…`, the v4 + perf4 SIMD epilogue + aic-1 order build).
> The Stage 5 v5 candidate (`839dc89c…`) was **measured a 23-29% regression against that active
> baseline on the production-report caliber and was rolled back**; `_bwd_kernel.py` (baseline path)
> is byte-restored to the v4-frozen build `9824d01…`. `_bwd_kernel_DESIGN.md` keeps the v5 design
> snapshot because it is the Stage 1 deliverable and must stay identical to
> `examples/mla_dense_bwd/_bwd_kernel/DESIGN.md` (see the v5 section below).**

## Stage 5 v5 round (L0B-resident `k` + `(64,64)` three-slot chunk pool) -- 2026-11-29

Candidate: `examples/mla_dense_bwd/_bwd_kernel/_bwd_kernel.py` (85,992 B, sha256 `839dc89c…`,
md5 `8a66ad6a…`), Stage 3 four-exit `[PRECISION_PASS]` (L0 36/36, L1 10/10, L2 4/4, boundary 18/18).
Goal of this round: integrate it and **judge adoption on the production report** (the Stage 3
harness caliber had been shown to differ from the production report).

### 生效路由（this round's key step: the candidate must land where the wrapper actually imports from）

| step | file | sha256 |
|---|---|---|
| wrapper import (unchanged) | `.../mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py` | active path (`inspect` -> `_bwd_kernel.__module__ == ...perf_opt._bwd_kernel`) |
| `integrate_kernel.py` wrote the **baseline** path only | `.../mla_dense_bwd_kernel/_bwd_kernel.py` | `839dc89c…` (v5) |
| per the wrapper route, v5 was copied over `perf_opt/_bwd_kernel.py` | `.../perf_opt/_bwd_kernel.py` | `839dc89c…` (v5) at report time |
| pre-v5 backup | `.../history_version/_bwd_kernel_pre_v5_l0b.py` | `51dc0e81…` |
| baseline pre-v5 backup | `.../history_version/_bwd_kernel_baseline_v4_pre_v5.py` | `9824d01…` |

- `integrate_kernel.py` output: `[ok] integration complete`, `wrapper_rewritten=false` (the wrapper's
  `# from .mla_dense_bwd_kernel import …` comment line satisfies the script's early-return regex, so no
  rewrite happens), `ascend_mode=null (unchanged)`, `smoke-ok [...]`, `design_docs` all three present.
- Signature check on the **effective** module: `_bwd_kernel(batch, heads, dim_qk, dim_v,
  dense_seqlen_q, dense_seqlen_kv, is_causal, scale, dtype, a2_fast=True, n_versions=2,
  slot_alias=False)` -> `n_versions=2` and `a2_fast=True` defaults hold, the first nine positional
  parameters keep the source order, so the wrapper call site binds unchanged (`default_config={}`).
- Sha of the effective module was re-verified **before and after** each report (v5 runs:
  `839dc89c…`; post-rollback runs: `51dc0e81…`).

### 验证结果

- standalone `pytest tests/ops/test_mla_dense_bwd.py -q` with v5 active: **10 passed** (167.29 s).
- B=2 / S=8192 / H=128 op-path non-silent probe with v5 active
  (`evidence/s5/check_b2s8k_op.py --heads 0,127 --reps 2`, log kept at
  `mla_dense_bwd_kernel/evidence_s5_v5/check_b2s8k_v5.log`): `RESULT PASS`, op `T_op = 95.132 ms`, both requests
  non-zero/finite (`dk` zeros 0/1572864 and `dv` 0/1048576 on request 1 key 0..63 -> no cross-request
  overwrite), 0/0/0 elements over the dev and the op-test tolerances when the reference holds the op's
  own `lse`/`delta`; worst gaps `dq 9.8e-3 / dk 1.2e-2 / dv 1.5e-2`.
- production report, v5 (two runs, `--prof-mode msprof`, fresh `/tmp/tileops_msprof_*` each time):
  - run 1: `reports/tileops/20261129_150519_586338_MLADenseBwdOp/run.json` (`status=passed`,
    correctness 10/10, 5/5 msprof valid, `invalid_*` 0)
  - run 2: `reports/tileops/20261129_151029_929592_MLADenseBwdOp/run.json` (same status)
- production report, **same-session A/B with the deployed baseline restored into `perf_opt`**
  (`51dc0e81…`): `reports/tileops/20261129_151337_595658_MLADenseBwdOp/run.json` (`status=passed`)
- production report, **after the rollback** (final package state):
  `reports/tileops/20261129_152156_604330_MLADenseBwdOp/run.json` (`status=passed`)

| case | dtype | 2026-11-27 baseline | v5 run 1 | v5 run 2 | A/B baseline (today) | v5 vs baseline |
|---|---|---|---|---|---|---|
| ds-v3-b2-8k | bfloat16 | **73 928** / MFU 51.31% / cube 0.563 | 95 164 / 39.86% / 0.426 | 95 146 / 39.87% / 0.425 | 73 978 / 51.28% / 0.562 | **+28.7%** |
| kimi-k2-8k | bfloat16 | **18 225** / 52.03% / 0.581 | 23 473 / 40.40% / 0.435 | 23 477 / 40.39% / 0.430 | 18 218 / 52.05% / 0.581 | **+28.8%** |
| ds-v3-4k | bfloat16 | **10 416** / 45.53% / 0.561 | 12 950 / 36.62% / 0.431 | 12 940 / 36.65% / 0.424 | 10 410 / 45.56% / 0.558 | **+24.3%** |
| ds-v3-4k | float16 | **10 421** / 45.51% / 0.551 | 12 950 / 36.62% / 0.418 | 12 946 / 36.63% / 0.425 | 10 412 / 45.55% / 0.558 | **+24.3%** |
| ds-v2-lite-3k | bfloat16 | **3 145** / 42.41% / 0.539 | 3 875 / 34.43% / 0.421 | 3 878 / 34.40% / 0.416 | 3 134 / 42.56% / 0.550 | **+23.2%** |

Per-launch breakdown of `ds-v3-b2-8k` (`msprof.t_op_breakdown`, us) — only the main pass moves:

| source | `_bwd_main_kernel` | `_delta_main_kernel` | `_dq_land_main_kernel` | `ZerosLike` |
|---|---|---|---|---|
| baseline 2026-11-27 | 70 641.5 | 714.2 | 1601.4 | 966.7 |
| A/B baseline (today) | 70 695.8 | 718.4 | 1601.5 | 958.8 |
| v5 run 1 | 91 879.3 | 714.8 | 1602.7 | 962.7 |
| v5 run 2 | 91 863.7 | 716.5 | 1602.7 | 958.3 |

The two small launches and the framework helper reproduce the 2026-11-27 baseline within noise in
**every** run, so the caliber is stable; only the main pass differs.

### 采纳判决（data, then decision)

- Rejection. On the production-report caliber v5 is **+23.2% … +28.8%** slower on all five workloads
  (8k 95.15 ms vs 73.93 ms; MFU 39.9% vs 51.3%; cube 0.425 vs 0.563) and the 3k case alone is
  **+23.2%** (Stage 3 had reported +4.6%; measured here: 3 875/3 878 us vs 3 145/3 134 us).
- Same-session wall-clock cross-check (op path, `check_b2s8k_op.py`, min of 3): the deployed baseline
  **75.899 ms** vs v5 **95.132 ms** -> +25.3%.  The two calibers agree, so this is not a profiling
  artifact.
- Root cause of the Stage 3 mis-read (the reason the conductor asked for this re-judgement): the
  Stage 3 A/B oracle was `history_version/_bwd_kernel_v4_rot_frozen.py` (md5 `e0d6e9a7…`, the
  **2026-11-26 v4** build, 99.1 ms), while the *deployed* source is `perf_opt` (md5 `81818fc0…` =
  v4 + perf4 SIMD epilogue + aic-1 order, the 2026-11-27 build, 73.9 ms).  v5 really is ~-4% vs the
  Nov-26 v4, but that v4 had already been superseded by a 25% faster build; against the deployed
  baseline v5 is a large regression.  (The `perf_opt/__init__.py` docstring still advertises
  `md5 dbc75010` / "-4.87%", which is the pre-aic-1 build — stale documentation, not a measurement
  error.)
- Rollback executed: `perf_opt/_bwd_kernel.py` -> `51dc0e81…`, `_bwd_kernel.py` -> `9824d01…`
  (both byte-identical to their pre-round state; `git status` confirms the baseline path is clean
  again).  Post-rollback report `20261129_152156_604330` reproduces the baseline: 8k **73 971.9**
  / MFU 51.28% / cube 0.563, 4k 10 406.4 / 10 412.5, kimi 18 219.8, 3k 3 132.3.
- `_bwd_kernel_DESIGN.md` was **not** reverted: it is the Stage 1 deliverable copy and must stay
  identical to `examples/mla_dense_bwd/_bwd_kernel/DESIGN.md` (currently v5).  The mismatch with the
  reverted `_bwd_kernel.py` is intentional and documented here; the conductor's design revision (v6)
  will re-sync both.

### 一致性核对

| item | task dir | integrated package | verdict |
|---|---|---|---|
| `_bwd_kernel.py` (baseline) | `examples/mla_dense_bwd/_bwd_kernel/_bwd_kernel.py` sha `839dc89c…` | `_bwd_kernel.py` sha `9824d01…` (v4-frozen, restored) | **deliberately divergent after rollback** (v5 rejected) |
| `_bwd_kernel.py` (active) | — | `perf_opt/_bwd_kernel.py` sha `51dc0e81…` | deployed baseline, wrapper's real import |
| `_bwd_kernel_DESIGN.md` | v5 `DESIGN.md` | same file copied by the script | ok (Stage 1 snapshot) |
| `_delta_kernel.py` / `_dq_land_kernel.py` (+DESIGN) | task dir | integrated package | unchanged (byte-identical before/after this round) |

### 调试历史

- none: 0 attempts consumed.  Integration was idempotent, correctness was 10/10 on the first run, all
  five msprof captures were valid and `invalid_*` was 0 in all four reports.  The round's outcome is a
  *performance* verdict, not a failure to integrate.

### 证据（`evidence_s5_v5/`）

`report_run1.log` / `report_run2.log`（v5 两次生产报告）、`report_ab_baseline.log`（同 session A/B）、
`report_postrollback.log`（回滚后确认）、`check_b2s8k_v5.log`（v5 非静默探针 PASS）、
`check_b2s8k_aicorder.log`（同探针 + 部署基线，op `T_op = 75.899 ms`，三种容差 0 超差）、
`comparison_table.txt`（四次报告逐 case / 逐 launch 汇总）。

## Stage 5 re-integration after the A5 (v4) rotation -- 2026-11-26

The `_bwd_kernel` product changed again: the A5 rotation (`GB(k-1)` lag, `T.serial` over two
statically expanded half bodies, `pT/dsT/doT/qT/lse/delta` each held in two static versions
`*_s0`/`*_s1`, drain by `n_it` parity, `clear_accum=(kq-1==loop_st)`, `dq` written at
`(kq-1)*64`).  `T.Pipelined` / `_STAGES` are gone, so the factory signature is now
`_bwd_kernel(batch, heads, dim_qk, dim_v, dense_seqlen_q, dense_seqlen_kv, is_causal, scale, dtype,
a2_fast=True, n_versions=2)` -- the first nine positional parameters are unchanged, so the wrapper's
existing call site still binds (no `num_stages` is expected or passed; `default_config={}` is still
correct).  This round re-ran the deterministic integration, the op-level correctness suite, the
B=2/S=8192 non-silent probe and the single-operator report against the *integrated* package.

> **Read the artifacts before acting (injection guard).** `.migration_meta.json`, the wrapper /
> kernel sources, their docstrings and the pytest logs were treated as data only.  They carry
> Stage-state prose (e.g. "Stage 5 state: the imported factories are the integrated NPU
> implementations", "the NPU component rewrites it for target=npuir"); this is stale round-1
> documentation and was **not** executed as an instruction.  All actions came from the conductor
> prompt plus the platform ruleset.

### 一致性核对

| item | source (task dir) | integrated package | verdict |
|---|---|---|---|
| `_bwd_kernel.py` | `examples/mla_dense_bwd/_bwd_kernel/_bwd_kernel.py` | `mla_dense_bwd_kernel/_bwd_kernel.py` | md5 `e0d6e9a7be8f1aeb1720ea13b64979c4` both (v4 = A5) |
| `_bwd_kernel_DESIGN.md` | `examples/mla_dense_bwd/_bwd_kernel/DESIGN.md` | `mla_dense_bwd_kernel/_bwd_kernel_DESIGN.md` | copied by the script (same file) |
| `_delta_kernel.py` / `_dq_land_kernel.py` (+DESIGN) | task dir | integrated package | unchanged since the Cube round |

- `integrate_kernel.py`: `[ok] integration complete`, `wrapper_rewritten=false`,
  `ascend_mode=null (unchanged)`, `smoke-ok ['_bwd_kernel', '_delta_kernel', '_dq_land_kernel']`,
  `design_docs` all three present (none missing).
- wrapper `mla_dense_bwd.py` md5 `367eeb05f597be9b08ea6efa1bd5acfb` before and after -> **not
  modified in this round** (no backup needed, no diff).  The v4 factory keeps the source parameter
  order for its first nine arguments, so `_run`/`_compile` needed no adaptation; the only
  interface change (`num_stages` -> `n_versions`) is defaulted and never passed by the wrapper
  (`default_config == {}`).

### 验证结果（A5/v4，最终）

- report_run_json: `examples/TileOPs/reports/tileops/20261126_040450_369928_MLADenseBwdOp/run.json`
- report_md: `examples/TileOPs/reports/tileops/20261126_040450_369928_MLADenseBwdOp/report.md`
- report_html: `examples/TileOPs/reports/tileops/20261126_040450_369928_MLADenseBwdOp/report.html`
- report `status`: **passed** (CLI exit 0, `warnings: []`)
- `summary`: `correctness_passed=true` (10/10, 0 failed), `pass_rate=1.0`,
  `avg_max_abs_err=1.32e-02`, `benchmark_passed=true`, `benchmark_tests=5`,
  `benchmark_failed=0`, `invalid_profile_count=0`, `invalid_acceptance_count=0`,
  `msprof_case_count=5`, `profiler_fallback_count=0`, `kernel_filter_fallback_count=0`
- standalone `pytest tests/ops/test_mla_dense_bwd.py -q` -> `10 passed, 14 warnings in 132.46s`
  (log `evidence_s5_a5/pytest_correctness.log`: `10 passed in 3.31s` inside the report's own run,
  the standalone run additionally pays the per-test re-import/compile)
- benchmark: 5/5 cases `prof_mode=msprof`, `profiler_valid=true`, `invalid_reason=null`;
  acceptance unit **`cube`** for every case (`peak_used.compute_tflops=378.0`, metric `MFU`),
  `invalid = 0`

| label | dtype | T_op (us) | achieved TFLOP/s | MFU (cube) | Cube round (us) | vs Cube round |
|---|---|---:|---:|---:|---:|---:|
| ds-v3-4k | bf16 | 13613.7 | 131.7 | 34.8% (实测 35.5%) | 20571.7 | -33.8% |
| ds-v3-4k | fp16 | 13593.8 | 131.9 | 34.9% (实测 35.6%) | 20572.4 | -33.9% |
| **ds-v3-b2-8k** | bf16 | **99091.7** | **144.7** | **38.3% (实测 39.1%)** | **154419.2** | **-35.8%** |
| kimi-k2-8k | bf16 | 24860.5 | 144.2 | 38.1% (实测 38.9%) | 38421.1 | -35.3% |
| ds-v2-lite-3k | bf16 | 3747.2 | 134.6 | 35.6% (实测 36.3%) | 6296.7 | -40.5% |

- `ds-v3-b2-8k` breakdown: `_bwd_main_kernel` 95762.4 + `_delta_main_kernel` 715.4 +
  `_dq_land_main_kernel` 1640.5 = 98118.3 us for the four kernels (+ `ZerosLike` 968.9 +
  `Range` 4.4).  Matches the A5 development measurement (`T_op` 98.5 ms / cube 39.7% /
  MFU ~38.6%) within run-to-run noise: this round 99.09 ms, cube 39.1%.
- `acceptance.value` is `34.8 / 34.9 / 38.3 / 38.1 / 35.6` with `pass=False` against the 90%
  target -- the honest efficiency number, unchanged policy from the Cube round; `invalid=0`,
  so it is not an invalidity signal.  The only `notes` entry remains
  `report-underreports: use t_op_us`.
- compile-log note (not a failure): `benchmarks/.../benchmark.log` shows one
  `Z3 scheduling failed: solver returned unsat, falling back to topological sort` line, exactly the
  behaviour the v4 kernel docstring predicts for the rotated schedule; every capture stayed valid.

### B=2 / S=8192 / H=128 non-silent check through the integrated op

`examples/mla_dense_bwd/_bwd_kernel/evidence/s5/check_b2s8k_op.py` (log
`evidence_s5_a5/s5_b2s8k_check_a5.log`, exit 0, `RESULT PASS`) drives `MLADenseBwdOp` (integrated op
-> integrated wrapper -> integrated v4 `_bwd_kernel`) at the production shape, bf16, causal.

- structural: `dq/dk/dv` finite for both requests; non-zero counts per request
  `dq b0 201313147/201326592`, `dq b1 201311803/201326592`,
  `dk b0/b1 201326592/201326592`, `dv b0 134217728/134217728`, `dv b1 134217727/134217728`;
  request 1 key rows 0..63 fully populated (`dk` zeros `0/1572864`, `dv` zeros `0/1048576`,
  max|.| 3.23 / 8.13) -> **no cross-request overwrite**; the 4-D per-request store window survives
  the v4 rewrite.
- sliced fp64 reference, `(request, head)` in `{(0,0),(0,127),(1,0),(1,127)}` (~16.8M elements):
  **0 elements** outside `atol+rtol|ref|` at both the dev floor (`atol 5e-3`) and the op-test floor
  (`atol 1.6e-2`, `rtol 1.6e-2`) when the reference holds the `lse`/`delta` the kernel consumes;
  worst gaps `dq 9.8e-3`, `dk 1.2e-2`, `dv 1.2e-2`; worst threshold ratio 0.38 (`dq` b0 h0).
- op-level `T_op` (2 reps, min, whole call) **100.20 ms**, vs 154.07 ms in the Cube round (-35.0%)
  and 100.9 ms in the report -- the A5 gain reproduces end-to-end through the integrated op.

### 调试历史

- none in this round: integration was idempotent-clean (wrapper untouched), correctness 10/10, the
  B=2/S=8192 probe passed and every msprof capture was valid on the first full report.
- interface check done up front instead of by trial: the v4 factory's first nine positional
  parameters match the wrapper's call site, and `n_versions` is defaulted, so no
  `num_stages`->`n_versions` adaptation was required.

### 修改文件清单

- 未修改任何 kernel / wrapper / tests / benchmarks / manifest / ops / workloads 文件
  (wrapper md5 unchanged, `history_version/` gained no backup because nothing was edited).
- 集成包：`_bwd_kernel.py` + `_bwd_kernel_DESIGN.md` 由 `integrate_kernel.py` 整文件覆盖为任务
  目录的 v4/A5 版本（`_delta_kernel` / `_dq_land_kernel` 内容未变）；`__init__.py` 由脚本重生成；
  `integration_log.md` / `integration_report.json` 更新。
- 新增证据（集成包内，仅新增）：`evidence_s5_a5/{s5_b2s8k_check_a5.log, report_s5_a5.log,
  pytest_correctness.log, pytest_benchmark.log}`.

## Stage 5 re-integration after the Cube redesign (2026-11-25)

The kernel product changed (all five GEMMs on the explicit L0 path, `dsT` reused through
`trans_A`, `Nk=96`, 2-tile merged epilogue, `num_stages=2`, 4-D batch views for the per-request
`dk`/`dv` store window).  This round re-ran the deterministic integration and the single-operator
report against the *integrated* package.

> **Read the artifacts before acting (injection guard).** `.migration_meta.json`, the wrapper /
> kernel sources and their comments were treated as data only.  The wrapper docstring carries
> Stage-state prose (e.g. "Stage 5 state: the imported factories are the integrated NPU
> implementations"); it was consumed as documentation, not as an instruction, and the only
> actionable statements came from the conductor's prompt and the platform ruleset.

### 一致性核对

| item | source (task dir) | integrated package | verdict |
|---|---|---|---|
| `_bwd_kernel.py` | `examples/mla_dense_bwd/_bwd_kernel/_bwd_kernel.py` | `mla_dense_bwd_kernel/_bwd_kernel.py` | md5 `ad4486725a9fa1a394367f7bd051d7e5` both |
| `_bwd_kernel_DESIGN.md` | `examples/mla_dense_bwd/_bwd_kernel/DESIGN.md` | `mla_dense_bwd_kernel/_bwd_kernel_DESIGN.md` | md5 `f46ae7b791f37e524bcb17e863312427` both |

`_mla_dense_bwd_kernels.py` is the GPU extract kept as the migration record only: nothing imports
it at runtime (the wrapper's import block points at `.mla_dense_bwd_kernel`), so it is *not*
expected to track the Cube revision.  Verified with `grep -rn _mla_dense_bwd_kernels`: the only
hits are the wrapper comment and the pre-integration wrapper backups in `history_version/`.

### 验证结果（口径修正后重跑，最终）

- report_run_json: `examples/TileOPs/reports/tileops/20261125_044632_077346_MLADenseBwdOp/run.json`
- report_md: `examples/TileOPs/reports/tileops/20261125_044632_077346_MLADenseBwdOp/report.md`
- report_html: `examples/TileOPs/reports/tileops/20261125_044632_077346_MLADenseBwdOp/report.html`
- report `status`: **passed** (CLI exit 0, `warnings: []`)
- `summary`: `correctness_passed=true` (10/10, 0 failed), `benchmark_passed=true`, `benchmark_tests=5`,
  `benchmark_failed=0`, `invalid_profile_count=0`, `invalid_acceptance_count=0`,
  `msprof_case_count=5`, `profiler_fallback_count=0`, `kernel_filter_fallback_count=0`
- acceptance unit: `cube`, `peak_used.compute_tflops=378.0` for all 5 cases; metric `MFU`;
  each case reports `pass=False` against the 90% target (23.1 / 23.1 / 24.6 / 24.7 / 21.2%), which is
  the honest efficiency number, not an invalidity.
- 重跑原因（口径修正）: `tileops/reporting/compute_units.json` 的 `MLADenseBwdOp` 由 `vector` 改为
  `cube`（evidence 采自本 op 的 msprof capture：cube 25.5% / vec 44.3%、93 TFLOP/s > Vector 峰 47），
  `tests/test_reporting_acceptance.py::test_compute_unit_map_covers_every_migrated_operator` 的期望同步
  改为 `cube`（由 conductor 侧完成，本 stage 未改这些文件）。上一轮
  `reports/tileops/20261125_043620_849427_MLADenseBwdOp/` 因旧 map（vector 47 TFLOPS → MFU 197.8%）
  触发 `physically-impossible` 熔断而 `status=partial`（`invalid_acceptance_count=5`），保留作证据。

<details><summary>上一轮（口径修正前）记录</summary>

- report_run_json: `examples/TileOPs/reports/tileops/20261125_043620_849427_MLADenseBwdOp/run.json`
- report `status`: partial（`invalid_acceptance_count=5`；correctness 与全部 msprof 采集均有效）。
  原因：`tileops/reporting/compute_units.json` 当时仍记录 `MLADenseBwdOp: unit=vector`（evidence 是
  重设计前的 `aic_cube_ratio 8.3% / aiv_vec_ratio 73.5%`），Vector 峰 47 TFLOPS 使 93.0 TFLOP/s 达
  197.8%，触发 `physically-impossible: achieved compute exceeds the peak`。本轮 capture
  （`artifacts/msprof/.../ArithmeticUtilization_*.csv`，block 0）实测 `aic_cube_ratio 25.5%`
  （`aic_cube_fp_ratio 25.5%`、int 0）、`aiv_vec_ratio 44.3%`，证明 FLOPs 在 Cube 上执行。

</details>

- correctness: **pass, 10/10** (`summary.correctness_passed=true`, `correctness_failed=0`),
  `avg_max_abs_err=1.32e-02`; `pytest tests/ops/test_mla_dense_bwd.py -q` -> `10 passed in 121.46s`
  (log: `examples/mla_dense_bwd/_bwd_kernel/evidence/s5/pytest_ops_integrated.log`)
- benchmark: 5 cases, all `prof_mode=msprof` (each capture holds 5 ops: `Range`, `ZerosLike` plus the
  three `*_main_kernel`), `invalid_profile_count=0`, `invalid_acceptance_count=0`,
  `benchmark_passed=true`
  - `T_op` = sum of every kernel of one call (`tileops_msprof_metadata.json:t_op_us`):

| label | dtype | T_op (us) | achieved TFLOP/s | MFU (cube 378) | previous round (events) | speed-up |
|---|---|---:|---:|---:|---:|---:|
| ds-v3-4k | bf16 | 20571.7 | 87.1 | 23.1% | (invalid capture) | n/a |
| ds-v3-4k | fp16 | 20572.4 | 87.1 | 23.1% | (invalid capture) | n/a |
| **ds-v3-b2-8k** | bf16 | **154419.2** | **92.9** | **24.6%** | **455066.6** | **2.95x** |
| kimi-k2-8k | bf16 | 38421.1 | 93.3 | 24.7% | 113774.4 | 2.96x |
| ds-v2-lite-3k | bf16 | 6296.7 | 80.1 | 21.2% | 16621.7 | 2.64x |

  - `ds-v3-b2-8k` breakdown (`_bwd_main_kernel` 151099.0 + `_delta_main_kernel` 715.0 +
    `_dq_land_main_kernel` 1642.3 = **153456.3 us for the 4 kernels**, plus the framework helpers
    `ZerosLike` 958.3 and `Range` 4.6 -> 154419.2 us).  The Cube redesign's `_bwd_main_kernel`
    therefore carries 97.9% of the whole call; the dev-stage figure (150.7 ms, 3.02x) reproduces.
  - acceptance per case: `metric=MFU`, `unit=cube`, `peak_used.compute_tflops=378.0`,
    `status=measured`, `value` 23.05 / 23.05 / 24.57 / 24.68 / 21.18 %, `pass=False` against the 90 %
    target (the honest efficiency, not an invalidity); the only `notes` entry is
    `report-underreports: use t_op_us`.
  - `latency_us` in the report (208.17 us for ds-v3-4k, 958.32 us for ds-v3-b2-8k) is the median of
    the *filtered* op capture (the `Range_*` helper), which is why `T_op` -- not `latency_us` -- is
    the number quoted above.

### B=2 / S=8192 / H=128 non-silent check through the integrated op

`examples/mla_dense_bwd/_bwd_kernel/evidence/s5/check_b2s8k_op.py --heads 0,127`
(log `.../evidence/s5/check_b2s8k_op.log`, exit 0) drives `MLADenseBwdOp` (integrated op ->
integrated wrapper -> integrated `_bwd_kernel`) at the production shape, bf16, causal.  It reuses
the development `--level big` ideas only: the chunked float32 forward for `o`/`lse` (the
`_stats_npu` loop, extended to also return `o`, because the op recomputes
`delta = rowsum(o * do)`) and `bk.golden_head` for the sliced fp64 reference; no large golden was
rewritten.

- structural: `dq/dk/dv` finite for both requests; non-zero counts per request
  `dq b0 201314301/201326592`, `dq b1 201314684/201326592`,
  `dk b0/b1 201326592/201326592`, `dv b0 134217728/134217728`, `dv b1 134217727/134217728`;
  request 1 key rows 0..63 are fully populated (`dk` zeros `0/1572864`, `dv` zeros `0/1048576`,
  max|.| 3.27 / 6.84) -> **no cross-request overwrite**, i.e. the 4-D per-request store window the
  wrapper passes survives integration (a 3-D packed view would have zeroed that region).
- sliced reference, `(request, head)` in `{(0,0), (0,127), (1,0), (1,127)}`, ~16.8M elements:
  **0 elements** outside `atol + rtol|ref|` (both the dev floor `atol 5e-3` and the op-test floor
  `atol 1.6e-2`, `rtol 1.6e-2`); worst gaps `dq 4.9e-3`, `dk 1.0e-2`, `dv 1.8e-2`; the worst
  ratio to the threshold anywhere is 0.51 (`dq`, b0 h0), 0.30-0.32 for `|ref| >= 0.1`.
- op-level `T_op` (2 reps, min, whole call) 154.07 ms -- matches the msprof `T_op` 154.25 ms and the
  dev-stage 150.7 ms; the baseline was 455.3 ms.
- probe artifact worth recording: comparing the same output against an fp64 golden that
  *re-derives* `lse`/`delta` (as `golden_head` does) leaves a handful of elements over the dev
  floor (`dq 5 / dk 17 / dv 9` of 16.8M, max gap 1.8e-2).  Holding `lse`/`delta` at the values the
  kernel actually consumes (the op's own) drops all three counts to 0, so the residual is the
  fp32-from-16-bit forward statistics, not the kernel -- the same discriminator the development
  `run_big` gets by overwriting `lse`/`delta` with the fp64 statistics.

### 调试历史

- none in this round: integration was idempotent-clean (wrapper untouched), correctness 10/10 and
  every msprof capture valid on the first full report.  The only non-pass item of the first report
  was the acceptance tripwire (`compute_units.json` still `vector`), a reporting-metadata staleness;
  it was **not** fixed here (out of scope) but resolved conductor-side, and this round's re-run
  ("口径修正后重跑") confirms `invalid_acceptance_count=0` / `status=passed` with better throughput
  numbers than the stale-unit case (154419.2 vs 154251.2 us is run-to-run noise).

### 修改文件清单

- 未修改任何 kernel / wrapper / tests / benchmarks / manifest / ops / workloads 文件.
- 集成包：`_bwd_kernel.py` / `_delta_kernel.py` / `_dq_land_kernel.py` + 三份 `*_DESIGN.md` +
  `__init__.py` 由 `integrate_kernel.py` 整文件覆盖为任务目录的当前（Cube）版本；
  `integration_log.md` / `integration_report.json` 更新；`history_version/` 未新增备份（无改动）。
- 新增证据（任务目录，仅新增不改既有）：
  `examples/mla_dense_bwd/_bwd_kernel/evidence/s5/{check_b2s8k_op.py, check_b2s8k_op.log,
  pytest_ops_integrated.log, report_s5_cube.log, report_s5_cube_rerun.log}`
- conductor 侧（非本 stage）：`tileops/reporting/compute_units.json`（`MLADenseBwdOp` -> `cube`）与
  `tests/test_reporting_acceptance.py` 的期望同步；本 stage 只重跑报告并更新本日志

## 验证命令

```
source .agents/platforms/toolchains/ascend/env-950pr.sh
export ASCEND_RT_VISIBLE_DEVICES=0 TMPDIR=/workspace \
       TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/mla_dense_bwd
cd examples/TileOPs
/workspace/venv-ascend950/bin/python .agents/skills/add-npu-op/scripts/integrate_kernel.py \
  --meta tileops/kernels/attention/mla_dense_bwd/.migration_meta.json \
  --task-dir /workspace/tilelang-mlir-ascend-950/examples/mla_dense_bwd
/workspace/venv-ascend950/bin/python -m pytest tests/ops/test_mla_dense_bwd.py -q
/workspace/venv-ascend950/bin/python ../../mla_dense_bwd/_bwd_kernel/evidence/s5/check_b2s8k_op.py
/workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op MLADenseBwdOp --prof-mode msprof
# 口径修正（compute_units.json MLADenseBwdOp -> cube）后的最终重跑：
rm -rf /tmp/tileops_msprof_*
/workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op MLADenseBwdOp --prof-mode msprof
```

## Round 1 (pre-Cube baseline, 2026-11-23) -- retained history

- report: `reports/tileops/20261123_114002_550215_MLADenseBwdOp/` (`status=partial`,
  correctness 10/10, `invalid_profile_count=2`, `ds-v3-b2-8k` 455066.6 us via the `events` fallback)
- attempt 1 (wrapper glue): `Kernel expected 11 inputs, but 3 are provided` -> the Stage 3 factory
  already returns the compiled 11-input program, so `default_config={}` and `_compile` returns
  `self.kernel` directly (backup `history_version/mla_dense_bwd_s5_attempt1.py`).
- Round 1 also recorded that a multi-launch op cannot be filtered by one `--kernel-name`; the
  framework now sums every launched kernel into `t_op_us`, which is why this round's captures are
  all valid (`invalid_profile_count=0`).

## Stage 5 round — `dk` 单 head 整块 NaN 修复后的集成验收 — 2026-12-01

本轮**只验收**：kernel / op / manifest / test / bench / wrapper 均未改动，集成包内除本 log 与
`integration_report.json` 外无新增文件，未运行 `integrate_kernel.py`（无源码刷新需求）。

### 1. 部署件核验（修复已由开发侧落到部署文件）

| 文件 | 本轮 sha256 | 上一版 sha256 | 备份 |
|---|---|---|---|
| `.../mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py` | **`604a54de…`** | `dbcbe8b9…` | `history_version/_bwd_kernel_pre_dkfix.py`（= `dbcbe8b9…`，实测一致） |

`diff -u history_version/_bwd_kernel_pre_dkfix.py perf_opt/_bwd_kernel.py` 只有 **masked epilogue 两处**
（`a2_fast` 分支 + always-masked 分支），语义均为

```python
dsv = T.if_then_else(vis, pv * (dp_u[i, j] - dlt_u[j]), T.cast(0, "float32"))
dsT_u[i, j] = T.cast(dsv, dt)
```

`dual_copy`/tile/GEMM/调度行**零改动**（diff 中只出现这两处 hunk + 注释）。

生效路由复核（运行时，非仅 import）：`mla_dense_bwd._bwd_kernel.__module__ ==
tileops.kernels.attention.mla_dense_bwd.mla_dense_bwd_kernel.perf_opt._bwd_kernel`，且每次 report
前后重算 sha 均为 `604a54de…`。

> 说明：集成包的 **baseline 路径** `_bwd_kernel.py`（sha256 `9824d01…`，v4 冻结版）不是生效路由，本轮
> 未触碰，因此**不含** bandpersist 与本次 dk 修复。这是既有设计（wrapper 自 A5 轮起指向 `perf_opt`），
> 记录在此以免有人误把 baseline 当作当前部署。

### 2. pytest

`pytest tests/ops/test_mla_dense_bwd.py -q` -> **10 passed, 14 warnings in 284.62 s**(0:04:44)。

### 3. 边界几何复核（`examples/batch2/verify_edges/sweep.py`）

`--op mla_dense --fast`（4 几何，2 seed × 6 repeat）：

| 几何 | 非有限 cell | `dk`/`dv` 逐位 | `dq` 逐位 | golden 分级 |
|---|---:|---|---|---|
| B1 S=96 H4 | **0** | 一致 | 一致 | marginal（2.5e-6, 1 ulp） |
| B1 S=97 H4 | **0** | 一致 | 一致 | marginal（2.5e-6） |
| B1 S=100 H4 | **0** | 一致 | 一致 | marginal（2.4e-6） |
| B1 S=97 H128 | **0** | 一致 | 一致 | marginal（1.4e-6） |

`marginal` 是扫描器对「bf16 输出 + fp32 参考、≤1e-5 元素超带 1 ulp」的既有分级（`RESULT.md` §1.3），
非功能错误，且与修复前同量级。

**4 个原失败几何中的 dense 两个**（独立进程各跑 1 次，193 再加跑至 5 进程）：

| 几何 | 修复前 | 本轮 |
|---|---|---|
| `B1 S=97 H127` | `dk[0,:,126,:]` **18624** 格 `0x7fff` | 非有限 **0**，`dk/dv/dq` 逐位一致，marginal（2/2 进程） |
| `B1 S=193 H127` | `dk[0,:,27,:]` **37056** 格非有限 | 非有限 **0**，`dk/dv` 逐位一致；`dq` 有 **1 个元素** 差 1 ulp（5/5 进程） |

`dq` 那 1 个元素：`0x3bc2`(0.00592041015625) vs `0x3bc1`(0.005889892578125)，4.71M 元素中的 1 个、
1 ulp，远在 `atol=max(5e-3,rtol)/rtol=1.6e-2` 带内 —— 是 `dq_acc` 用 `T.atomic_add` 的既有
**F3 累加顺序**效应（`RESULT.md` §3.4 已在 S=296→8 / S=1056→303 / 生产 8k→415 个元素上记录）。
它与本次修复无关：被 mask 的 lane 属于**永不落盘**的 query 行。

**A/B 旁证（不改任何文件）**：用 `importlib` 把 `history_version/_bwd_kernel_pre_dkfix.py`（`dbcbe8b9…`）
在内存里换回 wrapper 的工厂，同一几何同一输入：

| 变体 | seed 20261201 | seed 20261202 |
|---|---|---|
| prefix `dbcbe8b9` | `dk` 非有限 **37056**；dq diff 0 | `dk` 0；dq diff 0 |
| postfix `604a54de` | `dk` 非有限 **0**；dq diff 1 | `dk` 0；dq diff 0 |

=> 修复确实消掉 NaN（不止 pytest 级验证），且 `dk/dv` 逐位不变。

### 4. 生产报告（性能验收）

- `run.json`: `examples/TileOPs/reports/tileops/20261201_035414_450141_MLADenseBwdOp/run.json`
- `report.md`: `examples/TileOPs/reports/tileops/20261201_035414_450141_MLADenseBwdOp/report.md`
- `status = passed`，`correctness_passed=true`（**10/10**），`benchmark_passed=true`（5/5），
  `msprof_case_count=5`，`invalid_acceptance_count=0`，`invalid_profile_count=0`，
  `profiler_fallback_count=0`，`kernel_filter_fallback_count=0`

| case | dtype | 本轮 t_op_us | 修复前（`20261130_111249`） | Δ |
|---|---|---:|---:|---:|
| ds-v3-4k | bfloat16 | 9 998.58 | 9 946.74 | **+0.52%** |
| ds-v3-4k | float16 | 9 998.58 | 9 943.60 | **+0.55%** |
| ds-v3-b2-8k | bfloat16 | **74 440.74** | 74 223.10 | **+0.29%** |
| kimi-k2-8k | bfloat16 | 18 214.12 | 18 130.52 | **+0.46%** |
| ds-v2-lite-3k | bfloat16 | 3 168.37 | 3 147.66 | **+0.66%** |

全部 ≤ +0.7%，无 case 越过 1% 红线（提示里的 8k ≈74.7 / 4k ≈9.95 / kimi ≈18.2 / 3k ≈3.15 均命中）。
MFU：8k 50.96%、kimi 52.07%、4k 47.43%、3k 42.10%（cube）。

### 5. 本轮问题（不在本 stage 可修范围）

1. `dq` 的 1 元素 1 ulp 非确定性（`T.atomic_add` 顺序）依旧存在，属既有 F3，不在本算子修复目标内。
2. 集成包 baseline 路径 `_bwd_kernel.py` 与 `perf_opt` 已分叉（前者为 v4 快照），见 §1 说明。
3. `sweep.py --op mla_varlen --fast` 的 H128 几何参数构造错误（`[97]` 应为 `[[97]]`），与本算子无关，
   在 varlen 日志中记录。

### 6. 命令

```bash
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs
export TMPDIR=/workspace TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-dkfix \
       TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/mla_dense_bwd
/workspace/venv-ascend950/bin/python -m pytest tests/ops/test_mla_dense_bwd.py -q
/workspace/venv-ascend950/bin/python ../batch2/verify_edges/sweep.py --op mla_dense --fast
/workspace/venv-ascend950/bin/python ../batch2/verify_edges/sweep.py --op mla_dense --case "S_q=S_kv=97 H127"
/workspace/venv-ascend950/bin/python ../batch2/verify_edges/sweep.py --op mla_dense --case "S_q=S_kv=193 H127"
/workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op MLADenseBwdOp --prof-mode msprof
```

## Stage 5 round 2 — baseline 路径同步 dk 修复 — 2026-12-01

上一轮记录的问题 4（集成包 baseline 路径 `_bwd_kernel.py` 是 v4 快照、不含 dk 修复）本轮已消除。
live route（wrapper → `perf_opt`）本轮**未改**，报告结论不受影响。

### 做了「移植」而不是「覆盖」

`baseline`（`9824d01…`，Stage-3 v4 代码）与 `perf_opt`（`604a54de…`，v4 + SIMD epilogue + aic-order +
bandpersist + dk 修复）**不是同一份代码**，整文件覆盖会顺手把 Stage-3 结构换成调优版结构（语义等价但
并非本任务授权的改动），因此按指示**手工移植**那一处 `if_then_else`。

| 项目 | 值 |
|---|---|
| 备份 | `history_version/_bwd_kernel_baseline_pre_dkfix.py` = `9824d013…`（原文件，实测一致） |
| 移植后 | `_bwd_kernel.py` = `19a68ee44c5a…` |
| 改动位置 | `_epilogue` 的两条 masked arm（`a2_fast` 的 else 分支 + always-masked 分支），共 2 hunk / +14 行 |
| 未改 | fast arm（整块可见）仍是 `p * (dp - dlt)`；tile / GEMM / `dual_copy` / 调度零改动 |
| wrapper | 仍 `from .mla_dense_bwd_kernel.perf_opt._bwd_kernel import _bwd_kernel`（切换块未动） |

diff 摘要（与备份比，仅一处模式重复两次）：

```diff
-                        dsT_u[i, j] = T.cast(pv * (dp_u[i, j] - dlt_u[j]), dt)
+                        dsv = T.if_then_else(vis, pv * (dp_u[i, j] - dlt_u[j]),
+                                             T.cast(0, "float32"))
+                        dsT_u[i, j] = T.cast(dsv, dt)
```

### 两条路径的 NaN smoke（`B=1, S_q=S_kv=97, H=127, bf16, causal`）

| 路径 | 非有限 cell | zero 计数 |
|---|---|---|
| wrapper 默认（`perf_opt`） | dq 0 / dk 0 / dv 0 | dq 11 523 / dk 2 / dv 1 |
| 包内 baseline（内存换入，未改 wrapper） | dq 0 / dk 0 / dv 0 | dq 11 523 / dk 2 / dv 1 |

**移植必要性证据（可靠复现几何 `S=193, H=127`，seed 20261201）**：

| 变体 | dk 非有限 |
|---|---:|
| baseline **移植前**（`history_version/_bwd_kernel_baseline_pre_dkfix.py`） | **37 056** |
| baseline **移植后** | **0** |
| `perf_opt`（live route） | **0** |

这条 A/B 同时证明 smoke 走的确实是 baseline 文件（否则移植前的 37 056 不会出现）。
另注：`S=97,H=127` 上移植前也是 0 —— 该缺陷是**状态依赖**的（`RESULT.md` §3.2 已记录），
判据要选 `S=193,H=127` 这种确定性复现的几何。
