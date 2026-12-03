# opt_log.md — `EngramGateConvFwdOp` Stage-4 scalarisation audit (perf3)

- Task: `examples/engram_gate_conv_perf3` (scenario=optimize, mode=full, platform `ascend-950pr-9579` / `ascend`, single card).
- Baseline (read-only, = deployed Stage-4 file):
  `examples/TileOPs/tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/perf_opt/_engram_gate_conv_fwd_kernel.py`
  sha256 `3a2c4f5324a46e463a3e92fdda51b732b0fded6adf0cc773d34bdc1b43581638`.
- Output: `perf_opt/EngramGateConvFwdOp.py` — **byte-identical** to the baseline (sha `3a2c4f53…`): the audit found no removable scalarised builtin, so the deployed best is unchanged (zero regression).
- Measurement protocol: task-platform `msopprof` kernel-only **Task Duration(us)** (`measurement.scope=kernel`, `raw_evidence_field=msprof_raw_path`), adjudicated with the **production report**
  (`python -m tileops.reporting.cli run --op EngramGateConvFwdOp --prof-mode msprof`). Per-branch cost measured with `perf_opt/diagnose.py` (direct `msopprof`, `PipeUtilization` max across blocks).

---

## 1. Performance Test Data

| kernel_id | workload_id | dtype | Task Duration(us) — conductor baseline | prior report (same sha) | this session (production) |
|---|---|---:|---:|---:|---:|
| `…/engram_gate_conv_kernel/perf_opt/_engram_gate_conv_fwd_kernel.py::_engram_gate_conv_fwd_kernel::main` | train-s96 | bf16 | 8.83 | 8.110 (`20261201_110637`) | **8.539** (`20261202_035425`) |
| 同上 | train-s64 | fp16 | – | 6.474 | **6.692** |
| 同上 | train-s128 | bf16 | – | 5.659 | **5.637** |

- The three numbers per shape are the **same sha** re-measured on different days; the ±5% spread is harness run-to-run noise, not a change.
- smoke: `train-s32` (fp16) — precision only (no performance baseline). L0-1 PASS.
- skip: none.

---

## 2. Scalarisation audit

### 2.1 Source scan (hit list from the task's checklist)

| candidate form | present in this kernel? | evidence |
|---|---|---|
| `T.fill` (no ascend lowering) | **no** | `grep T.fill` = 0 |
| `T.clear` (scalar float2 loop on multi-KB fp32) | **no** — replaced by `vsts(vdup(0))` in an earlier Stage-4 round | source comment at the prologue: "A vector store is used instead of T.clear: T.clear on a multi-KB fp32 UB buffer lowers to a scalar float2 loop"; generated code uses `simd_inst::vsts_norm(zero_p, …)` |
| small-extent `T.Parallel` (<32) | **no** | `grep T.Parallel` = 0; all compute is explicit `T.simd.*` |
| `T.serial` element-wise scalar arithmetic | **no** | every `T.serial` body is `simd_inst::v*` vector ops; generated `main_kernel_simd_vf_2` has 0 scalar arithmetic |
| `T.copy` replaced by element-wise stores | **no** | loads/stores are 6 bulk descriptors + 2-D output copies + 4 strided stat copies, all `asc_copy_*_align` |
| dynamic-extent `T.copy` degrading to element-wise | **no** | all copies have compile-time extents (rc, dw, taps constants) |

So the MoE `T.fill`/`T.clear` finding is **already absorbed** by this kernel's earlier Stage-4 round (the prologue explicitly vectorised the zero fill). What remains in `aiv_scalar_time` is structural.

### 2.2 Ablation — is the remaining scalar a removable builtin or structural wait/address?

Generated device code: `perf_opt/profiles/codegen/fwd_s96.cpp`. Ablations (direct `msopprof`, s96, one capture each; `scalar/vec/mte2/mte3` = per-block max):

| branch | change (single point) | Task Duration(us) | vec | **scalar** | mte2 | mte3 | reading |
|---|---|---:|---:|---:|---:|---:|---|
| base | none (deployed) | 8.549 | 4.54 | **2.23** | 1.40 | 1.69 | – |
| nostat | drop the 4 per-row single-lane stat stores (`vsts(st[…], …, one)`) | 8.715 | 4.35 | **2.45** | 1.55 | 1.31 | removing stores does **not** lower scalar → not the culprit |
| nog | drop the redundant `g = vhat·r_v` recompute loop (fills `slot`) | 6.911 | 2.77 | **2.50** | 1.52 | 1.43 | −1.64 µs of **vec**, scalar unchanged |
| readback | replace that recompute with a `vh_ub` read-back (`UNPK_B16`) + `mem_bar(VST_VLD)` | 8.72 | 4.65 | **2.79** | 1.44 | 1.79 | the barrier costs exactly what the recompute saved → net 0 |
| minbody | strip **all** per-row compute (1 zero store/row) | 4.705 | 0.27 | **2.74** | 1.36 | 2.31 | scalar stays ~2.7 with no arithmetic → it is **wait/sync**, not arithmetic |
| loadearly | issue owned-row window loads before the prologue (overlap DMA with prologue) | 8.59 | 4.41 | **2.57** | 1.32 | 1.50 | no gain; DMA/prologue overlap too short |

**Conclusion:** `aiv_scalar_time` is dominated by pipe serialisation (vector↔DMA waits, `mem_bar`, loop/address) and does **not** drop when scalar-adjacent stores or arithmetic are removed. There is **no hit with cost ≥0.3 µs that is equivalently vectorisable**, so per the task rule (“只对成本 ≥0.3 µs 且能等价向量化的项动手”) nothing is changed. The g-loop (−1.64 µs) is the only large lever but it is a *correct, load-bearing* recompute: the correct read-back needs a `VST_VLD` barrier whose cost cancels the saving (branch `readback`, measured).

---

## 3. Iteration log — candidate vs current best

**Current best** = deployed `3a2c4f53…` (Task Duration s96 = 8.539 production / 8.549 direct).

| branch | single optimisation point | workload | Task Duration(us) | vs current best | L0 | outcome |
|---|---|---|---:|---:|---|---|
| nostat | remove per-row stat stores | s96 | 8.715 (direct) | +1.9% | not run (incorrect) | ablation only: scalar unchanged |
| nog | remove vhat recompute loop | s96 | 6.911 (direct) | −19% (incorrect) | incorrect | ablation only: shows the loop is the vec cost |
| readback | vh_ub read-back + barrier | s96 | 8.721 (direct) | +2.0% | not run | **rejected**: barrier cancels the saving |
| minbody | strip row compute | s96 | 4.705 (direct) | −45% (incorrect) | incorrect | ablation only: scalar is structural |
| loadearly | overlap owned loads with prologue | s96 | 8.592 (direct) | +0.5% | correct reorder, not gated | **rejected**: no gain |

No valid branch improved on current best; current best unchanged. Stop reason: **plateau** for this operator under the audit scope (no scalarised builtin; the prior Stage-4 rounds already took the vector/descriptor wins). No `[DESIGN_LIMIT]`: the ceiling is not a DESIGN algorithm assumption being overturned and no >2× structural speedup is indicated.

---

## Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/perf_opt/_engram_gate_conv_fwd_kernel.py::_engram_gate_conv_fwd_kernel::main | train-s64-float16 | 6.692 | 6.692 | final-unchanged |
| tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/perf_opt/_engram_gate_conv_fwd_kernel.py::_engram_gate_conv_fwd_kernel::main | train-s128-bfloat16 | 5.637 | 5.637 | final-unchanged |
| tileops/kernels/sequence_modeling/engram_gate_conv/engram_gate_conv_kernel/perf_opt/_engram_gate_conv_fwd_kernel.py::_engram_gate_conv_fwd_kernel::main | train-s96-bfloat16 | 8.539 | 8.539 | final-unchanged |
## 5. Skill Retrospective

| # | finding | vp_type |
|---|---|---|
| 1 | `aiv_scalar_time` on this SIMD kernel is **not** proportional to scalar-adjacent instruction count: removing 4 stat stores or all row arithmetic leaves it at ~2.5–2.7 µs. It is pipe serialisation/wait time. Auditing "scalarised builtins" must therefore ablate a *minimal body* (`minbody`) before claiming a builtin is the cost. | P (diagnosis) |
| 2 | The `T.fill`/`T.clear` scalarisation was already removed by the earlier Stage-4 round (zero fill via `vsts`); re-auditing the same kernel finds no remaining hit. Cross-operator audits should diff against the source comments/round history first. | C (case) |
| 3 | The `g = vhat·r_v` recompute is the only large vec lever (−1.64 µs) but the correct `vh_ub` read-back needs `VST_VLD`, whose cost equals the saving (measured readback 8.72 vs base 8.55). Recorded as a structural constant. | D (measured cost) |

Evidence: `perf_opt/profiles/codegen/fwd_s96.cpp`, `perf_opt/logs/ablations_fwd.md`, production reports `20261201_110637` (prior) and `20261202_035425` (this session).
