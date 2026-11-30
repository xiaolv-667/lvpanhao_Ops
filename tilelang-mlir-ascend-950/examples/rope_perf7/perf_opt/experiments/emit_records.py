"""Emit perf_opt/perf_records.jsonl for the rope round-5 Stage 4 run.

Every row is one kernel-workload measurement under the task platform protocol
(msopprof ``Task Duration(us)``: one capture window around one operator call).
``phase=baseline`` / ``phase=final`` rows are the production report numbers
(``tileops.reporting.cli run --op RoPEFwdOp --prof-mode msprof``), which is the
adjudication protocol for this operator; ``phase=candidate`` rows are the
branch measurements of this round (same msopprof metric, harness driver).

    python perf_opt/experiments/emit_records.py
"""

import hashlib
import json
import os
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
TASK = os.path.dirname(PERF)

KERNEL_ID = ("tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py"
             "::_rope_positions_kernel::main")
BASE_PROD = ("examples/TileOps/tileops/kernels/rope/rope/rope_kernel/perf_opt/"
             "_rope_positions_kernel.py")
FINAL = "RoPEFwdOp.py"  # relative to perf_opt/ (gate 4 resolves it there)

HW = "ascend-950pr-9579"
TC = "ascend"
# hardware/toolchain evidence exactly as the task state records it (gate 4
# compares these dicts verbatim)
_STATE = json.load(open(os.path.join(TASK, ".stage_state.json"), encoding="utf-8"))
PCONF = _STATE["platform_config"]
PRUN = _STATE["platform_runtime"]

# Production report medians (Task Duration us).  Baseline: round-2 kernel
# (sha 162d7ed3) measured in this task at 20261126_214104_015264 /
# 20261126_214617_527618.  Final: the round-5 kernel (sha 8cb04a08) measured at
# 20261126_213519_394534 / 20261126_213839_582925 / 20261126_214407_182195.
BASE = {
    "llama3-8b-b2-2k-float32": 120.306,
    "llama3-8b-prefill-4k-bfloat16": 75.700,
    "llama3-8b-prefill-4k-float16": 75.188,
    "gptj-6b-prefill-float16": 78.575,
    "phi-2-query-only-bfloat16": 12.648,
    "llama3-8b-decode-b64-bfloat16": 6.011,
    "gptj-6b-decode-b32-float16": 4.688,
}
FINAL_US = {
    "llama3-8b-b2-2k-float32": 120.229,
    "llama3-8b-prefill-4k-bfloat16": 62.018,
    "llama3-8b-prefill-4k-float16": 63.939,
    "gptj-6b-prefill-float16": 60.440,
    "phi-2-query-only-bfloat16": 10.516,
    "llama3-8b-decode-b64-bfloat16": 5.901,
    "gptj-6b-decode-b32-float16": 3.832,
}
BASE_RAW = ("examples/TileOPs/reports/tileops/20261126_214104_015264_RoPEFwdOp,"
            "examples/TileOPs/reports/tileops/20261126_214617_527618_RoPEFwdOp")
FINAL_RAW = ("examples/TileOPs/reports/tileops/20261126_213519_394534_RoPEFwdOp,"
             "examples/TileOPs/reports/tileops/20261126_213839_582925_RoPEFwdOp,"
             "examples/TileOPs/reports/tileops/20261126_214407_182195_RoPEFwdOp")

# Branch measurements of this round (harness, 3 samples, median).
#   id: (module, {workload: us}, l0, raw dir prefix)
BRANCHES = [
    ("r1-gptj-bt16", "RoPEFwdOp_round1_gptj16.py",
     {"gptj-6b-prefill-float16": 70.869}, True, "r1_gptj16"),
    ("r1-gptj-bt8", "RoPEFwdOp_round1_gptj8.py",
     {"gptj-6b-prefill-float16": 69.495}, True, "r1_gptj8"),
    ("r1-gptj-wide-chunk", "RoPEFwdOp_round1_gptj_w.py",
     {"gptj-6b-prefill-float16": 60.594, "gptj-6b-decode-b32-float16": 4.519},
     True, "r1_gptj_w"),
    ("r1-gptj-wide-chunk-bt8", "RoPEFwdOp_round1_gptj_w2.py",
     {"gptj-6b-prefill-float16": 62.093}, True, "r1_gptj_w2"),
    ("r1-phi-shift", "RoPEFwdOp_round1_phi.py",
     {"phi-2-query-only-bfloat16": 13.974}, True, "r1_phi"),
    ("r1-phi-bt12", "RoPEFwdOp_round1_phi12.py",
     {"phi-2-query-only-bfloat16": 12.883}, True, "r1_phi12"),
    ("r1-phi-bt18", "RoPEFwdOp_round1_phi18.py",
     {"phi-2-query-only-bfloat16": 13.881}, True, "r1_phi18"),
    ("r1-phi-wide-chunk", "RoPEFwdOp_round1_phi_w.py",
     {"phi-2-query-only-bfloat16": 12.322}, True, "r1_phi_w"),
    ("r1-phi-wide-chunk-bt8", "RoPEFwdOp_round1_phi_w8.py",
     {"phi-2-query-only-bfloat16": 11.959}, True, "r1_phi_w8"),
    ("r1-phi-step9-bt3", "RoPEFwdOp_round1_phi_s9b3.py",
     {"phi-2-query-only-bfloat16": 10.398}, True, "r1_phi_s9b3"),
    ("r1-pre-bt4", "RoPEFwdOp_round1_pre_r4.py",
     {"llama3-8b-prefill-4k-bfloat16": 77.509}, True, "r1_pre_r4"),
    ("r1-pre-bt8", "RoPEFwdOp_round1_pre_r8.py",
     {"llama3-8b-prefill-4k-bfloat16": 74.377}, True, "r1_pre_r8"),
    ("r1-pre-bt16", "RoPEFwdOp_round1_pre_r16.py",
     {"llama3-8b-prefill-4k-bfloat16": 72.101}, True, "r1_pre_r16"),
    ("r1-pre-bt32", "RoPEFwdOp_round1_pre_r32.py",
     {"llama3-8b-prefill-4k-bfloat16": 74.241}, True, "r1_pre_r32"),
    ("r1-pre-wide-chunk", "RoPEFwdOp_round1_pre_h2.py",
     {"llama3-8b-prefill-4k-bfloat16": 67.477}, True, "r1_pre_h2"),
]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def row(**kw):
    base = {
        "round": 0,
        "candidate_id": "baseline-round2",
        "parent_id": None,
        "kernel_id": KERNEL_ID,
        "workload_id": None,
        "phase": "baseline",
        "artifact_path": BASE_PROD,
        "artifact_sha256": None,
        "duration_us": None,
        "l0_pass": True,
        "msprof_raw_path": BASE_RAW,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware_id": HW,
        "toolchain_id": TC,
        "platform_config": PCONF,
        "platform_runtime": PRUN,
    }
    base.update(kw)
    return base


def main():
    base_sha = sha(os.path.join(TASK, "perf_opt", "RoPEFwdOp_baseline.py"))
    final_sha = sha(os.path.join(TASK, "perf_opt", "RoPEFwdOp.py"))
    rows = []
    for wid, us in BASE.items():
        rows.append(row(workload_id=wid, duration_us=round(us, 3),
                        artifact_sha256=base_sha))
    for cid, module, meas, l0, tag in BRANCHES:
        path = os.path.join(TASK, "perf_opt", module)
        dig = sha(path)
        for wid, us in meas.items():
            rows.append(row(round=1, candidate_id=cid, parent_id="baseline-round2",
                            workload_id=wid, phase="candidate",
                            artifact_path=f"examples/rope_perf5/perf_opt/{module}",
                            artifact_sha256=dig, duration_us=round(us, 3),
                            l0_pass=l0,
                            msprof_raw_path=f"examples/rope_perf5/perf_opt/profiles/r1/{tag}_*"))
    for wid, us in FINAL_US.items():
        rows.append(row(round=1, candidate_id="r1-simd-16bit-regions",
                        parent_id="baseline-round2", workload_id=wid,
                        phase="final", artifact_path=FINAL,
                        artifact_sha256=final_sha, duration_us=round(us, 3),
                        l0_pass=True, msprof_raw_path=FINAL_RAW))
    out = os.path.join(PERF, "perf_records.jsonl")
    with open(out, "a" if os.path.exists(out) else "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print(f"{out}: +{len(rows)} rows (baseline {len(BASE)}, "
          f"candidate {sum(len(m) for _, _, m, _, _ in BRANCHES)}, final {len(FINAL_US)})")


if __name__ == "__main__":
    main()
