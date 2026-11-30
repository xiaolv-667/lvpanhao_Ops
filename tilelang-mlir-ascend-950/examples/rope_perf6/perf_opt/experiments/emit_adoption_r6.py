"""Append the round-6 **production adoption** rows to ``perf_opt/perf_records.jsonl``.

Append-only: existing lines are never rewritten.  Two independent production
reports were run with the adopted file in place
(``tileops.reporting.cli run --op RoPEFwdOp --prof-mode msprof``,
``TILEOPS_TASK_DIR=examples/rope``); each report lands **one** msprof sample per
case (``metadata.sample_count = 1`` under ``--aic-metrics=Roofline``), so the row
value is the median of the two independent reports.

    python perf_opt/experiments/emit_adoption_r6.py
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
FINAL = "RoPEFwdOp.py"
RUNS = ("examples/TileOPs/reports/tileops/20261127_043436_065994_RoPEFwdOp,"
        "examples/TileOPs/reports/tileops/20261127_043800_295820_RoPEFwdOp")
# median of the two independent production reports (us)
ADOPT_US = {
    "llama3-8b-b2-2k-float32": 114.150,
    "llama3-8b-prefill-4k-bfloat16": 61.344,
    "llama3-8b-prefill-4k-float16": 61.435,
    "gptj-6b-prefill-float16": 57.645,
    "phi-2-query-only-bfloat16": 10.418,
    "llama3-8b-decode-b64-bfloat16": 5.775,
    "gptj-6b-decode-b32-float16": 3.603,
}

state = json.load(open(os.path.join(TASK, ".stage_state.json"), encoding="utf-8"))
path = os.path.join(PERF, FINAL)
sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

with open(os.path.join(PERF, "perf_records.jsonl"), "a", encoding="utf-8") as f:
    for wid, us in ADOPT_US.items():
        rec = {
            "round": 6, "candidate_id": "r6-adopted-production",
            "parent_id": "r5-merged-all", "kernel_id": KERNEL_ID,
            "workload_id": wid, "phase": "merged",
            "artifact_path": FINAL, "artifact_sha256": sha,
            "duration_us": us, "l0_pass": True, "msprof_raw_path": RUNS,
            "timestamp": ts, "hardware_id": state["hardware_id"],
            "toolchain_id": state["toolchain_id"],
            "platform_config": state["platform_config"],
            "platform_runtime": state["platform_runtime"],
        }
        f.write(json.dumps(rec, sort_keys=True) + "\n")
print(f"appended {len(ADOPT_US)} adoption rows for {FINAL} sha256={sha}")
