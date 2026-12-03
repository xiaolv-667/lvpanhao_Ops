"""Append one measurement per workload to ``perf_opt/perf_records.jsonl`` (append-only).

Field contract: ``_shared/standards/signal-registry.md`` §5.  Rows are produced
from a ``report_arm.py`` summary (production report, median of N independent
runs) or from the harness summary (``bench_prod.py``), never hand-typed.

    python perf_opt/experiments/emit_records7.py --round 0 \
        --candidate-id baseline-r6-prod --phase baseline \
        --module perf_opt/RoPEFwdOp_baseline.py --summary perf_opt/profiles/report/base_r7.json
"""

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
TASK = os.path.dirname(PERF)
KERNEL_ID = ("tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py"
             "::_rope_positions_kernel::main")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--candidate-id", required=True)
    ap.add_argument("--parent-id", default=None)
    ap.add_argument("--phase", required=True,
                    choices=["baseline", "candidate", "merged", "final"])
    ap.add_argument("--module", required=True)
    ap.add_argument("--summary", required=True)
    ap.add_argument("--l0-pass", default="1")
    ap.add_argument("--note", default="")
    args = ap.parse_args()

    state = json.load(open(os.path.join(TASK, ".stage_state.json"), encoding="utf-8"))
    module = os.path.abspath(args.module)
    sha = hashlib.sha256(open(module, "rb").read()).hexdigest()
    s = json.load(open(args.summary, encoding="utf-8"))
    us = s["median_us"]
    runs = ",".join("examples/TileOPs/reports/tileops/%s" % r
                    for r in s.get("runs") or [] if r)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    n = 0
    with open(os.path.join(PERF, "perf_records.jsonl"), "a", encoding="utf-8") as f:
        for wid, val in sorted(us.items()):
            rec = {
                "round": args.round,
                "candidate_id": args.candidate_id,
                "parent_id": args.parent_id,
                "kernel_id": KERNEL_ID,
                "workload_id": wid,
                "phase": args.phase,
                "artifact_path": os.path.relpath(module, TASK),
                "artifact_sha256": sha,
                "duration_us": val,
                "l0_pass": args.l0_pass == "1",
                "msprof_raw_path": runs,
                "timestamp": ts,
                "hardware_id": state["hardware_id"],
                "toolchain_id": state["toolchain_id"],
                "platform_config": state["platform_config"],
                "platform_runtime": state["platform_runtime"],
                "note": args.note,
            }
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            n += 1
    print(f"appended {n} rows ({args.phase}, round {args.round}, "
          f"{args.candidate_id}) sha256={sha[:12]}")


if __name__ == "__main__":
    main()
