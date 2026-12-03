"""Append one measurement row to ``perf_opt/perf_records.jsonl`` (append-only).

Reads a ``collect.py`` JSON payload (per-op Task Duration sums, pipe ratios, ...)
and the task state, and appends exactly one row with the signal-registry §5
fields.  Numbers are copied from the payload, never hand-typed.

    python append_record.py --payload profiles/round0/x.json \
        --round 0 --candidate-id baseline-prod --phase baseline \
        --artifact MLADenseBwdOp.py --l0-pass true --atomic-us 0
"""

import argparse
import datetime as _dt
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
STATE = TASK / ".stage_state.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payload", required=True, help="collect.py JSON payload")
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--candidate-id", required=True)
    ap.add_argument("--parent-id", default=None)
    ap.add_argument("--phase", required=True,
                    choices=["baseline", "candidate", "merged", "final"])
    ap.add_argument("--artifact", required=True, help="path measured (relative to perf_opt)")
    ap.add_argument("--artifact-abs", default="")
    ap.add_argument("--l0-pass", default="true")
    ap.add_argument("--atomic-us", type=float, default=None,
                    help="dQ store-atomic segment of this case (ablation main - main)")
    ap.add_argument("--note", default="")
    ap.add_argument("--kernel-id", default="")
    ap.add_argument("--workload-id", default="")
    args = ap.parse_args()

    p = json.loads(Path(args.payload).read_text())
    state = json.loads(STATE.read_text())
    with open(HERE / "workload_inventory.json") as fh:
        inv = json.load(fh)
    wl = args.workload_id or p["case"]
    if not args.workload_id:
        for w in inv["workloads"]:
            if w["workload_id"] == p["case"]:
                wl = w["workload_id"]
                break
    kernel_id = args.kernel_id or inv["kernel_id"]

    art_abs = Path(args.artifact_abs) if args.artifact_abs else (HERE / args.artifact)
    row = {
        "round": args.round,
        "candidate_id": args.candidate_id,
        "parent_id": args.parent_id,
        "kernel_id": kernel_id,
        "workload_id": wl,
        "phase": args.phase,
        "artifact_path": args.artifact,
        "artifact_sha256": sha(art_abs),
        "duration_us": p.get("median_us", p["task_duration_us"]),
        "l0_pass": args.l0_pass.lower() == "true",
        "per_op_us": {k: v["sum_us"] for k, v in p["ops"].items()},
        "main_us": p.get("median_main_us", p["main_us"]),
        "iterations": p["iterations"],
        "us_per_iteration": p["us_per_iteration"],
        "captured_samples": p["captured_samples"],
        "launch_count_per_call": p["per_call_launches"],
        "window_ok": p.get("window_ok"),
        "pipe": p.get("pipe"),
        "atomic_us": args.atomic_us,
        "implementation": args.candidate_id,
        "t_op_from": "sum of every captured launch of one call",
        "msprof_raw_path": p["raw_profile_dir"],
        "measurement": "msopprof Task Duration(us), one operator call per capture window",
        "repeats_us": p.get("repeats_us"),
        "median_us": p.get("median_us", p["task_duration_us"]),
        "spread_pct": p.get("spread_pct"),
        "note": args.note,
        "timestamp": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware_id": state["hardware_id"],
        "toolchain_id": state["toolchain_id"],
        "platform_config": state["platform_config"],
        "platform_runtime": state["platform_runtime"],
    }
    with open(HERE / "perf_records.jsonl", "a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(f"appended {wl} {args.phase} {row['duration_us']} us -> perf_records.jsonl")


if __name__ == "__main__":
    main()
