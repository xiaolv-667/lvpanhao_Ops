"""Run one EngramGateConvBwd kernel variant over its 3 tune workloads; record it.

Stage 4 driver (perf_opt).  Wraps `experiments/bench_one.py` (platform msprof
protocol: msopprof around one operator call, sum of every captured
`Task Duration(us)`, median of --reps independent capture processes) and appends
one `perf_records.jsonl` line per workload (append-only).

The smoke workload (train-s32) is never measured here: precision only.

Usage (cwd = examples/engram_gate_conv_bwd_perf4):
    python perf_opt/engram_run_experiments.py --module <abs.py> \
        --candidate-id baseline --round 0 --phase baseline --reps 3 \
        --records perf_opt/perf_records.jsonl
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "experiments", "bench_one.py")
STATE = os.path.join(os.path.dirname(HERE), ".stage_state.json")

LABELS = ["s64", "s128", "s96"]  # tune workloads; s32 is smoke
KERNEL_ID = ("tileops/kernels/sequence_modeling/engram_gate_conv_bwd/"
             "engram_gate_conv_bwd_kernel::_engram_gate_conv_bwd_kernel::main")
WORKLOAD_IDS = {"s64": "train-s64-float16", "s128": "train-s128-bfloat16", "s96": "train-s96-bfloat16"}


def platform_fields():
    st = json.load(open(STATE))
    return {
        "hardware_id": st["hardware_id"],
        "toolchain_id": st["toolchain_id"],
        "platform_config": st["platform_config"],
        "platform_runtime": st["platform_runtime"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--candidate-id", required=True)
    ap.add_argument("--parent-id", default="")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--phase", default="baseline")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--records", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--l0", default=None, help="pass/fail; run separately")
    args = ap.parse_args()

    module = os.path.abspath(args.module)
    sha = hashlib.sha256(open(module, "rb").read()).hexdigest()
    labels = [s for s in args.labels.split(",") if s] or LABELS
    plat = platform_fields()
    out_root = os.path.join(HERE, "profiles", "experiments")

    for label in labels:
        cmd = [sys.executable, BENCH, "--module", module, "--workload", label,
               "--reps", str(args.reps), "--out-root", out_root]
        res = subprocess.run(cmd, cwd=os.getcwd(), capture_output=True, text=True)
        lines = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
        if res.returncode != 0 or not lines:
            print(f"[{label}] FAILED rc={res.returncode}\n{res.stdout[-1500:]}\n{res.stderr[-1500:]}")
            return 2
        summary = json.loads(lines[-1])
        caps = [json.loads(ln) for ln in lines[:-1]]
        rec = {
            "round": args.round,
            "candidate_id": args.candidate_id,
            "parent_id": args.parent_id,
            "kernel_id": KERNEL_ID,
            "workload_id": WORKLOAD_IDS.get(label, label),
            "phase": args.phase,
            "artifact_path": module,
            "artifact_sha256": sha,
            "duration_us": summary["median_us"],
            "l0_pass": (None if args.l0 is None else args.l0 == "pass"),
            "msprof_raw_path": os.path.join(
                out_root, f"{os.path.basename(module)[:-3]}_{label}_r0"),
            "launch_count": 2,
            "launches_us": caps[0]["launches_us"],
            "samples_us": summary["samples"],
            **plat,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with open(args.records, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"[{label}] median={summary['median_us']:.3f} samples={summary['samples']} "
              f"launches={caps[0]['launches_us']}")

    print(json.dumps({"module": os.path.basename(module), "candidate_id": args.candidate_id,
                      "phase": args.phase, "sha": sha[:16]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
