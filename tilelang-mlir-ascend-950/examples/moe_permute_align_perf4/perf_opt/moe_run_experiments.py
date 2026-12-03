"""Run one MoEPermuteAlignFwdOp variant over the full manifest set and record it.

Stage 4 experiment driver (perf_opt).  For one variant file it:
  1. runs the operator's own correctness suite against the variant (L0),
  2. measures all 12 manifest workloads through `moe_bench_one.py` (platform
     msprof protocol, `--reps` independent capture processes, median),
  3. appends one `perf_records.jsonl` line per workload (append-only).

Usage (cwd = examples/TileOPs):
    python <this file> --variant <abs.py> --candidate-id m1 --round 1 \
        --phase candidate --reps 3 --records ../moe_permute_align_perf4/perf_opt/perf_records.jsonl
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.join(HERE, "moe_bench_one.py")
STATE = os.path.join(os.path.dirname(HERE), ".stage_state.json")

LABELS = [
    "kimi-k2-t1", "kimi-k2-t32", "kimi-k2-t512", "kimi-k2-t4096",
    "ds-v3-t1", "ds-v3-t32", "ds-v3-t512", "ds-v3-t4096",
    "qwen3-235b-t1", "qwen3-235b-t32", "qwen3-235b-t512", "qwen3-235b-t4096",
]

KERNEL_ID = "tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel::MoEPermuteAlignKernel::forward"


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
    ap.add_argument("--variant", required=True)
    ap.add_argument("--candidate-id", required=True)
    ap.add_argument("--parent-id", default="")
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--phase", default="candidate")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--records", required=True)
    ap.add_argument("--labels", default="")
    ap.add_argument("--skip-l0", action="store_true")
    ap.add_argument("--l0", default=None, help="reuse a known L0 result: pass/fail")
    args = ap.parse_args()

    variant = os.path.abspath(args.variant)
    sha = hashlib.sha256(open(variant, "rb").read()).hexdigest()
    labels = [s for s in args.labels.split(",") if s] or LABELS
    plat = platform_fields()

    if args.l0 is not None:
        l0_pass = args.l0 == "pass"
    elif args.skip_l0:
        l0_pass = None
    else:
        print(f"[l0] running tests against {os.path.basename(variant)}", flush=True)
        rc = subprocess.run([sys.executable, BENCH, "--variant", variant, "--l0"],
                            cwd=os.getcwd()).returncode
        l0_pass = rc == 0
        print(f"[l0] {'PASS' if l0_pass else 'FAIL'}", flush=True)
        if not l0_pass:
            print(json.dumps({"l0": "fail", "stopped": True}))
            return 1

    out = []
    for label in labels:
        cmd = [sys.executable, BENCH, "--variant", variant, "--workload", label,
               "--reps", str(args.reps)]
        res = subprocess.run(cmd, cwd=os.getcwd(), capture_output=True, text=True)
        lines = [ln for ln in res.stdout.splitlines() if ln.strip().startswith("{")]
        if res.returncode != 0 or not lines:
            print(f"[{label}] FAILED rc={res.returncode}\n{res.stderr[-2000:]}", flush=True)
            return 2
        summary = json.loads(lines[-1])
        first = json.loads(lines[0])
        dur = summary["median_us"]
        rec = {
            "round": args.round,
            "candidate_id": args.candidate_id,
            "parent_id": args.parent_id,
            "kernel_id": KERNEL_ID,
            "workload_id": label,
            "phase": args.phase,
            "artifact_path": variant,
            "artifact_sha256": sha,
            "duration_us": dur,
            "l0_pass": l0_pass,
            "msprof_raw_path": first.get("artifact", ""),
            "launch_count": summary.get("launch_count"),
            "launches": first.get("launches", []),
            "samples_us": summary["samples"],
            **plat,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        with open(args.records, "a") as f:
            f.write(json.dumps(rec) + "\n")
        out.append((label, dur, [l["us"] for l in rec["launches"]]))
        print(f"[{label}] {dur:.3f} us  launches={[l['us'] for l in rec['launches']]}", flush=True)

    print(json.dumps({"variant": os.path.basename(variant), "candidate_id": args.candidate_id,
                      "l0_pass": l0_pass,
                      "results": {k: v for k, v, _ in out}}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
