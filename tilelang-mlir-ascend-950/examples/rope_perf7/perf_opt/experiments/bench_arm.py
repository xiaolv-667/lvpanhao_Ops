"""Run the task harness (``bench_prod.py``) over a list of workloads for one variant.

Single-capture protocol, 10-sample median, identical window to the production
report; used for direction finding.  Adjudication uses ``report_arm.py``.

    python perf_opt/experiments/bench_arm.py --module perf_opt/RoPEFwdOp.py \
        --tag r7_final --workloads all
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
ALL = [
    "llama3-8b-b2-2k-float32",
    "llama3-8b-prefill-4k-bfloat16",
    "llama3-8b-prefill-4k-float16",
    "gptj-6b-prefill-float16",
    "phi-2-query-only-bfloat16",
    "llama3-8b-decode-b64-bfloat16",
    "gptj-6b-decode-b32-float16",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--workloads", nargs="+", default=["all"])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--skip-l0", action="store_true")
    args = ap.parse_args()

    wls = ALL if args.workloads == ["all"] else args.workloads
    module = os.path.abspath(args.module)
    out_dir = os.path.join(PERF, "profiles", "harness", args.tag)
    os.makedirs(out_dir, exist_ok=True)
    log_dir = os.path.join(PERF, "logs", "harness", args.tag)
    os.makedirs(log_dir, exist_ok=True)
    summary = {"tag": args.tag, "module": os.path.basename(module),
               "harness": "bench_prod (msopprof Roofline, warm_up=5, launch_count=10)",
               "median_us": {}}
    for wid in wls:
        js = os.path.join(out_dir, f"{wid}.json")
        cmd = [sys.executable, os.path.join(HERE, "bench_prod.py"),
               "--module", module, "--workload", wid, "--reps", str(args.reps),
               "--tag", f"{args.tag}_{wid}", "--json", js]
        if args.skip_l0:
            cmd.append("--no-l0")
        p = subprocess.run(cmd, cwd=os.path.dirname(PERF), capture_output=True, text=True)
        with open(os.path.join(log_dir, f"{wid}.log"), "w") as f:
            f.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
        if p.returncode != 0:
            print(f"[FAIL] {wid} rc={p.returncode} (see {log_dir}/{wid}.log)")
            continue
        d = json.load(open(js))
        summary["median_us"][wid] = d["median_us"]
        print(f"{wid:42s} {d['median_us']:8.3f} us  medians={d['medians']}", flush=True)
    with open(os.path.join(PERF, "profiles", "harness", f"{args.tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary["median_us"]))


if __name__ == "__main__":
    main()
