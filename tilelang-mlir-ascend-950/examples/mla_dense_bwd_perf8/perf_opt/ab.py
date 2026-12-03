"""Interleaved A/B for MLADenseBwdOp (task perf8).

For each rep it measures *baseline first, then candidate* on the same case, so a
machine-state drift cannot be attributed to one arm.  Each measurement is one
``collect.py`` capture (one operator call per window, msopprof Task Duration,
``T_op`` = sum of the six launches), exactly the perf6/perf7 protocol.

    cd examples/TileOPs && source ../mla_dense_bwd_perf8/perf_opt/env.sh
    python ../mla_dense_bwd_perf8/perf_opt/ab.py --cand p8_range1.py \
        --cases ds-v2-lite-3k-bfloat16 --reps 3 --tag r1_3k
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLLECT = HERE / "collect.py"


def one(impl, case, out, metrics="roofline"):
    cmd = [sys.executable, str(COLLECT), "--impl", impl, "--case", case,
           "--out", str(out), "--metrics", metrics,
           "--json", str(out.parent / (out.name + ".json"))]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          cwd=str(HERE.parents[1] / "TileOPs"))
    (out.parent / (out.name + ".stdout")).write_text(
        proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    if proc.returncode != 0:
        print(f"FAIL {impl} {case}: {proc.stderr[-1500:]}", flush=True)
        return None
    return json.loads((out.parent / (out.name + ".json")).read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True, help="candidate kernel module (in perf_opt)")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--metrics", default="roofline")
    args = ap.parse_args()
    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    cand = args.cand if args.cand == "cand" else str((HERE / args.cand).resolve())
    out_root = HERE / "profiles" / args.tag

    rows = {}
    for case in cases:
        base_vals, cand_vals = [], []
        for rep in range(args.reps):
            for impl, vals, name in (("baseline", base_vals, "base"),
                                     (cand, cand_vals, "cand")):
                payload = one(impl, case, out_root / case / f"{name}_r{rep}",
                              args.metrics)
                if payload is None:
                    continue
                vals.append(payload["task_duration_us"])
                print(f"{case:26s} r{rep} {name:5s} T_op={payload['task_duration_us']:10.1f} "
                      f"main={payload['main_us']:10.1f} us/it={payload['us_per_iteration']:.4f}",
                      flush=True)
        if not base_vals or not cand_vals:
            continue
        mb, mc = statistics.median(base_vals), statistics.median(cand_vals)
        rows[case] = {
            "baseline_us": base_vals, "candidate_us": cand_vals,
            "baseline_median_us": round(mb, 1), "candidate_median_us": round(mc, 1),
            "delta_pct": round((mc - mb) / mb * 100, 3),
            "spread_pct": round((max(cand_vals) - min(cand_vals)) / mc * 100, 3),
        }
        print(f"[AB] {case:26s} base={mb:10.1f} cand={mc:10.1f} "
              f"delta={(mc - mb) / mb * 100:+.2f}%", flush=True)

    out = out_root / "ab_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1) + "\n")
    print(f"\n[AB] {out}")


if __name__ == "__main__":
    main()
