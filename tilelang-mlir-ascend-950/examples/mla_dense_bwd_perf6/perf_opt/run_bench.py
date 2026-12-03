"""Batch platform measurement runner for MLADenseBwdOp (Stage 4, task perf3).

For every (impl, case) pair it calls ``collect.py`` (msopprof Task Duration(us),
one operator call per capture window) and writes
``profiles/<tag>/<case>.json``.  Small/medium shapes can be measured in several
independent processes (``--repeat``) and are reported by median, per the task
brief ("中/小 shape 独立进程多次取中位（≥3），<2% 视为平局").

    cd examples/TileOPs && source ../mla_dense_bwd_perf3/perf_opt/env.sh
    python ../mla_dense_bwd_perf3/perf_opt/run_bench.py --impl perf_opt/MLADenseBwdOp.py \
        --tag round0/base --cases ds-v3-4k-bfloat16 --repeat 3

Append the record right after with ``write_records.py`` (one row per workload,
fields per signal-registry §5) -- this runner never writes perf_records.jsonl
itself so a repeated measurement cannot create duplicate rows.
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLLECT = HERE / "collect.py"
TILEOPS_ROOT = HERE.parents[1] / "TileOPs"
ALL_CASES = [
    "ds-v3-b2-8k-bfloat16",
    "ds-v3-4k-bfloat16",
    "ds-v3-4k-float16",
    "kimi-k2-8k-bfloat16",
    "ds-v2-lite-3k-bfloat16",
]


def run_one(impl, case, out_json, metrics, repeats):
    payloads = []
    for rep in range(repeats):
        cmd = [sys.executable, str(COLLECT), "--impl", impl, "--case", case,
               "--out", str(out_json.parent / f"{out_json.stem}_r{rep}"),
               "--metrics", metrics, "--json", str(out_json.parent /
                                                    f"{out_json.stem}_r{rep}.json")]
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              cwd=str(TILEOPS_ROOT))
        if proc.returncode != 0:
            print(proc.stdout[-3000:])
            print(proc.stderr[-3000:])
            raise SystemExit(f"collect failed: {impl} {case} rep{rep}")
        payloads.append(json.loads((out_json.parent /
                                    f"{out_json.stem}_r{rep}.json").read_text()))
    totals = [p["task_duration_us"] for p in payloads]
    mains = [p["main_us"] for p in payloads]
    best = dict(payloads[len(payloads) // 2])
    best["repeats_us"] = totals
    best["repeats_main_us"] = mains
    best["median_us"] = statistics.median(totals)
    best["median_main_us"] = statistics.median(mains)
    best["spread_pct"] = (max(totals) - min(totals)) / statistics.median(totals) * 100
    best["impl"] = impl
    best["case"] = case
    out_json.write_text(json.dumps(best, indent=1) + "\n")
    print(f"{case:26s} T_op median={best['median_us']:10.1f} "
          f"[{min(totals):.1f}..{max(totals):.1f}] main={best['median_main_us']:10.1f} "
          f"us/it={best['us_per_iteration']:.4f} spread={best['spread_pct']:.2f}%",
          flush=True)
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", required=True)
    parser.add_argument("--tag", required=True, help="profiles/<tag>/ output folder")
    parser.add_argument("--cases", default="all")
    parser.add_argument("--metrics", default="roofline")
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    cases = ALL_CASES if args.cases == "all" else [c.strip() for c in args.cases.split(",")]
    out_dir = HERE / "profiles" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for case in cases:
        summary[case] = run_one(args.impl, case, out_dir / f"{case}.json",
                                args.metrics, args.repeat)
    (out_dir / "summary.json").write_text(json.dumps(
        {c: {k: v[k] for k in ("median_us", "median_main_us", "us_per_iteration",
                               "iterations", "repeats_us", "spread_pct")}
         for c, v in summary.items()}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
