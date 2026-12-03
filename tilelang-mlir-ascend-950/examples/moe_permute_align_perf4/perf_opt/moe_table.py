"""Tabulate MoE perf_records.jsonl as a baseline-vs-candidate matrix.

Reads the append-only record file and prints one row per workload with the
platform metric per phase, the launch split of each phase, and the delta.
Also prints the per-launch movement (which launch the change actually hit),
which is what a launch-overhead round needs to see.

Usage:
    python perf_opt/moe_table.py perf_opt/perf_records.jsonl [--phase-a baseline] [--phase-b candidate]
"""

import argparse
import json
import sys


def load(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def pick(rows, phase):
    out = {}
    for r in rows:
        if r["phase"] != phase:
            continue
        out.setdefault(r["workload_id"], []).append(r)
    # latest record wins (append-only corrections land later)
    return {k: v[-1] for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records")
    ap.add_argument("--phase-a", default="baseline")
    ap.add_argument("--phase-b", default="candidate")
    args = ap.parse_args()

    rows = load(args.records)
    a = pick(rows, args.phase_a)
    b = pick(rows, args.phase_b)
    keys = sorted(set(a) | set(b))

    print("| workload | %s (us) | %s (us) | delta | launches %s | launches %s |"
          % (args.phase_a, args.phase_b, args.phase_a, args.phase_b))
    print("|---|---:|---:|---:|---|---|")
    for k in keys:
        ra, rb = a.get(k), b.get(k)
        da = ra["duration_us"] if ra else float("nan")
        db = rb["duration_us"] if rb else float("nan")
        dlt = (db - da) / da * 100.0 if ra and rb else float("nan")
        la = " + ".join("%.2f" % x for x in ra.get("launches_us", [])) if ra else "-"
        lb = " + ".join("%.2f" % x for x in rb.get("launches_us", [])) if rb else "-"
        print("| %s | %.3f | %.3f | %+.1f%% | %s | %s |" % (k, da, db, dlt, la, lb))

    if a and b:
        both = [k for k in keys if k in a and k in b]
        if both:
            worst = max(both, key=lambda k: (b[k]["duration_us"] - a[k]["duration_us"]) / a[k]["duration_us"])
            best = min(both, key=lambda k: (b[k]["duration_us"] - a[k]["duration_us"]) / a[k]["duration_us"])
            print()
            print("best : %s %+.1f%%" % (best, (b[best]["duration_us"] / a[best]["duration_us"] - 1) * 100))
            print("worst: %s %+.1f%%" % (worst, (b[worst]["duration_us"] / a[worst]["duration_us"] - 1) * 100))
    return 0


if __name__ == "__main__":
    sys.exit(main())
