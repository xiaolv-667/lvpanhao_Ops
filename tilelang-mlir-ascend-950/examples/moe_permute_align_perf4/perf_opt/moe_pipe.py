"""Per-launch pipe breakdown of the captured msprof artifacts in perf_records.jsonl.

For every record (one per workload per phase) this reads the retained artifact
directory recorded in `msprof_raw_path` and prints, per launch, the median over
blocks of `aiv_time` / `aiv_vec_time` / `aiv_scalar_time` / `aiv_mte2_time` plus
the launch's `Task Duration(us)` and `Block Dim`.

This is the evidence that a launch-overhead change actually moved the launch it
was aimed at, rather than being absorbed somewhere else.

Usage:
    python perf_opt/moe_pipe.py perf_opt/perf_records.jsonl --phase candidate
"""

import argparse
import csv
import glob
import json
import os
import sys


def median(values):
    v = sorted(values)
    return v[len(v) // 2] if v else float("nan")


def launch_stats(artifact):
    out = []
    for d in sorted(glob.glob(os.path.join(artifact, "**", "main_kernel", "*"), recursive=True)):
        if not os.path.isdir(d):
            continue
        idx = os.path.basename(d)
        if not idx.isdigit():
            continue
        dur = blk = None
        for p in glob.glob(os.path.join(d, "OpBasicInfo*.csv")):
            for row in csv.DictReader(open(p, newline="")):
                if (row.get("Task Duration(us)") or "").strip():
                    dur = float(row["Task Duration(us)"])
                    blk = (row.get("Block Dim") or "").strip()
        stats = {"launch": idx, "duration_us": dur, "block_dim": blk}
        for p in glob.glob(os.path.join(d, "PipeUtilization*.csv")):
            rows = list(csv.DictReader(open(p, newline="")))
            for key, col in (("aiv", "aiv_time(us)"), ("vec", "aiv_vec_time(us)"),
                             ("scalar", "aiv_scalar_time(us)"), ("mte2", "aiv_mte2_time(us)"),
                             ("mte3", "aiv_mte3_time(us)")):
                vals = [float(r[col]) for r in rows if r.get(col) not in (None, "", "NA")]
                stats[key] = round(median(vals), 3)
        out.append(stats)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records")
    ap.add_argument("--phase", default="candidate")
    args = ap.parse_args()

    latest = {}
    for line in open(args.records):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        if r["phase"] == args.phase:
            latest[r["workload_id"]] = r

    print("| workload | launch | Task Duration(us) | Block Dim | aiv | vec | scalar | mte2 |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for wl in sorted(latest):
        rec = latest[wl]
        for s in launch_stats(rec["msprof_raw_path"]):
            print("| %s | %s | %.3f | %s | %.3f | %.3f | %.3f | %.3f |"
                  % (wl, s["launch"], s["duration_us"] or float("nan"), s["block_dim"],
                     s.get("aiv", float("nan")), s.get("vec", float("nan")),
                     s.get("scalar", float("nan")), s.get("mte2", float("nan"))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
