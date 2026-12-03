"""Extract t_op_us / MBU / per-launch decomposition from one tileops-report run dir.

Reads `run.json` for the published `T_op` and the acceptance block (MBU is the
report's `mu_value`, i.e. achieved TB/s over the 1.6 TB/s vendor peak), then walks
the retained msprof artifacts for the per-launch `Task Duration(us)` rows.

Usage:
    python perf_opt/production_extract.py <run-dir> [--json out.json]
"""

import argparse
import csv
import glob
import json
import os
import sys


def launches(artifact):
    rows = []
    for path in glob.glob(os.path.join(artifact, "**", "OpBasicInfo*.csv"), recursive=True):
        idx = os.path.basename(os.path.dirname(path))
        if not idx.isdigit():
            continue
        with open(path, newline="") as f:
            for r in csv.DictReader(f):
                dur = (r.get("Task Duration(us)") or "").strip()
                if dur:
                    rows.append((int(idx), float(dur), (r.get("Block Dim") or "").strip()))
    rows.sort()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    data = json.load(open(os.path.join(args.run_dir, "run.json")))
    cases = [c for c in data["performance"]["cases"] if c["operator"] == "MoEPermuteAlignFwdOp"]
    out = []
    print("| case | T_op (us) | MBU % | achieved TB/s | launches (us @ BlockDim) | invalid |")
    print("|---|---:|---:|---:|---|---|")
    for c in cases:
        m = c.get("msprof") or {}
        acc = c.get("acceptance") or {}
        ls = launches(c["artifact_dir"])
        desc = " + ".join("%.3f@%s" % (u, b) for _, u, b in ls)
        invalid = m.get("invalid_reason") or c.get("invalid_reason") or "-"
        print("| %s | %.3f | %.2f | %.4f | %s | %s |"
              % (c["label"], m.get("t_op_us") or 0.0, acc.get("mu_value") or 0.0,
                 acc.get("achieved_tbps") or 0.0, desc, invalid))
        out.append({
            "label": c["label"],
            "t_op_us": m.get("t_op_us"),
            "latency_us": c.get("latency_us"),
            "mbu_percent": acc.get("mu_value"),
            "mbu_measured_percent": acc.get("mu_value_measured"),
            "achieved_tbps": acc.get("achieved_tbps"),
            "mfu_percent": acc.get("value"),
            "launch_count": len(ls),
            "launches_us": [u for _, u, _ in ls],
            "block_dims": [b for _, _, b in ls],
            "artifact_dir": c["artifact_dir"],
            "profiler_valid": c.get("profiler_valid"),
            "invalid_reason": invalid,
        })
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
    print()
    print("status:", data.get("status"), "| cases:", len(cases),
          "| invalid:", sum(1 for o in out if o["invalid_reason"] != "-"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
