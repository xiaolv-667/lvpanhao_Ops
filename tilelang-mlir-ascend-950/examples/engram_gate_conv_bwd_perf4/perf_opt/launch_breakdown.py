"""Launch decomposition for one tileops-report run directory (Stage 4).

Reads ``run.json`` for the reported latency / T_op and then walks the retained
msprof artifacts for the per-launch ``OpBasicInfo`` rows (``Task Duration(us)``
and ``Block Dim``).  Each msprof artifact dir holds one sub-directory per
captured launch (``.../<op>/<i>/OpBasicInfo_*.csv``), which is exactly the
launch split the platform metric sums over.

Usage:
    python perf_opt/launch_breakdown.py <run-dir> [--op <OperatorName>]
"""

import argparse
import csv
import glob
import json
import os
import sys

PLATFORM = "us"


def launches(artifact_dir):
    rows = []
    for path in sorted(glob.glob(os.path.join(artifact_dir, "**", "OpBasicInfo*.csv"), recursive=True)):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                name = (row.get("Op Name") or "").strip()
                dur = (row.get("Task Duration(us)") or "").strip()
                if not name or not dur:
                    continue
                rows.append(
                    {
                        "op": name,
                        "type": (row.get("Op Type") or "").strip(),
                        "us": float(dur),
                        "block_dim": (row.get("Block Dim") or "").strip(),
                        "launch_idx": os.path.basename(os.path.dirname(path)),
                    }
                )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--op", default=None)
    args = ap.parse_args()

    run_json = os.path.join(args.run_dir, "run.json")
    data = json.load(open(run_json))
    cases = data.get("performance", {}).get("cases", [])

    print("%-22s %-9s %-9s %-6s  %s" % ("workload", "latency", "T_op", "n_lau", "launches (us @ BlockDim)"))
    for c in cases:
        if args.op and c.get("operator") != args.op:
            continue
        m = c.get("msprof") or {}
        art = c.get("artifact_dir")
        ls = launches(art) if art and os.path.isdir(art) else []
        ls.sort(key=lambda r: int(r["launch_idx"]) if r["launch_idx"].isdigit() else 0)
        desc = " + ".join("%.3f@%s" % (r["us"], r["block_dim"]) for r in ls) or "(none)"
        tot = sum(r["us"] for r in ls)
        print(
            "%-22s %-9.4f %-9.4f %-6d  %s  [sum=%.4f]"
            % (c.get("label"), c.get("latency_us") or 0.0, m.get("t_op_us") or 0.0, len(ls), desc, tot)
        )


if __name__ == "__main__":
    sys.exit(main())
