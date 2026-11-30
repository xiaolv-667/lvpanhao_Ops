"""Extract the traffic/occupancy counters of one msopprof capture.

Answers the two questions a "too fast" measurement always raises:

  1. did the captured launch cover the whole problem (grid, per-block task
     count, main-memory read/write bytes vs the analytic minimum)?
  2. is the reported duration consistent with those bytes at the SKU bandwidth?

Reads ``OpBasicInfo.csv`` (duration, block dim), ``Memory.csv`` (main-memory
bytes per block) and ``L2Cache.csv`` of a capture directory produced by
``bench_one.py`` (``msopprof --output=...`` layout).

Usage:
    python counter_check.py --capture <dir> --param 288,128,128
        (panels, panel_read_KB, panel_write_KB)
"""

import argparse
import csv
import glob
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--param", default=None,
                    help="expected panels,read_KB_per_panel,write_KB_per_panel")
    ap.add_argument("--bw-tbs", type=float, default=1.6)
    args = ap.parse_args()

    info = list(csv.DictReader(open(glob.glob(os.path.join(
        args.capture, "**", "OpBasicInfo*.csv"), recursive=True)[0])))
    mem = list(csv.DictReader(open(glob.glob(os.path.join(
        args.capture, "**", "Memory.csv"), recursive=True)[0])))
    def num(row, key):
        raw = (row.get(key) or "").strip()
        return float(raw) if raw and raw != "NA" else 0.0

    cube = [r for r in mem if r["sub_block_id"] == "cube0"]
    aiv = [r for r in mem if r["sub_block_id"].startswith("vector")]
    dur = sum(float(r["Task Duration(us)"]) for r in info)
    # ``read/write_main_memory_datas(KB)`` is reported per sub-block: the Cube
    # row carries the L0C->GM (fixpipe) part, each Vector row its UB->GM part.
    read_mb = sum(num(r, "read_main_memory_datas(KB)") for r in mem) / 1024.0
    write_mb = sum(num(r, "write_main_memory_datas(KB)") for r in mem) / 1024.0
    write_cube_mb = sum(num(r, "write_main_memory_datas(KB)") for r in cube) / 1024.0
    write_aiv_mb = sum(num(r, "write_main_memory_datas(KB)") for r in aiv) / 1024.0
    total_mb = read_mb + write_mb
    out = {
        "capture": os.path.abspath(args.capture),
        "kernel": [r["Op Name"] for r in info],
        "task_duration_us": round(dur, 3),
        "block_dim": [int(r["Block Dim"]) for r in info],
        "mix_block_dim": [int(r["Mix Block Dim"]) for r in info],
        "cube_blocks": len(cube),
        "aiv_sub_blocks": len(aiv),
        "read_main_memory_MB": round(read_mb, 2),
        "write_main_memory_MB": round(write_cube_mb + write_aiv_mb, 2),
        "total_traffic_MB": round(total_mb, 2),
        "effective_TBps": round(total_mb / 1e6 / (dur * 1e-6), 3),
        "effective_pct_of_sku_bw": round(100.0 * total_mb / 1e6 / (dur * 1e-6) / args.bw_tbs, 1),
    }
    if args.param:
        panels, read_kb, write_kb = (int(v) for v in args.param.split(","))
        out["expected"] = {
            "panels": panels,
            "read_MB": round(panels * read_kb / 1024.0, 2),
            "write_MB": round(panels * write_kb / 1024.0, 2),
        }
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
