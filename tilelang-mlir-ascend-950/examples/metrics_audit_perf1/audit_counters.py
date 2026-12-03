"""Reconcile one msprof capture's HBM byte counters against the manifest model bytes.

Reads ``Memory.csv`` (main-memory read/write bytes per sub-block, in KiB),
``L2Cache.csv`` (L2 hit/miss/victim transaction counts) and ``OpBasicInfo.csv``
(kernel ``Task Duration``), all produced by ``msprof op --aic-metrics=Roofline``.

Usage:
    python audit_counters.py --capture <dir> --model-bytes N [--label name]
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os


def _rows(capture: str, name: str):
    paths = glob.glob(os.path.join(capture, "**", name), recursive=True)
    if not paths:
        raise FileNotFoundError(f"{name} not found under {capture}")
    with open(paths[0], newline="") as f:
        return list(csv.DictReader(f))


def _num(row, key) -> float:
    raw = (row.get(key) or "").strip()
    try:
        return float(raw)
    except ValueError:
        return 0.0


def analyse(capture: str, model_bytes: int) -> dict:
    mem = _rows(capture, "Memory.csv")
    info = _rows(capture, "OpBasicInfo*.csv")
    l2 = _rows(capture, "L2Cache.csv")

    read_kib = sum(_num(r, "read_main_memory_datas(KB)") for r in mem)
    write_kib = sum(_num(r, "write_main_memory_datas(KB)") for r in mem)
    read_b = read_kib * 1024.0
    write_b = write_kib * 1024.0
    total_b = read_b + write_b
    dur_us = sum(float(r["Task Duration(us)"]) for r in info)
    blocks = len({r["block_id"] for r in mem})

    read_eff = read_b / (dur_us * 1e-6) / 1e12
    write_eff = write_b / (dur_us * 1e-6) / 1e12
    total_eff = total_b / (dur_us * 1e-6) / 1e12

    l2_read_hit = l2_read_miss = l2_read_vic = 0.0
    l2_write_hit = l2_write_miss = l2_write_vic = 0.0
    for pre in ("aic_", "aiv_"):
        for suffix, acc in (
            ("read_close_hit", "rh"), ("read_far_hit", "rh"),
            ("read_close_miss", "rm"), ("read_far_miss", "rm"),
            ("read_close_victim", "rv"), ("read_far_victim", "rv"),
            ("write_close_hit", "wh"), ("write_far_hit", "wh"),
            ("write_close_miss", "wm"), ("write_far_miss", "wm"),
            ("write_close_victim", "wv"), ("write_far_victim", "wv"),
        ):
            val = sum(_num(r, pre + suffix) for r in l2)
            if acc == "rh":
                l2_read_hit += val
            elif acc == "rm":
                l2_read_miss += val
            elif acc == "rv":
                l2_read_vic += val
            elif acc == "wh":
                l2_write_hit += val
            elif acc == "wm":
                l2_write_miss += val
            else:
                l2_write_vic += val

    def pct(part, whole):
        return round(100.0 * part / whole, 2) if whole else None

    return {
        "capture": os.path.abspath(capture),
        "kernel": [r.get("Op Name") for r in info],
        "blocks": blocks,
        "task_duration_us": round(dur_us, 4),
        "model_bytes": model_bytes,
        "hbm_read_bytes": round(read_b),
        "hbm_write_bytes": round(write_b),
        "hbm_total_bytes": round(total_b),
        "hbm_read_MiB": round(read_kib / 1024.0, 4),
        "hbm_write_MiB": round(write_kib / 1024.0, 4),
        "model_vs_hbm_pct": round(100.0 * (total_b - model_bytes) / model_bytes, 3),
        "eff_read_TBps": round(read_eff, 4),
        "eff_write_TBps": round(write_eff, 4),
        "eff_total_TBps": round(total_eff, 4),
        "mbu_at_1p6_pct": round(100.0 * total_eff / 1.6, 2),
        "reported_mbu_at_1p6_pct": round(100.0 * (model_bytes / (dur_us * 1e-6) / 1e12) / 1.6, 2),
        "l2_read": {
            "hit": l2_read_hit, "miss": l2_read_miss, "victim": l2_read_vic,
            "hit_rate_pct": pct(l2_read_hit, l2_read_hit + l2_read_miss),
        },
        "l2_write": {
            "hit": l2_write_hit, "miss": l2_write_miss, "victim": l2_write_vic,
            "hit_rate_pct": pct(l2_write_hit, l2_write_hit + l2_write_miss),
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--capture", required=True)
    ap.add_argument("--model-bytes", type=int, required=True)
    ap.add_argument("--label", default=None)
    args = ap.parse_args()
    out = analyse(args.capture, args.model_bytes)
    if args.label:
        out["label"] = args.label
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
