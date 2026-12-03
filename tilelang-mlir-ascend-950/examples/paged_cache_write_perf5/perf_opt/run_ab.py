"""Interleaved A/B runner for PagedKVCacheWrite candidates (task perf5).

For ``--reps`` rounds it measures every (impl, workload) pair once, in the
listed order, so a slow drift of the machine hits both arms rather than one.
Each measurement is one ``measure.py`` capture window (``--launches`` measured
launches, median).  Nothing is written to ``perf_records.jsonl`` here -- the
records are appended from the payloads afterwards, so a repeated run cannot
duplicate rows.

    cd examples/TileOPs && source ../paged_cache_write_perf5/perf_opt/env.sh
    python ../paged_cache_write_perf5/perf_opt/run_ab.py \
        --impl perf_opt/deployed_baseline.py --impl perf_opt/p5_c1_wbh.py \
        --workloads decode,fp8,prefill --reps 3 --tag r1_wbh
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MEASURE = HERE / "measure.py"


def one(impl, workload, reps, launches, tag, cfg=""):
    out_root = HERE / "profiles" / tag
    cmd = [sys.executable, str(MEASURE), "--module", str((HERE / impl).resolve()),
           "--workload", workload, "--reps", str(reps), "--launches", str(launches),
           "--tag", tag, "--out-root", str(out_root)]
    if cfg:
        cmd += ["--cfg", cfg]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=os.getcwd())
    log = HERE / "logs" / tag / f"{Path(impl).stem}_{workload}.stdout"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    if proc.returncode != 0:
        print(f"FAIL {impl} {workload}: see {log}")
        return None
    payload_path = out_root / f"{Path(impl).stem}_{workload}.json"
    return json.loads(payload_path.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", action="append", required=True)
    ap.add_argument("--workloads", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--launches", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=3,
                    help="interleaved A/B rounds (one measure.py window each)")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cfg", action="append", default=None,
                    help="explicit block_rows,block_cols (repeatable; interleaved)")
    args = ap.parse_args()
    workloads = [w for w in args.workloads.split(",") if w]
    cfgs = args.cfg or [""]

    results = {}
    for rnd in range(args.rounds):
        for wl in workloads:
            for impl in args.impl:
                for cfg in cfgs:
                    label = Path(impl).stem + (f"@{cfg}" if cfg else "")
                    sub_tag = f"{args.tag}/{wl}_r{rnd}/{label}"
                    payload = one(impl, wl, 1, args.launches, sub_tag, cfg)
                    if payload is None:
                        continue
                    key = (label, wl)
                    results.setdefault(key, []).append(payload)
                    print(f"r{rnd} {label:32s} {wl:11s} "
                          f"median={payload['median_us']:.3f} us "
                          f"mbu={payload['mbu_pct']:.2f}% "
                          f"tbps={payload['achieved_tbps']:.3f}", flush=True)

    summary = {}
    for (label, wl), payloads in results.items():
        med = statistics.median(p["median_us"] for p in payloads)
        impl = payloads[0]["module_path"]
        summary[f"{label}|{wl}"] = {
            "impl": impl,
            "label": label,
            "workload": wl,
            "round_medians_us": [round(p["median_us"], 3) for p in payloads],
            "median_us": round(med, 3),
            "spread_pct": round(
                (max(p["median_us"] for p in payloads) -
                 min(p["median_us"] for p in payloads)) / med * 100, 3),
            "mbu_pct": round(payloads[0]["model_bytes"] / med / 1e6 / 1.6 * 100, 2),
            "achieved_tbps": round(payloads[0]["model_bytes"] / med / 1e6, 4),
            "cfg": payloads[0]["cfg"],
            "samples": [round(v, 3) for p in payloads for v in p["samples_us"]],
            "raw_profile_dir": payloads[0]["raw_profile_dir"],
        }
    out = HERE / "profiles" / args.tag / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"\n[SUMMARY] {out}")
    for key, row in summary.items():
        print(f"{key:45s} {row['median_us']:10.3f} us  mbu={row['mbu_pct']:6.2f}%  "
              f"cfg={row['cfg']}  spread={row['spread_pct']:.2f}%")


if __name__ == "__main__":
    main()
