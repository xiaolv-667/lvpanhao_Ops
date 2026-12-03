"""Append the production-acceptance rows (``phase=merged``) from the single-op runs.

Reads ``reports/tileops/<run-id>/run.json`` of the two production acceptance runs
(``tileops.reporting.cli run --op MLADenseBwdOp --prof-mode msprof``), takes the
median ``t_op_us`` over the two runs per case, pulls cube/mte1/mte2/fixpipe from
each capture's own ``_bwd_main_kernel/PipeUtilization*.csv`` and the per-launch
breakdown from ``t_op_breakdown`` (or, when the report leaves it empty, from the
captured ``OpBasicInfo*.csv`` of the artifact dir).  Append-only (signal-registry §5).

Usage:
    python append_production.py --runs 20261130_110000_000000_MLADenseBwdOp \
        20261130_110500_000000_MLADenseBwdOp [--dry-run]
"""

import argparse
import csv
import glob
import hashlib
import json
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILEOPS = Path("/workspace/tilelang-mlir-ascend-950/examples/TileOPs")
KERNEL_ID = ("tileops/kernels/attention/mla_dense_bwd/"
             "mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel")
DEPLOYED = ("tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/"
            "perf_opt/_bwd_kernel.py")
PLATFORM_CONFIG = {
    "hardware": "0f2c8d59d2fce13995a3266d66e34d18dc2b602d7533779b6455af426b727f1c",
    "toolchain": "02257b6fc82378310c1d827b0cb2ecddac03b18f2fdcd3c19072baf29cae0078",
}
PLATFORM_RUNTIME = {
    "device": {"cores": {"cube": 28, "vector": 56}, "name": "Ascend950PR_9579"},
    "toolchain_stamp": {
        "cann": "CANN9.2.1 /usr/local/Ascend/cann", "compiler": "12.3.0",
        "raw": "7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa",
        "runtime_opp": "CANN9.2.1 /usr/local/Ascend/cann/lib64",
        "tilelang": "0.1.15", "tilelang_commit": None,
    },
}
GEO = {"ds-v3-b2-8k-bfloat16": (2, 8192, 128), "ds-v3-4k-bfloat16": (1, 4096, 128),
       "ds-v3-4k-float16": (1, 4096, 128), "kimi-k2-8k-bfloat16": (1, 8192, 64),
       "ds-v2-lite-3k-bfloat16": (4, 3072, 16)}


def iterations(B, S, H):
    total = 0
    for kn in range(-(-S // 96)):
        loop_st = max(0, (96 * kn) // 64)
        loop_ed = max(-(-S // 64), loop_st + 1)
        total += max(0, loop_ed - loop_st)
    return total * H * B


def pipes(artdir):
    rows = []
    for f in glob.glob(os.path.join(artdir, "**", "_bwd_main_kernel", "*",
                                    "PipeUtilization*.csv"), recursive=True):
        rows += list(csv.DictReader(open(f)))
    cube = [r for r in rows if (r.get("sub_block_id") or "").startswith("cube")]
    out = {}
    for k, key in (("cube", "aic_cube_ratio"), ("mte1", "aic_mte1_ratio"),
                   ("mte2", "aic_mte2_ratio"), ("fixpipe", "aic_fixpipe_ratio")):
        v = [float(r[key]) for r in cube if r.get(key) not in (None, "", "NA")]
        out[k] = round(sum(v) / len(v), 6) if v else None
    return {"cube": {"aic_cube_ratio": out["cube"], "aic_mte1_ratio": out["mte1"],
                     "aic_mte2_ratio": out["mte2"], "aic_fixpipe_ratio": out["fixpipe"]}}


def breakdown(artdir):
    """Per-op summed Task Duration(us) from the capture (fallback path)."""
    by_op = {}
    for path in sorted(Path(artdir).glob("**/OpBasicInfo*.csv")):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                value = row.get("Task Duration(us)")
                if value is None or not value.strip():
                    continue
                name = (row.get("Op Name") or "").strip()
                by_op[name] = by_op.get(name, 0.0) + float(value)
    return {k: round(v, 3) for k, v in by_op.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    payload = {}
    meta = []
    for rid in a.runs:
        run = json.load(open(TILEOPS / "reports/tileops" / rid / "run.json"))
        assert run["status"] == "passed", (rid, run["status"])
        acc = run["acceptance_summary"]["MLADenseBwdOp"]
        csum = run["summary"]
        meta.append(dict(run_id=rid, status=run["status"],
                         correctness=f"{csum['correctness_passed']} "
                                     f"({csum['correctness_tests']} tests, "
                                     f"{csum['correctness_failed']} failed)",
                         cases=f"{csum['passed_cases']}/{csum['total_cases']}",
                         invalid=acc.get("invalid"), blocked=acc.get("blocked"),
                         mfu_best=round(acc.get("best", 0.0), 4),
                         mfu_worst=round(acc.get("worst", 0.0), 4)))
        for c in run["performance"]["cases"]:
            wid = f"{c['label']}-{c['params']['dtype']}"
            assert c["profiler_valid"], (rid, wid, c["invalid_reason"])
            ops = c["msprof"].get("t_op_breakdown") or breakdown(c["artifact_dir"])
            main = next(v for k, v in ops.items() if "_bwd_main" in k)
            payload.setdefault(wid, []).append(dict(
                t_op=c["msprof"]["t_op_us"], main=main, ops=ops,
                artifact_dir=c["artifact_dir"], mfu=c["acceptance"]["value"],
                pipe=pipes(c["artifact_dir"]), case=c["case_id"], run=rid,
            ))
    sha = hashlib.sha256((TILEOPS / DEPLOYED).read_bytes()).hexdigest()
    tsv = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(f"deployed {DEPLOYED}\n         sha256 {sha}")
    for m in meta:
        print(f"run {m['run_id']}: {m['status']} correctness={m['correctness']} "
              f"cases={m['cases']} invalid={m['invalid']} blocked={m['blocked']} "
              f"MFU {m['mfu_worst']:.2f}..{m['mfu_best']:.2f}%")
    rows = []
    for wid, rs in payload.items():
        B, S, H = GEO[wid]
        it = iterations(B, S, H)
        t_op = statistics.median(r["t_op"] for r in rs)
        main_us = statistics.median(r["main"] for r in rs)
        row = {
            "round": 3, "candidate_id": "prod-bandpersist", "parent_id": "final-banded-persist",
            "kernel_id": KERNEL_ID, "workload_id": wid, "phase": "merged",
            "artifact_path": DEPLOYED, "artifact_sha256": sha,
            "duration_us": round(t_op, 3), "l0_pass": True,
            "per_op_us": {k: round(v, 3) for k, v in rs[0]["ops"].items()},
            "main_us": round(main_us, 3), "iterations": it,
            "us_per_iteration": round(main_us * 28.0 / it, 4),
            "captured_samples": None, "launch_count_per_call": 6,
            "pipe": rs[0]["pipe"],
            "mfu_percent": round(statistics.median(r["mfu"] for r in rs), 4),
            "implementation": DEPLOYED + " (byte-identical to perf6 MLADenseBwdOp.py)",
            "t_op_from": "tileops.reporting msprof t_op_us (6 launches); median of 2 acceptance runs",
            "msprof_raw_path": rs[0]["artifact_dir"],
            "measurement": ("single-op report (tileops.reporting.cli run --op MLADenseBwdOp "
                            "--prof-mode msprof), 2 runs"),
            "repeats_us": [round(r["t_op"], 3) for r in rs],
            "note": ("production adoption: perf_opt/_bwd_kernel.py overwritten with perf6 "
                     "MLADenseBwdOp.py (dbcbe8b9); backup history_version/"
                     "_bwd_kernel_pre_bandpersist.py (51dc0e81); pytest 10/10; "
                     "tail scan 48/48; status=passed, invalid=0"),
            "timestamp": tsv, "hardware_id": "ascend-950pr-9579", "toolchain_id": "ascend",
            "platform_config": PLATFORM_CONFIG, "platform_runtime": PLATFORM_RUNTIME,
        }
        rows.append(row)
        print(f"  {wid:26s} t_op={row['duration_us']:9.1f} main={row['main_us']:9.1f} "
              f"MFU={row['mfu_percent']:.2f}% cube={row['pipe']['cube']['aic_cube_ratio']} "
              f"t_op_runs={row['repeats_us']}")
        print(f"      breakdown: " + " ".join(
            f"{k.split('_high_performance')[0][:22]}={v:.1f}" for k, v in row["per_op_us"].items()))
    if not a.dry_run:
        with (HERE / "perf_records.jsonl").open("a") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        print(f"appended {len(rows)} merged rows -> {HERE / 'perf_records.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
