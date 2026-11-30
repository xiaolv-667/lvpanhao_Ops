"""Append the rollback acceptance rows (candidate_id=rollback_p0_nan, round 2).

Incident: the SIMD block-tail cast (``_bwd_kernel.py`` sha ``83f4be75``, round-1
winner) corrupts ``dk`` on the last key block of the grid for most tail
geometries (uniform bf16 ``0x7fff``).  The production package was rolled back to
``history_version/_bwd_kernel_pre_simdtail.py`` (sha ``51dc0e81``); this script
records the two post-rollback production reports in ``perf_records.jsonl``
(append-only, signal-registry §5).

    cd examples/TileOPs && source ../mla_dense_bwd_perf5/perf_opt/env.sh
    python ../mla_dense_bwd_perf5/perf_opt/append_rollback.py
"""

import csv
import glob
import hashlib
import json
import os
import statistics
from datetime import datetime, timezone
from pathlib import Path

PERF_OPT = Path(__file__).resolve().parent
TILEOPS = PERF_OPT.parents[1] / "TileOPs"
KERNEL_ID = ("tileops/kernels/attention/mla_dense_bwd/"
             "mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel")
RUNS = ["reports/tileops/20261130_044725_158335_MLADenseBwdOp",
        "reports/tileops/20261130_045333_549207_MLADenseBwdOp"]
PLATFORM_CONFIG = {"hardware": "0f2c8d59d2fce13995a3266d66e34d18dc2b602d7533779b6455af426b727f1c",
                   "toolchain": "02257b6fc82378310c1d827b0cb2ecddac03b18f2fdcd3c19072baf29cae0078"}
PLATFORM_RUNTIME = {"device": {"cores": {"cube": 28, "vector": 56}, "name": "Ascend950PR_9579"},
                    "toolchain_stamp": {"cann": "CANN9.2.1 /usr/local/Ascend/cann", "compiler": "12.3.0",
                                        "raw": "7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa",
                                        "runtime_opp": "CANN9.2.1 /usr/local/Ascend/cann/lib64",
                                        "tilelang": "0.1.15", "tilelang_commit": None}}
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


def op_breakdown(artdir):
    """Sum ``Task Duration(us)`` per op name over the capture's OpBasicInfo CSVs."""
    rows = []
    for f in glob.glob(os.path.join(artdir, "**", "OpBasicInfo*.csv"), recursive=True):
        rows += list(csv.DictReader(open(f)))
    out = {}
    for r in rows:
        name = (r.get("Op Name") or "").strip()
        val = r.get("Task Duration(us)")
        if name and val not in (None, "", "NA"):
            out[name] = round(out.get(name, 0.0) + float(val), 3)
    return out


def pipes(artdir):
    rows = []
    for f in glob.glob(os.path.join(artdir, "**", "_bwd_main_kernel", "*", "PipeUtilization*.csv"),
                       recursive=True):
        rows += list(csv.DictReader(open(f)))
    cube = [r for r in rows if (r.get("sub_block_id") or "").startswith("cube")]
    out = {}
    for k, key in (("cube", "aic_cube_ratio"), ("mte1", "aic_mte1_ratio"),
                   ("mte2", "aic_mte2_ratio"), ("fixpipe", "aic_fixpipe_ratio")):
        v = [float(r[key]) for r in cube if r.get(key) not in (None, "", "NA")]
        out[k] = round(sum(v) / len(v), 6) if v else None
    return {"cube": {"aic_cube_ratio": out["cube"], "aic_mte1_ratio": out["mte1"],
                     "aic_mte2_ratio": out["mte2"], "aic_fixpipe_ratio": out["fixpipe"]}}


def main():
    payload = {}
    for rid in RUNS:
        run = json.load(open(os.path.join(TILEOPS, rid, "run.json")))
        assert run["status"] == "passed", (rid, run["status"])
        assert run["correctness"]["failed"] == 0 and run["correctness"]["errors"] == 0, rid
        for c in run["performance"]["cases"]:
            wid = f"{c['label']}-{c['params']['dtype']}"
            payload.setdefault(wid, []).append(dict(
                t_op=c["msprof"]["t_op_us"],
                ops=op_breakdown(c["artifact_dir"]),
                artifact_dir=c["artifact_dir"],
                main=next(v for k, v in op_breakdown(c["artifact_dir"]).items() if "_bwd_main" in k),
                mfu=c["acceptance"]["value"],
                pipe=pipes(c["artifact_dir"]),
                case=c["case_id"],
                captured=c["msprof"]["captured_op_count"],
            ))
    art = PERF_OPT / "MLADenseBwdOp.py"
    sha = hashlib.sha256(art.read_bytes()).hexdigest()
    assert sha.startswith("51dc0e81"), sha
    out = PERF_OPT / "perf_records.jsonl"
    tsv = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with out.open("a") as fh:
        for wid, rows in payload.items():
            assert len({r["case"] for r in rows}) == 1, wid
            assert len(rows) == 2, (wid, len(rows))
            B, S, H = GEO[wid]
            it = iterations(B, S, H)
            t_op = statistics.median(r["t_op"] for r in rows)
            main_us = statistics.median(r["main"] for r in rows)
            row = {
                "round": 2, "candidate_id": "rollback_p0_nan", "parent_id": "final-simdtail",
                "kernel_id": KERNEL_ID, "workload_id": wid, "phase": "merged",
                "artifact_path": "MLADenseBwdOp.py", "artifact_sha256": sha,
                "duration_us": round(t_op, 3), "l0_pass": True,
                "per_op_us": {k: round(v, 3) for k, v in rows[0]["ops"].items()},
                "main_us": round(main_us, 3), "iterations": it,
                "us_per_iteration": round(main_us * 28.0 / it, 4),
                "captured_samples": rows[0]["captured"], "launch_count_per_call": 6,
                "pipe": rows[0]["pipe"], "mfu_percent": round(statistics.median(r["mfu"] for r in rows), 4),
                "implementation": "MLADenseBwdOp.py == perf_opt/_bwd_kernel.py (sha 51dc0e81, rollback)",
                "t_op_from": "tileops.reporting msprof t_op_us (6 launches); median of 2 acceptance runs",
                "msprof_raw_path": rows[0]["artifact_dir"],
                "measurement": "single-op report (tileops.reporting.cli run --op MLADenseBwdOp --prof-mode msprof), 2 runs",
                "note": ("rollback after the round-1 SIMD block-tail NaN incident: dk was uniformly bf16 0x7fff on the "
                         "last key block for S_kv in 993..1056 (probe: S=1000/1008/1032/1040/1056 B=1 H=1..4, dv/dq and "
                         "interior blocks bit-identical, data-independent). perf_opt/_bwd_kernel.py restored to "
                         "history_version/_bwd_kernel_pre_simdtail.py (51dc0e81); repro geometry S=1008 B=1 H=1 -> 0 "
                         "non-finite, two runs bitwise identical, dk/dv bitwise == this artifact. pytest 10/10; "
                         "status=passed, invalid=0 (captured_op_count=6 per case in both runs)"),
                "timestamp": tsv, "hardware_id": "ascend-950pr-9579", "toolchain_id": "ascend",
                "platform_config": PLATFORM_CONFIG, "platform_runtime": PLATFORM_RUNTIME,
            }
            fh.write(json.dumps(row, sort_keys=False) + "\n")
            print("merged", wid, "t_op", row["duration_us"], "MFU", row["mfu_percent"],
                  "cube", row["pipe"]["cube"]["aic_cube_ratio"])


if __name__ == "__main__":
    main()
