"""Append phase=merged rows from the two single-op report runs (task dir perf_opt).

Reads ``reports/tileops/<run-id>/run.json`` of the production acceptance runs,
takes the median t_op over the two runs per case, pulls cube/mte1/mte2/fixpipe
from each capture's own ``_bwd_main_kernel/PipeUtilization*.csv`` and appends one
``phase=merged`` row per tune workload.  Append-only (signal-registry §5).
"""

import csv, glob, hashlib, json, os, statistics
from datetime import datetime, timezone
from pathlib import Path

PERF_OPT = Path(__file__).resolve().parent
TILEOPS = PERF_OPT.parents[1] / "TileOPs"
KERNEL_ID = ("tileops/kernels/attention/mla_dense_bwd/"
             "mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel")
RUNS = ["reports/tileops/20261130_033306_088810_MLADenseBwdOp",
        "reports/tileops/20261130_033716_295528_MLADenseBwdOp"]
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
        for c in run["performance"]["cases"]:
            wid = f"{c['label']}-{c['params']['dtype']}"
            payload.setdefault(wid, []).append(dict(
                t_op=c["msprof"]["t_op_us"],
                main=next(v for k, v in c["msprof"]["t_op_breakdown"].items() if "_bwd_main" in k),
                ops=c["msprof"]["t_op_breakdown"],
                artifact_dir=c["artifact_dir"],
                mfu=c["acceptance"]["value"],
                pipe=pipes(c["artifact_dir"]),
                case=c["case_id"],
            ))
    art = PERF_OPT / "MLADenseBwdOp.py"
    sha = hashlib.sha256(art.read_bytes()).hexdigest()
    out = PERF_OPT / "perf_records.jsonl"
    tsv = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    with out.open("a") as fh:
        for wid, rows in payload.items():
            assert len({r["case"] for r in rows}) == 1, wid
            B, S, H = GEO[wid]
            it = iterations(B, S, H)
            t_op = statistics.median(r["t_op"] for r in rows)
            main_us = statistics.median(r["main"] for r in rows)
            row = {
                "round": 1, "candidate_id": "final-simdtail", "parent_id": "final-simdtail",
                "kernel_id": KERNEL_ID, "workload_id": wid, "phase": "merged",
                "artifact_path": "MLADenseBwdOp.py", "artifact_sha256": sha,
                "duration_us": round(t_op, 3), "l0_pass": True,
                "per_op_us": {k: round(v, 3) for k, v in rows[0]["ops"].items()},
                "main_us": round(main_us, 3), "iterations": it,
                "us_per_iteration": round(main_us * 28.0 / it, 4),
                "captured_samples": None, "launch_count_per_call": 6,
                "pipe": rows[0]["pipe"], "mfu_percent": round(statistics.median(r["mfu"] for r in rows), 4),
                "implementation": "MLADenseBwdOp.py (byte-identical to deployed perf_opt/_bwd_kernel.py)",
                "t_op_from": "tileops.reporting msprof t_op_us (6 launches); median of 2 acceptance runs",
                "msprof_raw_path": rows[0]["artifact_dir"],
                "measurement": "single-op report (tileops.reporting.cli run --op MLADenseBwdOp --prof-mode msprof), 2 runs",
                "note": "production adoption: perf_opt/_bwd_kernel.py overwritten with MLADenseBwdOp.py (83f4be75); "
                        "backup history_version/_bwd_kernel_pre_simdtail.py (51dc0e81); pytest 10/10; status=passed, invalid=0",
                "timestamp": tsv, "hardware_id": "ascend-950pr-9579", "toolchain_id": "ascend",
                "platform_config": PLATFORM_CONFIG, "platform_runtime": PLATFORM_RUNTIME,
            }
            fh.write(json.dumps(row, sort_keys=False) + "\n")
            print("merged", wid, "t_op", row["duration_us"], "MFU", row["mfu_percent"],
                  "cube", row["pipe"]["cube"]["aic_cube_ratio"])


if __name__ == "__main__":
    main()
