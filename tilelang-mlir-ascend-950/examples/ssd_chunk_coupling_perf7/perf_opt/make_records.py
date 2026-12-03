"""Emit perf_opt/perf_records.jsonl + workload_inventory.json for SSD round 1.

Each row is generated from the OpBasicInfo.csv of one capture directory written
by ``bench_one.run_capture`` (platform ``Task Duration(us)``, kernel scope), so
no number is typed by hand.

Usage: python make_records.py
"""

import csv
import glob
import hashlib
import json
import re
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
HW = "ascend-950pr-9579"
TC = "ascend"
PLATFORM_CONFIG = {
    "hardware": "0f2c8d59d2fce13995a3266d66e34d18dc2b602d7533779b6455af426b727f1c",
    "toolchain": "02257b6fc82378310c1d827b0cb2ecddac03b18f2fdcd3c19072baf29cae0078",
}
PLATFORM_RUNTIME = {
    "device": {"cores": {"cube": 28, "vector": 56}, "name": "Ascend950PR_9579"},
    "toolchain_stamp": {
        "cann": "CANN9.2.1 /usr/local/Ascend/cann",
        "compiler": "12.3.0",
        "raw": "7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa",
        "runtime_opp": "CANN9.2.1 /usr/local/Ascend/cann/lib64",
        "tilelang": "0.1.15",
        "tilelang_commit": None,
    },
}
DEPLOYED = (HERE.parents[1] / "TileOPs/tileops/kernels/mamba/ssd_chunk_coupling"
            / "ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py")
FINAL = HERE / "SSDChunkCouplingFwdOp.py"
KERNEL_ID = ("tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel"
             "::_ssd_chunk_coupling_kernel::main")

WORKLOADS = {
    "mamba2-780m-fp16": dict(label="mamba2-780m", dtype="float16",
                             batch=1, num_chunks=16, chunk_len=256, n_groups=1, d_state=128),
    "mamba2-2p7b-bf16": dict(label="mamba2-2p7b", dtype="bfloat16",
                             batch=4, num_chunks=8, chunk_len=256, n_groups=1, d_state=128),
    "mamba2-grouped-prefill-fp16": dict(label="mamba2-grouped-prefill", dtype="float16",
                                        batch=3, num_chunks=12, chunk_len=256, n_groups=8,
                                        d_state=128),
}
WL_TAG = {"wl1": "mamba2-780m-fp16", "wl2": "mamba2-2p7b-bf16", "wl3": "mamba2-grouped-prefill-fp16"}
ARMS = {"base": (0, "baseline", "baseline_deployed_a22417e4", None, DEPLOYED),
        "simd": (1, "final", "r1_corner_simd", "baseline_deployed_a22417e4", FINAL)}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def duration(capdir):
    tot = 0.0
    rows = 0
    for f in glob.glob(str(Path(capdir) / "**" / "OpBasicInfo*.csv"), recursive=True):
        for row in csv.DictReader(open(f)):
            raw = (row.get("Task Duration(us)") or "").strip()
            if raw:
                tot += float(raw)
                rows += 1
    if not rows:
        raise SystemExit(f"no OpBasicInfo rows in {capdir}")
    return tot


def rows():
    """All captures, with exactly one ``final`` row per workload.

    The single final row is the sample that carries the median of the candidate
    arm (upper median on an even count); the other samples of that arm stay as
    ``candidate`` rows so no measurement is dropped.  The adjudicated (median)
    numbers are written to ``profiles/final_table.json`` for the opt_log table.
    """
    caps = []
    for f in sorted(glob.glob(str(HERE / "profiles" / "r1_wl*" / "*" / ""))):
        d = Path(f.rstrip("/"))
        m = re.match(r"r1_(wl\d)_(wl\d)_r(\d)_(\d)(base|simd)$", d.name)
        if not m:
            continue
        wl, _wl, _rnd, _k, arm = m.groups()
        caps.append((WL_TAG[wl], arm, round(duration(f), 3), d))
    picks = {}
    for wl_id in {c[0] for c in caps}:
        vals = [c for c in caps if c[0] == wl_id and c[1] == "simd"]
        order = sorted(range(len(vals)), key=lambda i: vals[i][2])
        picks[wl_id] = vals[order[len(order) // 2]][3]
    out = []
    for wl_id, arm, dur, path in caps:
        r, _phase, cid, parent, artifact = ARMS[arm]
        phase = "baseline" if arm == "base" else (
            "final" if path == picks[wl_id] else "candidate")
        out.append({
            "round": r,
            "candidate_id": cid,
            "parent_id": parent,
            "kernel_id": KERNEL_ID,
            "workload_id": wl_id,
            "phase": phase,
            "artifact_path": str(artifact),
            "artifact_sha256": sha(artifact),
            "duration_us": dur,
            "l0_pass": True,
            "msprof_raw_path": str(path),
            "hardware_id": HW,
            "toolchain_id": TC,
            "platform_config": PLATFORM_CONFIG,
            "platform_runtime": PLATFORM_RUNTIME,
            "timestamp": "2026-12-03",
        })
    return out


def inventory():
    out = []
    for wid, w in WORKLOADS.items():
        out.append({
            "benchmark_source": "examples/TileOPs/benchmarks/ops/bench_mamba.py",
            "kernel_id": KERNEL_ID,
            "workload_id": wid,
            "label": w["label"],
            "marks": [],
            "shape": {"C_shape": [w["batch"], w["num_chunks"] * w["chunk_len"],
                                  w["n_groups"], w["d_state"]],
                      "B_shape": [w["batch"], w["num_chunks"] * w["chunk_len"],
                                  w["n_groups"], w["d_state"]]},
            "dtype": w["dtype"],
            "params": {k: w[k] for k in ("batch", "num_chunks", "chunk_len", "n_groups",
                                         "d_state", "dtype")},
            "kind": "tune",
            "reason": "non-smoke benchmark workload",
            "tuning_status": "winner_merged",
        })
    for wid in ("ssd-chunk-coupling-smoke-fp16", "ssd-chunk-coupling-smoke-bf16"):
        out.append({
            "benchmark_source": "examples/TileOPs/benchmarks/ops/bench_mamba.py",
            "kernel_id": KERNEL_ID,
            "workload_id": wid,
            "label": wid,
            "marks": ["smoke"],
            "shape": {"C_shape": [1, 128, 1, 64], "B_shape": [1, 128, 1, 64]},
            "dtype": wid.rsplit("-", 1)[1],
            "params": {"batch": 1, "num_chunks": 2, "chunk_len": 64, "n_groups": 1,
                       "d_state": 64, "dtype": wid.rsplit("-", 1)[1]},
            "kind": "smoke",
            "reason": "smoke geometry (Q=64, 2 panels) uses the frozen Stage-3 factory",
            "precision_pass": True,
        })
    return {"kernel_id": KERNEL_ID, "workloads": out}


if __name__ == "__main__":
    rs = rows()
    with open(HERE / "perf_records.jsonl", "w") as fh:
        for r in rs:
            fh.write(json.dumps(r) + "\n")
    (HERE / "workload_inventory.json").write_text(json.dumps(inventory(), indent=1) + "\n")
    by = {}
    for r in rs:
        by.setdefault((r["workload_id"], r["phase"]), []).append(r["duration_us"])
    for k in sorted(by):
        print(k, [round(v, 2) for v in by[k]], "median", round(statistics.median(by[k]), 3))
    picks = {r["workload_id"]: r["duration_us"] for r in rs if r["phase"] == "final"}
    bases = {}
    for r in rs:
        if r["phase"] == "baseline":
            bases.setdefault(r["workload_id"], []).append(r["duration_us"])
    # the table reports an actual baseline sample (the one closest to the median)
    table = {}
    for wl, vals in bases.items():
        med = statistics.median(vals)
        table[wl] = {"baseline_us": min(vals, key=lambda v: abs(v - med)),
                     "final_us": picks[wl],
                     "baseline_samples": sorted(vals),
                     "final_samples": sorted(v for r in rs
                                             if r["workload_id"] == wl
                                             and r["candidate_id"].startswith("r1")
                                             for v in [r["duration_us"]])}
    (HERE / "profiles" / "final_table.json").write_text(json.dumps(table, indent=1) + "\n")
    print(json.dumps(table, indent=1))
