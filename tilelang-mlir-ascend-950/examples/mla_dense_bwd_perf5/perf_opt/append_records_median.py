"""Append one perf_records row per (candidate, workload), taking the MEDIAN of
several independent collect.py captures (append-only; schema = signal-registry §5).

Like write_records.py, but ``--capture`` accepts 1..N collector JSONs and the
recorded duration/main are their medians; pipe/iterations come from the first
capture (identical geometry).  Nothing is retyped: every value is read from the
collector JSONs.
"""

import argparse
import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNEL_ID = ("tileops/kernels/attention/mla_dense_bwd/"
             "mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel")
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


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--parent-id", default=None)
    parser.add_argument("--artifact", required=True)
    parser.add_argument("--phase", required=True,
                        choices=["baseline", "candidate", "merged", "final"])
    parser.add_argument("--l0-pass", required=True)
    parser.add_argument("--capture", nargs="+", required=True)
    parser.add_argument("--note", default="")
    args = parser.parse_args()

    payloads = [json.loads((HERE / c).read_text()) for c in args.capture]
    durs = [p["task_duration_us"] for p in payloads]
    mains = [p["main_us"] for p in payloads]
    first = payloads[0]
    duration = statistics.median(durs)
    main_us = statistics.median(mains)

    artifact = Path(args.artifact)
    if not artifact.is_absolute():
        artifact = (HERE.parent / artifact).resolve()
    rel_artifact = str(artifact.relative_to(HERE))
    row = {
        "round": args.round,
        "candidate_id": args.candidate_id,
        "parent_id": args.parent_id,
        "kernel_id": KERNEL_ID,
        "workload_id": first["case"],
        "phase": args.phase,
        "artifact_path": rel_artifact,
        "artifact_sha256": sha256(artifact),
        "duration_us": round(duration, 3),
        "l0_pass": args.l0_pass.lower() == "true",
        "per_op_us": {name: entry["sum_us"] for name, entry in first["ops"].items()},
        "main_us": round(main_us, 3),
        "iterations": first["iterations"],
        "us_per_iteration": (round(main_us * 28.0 / first["iterations"], 4)
                             if first["iterations"] else 0.0),
        "captured_samples": first["captured_samples"],
        "launch_count_per_call": first["per_call_launches"],
        "pipe": first["pipe"],
        "implementation": first["impl"],
        "t_op_from": ("sum of every captured launch of one call: Range x2 + ZerosLike "
                      "+ _delta_main + _bwd_main + _dq_land_main"),
        "msprof_raw_path": first["raw_profile_dir"],
        "measurement": ("msopprof --aic-metrics=PipeUtilization, Task Duration(us), "
                        "one call per capture window"),
        "repeats_us": durs,
        "note": args.note,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware_id": "ascend-950pr-9579",
        "toolchain_id": "ascend",
        "platform_config": PLATFORM_CONFIG,
        "platform_runtime": PLATFORM_RUNTIME,
    }
    out = HERE / "perf_records.jsonl"
    with out.open("a") as handle:
        handle.write(json.dumps(row, sort_keys=False) + "\n")
    print(f"appended {row['candidate_id']} / {row['workload_id']} phase={row['phase']} "
          f"T_op={row['duration_us']} main={row['main_us']} -> {out}")


if __name__ == "__main__":
    main()
