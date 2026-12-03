"""Append one ``perf_records.jsonl`` row per (candidate, workload), append-only.

The duration is the median of N independent ``collect.py`` captures (the task
protocol: >= 3 interleaved runs for 8k, >= 3 for 4k/3k); the pipe block and the
per-op breakdown come from the first capture (identical geometry).  Nothing is
retyped: every number is read from the collector JSONs.

``mfu_percent`` uses the manifest roofline formula of ``MLADenseBwdOp``
(``tileops/manifest/attention.yaml``) over the platform cube bf16 peak of
378 TFLOP/s, the same convention as the previous rounds.

Usage:
    python append_records.py --round 1 --candidate-id r1-persist --parent-id base \
        --artifact MLADenseBwdOp.py --phase candidate --l0-pass yes \
        --capture profiles/ab8k/base_r0.json profiles/ab8k/base_r1.json ...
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
PEAK_FLOPS = 378.0e12
# (B, S_q, S_kv, H, D_qk, D_v) of the manifest workloads, keyed by workload id.
GEO = {
    "ds-v3-b2-8k-bfloat16": (2, 8192, 8192, 128, 192, 128),
    "ds-v3-4k-bfloat16": (1, 4096, 4096, 128, 192, 128),
    "ds-v3-4k-float16": (1, 4096, 4096, 128, 192, 128),
    "kimi-k2-8k-bfloat16": (1, 8192, 8192, 64, 192, 128),
    "ds-v2-lite-3k-bfloat16": (4, 3072, 3072, 16, 192, 128),
    "mla-dense-bwd-smoke-bfloat16": (1, 512, 512, 8, 192, 128),
    "mla-dense-bwd-smoke-float16": (1, 512, 512, 8, 192, 128),
}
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


def roofline_flops(batch, seq_q, seq_kv, heads, dim_qk, dim_v, causal=True):
    rows = min(seq_q, seq_kv) if causal else seq_q
    scores = (rows * seq_kv - rows * (rows - 1) // 2) if causal else seq_q * seq_kv
    per_score = 2 * (3 * dim_qk + 2 * dim_v) + 5
    return batch * heads * (scores * per_score + rows * 2 * dim_v)


def mfu(duration_us, workload_id):
    geo = GEO[workload_id]
    flops = roofline_flops(*geo)
    return round(flops / (duration_us * 1e-6) / PEAK_FLOPS * 100.0, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--candidate-id", required=True)
    ap.add_argument("--parent-id", default=None)
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--phase", required=True,
                    choices=["baseline", "candidate", "merged", "final"])
    ap.add_argument("--l0-pass", required=True)
    ap.add_argument("--capture", nargs="+", required=True)
    ap.add_argument("--workload", default="", help="override workload id")
    ap.add_argument("--note", default="")
    ap.add_argument("--records", default=str(HERE / "perf_records.jsonl"))
    a = ap.parse_args()
    payloads = [json.loads(Path(c).read_text()) for c in a.capture]
    wid = a.workload or payloads[0]["case"]
    duration = statistics.median(p["task_duration_us"] for p in payloads)
    main_us = statistics.median(p["main_us"] for p in payloads)
    first = payloads[0]
    artifact = Path(a.artifact)
    if not artifact.is_absolute():
        artifact = HERE / artifact
    row = {
        "round": a.round, "candidate_id": a.candidate_id, "parent_id": a.parent_id,
        "kernel_id": KERNEL_ID, "workload_id": wid, "phase": a.phase,
        "artifact_path": a.artifact,
        "artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "duration_us": round(duration, 3),
        "l0_pass": a.l0_pass.lower() in ("yes", "true", "1"),
        "per_op_us": {k: round(v["sum_us"], 3) for k, v in first["ops"].items()},
        "main_us": round(main_us, 3),
        "iterations": first["iterations"],
        "us_per_iteration": round(main_us * 28.0 / first["iterations"], 4)
        if first["iterations"] else 0.0,
        "captured_samples": first["captured_samples"],
        "launch_count_per_call": first["per_call_launches"],
        "pipe": first["pipe"],
        "mfu_percent": mfu(duration, wid),
        "implementation": a.artifact,
        "t_op_from": ("sum of every captured launch of one call: Range x2 + ZerosLike + "
                      "_delta_main + _bwd_main + _dq_land_main"),
        "msprof_raw_path": first["raw_profile_dir"],
        "measurement": ("msopprof --aic-metrics=" + first["metrics"] +
                        ", Task Duration(us), one call per capture window"),
        "repeats_us": [round(p["task_duration_us"], 3) for p in payloads],
        "note": a.note,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware_id": "ascend-950pr-9579", "toolchain_id": "ascend",
        "platform_config": PLATFORM_CONFIG, "platform_runtime": PLATFORM_RUNTIME,
    }
    with Path(a.records).open("a") as fh:
        fh.write(json.dumps(row) + "\n")
    print(f"appended {wid} {a.phase} T_op={row['duration_us']:.1f} "
          f"main={row['main_us']:.1f} MFU={row['mfu_percent']:.2f}% "
          f"repeats={row['repeats_us']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
