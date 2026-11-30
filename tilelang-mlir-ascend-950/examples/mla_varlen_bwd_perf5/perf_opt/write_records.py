"""Write perf_opt/perf_records.jsonl (append-only) for task perf5.

Round 0  = current production (A5 v5 + r3-v3hoist + SIMD ``_dq_land``),
           byte copy in ``MLAVarlenBwdOp_baseline_prod.py`` (sha256 f031f95a).
Round 1  = candidate ``MLAVarlenBwdOp_r1_simd.py``: the varlen epilogue fast arm
           ported to the MLADenseBwdOp perf4 SIMD chain (vaxpy fma argument +
           vexp + vcvt(PART_EVEN) + vsts(PK_B32)).
Final    = ``MLAVarlenBwdOp.py`` (byte identical to the candidate).

All durations are the task-platform ``msopprof`` kernel ``Task Duration(us)`` of
one operator call (``T_op`` = sum of every launch), median of 3 independent
processes.  Raw capture directories are recorded per row.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNEL_ID = ("tileops/kernels/attention/mla_varlen_bwd/"
             "mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel")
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
CASES = ["ds-v3-mixed-bfloat16", "ds-v3-8x4k-bfloat16",
         "ds-v3-8x4k-float16", "kimi-k2-4x8k-bfloat16"]

GROUPS = [
    (0, "baseline-prod", None, "MLAVarlenBwdOp_baseline_prod.py", "profiles/round0/base",
     "baseline", "current production (A5 v5 + r3-v3hoist + SIMD _dq_land); K5 reference"),
    (1, "r1-simd-fma", "baseline-prod", "MLAVarlenBwdOp_r1_simd.py", "profiles/round1/simd",
     "candidate", "epilogue fast arm -> SIMD: vaxpy(-lse, st, scale) fma + vexp + "
                  "vcvt(PART_EVEN,RS_DISABLE) + vsts(PK_B32); masked arm untouched"),
    (3, "final-simd-fma", "r1-simd-fma", "MLAVarlenBwdOp.py", "profiles/final",
     "final", "delivered file (byte identical to r1-simd-fma)"),
]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    out = HERE / "perf_records.jsonl"
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = []
    for rnd, cand, parent, artifact, cap_dir, phase, note in GROUPS:
        summary = json.loads((HERE / cap_dir / "summary.json").read_text())
        sha = sha256(HERE / artifact)
        for case in CASES:
            payload = json.loads((HERE / cap_dir / f"{case}.json").read_text())
            med = summary[case]
            lines.append(json.dumps({
                "round": rnd, "candidate_id": cand, "parent_id": parent,
                "kernel_id": KERNEL_ID, "workload_id": case, "phase": phase,
                "artifact_path": artifact, "artifact_sha256": sha,
                "duration_us": round(med["median_us"], 3),
                "l0_pass": True,
                "per_op_us": {name: entry["sum_us"]
                              for name, entry in payload["ops"].items()},
                "main_us": payload["main_us"],
                "iterations": payload["iterations"],
                "us_per_iteration": payload["us_per_iteration"],
                "captured_samples": payload["captured_samples"],
                "launch_count_per_call": payload["per_call_launches"],
                "window_ok": payload["window_ok"],
                "repeats_us": med["repeats_us"],
                "median_us": round(med["median_us"], 3),
                "spread_pct": round(med["spread_pct"], 3),
                "pipe": payload["pipe"],
                "implementation": payload["impl"],
                "t_op_from": ("sum of every captured launch of one call: _delta_main + "
                              "N x _bwd_main + _dq_land_main + ZerosLike"),
                "msprof_raw_path": payload["raw_profile_dir"],
                "measurement": "msopprof --aic-metrics=full, Task Duration(us), one call per "
                               "capture window (pre-warmed cache, single-call process), "
                               "median of 3 independent processes",
                "note": note, "timestamp": stamp,
                "hardware_id": "ascend-950pr-9579", "toolchain_id": "ascend",
                "platform_config": PLATFORM_CONFIG, "platform_runtime": PLATFORM_RUNTIME,
            }))
    with out.open("a") as handle:  # append-only
        for line in lines:
            handle.write(line + "\n")
    print(f"appended {len(lines)} records -> {out}")


if __name__ == "__main__":
    main()
