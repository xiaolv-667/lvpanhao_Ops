"""Write the Stage-4 diagnosis records (baseline + final) for task perf6.

Only valid measurements go into ``perf_records.jsonl``: the deployed baseline
and the byte-identical final copy.  The diagnostic probes (p1..p6) intentionally
break numerics and are documented in ``diagnosis.md`` instead, so they do not
pollute the candidate record stream (the gate requires ``l0_pass=true`` on every
row).
"""

import hashlib
import json
import shutil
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
FINAL = HERE / "MLAVarlenBwdOp.py"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    sha = sha256(FINAL)
    if sha != "539670365a2081ee1f50ab37a907e344fae95dbd2701753e68efcb3a7417a6b9":
        raise SystemExit(f"final artifact sha {sha} is not the deployed 53967036")
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rows = []
    for round_no, cand, parent, tag, phase, note in (
        (0, "baseline-prod", None, "base", "baseline",
         "deployed production (A5 v5 + V=3 + SIMD epilogue), sha 53967036; measured in this session"),
        (4, "final-prod", "baseline-prod", "final", "final",
         "final = deployment byte-identical copy; no valid candidate beat it (>3% band)"),
    ):
        for case in CASES:
            payload = json.loads((HERE / "profiles" / tag / f"{case}.json").read_text())
            rows.append(json.dumps({
                "round": round_no, "candidate_id": cand, "parent_id": parent,
                "kernel_id": KERNEL_ID, "workload_id": case, "phase": phase,
                "artifact_path": "MLAVarlenBwdOp.py", "artifact_sha256": sha,
                "duration_us": payload["task_duration_us"],
                "l0_pass": True,
                "per_op_us": {name: entry["sum_us"]
                              for name, entry in payload["ops"].items()},
                "main_us": payload["main_us"],
                "iterations": payload["iterations"],
                "us_per_iteration": payload["us_per_iteration"],
                "captured_samples": payload["captured_samples"],
                "launch_count_per_call": payload["per_call_launches"],
                "window_ok": payload["window_ok"],
                "repeats_us": [payload["task_duration_us"]],
                "median_us": payload["task_duration_us"],
                "spread_pct": 0.0,
                "pipe": payload["pipe"],
                "implementation": payload["impl"],
                "t_op_from": ("sum of every captured launch of one call: _delta_main + "
                              "N x _bwd_main + _dq_land_main + ZerosLike"),
                "msprof_raw_path": payload["raw_profile_dir"],
                "measurement": ("msopprof --aic-metrics=BasicInfo,PipeUtilization, "
                                "Task Duration(us), one call per capture window "
                                "(pre-warmed cache, single-call process), one run"),
                "note": note, "timestamp": stamp,
                "hardware_id": "ascend-950pr-9579", "toolchain_id": "ascend",
                "platform_config": PLATFORM_CONFIG, "platform_runtime": PLATFORM_RUNTIME,
            }))
    out = HERE / "perf_records.jsonl"
    with out.open("a") as handle:
        for line in rows:
            handle.write(line + "\n")
    print(f"appended {len(rows)} records -> {out}")

    # inventory: copy perf5 and mark this diagnostic round
    src = HERE.parents[1] / "mla_varlen_bwd_perf5" / "perf_opt" / "workload_inventory.json"
    inv = json.loads(src.read_text())
    inv["round"] = 6
    inv["task"] = ("mla_varlen_bwd_perf6: Stage-4 AIC-idle dependency attribution "
                   "(ablations + PipeTimeline); no valid candidate >3%, final = production")
    for item in inv["workloads"]:
        if item["kind"] != "tune":
            continue
        item["tuning_status"] = "no_gain"
        item["reason"] = (
            "Diagnostic round: AIC idle attributed to the dq store-atomic "
            "(mixed -21.6%, 8x4k -27.0%, kimi -38.4% when removed) and the "
            "single-version L0 operand floor (p6 288.7 ms vs cube 146.6 ms), "
            "not EP/AIV (1.0%).  No correctness-preserving candidate >3% "
            "(c1 UB-staged atomic: -0.9% mixed, -1.5% 8x4k); final is the "
            "deployed 53967036 kernel."
        )
    (HERE / "workload_inventory.json").write_text(json.dumps(inv, indent=1) + "\n")
    print("wrote workload_inventory.json")


if __name__ == "__main__":
    main()
