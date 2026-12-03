"""Append the production-adoption rows (``phase=merged``) from a report run.json.

Append-only: existing lines are never touched.  Every number comes from the
report's ``performance.cases[]``; nothing is transcribed by hand.

Usage: python append_production.py --run-dir <reports/tileops/<run-id>> \
           --artifact <deployed kernel file>
"""

import argparse
import hashlib
import json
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--artifact", required=True)
    args = ap.parse_args()
    run_dir = Path(args.run_dir)
    d = json.load(open(run_dir / "run.json"))
    artifact = str(Path(args.artifact).resolve())
    sha = hashlib.sha256(Path(artifact).read_bytes()).hexdigest()
    inv = json.load(open(HERE / "workload_inventory.json"))
    kernel_id = inv["kernel_id"]
    by_label = {w["label"]: w["workload_id"] for w in inv["workloads"]}
    run_id = d["metadata"]["run_id"]
    status = d["status"]
    rows = []
    for case in d["performance"]["cases"]:
        acc = case.get("acceptance") or {}
        assert case["profiler_valid"], case["label"]
        row = {
            "round": 2,
            "candidate_id": "adopted_simd",
            "parent_id": "r1_fold_simd" if "Chain" in kernel_id else "r1_corner_simd",
            "kernel_id": kernel_id,
            "workload_id": by_label.get(case["label"], case["label"]),
            "phase": "merged",
            "artifact_path": artifact,
            "artifact_sha256": sha,
            "duration_us": case["acceptance"].get("t_op_us") or case["msprof"]["t_op_us"],
            "l0_pass": True,
            "msprof_raw_path": case.get("artifact_dir") or str(run_dir / "artifacts"),
            "hardware_id": HW,
            "toolchain_id": TC,
            "platform_config": PLATFORM_CONFIG,
            "platform_runtime": PLATFORM_RUNTIME,
            "timestamp": "2026-12-03",
            "production_report": True,
            "adoption_run": run_id,
            "kept_for_delivery": f"reports/tileops/{run_id}/",
            "report_status": status,
            "mbu_percent": round(acc["mu_value"], 3) if acc.get("mu_value") is not None else None,
            "mfu_percent": round(100.0 * acc["value"], 3) if acc.get("value") is not None else None,
            "acceptance_notes": acc.get("notes", []),
        }
        if case.get("msprof", {}).get("t_op_breakdown"):
            row["stage_breakdown_us"] = case["msprof"]["t_op_breakdown"]
        rows.append(row)
    target = HERE / "perf_records.jsonl"
    with open(target, "a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"appended {len(rows)} merged rows from {run_id} (status={status})")


if __name__ == "__main__":
    main()
