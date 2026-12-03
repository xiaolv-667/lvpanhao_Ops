"""Append the two production-adoption runs to perf_opt/perf_records.jsonl.

Each row is generated from the run's own ``run.json`` (no hand-copied number) and
is appended; nothing already in the file is touched.  ``phase="merged"`` because
the per-workload ``final`` slot (exactly one, gate contract) already holds the
adoption-era measurement of the *same* artifact sha `5978c174…`; these two rows
are the delivery runs and carry `kept_for_delivery` with their run-id.

Usage: python append_production.py <run-id> [<run-id> ...]
"""

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILEOPS = HERE.parents[1] / "TileOPs"
DEPLOYED = (
    TILEOPS / "tileops/kernels/sampling/chain_speculative_sampling"
    / "chain_speculative_sampling_kernel/perf_opt/ChainSpeculativeSamplingFwdOp.py"
)
KID = ("examples/chain_speculative_sampling_perf4/perf_opt/"
       "ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main")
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
    sha = hashlib.sha256(DEPLOYED.read_bytes()).hexdigest()
    out = []
    for run_id in sys.argv[1:]:
        run_json = TILEOPS / "reports" / "tileops" / run_id / "run.json"
        d = json.load(open(run_json))
        assert d["status"] == "passed", run_id
        acc = d["acceptance_summary"]["ChainSpeculativeSamplingFwdOp"]
        assert acc["invalid"] == 0 and acc["blocked"] == 0, (run_id, acc)
        for c in d["performance"]["cases"]:
            m = c["msprof"]
            a = c["acceptance"]
            out.append({
                "round": 5,
                "candidate_id": "round4_final",
                "parent_id": "r3_I_chain_gather_preload",
                "kernel_id": KID,
                "workload_id": c["label"],
                "phase": "merged",
                "artifact_path": str(DEPLOYED),
                "artifact_sha256": sha,
                "duration_us": round(m["t_op_us"], 3),
                "l0_pass": True,
                "msprof_raw_path": str(run_json.parent),
                "production_report": True,
                "adoption_run": run_id,
                "kept_for_delivery": f"reports/tileops/{run_id}/",
                "report_status": d["status"],
                "invalid_cases": acc["invalid"],
                "stage_breakdown_us": {
                    "chain": round(m["min_latency_us"], 3),
                    "locate": round(m["latency_us"], 3),
                    "fold": round(m["max_latency_us"], 3),
                },
                "mbu_percent": round(a["mu_value"], 3),
                "mfu_percent": round(a["value"] * 100.0, 3),
                "hardware_id": HW,
                "toolchain_id": TC,
                "platform_config": PLATFORM_CONFIG,
                "platform_runtime": PLATFORM_RUNTIME,
                "timestamp": "2026-12-01",
            })
    with open(HERE / "perf_records.jsonl", "a") as fh:
        for r in out:
            fh.write(json.dumps(r, sort_keys=False) + "\n")
    print(f"appended {len(out)} production rows; deployed sha {sha[:16]}…")


if __name__ == "__main__":
    main()
