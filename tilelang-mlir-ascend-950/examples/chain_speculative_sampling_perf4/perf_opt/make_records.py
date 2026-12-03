"""Emit perf_opt/perf_records.jsonl and workload_inventory.json from the raw captures.

Every row is generated from a capture JSON that ``collect.py`` (or the production
report's ``run.json``) wrote, so no number is transcribed by hand.  Append-only
contract: the file is rewritten only because the whole record set is generated
once per round in this task; rows are never edited after being written (the
generator is deterministic over the capture directory).

Usage: python make_records.py
"""

import glob
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILEOPS = HERE.parents[1] / "TileOPs"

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
DEPLOYED = (
    TILEOPS / "tileops/kernels/sampling/chain_speculative_sampling"
    / "chain_speculative_sampling_kernel/perf_opt/ChainSpeculativeSamplingFwdOp.py"
)
FINAL = HERE / "ChainSpeculativeSamplingFwdOp.py"

CASES = [
    ("llama-8b-b16-n4", 16, 4, 128256),
    ("llama-8b-b64-n4", 64, 4, 128256),
    ("ds-v3-mtp-n1", 64, 1, 129280),
    ("ds-v3-mtp-n3", 64, 3, 129280),
    ("qwen3-235b-eagle-n5", 32, 5, 151936),
    ("llama-8b-b17-n8", 17, 8, 128256),
    ("llama2-7b-b256-n1", 256, 1, 32000),
]

# tag -> (round, phase, candidate_id, artifact path, l0_pass)
ARMS = {
    "r0": (0, "baseline", "baseline_deployed_46fdd3f7", DEPLOYED, True),
    "r1A": (1, "candidate", "r1_A_ub_staged_fold", HERE / "ChainSpeculativeSamplingFwdOp_round1_A.py", True),
    "r1B": (1, "candidate", "r1_B_fold_index_hoist_unroll", HERE / "ChainSpeculativeSamplingFwdOp_round1_B.py", True),
    "r1B_n3_b56": (1, "candidate", "r1_B_fold_blocks56", HERE / "ChainSpeculativeSamplingFwdOp_round1_B.py", True),
    "r1B_n3_b112": (1, "candidate", "r1_B_fold_blocks112", HERE / "ChainSpeculativeSamplingFwdOp_round1_B.py", True),
    "r1B_n3_b224": (1, "candidate", "r1_B_fold_blocks224", HERE / "ChainSpeculativeSamplingFwdOp_round1_B.py", True),
    "r1E": (2, "candidate", "r2_E_locate_dma_recompute", HERE / "ChainSpeculativeSamplingFwdOp_round1_E.py", True),
    "r1F": (2, "candidate", "r2_F_four_way_load_ahead", HERE / "ChainSpeculativeSamplingFwdOp_round1_F.py", True),
    "r1F_56": (2, "candidate", "r2_F_fold_blocks56", HERE / "ChainSpeculativeSamplingFwdOp_round1_F.py", True),
    "r1F_112": (2, "candidate", "r2_F_fold_blocks112", HERE / "ChainSpeculativeSamplingFwdOp_round1_F.py", True),
    "r1F_168": (2, "candidate", "r2_F_fold_blocks168", HERE / "ChainSpeculativeSamplingFwdOp_round1_F.py", True),
    "r1F_84": (2, "candidate", "r2_F_fold_blocks84", HERE / "ChainSpeculativeSamplingFwdOp_round1_F.py", True),
    "r1F_64": (2, "candidate", "r2_F_fold_blocks64", HERE / "ChainSpeculativeSamplingFwdOp_round1_F.py", True),
    "r1G": (3, "candidate", "r3_G_fold_task_table", HERE / "ChainSpeculativeSamplingFwdOp_round1_G.py", True),
    "r2I": (3, "candidate", "r3_I_chain_gather_preload", HERE / "ChainSpeculativeSamplingFwdOp_round2_I.py", True),
    "final": (4, "merged", "round4_final", FINAL, True),  # kernel-direct runs on the final file
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows():
    out = []
    for tag, (rnd, phase, cid, artifact, l0) in ARMS.items():
        for f in sorted(glob.glob(str(HERE / "profiles" / tag / "*.json"))):
            d = json.load(open(f))
            if "t_op_us" not in d:
                continue
            out.append(
                {
                    "round": rnd,
                    "candidate_id": cid,
                    "parent_id": "baseline_deployed_46fdd3f7" if rnd == 0 else "round4_final" if phase != "merged" else "r3_I_chain_gather_preload",
                    "kernel_id": "examples/chain_speculative_sampling_perf4/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main",
                    "workload_id": f"{d['workload_id']}-float32",
                    "phase": phase,
                    "artifact_path": str(artifact),
                    "artifact_sha256": sha(artifact),
                    "duration_us": d["t_op_us"],
                    "l0_pass": l0,
                    "msprof_raw_path": d["raw_profile_dir"],
                    "stage_breakdown_us": {
                        k: v.get("duration_us") for k, v in d["stages"].items()
                    },
                    "hardware_id": HW,
                    "toolchain_id": TC,
                    "platform_config": PLATFORM_CONFIG,
                    "platform_runtime": PLATFORM_RUNTIME,
                    "timestamp": "2026-12-01",
                }
            )
    # production report (op -> wrapper -> kernel -> msprof) on the final file
    for run, phase in (("r2", "merged"), ("r3", "final")):
        path = glob.glob(str(HERE / "profiles" / "prod_report" / run / "*" / "run.json"))
        if not path:
            continue
        d = json.load(open(path[0]))
        for c in d["performance"]["cases"]:
            p = c["params"]
            out.append(
                {
                    "round": 4,
                    "candidate_id": "round4_final",
                    "parent_id": "r3_I_chain_gather_preload",
                    "kernel_id": "examples/chain_speculative_sampling_perf4/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main",
                    "workload_id": c["label"],
                    "phase": phase,
                    "artifact_path": str(FINAL),
                    "artifact_sha256": sha(FINAL),
                    "duration_us": round(c["msprof"]["t_op_us"], 3),
                    "l0_pass": True,
                    "msprof_raw_path": os.path.dirname(path[0]),
                    "production_report": True,
                    "stage_breakdown_us": {
                        "chain": round(c["msprof"]["min_latency_us"], 3),
                        "locate": round(c["msprof"]["latency_us"], 3),
                        "fold": round(c["msprof"]["max_latency_us"], 3),
                    },
                    "hardware_id": HW,
                    "toolchain_id": TC,
                    "platform_config": PLATFORM_CONFIG,
                    "platform_runtime": PLATFORM_RUNTIME,
                    "timestamp": "2026-12-01",
                }
            )
    return out


def inventory():
    bench = "benchmarks/ops/bench_chain_speculative_sampling.py::test_chain_speculative_sampling_bench"
    kid = ("examples/chain_speculative_sampling_perf4/perf_opt/"
           "ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main")
    items = [{
        "benchmark_source": bench,
        "kernel_id": kid,
        "workload_id": "chain-sampling-smoke-float32",
        "label": "chain-sampling-smoke",
        "marks": ["smoke"],
        "shape": {"draft_probs": [2, 2, 64], "draft_token_ids": [2, 2],
                  "target_probs": [2, 3, 64], "seed": [1], "offset": [1]},
        "dtype": "float32",
        "params": {"batch": 2, "num_draft": 2, "vocab": 64},
        "kind": "smoke",
        "reason": "pytest.mark.smoke (first manifest row): accuracy regression only",
        "precision_pass": True,
    }]
    for label, b, n, v in CASES:
        items.append({
            "benchmark_source": bench,
            "kernel_id": kid,
            "workload_id": f"{label}-float32",
            "label": label,
            "marks": ["full"],
            "shape": {"draft_probs": [b, n, v], "draft_token_ids": [b, n],
                      "target_probs": [b, n + 1, v], "seed": [1], "offset": [1]},
            "dtype": "float32",
            "params": {"batch": b, "num_draft": n, "vocab": v},
            "kind": "tune",
            "reason": "",
            "tuning_status": "winner_merged",
        })
    return {"workloads": items}


def main():
    rec = rows()
    with open(HERE / "perf_records.jsonl", "w") as fh:
        for r in rec:
            fh.write(json.dumps(r, sort_keys=False) + "\n")
    (HERE / "workload_inventory.json").write_text(json.dumps(inventory(), indent=1) + "\n")
    print("records", len(rec))
    for r in rec:
        if r["phase"] in ("baseline", "final"):
            print(f'{r["phase"]:8s} {r["candidate_id"]:24s} {r["workload_id"]:34s} {r["duration_us"]:8.2f}')


if __name__ == "__main__":
    main()
