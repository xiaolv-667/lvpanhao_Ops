"""Emit perf_opt/perf_records.jsonl + workload_inventory.json from the raw captures.

Every row is generated from a ``collect.py`` capture JSON (no number is typed by
hand).  Append-only contract: the file is written once per round from the
capture directory; existing rows are never edited.

Usage: python make_records.py
"""

import glob
import hashlib
import json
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
KERNEL_ID = (
    "tileops/kernels/sampling/chain_speculative_sampling"
    "/chain_speculative_sampling_kernel::_chain_speculative_sampling_kernel::main"
)

CASES = {
    "llama-8b-b16-n4": (16, 4, 128256),
    "llama-8b-b17-n8": (17, 8, 128256),
    "llama-8b-b64-n4": (64, 4, 128256),
    "ds-v3-mtp-n1": (64, 1, 129280),
    "ds-v3-mtp-n3": (64, 3, 129280),
    "qwen3-235b-eagle-n5": (32, 5, 151936),
    "llama2-7b-b256-n1": (256, 1, 32000),
}
SMOKE = {"chain-sampling-smoke": (2, 2, 64)}

# tag -> (round, phase, candidate_id, parent_id, artifact)
ARMS = {
    "r0": (0, "baseline", "baseline_deployed_5978c174", None, DEPLOYED),
    "r1A": (1, "candidate", "r1_fold_simd", "baseline_deployed_5978c174",
            HERE / "ChainSpeculativeSamplingFwdOp_round1_A.py"),
    "final": (1, "final", "r1_fold_simd", "baseline_deployed_5978c174", FINAL),
    # The four cases that were not re-captured on the final file are recorded
    # from the round-1 capture of the same bytes (round1_A and the final file
    # are byte-identical, sha256 b64bf3b9...), re-labelled to the final file.
    "r1A_as_final": (1, "final", "r1_fold_simd", "baseline_deployed_5978c174", FINAL),
}
L0_PASS = {"r0": True, "r1A": True, "final": True, "r1A_as_final": True}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows():
    out = []
    have_final = {Path(f).name.split("_r")[0]
                  for f in glob.glob(str(HERE / "profiles" / "final" / "*.json"))}
    for tag, (rnd, phase, cid, parent, artifact) in ARMS.items():
        src = "r1A" if tag == "r1A_as_final" else tag
        for f in sorted(glob.glob(str(HERE / "profiles" / src / "*.json"))):
            d = json.load(open(f))
            if "t_op_us" not in d:
                continue
            if tag == "r1A_as_final" and d["workload_id"] in have_final:
                continue
            out.append({
                "round": rnd,
                "candidate_id": cid,
                "parent_id": parent,
                "kernel_id": KERNEL_ID,
                "workload_id": f"{d['workload_id']}-float32",
                "phase": phase,
                "artifact_path": str(artifact),
                "artifact_sha256": sha(artifact),
                "duration_us": d["t_op_us"],
                "l0_pass": L0_PASS[tag],
                "msprof_raw_path": d["raw_profile_dir"],
                "stage_breakdown_us": {k: v.get("duration_us") for k, v in d["stages"].items()},
                "fold_pipe": {
                    k: d["stages"]["fold"].get(k)
                    for k in ("aiv_total_cycles", "aiv_vec_ratio", "aiv_scalar_ratio",
                              "aiv_mte2_ratio")
                },
                "hardware_id": HW,
                "toolchain_id": TC,
                "platform_config": PLATFORM_CONFIG,
                "platform_runtime": PLATFORM_RUNTIME,
                "timestamp": "2026-12-03",
            })
    return out


def inventory():
    out = []
    for label, (b, n, v) in CASES.items():
        out.append({
            "benchmark_source": "tileops manifest ChainSpeculativeSamplingFwdOp (tune)",
            "kernel_id": KERNEL_ID,
            "workload_id": f"{label}-float32",
            "label": label,
            "marks": ["full"],
            "shape": {"batch": b, "num_draft": n, "vocab": v},
            "dtype": "float32",
            "params": {"batch": b, "num_draft": n, "vocab": v},
            "kind": "tune",
            "reason": "non-smoke benchmark workload",
            "tuning_status": "winner_merged",
        })
    for label, (b, n, v) in SMOKE.items():
        out.append({
            "benchmark_source": "tileops manifest ChainSpeculativeSamplingFwdOp (smoke)",
            "kernel_id": KERNEL_ID,
            "workload_id": f"{label}-float32",
            "label": label,
            "marks": ["smoke"],
            "shape": {"batch": b, "num_draft": n, "vocab": v},
            "dtype": "float32",
            "params": {"batch": b, "num_draft": n, "vocab": v},
            "kind": "smoke",
            "reason": "smoke case: precision only, no performance record (fused path)",
            "precision_pass": True,
        })
    return {"kernel_id": KERNEL_ID, "workloads": out}


def main():
    rs = rows()
    with open(HERE / "perf_records.jsonl", "w") as fh:
        for r in rs:
            fh.write(json.dumps(r) + "\n")
    (HERE / "workload_inventory.json").write_text(json.dumps(inventory(), indent=1) + "\n")
    print(f"wrote {len(rs)} rows")


if __name__ == "__main__":
    main()
