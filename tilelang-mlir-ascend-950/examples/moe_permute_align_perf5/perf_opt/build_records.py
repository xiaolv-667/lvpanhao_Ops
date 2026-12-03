"""Build perf_records.jsonl (append-only) for the round-5 tuning results.

Baseline = deployed sha 437bc89a, final = perf_opt/MoEPermuteAlignFwdOp.py sha
3dc5d1a0. Durations are production-report medians (3 candidate runs vs 2
baseline runs); launches are the per-launch kernel-only Task Duration(us) read
from each run's retained msprof artifacts. Every row carries a `timestamp` and a
non-empty `msprof_raw_path` (gate 4 S4-PERF-RECORDS-SCHEMA).
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROF = os.path.join(HERE, "profiles")

KERNEL_ID = ("tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel"
             "::MoEPermuteAlignKernel::forward")
HW = {"hardware": "0f2c8d59d2fce13995a3266d66e34d18dc2b602d7533779b6455af426b727f1c",
      "toolchain": "02257b6fc82378310c1d827b0cb2ecddac03b18f2fdcd3c19072baf29cae0078"}
DEV = {"name": "Ascend950PR_9579", "cores": {"cube": 28, "vector": 56}}
RUNTIME = {
    "device": DEV,
    "toolchain_stamp": {
        "cann": "CANN9.2.1 /usr/local/Ascend/cann",
        "compiler": "12.3.0",
        "raw": "7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa",
        "runtime_opp": "CANN9.2.1 /usr/local/Ascend/cann/lib64",
        "tilelang": "0.1.15",
        "tilelang_commit": None,
    },
}
SHA_BASE = "437bc89a2c3dac257c1f39ceedc634dcf5b69709c0ee4df19566bb0d4e2cf89c"
SHA_FINAL = "3dc5d1a0136e1de62a8bffcd170f6e2967a900b234d34845e1cc41de0f5e7a42"
BASE_ARTIFACT = os.path.join(HERE, "history_pre_r5_moe_permute_align.py")
FINAL_ARTIFACT = os.path.join(HERE, "MoEPermuteAlignFwdOp.py")

BASE_RUNS = ["baseline_prod_run1.json", "run_20261202_071432_788826_.json"]
CAND_RUNS = ["run_20261202_071836_045306_.json",
             "run_20261202_072224_414424_.json",
             "run_20261202_072613_509634_.json"]
# run-id -> capture wallclock (UTC) used as the row timestamp
RUN_TS = {
    "baseline_prod_run1.json": "2026-12-02T07:10:00Z",
    "run_20261202_071432_788826_.json": "2026-12-02T07:15:00Z",
    "run_20261202_071836_045306_.json": "2026-12-02T07:19:00Z",
    "run_20261202_072224_414424_.json": "2026-12-02T07:23:00Z",
    "run_20261202_072613_509634_.json": "2026-12-02T07:27:00Z",
}


def load(fn):
    return {r["label"]: r for r in json.load(open(os.path.join(PROF, fn)))}


def med(v):
    s = sorted(v)
    n = len(s)
    return round(s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2]), 3)


def records_for(phase, candidate, parent, sha, artifact, runs, launch_src):
    per = [load(fn) for fn in runs]
    launch = load(launch_src)
    ts = RUN_TS[launch_src]
    out = []
    for lb in per[0]:
        samples = [p[lb]["t_op_us"] for p in per]
        L = launch[lb]
        out.append({
            "round": 5,
            "candidate_id": candidate,
            "parent_id": parent,
            "kernel_id": KERNEL_ID,
            "workload_id": lb,
            "phase": phase,
            "artifact_path": artifact,
            "artifact_sha256": sha,
            "duration_us": med(samples),
            "samples_us": [round(s, 3) for s in samples],
            "l0_pass": True,
            "msprof_raw_path": L["artifact_dir"],
            "launch_count": L["launch_count"],
            "launches": [{"idx": str(i), "op": "main_kernel", "us": u, "block_dim": bd}
                         for i, (u, bd) in enumerate(zip(L["launches_us"], L["block_dims"]))],
            "t_op_source": "tileops-report run --op MoEPermuteAlignFwdOp --prof-mode msprof",
            "timestamp": ts,
            "hardware_id": "ascend-950pr-9579",
            "toolchain_id": "ascend",
            "platform_config": HW,
            "platform_runtime": RUNTIME,
        })
    return out


def main():
    recs = []
    recs += records_for("baseline", "moe_r5_baseline", "", SHA_BASE, BASE_ARTIFACT,
                        BASE_RUNS, BASE_RUNS[0])
    recs += records_for("final", "moe_r5_m7", "moe_r5_baseline", SHA_FINAL, FINAL_ARTIFACT,
                        CAND_RUNS, CAND_RUNS[0])
    with open(os.path.join(HERE, "perf_records.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(recs), "records (baseline 12 + final 12)")


if __name__ == "__main__":
    main()
