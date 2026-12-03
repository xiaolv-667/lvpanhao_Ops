"""Append the two adopted-file production runs to perf_records.jsonl (append-only).

Phase "merged", candidate "moe_r5_production", parent "moe_r5_m7", kept-for-delivery.
Duration = median of the two runs; launches come from run 1's retained artifacts.
Existing rows are never touched.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROF = os.path.join(HERE, "profiles")
KERNEL_ID = ("tileops/kernels/moe/moe_permute_align/moe_permute_align_kernel"
             "::MoEPermuteAlignKernel::forward")
HW = {"hardware": "0f2c8d59d2fce13995a3266d66e34d18dc2b602d7533779b6455af426b727f1c",
      "toolchain": "02257b6fc82378310c1d827b0cb2ecddac03b18f2fdcd3c19072baf29cae0078"}
RUNTIME = {
    "device": {"name": "Ascend950PR_9579", "cores": {"cube": 28, "vector": 56}},
    "toolchain_stamp": {
        "cann": "CANN9.2.1 /usr/local/Ascend/cann", "compiler": "12.3.0",
        "raw": "7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa",
        "runtime_opp": "CANN9.2.1 /usr/local/Ascend/cann/lib64",
        "tilelang": "0.1.15", "tilelang_commit": None,
    },
}
SHA = "3dc5d1a0136e1de62a8bffcd170f6e2967a900b234d34845e1cc41de0f5e7a42"
DEPLOYED = ("/workspace/tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/moe/"
            "moe_permute_align/moe_permute_align_kernel/perf_opt/moe_permute_align.py")

r1 = {r["label"]: r for r in json.load(open(os.path.join(PROF, "prod_adopt_run1.json")))}
r2 = {r["label"]: r for r in json.load(open(os.path.join(PROF, "prod_adopt_run2.json")))}


def med(a, b):
    return round(0.5 * (a + b), 3)


rows = []
for lb in r1:
    L = r1[lb]
    rows.append({
        "round": 5, "candidate_id": "moe_r5_production", "parent_id": "moe_r5_m7",
        "kernel_id": KERNEL_ID, "workload_id": lb, "phase": "merged",
        "artifact_path": DEPLOYED, "artifact_sha256": SHA,
        "duration_us": med(r1[lb]["t_op_us"], r2[lb]["t_op_us"]),
        "samples_us": [r1[lb]["t_op_us"], r2[lb]["t_op_us"]],
        "l0_pass": True,
        "msprof_raw_path": L["artifact_dir"],
        "launch_count": L["launch_count"],
        "launches": [{"idx": str(i), "op": "main_kernel", "us": u, "block_dim": bd}
                     for i, (u, bd) in enumerate(zip(L["launches_us"], L["block_dims"]))],
        "t_op_source": "tileops-report run --op MoEPermuteAlignFwdOp --prof-mode msprof",
        "timestamp": "2026-12-02T07:58:00Z",
        "hardware_id": "ascend-950pr-9579", "toolchain_id": "ascend",
        "platform_config": HW, "platform_runtime": RUNTIME,
        "note": "production adoption: deployed file overwritten, kept-for-delivery",
    })

with open(os.path.join(HERE, "perf_records.jsonl"), "a") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("appended", len(rows), "merged rows")
for r in rows:
    ls = " + ".join(f"{l['us']}@{l['block_dim']}" for l in r["launches"])
    print(f"  {r['workload_id']:18} {r['duration_us']:.3f}  {ls}")
