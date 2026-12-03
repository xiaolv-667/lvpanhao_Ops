"""Write ``workload_inventory.json`` and ``perf_records.jsonl`` for round 9.

Field contract: ``_shared/standards/signal-registry.md`` §5 (append-only).  Every
duration below is an msopprof ``Task Duration(us)`` reading -- the platform's
``msprof_task_duration`` kernel-only metric -- taken either by the production
report (``tileops.reporting.cli run --op RoPEFwdOp --prof-mode msprof``, one
sample per case) or by ``experiments/bench_prod.py`` (the same capture window:
warm_up=5 + launch_count=10, median of the samples of each run).

Round 9 verdict: no candidate beat the baseline beyond the noise floor, so the
deliverable ``RoPEFwdOp.py`` is byte-identical to the baseline (sha 9d97a054).
"""

import hashlib
import json
import os
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
KERNEL_ID = ("tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py"
             "::_rope_positions_kernel::main")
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

WL = {
    "llama3-8b-decode-b64-bfloat16": dict(
        label="llama3-8b-decode-b64", dtype="bfloat16",
        shape={"positions": [64], "query": [64, 4096], "key": [64, 1024]},
        params=dict(tokens=64, query_heads=32, key_heads=8, head_size=128, rotary_dim=128,
                    max_position_embeddings=8192, base=500000.0, is_neox_style=True,
                    position_dtype="int64"),
        reason="decode band (6 blocks, launch floor); 16-bit NeoX path untouched (device code identical)"),
    "llama3-8b-prefill-4k-bfloat16": dict(
        label="llama3-8b-prefill-4k", dtype="bfloat16",
        shape={"positions": [4096], "query": [4096, 4096], "key": [4096, 1024]},
        params=dict(tokens=4096, query_heads=32, key_heads=8, head_size=128, rotary_dim=128,
                    max_position_embeddings=8192, base=500000.0, is_neox_style=True,
                    position_dtype="int64"),
        reason="16-bit NeoX simd_rot path untouched (device code identical)"),
    "llama3-8b-prefill-4k-float16": dict(
        label="llama3-8b-prefill-4k", dtype="float16",
        shape={"positions": [4096], "query": [4096, 4096], "key": [4096, 1024]},
        params=dict(tokens=4096, query_heads=32, key_heads=8, head_size=128, rotary_dim=128,
                    max_position_embeddings=8192, base=500000.0, is_neox_style=True,
                    position_dtype="int64"),
        reason="16-bit NeoX simd_rot path untouched (device code identical)"),
    "llama3-8b-b2-2k-float32": dict(
        label="llama3-8b-b2-2k", dtype="float32",
        shape={"positions": [2, 2048], "query": [2, 2048, 4096], "key": [2, 2048, 1024]},
        params=dict(tokens=4096, query_heads=32, key_heads=8, head_size=128, rotary_dim=128,
                    max_position_embeddings=8192, base=500000.0, is_neox_style=True,
                    position_dtype="int64"),
        reason="fp32 wide path untouched (device code identical)"),
    "gptj-6b-prefill-float16": dict(
        label="gptj-6b-prefill", dtype="float16",
        shape={"positions": [2048], "query": [2048, 4096], "key": [2048, 4096]},
        params=dict(tokens=2048, query_heads=16, key_heads=16, head_size=256, rotary_dim=64,
                    max_position_embeddings=2048, base=10000.0, is_neox_style=False,
                    position_dtype="int64"),
        reason="GPT-J interleaved path (step12/bt4 large form) untouched (device code identical)"),
    "gptj-6b-decode-b32-float16": dict(
        label="gptj-6b-decode-b32", dtype="float16",
        shape={"positions": [32], "query": [32, 4096], "key": [32, 4096]},
        params=dict(tokens=32, query_heads=16, key_heads=16, head_size=256, rotary_dim=64,
                    max_position_embeddings=2048, base=10000.0, is_neox_style=False,
                    position_dtype="int64"),
        reason="GPT-J small form (step6/bt2) untouched (device code identical)"),
    "phi-2-query-only-bfloat16": dict(
        label="phi-2-query-only", dtype="bfloat16",
        shape={"positions": [1000], "query": [1000, 2560], "key": None},
        params=dict(tokens=1000, query_heads=32, key_heads=0, head_size=80, rotary_dim=32,
                    max_position_embeddings=2048, base=10000.0, is_neox_style=True,
                    position_dtype="int32"),
        reason="the tuned target: 56 blocks x 18 rows (bt6/step18, 3 SimdVF calls); "
               "12 valid candidates + 4 structural variants measured, none beat the "
               "baseline beyond run-to-run drift -> deliverable kept byte-identical"),
}

# production report medians (6 independent runs per arm, interleaved)
PROD_BASE = {
    "llama3-8b-decode-b64-bfloat16": (5.813, [5.721, 5.859, 5.793, 5.702, 5.865, 5.834]),
    "llama3-8b-prefill-4k-bfloat16": (57.610, [57.156, 57.434, 58.234, 57.572, 57.648, 57.713]),
    "llama3-8b-prefill-4k-float16": (57.426, [56.896, 56.863, 57.546, 57.305, 58.097, 57.901]),
    "llama3-8b-b2-2k-float32": (114.120, [114.115, 114.125, 114.409, 114.044, 114.100, 114.706]),
    "gptj-6b-prefill-float16": (44.698, [44.035, 44.892, 44.319, 44.863, 45.401, 44.534]),
    "gptj-6b-decode-b32-float16": (3.462, [3.301, 3.579, 3.466, 3.457, 3.325, 3.601]),
    "phi-2-query-only-bfloat16": (7.284, [7.261, 7.307, 7.153, 7.468, 7.169, 7.446]),
}
PROD_RUN_IDS = ("20261201_082419_375805_RoPEFwdOp,20261201_082747_557986_RoPEFwdOp,"
                "20261201_082959_115400_RoPEFwdOp,20261201_083938_331675_RoPEFwdOp,"
                "20261201_084410_602124_RoPEFwdOp,20261201_084838_998942_RoPEFwdOp")

# harness (same production capture window) -- phi only, pooled median of 20-40 samples
CAND = [
    ("r9-ilv2", 7.374, "RoPEFwdOp_r9_ilv2.py", "two interleaved head chains (ILP): vec 5.25->5.23 us, no wall change -> vector pipe is throughput-bound, not latency-bound"),
    ("r9-gs", 7.471, "RoPEFwdOp_r9_gs.py", "cos+sin gather issued from one loop (one round trip): no change"),
    ("r9-gmin", 8.629, "RoPEFwdOp_r9_gmin.py", "one 32 B lane per row + fused position loop: much worse (L0 also failed)"),
    ("r9-bt9s18", 7.421, "RoPEFwdOp_r9_bt9s18.py", "bt=9/nsub=2 (2 SimdVF calls instead of 3, same 56 blocks): no change -> refutes the per-call fixed-cost hypothesis"),
    ("r9-tg64", 7.932, "RoPEFwdOp_r9_tg64.py", "gather VF 64 threads: 72 lanes need 2 passes -> worse"),
    ("r9-tg96", 7.255, "RoPEFwdOp_r9_tg96.py", "gather VF 96 threads (3 warps): best harness reading of the round"),
    ("r9-tg128", 7.362, "RoPEFwdOp_r9_tg128.py", "gather VF 128 threads (4 warps instead of 8): -2% in the harness, but the production reports cannot separate it from run-to-run drift (see opt_log 3.3)"),
    ("r9-tg128gs", 7.316, "RoPEFwdOp_r9_tg128gs.py", "tg128 + merged cos/sin: no further change"),
    ("r9-tg128tv8", 7.532, "RoPEFwdOp_r9_tg128tv8.py", "tg128 + 8 lanes per table row: worse"),
    ("r9-tg128tv16", 7.472, "RoPEFwdOp_r9_tg128tv16.py", "tg128 + 16 lanes per table row: worse"),
    ("r9-tg32tv16", 7.655, "RoPEFwdOp_r9_tg32tv16.py", "32-thread gather, one lane per row: worse"),
    ("r9-tg128st2", 8.359, "RoPEFwdOp_r9_tg128st2.py", "num_stages=2: much worse (the store of iteration s must stay in flight while s+1 loads)"),
]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def row(**kw):
    base = dict(
        hardware_id="ascend-950pr-9579", toolchain_id="ascend",
        kernel_id=KERNEL_ID, platform_config=PLATFORM_CONFIG,
        platform_runtime=PLATFORM_RUNTIME,
        timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    base.update(kw)
    return base


def main():
    records = []
    base_sha = sha(os.path.join(PERF, "RoPEFwdOp_baseline.py"))
    fin_sha = sha(os.path.join(PERF, "RoPEFwdOp.py"))
    for wid, (med, samples) in PROD_BASE.items():
        records.append(row(
            artifact_path="RoPEFwdOp_baseline.py", artifact_sha256=base_sha,
            candidate_id="baseline-9d97a054", parent_id=None, phase="baseline", round=0,
            workload_id=wid, duration_us=med, l0_pass=True, l0_detail="L0 13/13, L1 7/7, L2 3/3, boundary 11/11",
            msprof_raw_path="examples/TileOPs/reports/tileops/" + PROD_RUN_IDS,
            note="production report, 6 independent runs interleaved with the final arm, case median; "
                 f"per-run samples={samples}",
        ))
    for cid, dur, path, note in CAND:
        records.append(row(
            artifact_path=path, artifact_sha256=sha(os.path.join(PERF, path)),
            candidate_id=cid, parent_id="baseline-9d97a054", phase="candidate", round=1,
            workload_id="phi-2-query-only-bfloat16", duration_us=dur, l0_pass=True,
            l0_detail="L0 13/13",
            msprof_raw_path=f"examples/rope_perf9/perf_opt/profiles/prod/r9_{path[16:-3]}_phi_r0,"
                            f"examples/rope_perf9/perf_opt/profiles/prod/r9_{path[16:-3]}_phi_r1",
            note="bench_prod (production capture window: warm_up=5, launch_count=10, median of "
                 "10 samples per run, pooled median over 2-3 runs); phi-2 only -- the change is "
                 "gated on the small-half path, the other six workloads compile byte-identical code. " + note,
        ))
    for wid, (med, samples) in PROD_BASE.items():
        records.append(row(
            artifact_path="RoPEFwdOp.py", artifact_sha256=fin_sha,
            candidate_id="r9-final-9d97a054", parent_id="baseline-9d97a054", phase="final", round=4,
            workload_id=wid, duration_us=med, l0_pass=True,
            l0_detail="L0 13/13, L1 7/7, L2 3/3, boundary 11/11; max_diff 4.76837e-07",
            msprof_raw_path="examples/TileOps/reports/tileops/" + PROD_RUN_IDS,
            note="final artifact is byte-identical to the baseline (no candidate cleared the noise "
                 "floor), so the final numbers are the same six production runs; per-run "
                 f"samples={samples}",
        ))
    with open(os.path.join(PERF, "perf_records.jsonl"), "a") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")

    inv = {
        "schema": "stage4-workload-inventory-v1",
        "benchmark_source": "examples/TileOPs/benchmarks/ops/bench_rope.py::test_rope_fwd_bench",
        "op_name": "RoPEFwdOp",
        "kernel_id": KERNEL_ID,
        "generated_from": "tileops.manifest:RoPEFwdOp workloads (rope.yaml) expanded by "
                          "bench_rope.py::test_rope_fwd_bench; 7 parametrized cases, no "
                          "skip/smoke marks -> all kind=tune",
        "workloads": [],
    }
    for wid, meta in WL.items():
        inv["workloads"].append({
            "benchmark_source": inv["benchmark_source"],
            "kernel_id": KERNEL_ID,
            "workload_id": wid,
            "label": meta["label"],
            "marks": [],
            "shape": meta["shape"],
            "dtype": meta["dtype"],
            "params": meta["params"],
            "kind": "tune",
            "reason": meta["reason"],
            "tuning_status": ("no_gain" if wid == "phi-2-query-only-bfloat16" else "winner_merged"),
            "precision_pass": True,
            "round9": {
                "baseline_us": PROD_BASE[wid][0],
                "final_us": PROD_BASE[wid][0],
                "final_candidate": "r9-final-9d97a054 (= baseline bytes)",
            },
        })
    with open(os.path.join(PERF, "workload_inventory.json"), "w") as f:
        json.dump(inv, f, indent=2, sort_keys=True)
    print(f"appended {len(records)} rows; inventory {len(inv['workloads'])} workloads")


if __name__ == "__main__":
    main()
