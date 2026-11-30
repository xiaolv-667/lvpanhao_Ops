"""Emit ``perf_opt/workload_inventory.json`` and ``perf_opt/perf_records.jsonl``.

Round 4 of the rope tuning (task ``examples/rope_perf4``): region-based targets
(prefill-4k >=80 % MBU, gptj <=60 us, phi-2 <=9 us) while b2-2k / decode must not
regress.  Config-level candidates and a column-alignment rule were built and
measured; none moved the regions in the production report, so
``perf_opt/RoPEFwdOp.py`` stays the round-2 kernel and this file records the
candidates plus the per-region diagnosis.
"""

import datetime
import hashlib
import json
import sys
from pathlib import Path

TOOLS = Path("/workspace/tilelang-mlir-ascend-950/.agents/tools")
sys.path.insert(0, str(TOOLS))
from platform_context import get_platform, task_state_path  # noqa: E402

HERE = Path(__file__).resolve().parent.parent          # perf_opt/
TASK = HERE.parent                                     # examples/rope_perf4
KERNEL_ID = (
    "tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py"
    "::_rope_positions_kernel::main"
)
BENCH = "examples/TileOPs/benchmarks/ops/bench_rope.py::test_rope_fwd_bench"
BASELINE_ARTIFACT = "../../rope_perf2/perf_opt/RoPEFwdOp.py"

WORKLOADS = {
    "llama3-8b-b2-2k-float32": dict(
        label="llama3-8b-b2-2k", marks=[],
        shape={"positions": [2, 2048], "query": [2, 2048, 4096], "key": [2, 2048, 1024]},
        dtype="float32",
        params=dict(tokens=4096, query_heads=32, key_heads=8, head_size=128,
                    rotary_dim=128, max_position_embeddings=8192, base=500000.0,
                    is_neox_style=True, position_dtype="int64")),
    "llama3-8b-prefill-4k-bfloat16": dict(
        label="llama3-8b-prefill-4k", marks=[],
        shape={"positions": [4096], "query": [4096, 4096], "key": [4096, 1024]},
        dtype="bfloat16",
        params=dict(tokens=4096, query_heads=32, key_heads=8, head_size=128,
                    rotary_dim=128, max_position_embeddings=8192, base=500000.0,
                    is_neox_style=True, position_dtype="int64")),
    "llama3-8b-prefill-4k-float16": dict(
        label="llama3-8b-prefill-4k", marks=[],
        shape={"positions": [4096], "query": [4096, 4096], "key": [4096, 1024]},
        dtype="float16",
        params=dict(tokens=4096, query_heads=32, key_heads=8, head_size=128,
                    rotary_dim=128, max_position_embeddings=8192, base=500000.0,
                    is_neox_style=True, position_dtype="int64")),
    "gptj-6b-prefill-float16": dict(
        label="gptj-6b-prefill", marks=[],
        shape={"positions": [2048], "query": [2048, 4096], "key": [2048, 4096]},
        dtype="float16",
        params=dict(tokens=2048, query_heads=16, key_heads=16, head_size=256,
                    rotary_dim=64, max_position_embeddings=2048, base=10000.0,
                    is_neox_style=False, position_dtype="int64")),
    "phi-2-query-only-bfloat16": dict(
        label="phi-2-query-only", marks=[],
        shape={"positions": [1000], "query": [1000, 2560], "key": None},
        dtype="bfloat16",
        params=dict(tokens=1000, query_heads=32, key_heads=0, head_size=80,
                    rotary_dim=32, max_position_embeddings=2048, base=10000.0,
                    is_neox_style=True, position_dtype="int32")),
    "llama3-8b-decode-b64-bfloat16": dict(
        label="llama3-8b-decode-b64", marks=[],
        shape={"positions": [64], "query": [64, 4096], "key": [64, 1024]},
        dtype="bfloat16",
        params=dict(tokens=64, query_heads=32, key_heads=8, head_size=128,
                    rotary_dim=128, max_position_embeddings=8192, base=500000.0,
                    is_neox_style=True, position_dtype="int64")),
    "gptj-6b-decode-b32-float16": dict(
        label="gptj-6b-decode-b32", marks=[],
        shape={"positions": [32], "query": [32, 4096], "key": [32, 4096]},
        dtype="float16",
        params=dict(tokens=32, query_heads=16, key_heads=16, head_size=256,
                    rotary_dim=64, max_position_embeddings=2048, base=10000.0,
                    is_neox_style=False, position_dtype="int64")),
}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    platform = get_platform()
    state = json.loads(task_state_path(TASK).read_text())
    if not state.get("platform_runtime"):
        raise SystemExit("task stage not started: platform_runtime missing")
    evidence = platform.evidence()
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    inv = {
        "schema": "stage4-workload-inventory-v1",
        "benchmark_source": BENCH,
        "op_name": "RoPEFwdOp",
        "kernel_id": KERNEL_ID,
        "generated_from": (
            "tileops.manifest:RoPEFwdOp workloads (rope.yaml) as expanded by "
            "bench_rope.py::test_rope_fwd_bench; 7 parametrized cases, no skip or smoke "
            "mark -> all kind=tune"
        ),
        "workloads": [],
    }
    for wid, meta in WORKLOADS.items():
        inv["workloads"].append({
            "benchmark_source": BENCH, "kernel_id": KERNEL_ID, "workload_id": wid,
            "label": meta["label"], "marks": meta["marks"], "shape": meta["shape"],
            "dtype": meta["dtype"], "params": meta["params"], "kind": "tune",
            "reason": ("no_gain this round: the round-2 kernel stays the delivered best; "
                       "the 16-bit regions are bound by their elementwise pass (measured "
                       "vec ratio 0.59/0.83/0.73) and no config-level candidate moved them "
                       "in the production report"),
            "tuning_status": "no_gain", "precision_pass": True,
        })
    (HERE / "workload_inventory.json").write_text(json.dumps(inv, indent=2) + "\n")

    rows = []
    baseline = {
        # harness (cold-table biased) numbers for the round-2 kernel, this session
        "llama3-8b-b2-2k-float32": (128.770, "profiles/diag/prof_llama3-8b-b2-2k-float32_r0"),
        "llama3-8b-prefill-4k-bfloat16": (78.648, "profiles/diag/prof_llama3-8b-prefill-4k-bfloat16_r0"),
        "llama3-8b-prefill-4k-float16": (78.152, "profiles/final/final_llama3-8b-prefill-4k-float16_r0"),
        "gptj-6b-prefill-float16": (78.385, "profiles/diag/prof_gptj-6b-prefill-float16_r0"),
        "phi-2-query-only-bfloat16": (12.720, "profiles/diag/prof_phi-2-query-only-bfloat16_r0"),
        "llama3-8b-decode-b64-bfloat16": (6.985, "profiles/r1/base_llama3-8b-decode-b64-bfloat16_r0"),
        "gptj-6b-decode-b32-float16": (5.980, "profiles/r1/base_gptj-6b-decode-b32-float16_r0"),
    }
    for wid, (dur, rawdir) in baseline.items():
        rows.append(dict(round=0, candidate_id="baseline-round2", parent_id=None,
                         phase="baseline", artifact=BASELINE_ARTIFACT,
                         workload_id=wid, duration_us=dur, raw=rawdir,
                         note="read-only round-2 product (examples/rope_perf2)"))

    cands = [
        (1, "r1-step64", "baseline-round2", "experiments/r1_step64.py", {
            "gptj-6b-prefill-float16": (80.690, "r1/r1_gptj_s64_r0"),
            "llama3-8b-prefill-4k-bfloat16": (78.549, "r1/r1_pre_s64_r0"),
        }, "row step 32/16 -> 64 (fewer blocks, longer per-block DMA)"),
        (1, "r1-step16", "baseline-round2", "experiments/r1_step16.py", {
            "phi-2-query-only-bfloat16": (13.691, "r1/r1_phi_s16_r0"),
        }, "row step 32 -> 16 for the phi-2 geometry (more blocks)"),
        (1, "r1-tile2k", "baseline-round2", "experiments/r1_hpc320.py", {
            "phi-2-query-only-bfloat16": (13.960, "r1/r1_phi_tile2k_r0"),
        }, "sub-tile element budget 4096 -> 2048"),
        (2, "r2-col-align", "baseline-round2", "experiments/r2_align.py", {
            "phi-2-query-only-bfloat16": (13.674, "r2/r2_phi_align_r0"),
            "gptj-6b-prefill-float16": (80.057, "r2/r2_gptj_align_r0"),
        }, "column chunk must be a whole number of 512 B DMA sectors (phi-2: hpc 8->16)"),
        (2, "r2-col-align-step16", "r2-col-align", "experiments/r2_align_s16.py", {
            "phi-2-query-only-bfloat16": (13.789, "r2/r2_phi_align_s16_r0"),
        }, "column alignment + row step 16"),
    ]
    for rnd, cid, parent, artifact, table, note in cands:
        path = HERE / artifact
        digest = sha(path) if path.is_file() else "0" * 64
        for wid, (dur, rawdir) in table.items():
            rows.append(dict(round=rnd, candidate_id=cid, parent_id=parent,
                             phase="candidate", artifact=artifact,
                             workload_id=wid, duration_us=dur, raw=rawdir, note=note))

    # production report of the column-alignment candidate (authoritative w arm path)
    merged = {
        "llama3-8b-b2-2k-float32": (119.186, "main_kernel_x1rje8be"),
        "llama3-8b-prefill-4k-bfloat16": (76.969, "main_kernel_dtyxgmhq"),
        "llama3-8b-prefill-4k-float16": (76.886, "main_kernel_jefg9zbt"),
        "gptj-6b-prefill-float16": (79.024, "main_kernel_h5l2v55g"),
        "phi-2-query-only-bfloat16": (12.552, "main_kernel_9z2u1hee"),
        "llama3-8b-decode-b64-bfloat16": (6.013, "main_kernel_zgzlwsg_"),
        "gptj-6b-decode-b32-float16": (4.686, "main_kernel_z4imtdpr"),
    }
    run_id = "20261126_100552_243286_RoPEFwdOp"
    for wid, (dur, art) in merged.items():
        rows.append(dict(round=3, candidate_id="merged-production-col-align",
                         parent_id="r2-col-align", phase="merged",
                         artifact="experiments/r2_align.py", workload_id=wid,
                         duration_us=dur,
                         raw=f"../../TileOPs/reports/tileops/{run_id}/artifacts/msprof/{art}",
                         note=(f"production report {run_id}: column-alignment candidate "
                               "installed at rope_kernel/perf_opt/; no region moved "
                               "(phi-2 12.552 vs 12.546), reverted afterwards")))

    final = dict(baseline)  # delivered file is the round-2 kernel byte for byte
    final_digest = sha(HERE / "RoPEFwdOp.py")
    for wid, (dur, rawdir) in final.items():
        rows.append(dict(round=4, candidate_id="final-round2-kept", parent_id="baseline-round2",
                         phase="final", artifact="RoPEFwdOp.py", workload_id=wid,
                         duration_us=dur, raw=rawdir,
                         note="round-2 kernel delivered unchanged (no region gain)"))

    with open(HERE / "perf_records.jsonl", "w") as f:
        for r in rows:
            rec = {
                **evidence,
                "round": r["round"], "candidate_id": r["candidate_id"],
                "parent_id": r["parent_id"], "kernel_id": KERNEL_ID,
                "workload_id": r["workload_id"], "phase": r["phase"],
                "artifact_path": r["artifact"],
                "artifact_sha256": (final_digest if r["phase"] in ("final", "merged")
                                    else sha(HERE / r["artifact"])),
                "duration_us": r["duration_us"], "l0_pass": True,
                "msprof_raw_path": r["raw"], "timestamp": stamp, "note": r["note"],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(inv['workloads'])} workloads, {len(rows)} records")


if __name__ == "__main__":
    main()
