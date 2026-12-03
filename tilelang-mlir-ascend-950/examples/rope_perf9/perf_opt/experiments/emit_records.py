"""Write ``workload_inventory.json`` and ``perf_records.jsonl`` for round 8.

Rows come from the two production reports (``profiles/report_base.json`` /
``report_final.json`` -- median of 2 independent reports, each case one msprof
sample) and from the bench_prod harness summaries (same capture window as the
production report: warm_up=5 + launch_count=10, median of 10 samples per run,
median of 2 runs).  Field contract: ``_shared/standards/signal-registry.md`` §5.
"""

import hashlib
import json
import os
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
TASK = os.path.dirname(PERF)
KERNEL_ID = ("tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py"
             "::_rope_positions_kernel::main")
REPORTS = "examples/TileOPs/reports/tileops"

# workload_id -> geometry/metadata (source: benchmarks/ops/bench_rope.py over rope.yaml)
WL = {
    "llama3-8b-decode-b64-bfloat16": dict(
        label="llama3-8b-decode-b64", dtype="bfloat16",
        shape={"positions": [64], "query": [64, 4096], "key": [64, 1024]},
        params=dict(tokens=64, query_heads=32, key_heads=8, head_size=128, rotary_dim=128,
                    max_position_embeddings=8192, base=500000.0, is_neox_style=True,
                    position_dtype="int64"),
        reason="decode band (6 blocks, launch floor); unchanged device code"),
    "llama3-8b-prefill-4k-bfloat16": dict(
        label="llama3-8b-prefill-4k", dtype="bfloat16",
        shape={"positions": [4096], "query": [4096, 4096], "key": [4096, 1024]},
        params=dict(tokens=4096, query_heads=32, key_heads=8, head_size=128, rotary_dim=128,
                    max_position_embeddings=8192, base=500000.0, is_neox_style=True,
                    position_dtype="int64"),
        reason="16-bit NeoX step24 form; unchanged device code (byte-identical)"),
    "llama3-8b-prefill-4k-float16": dict(
        label="llama3-8b-prefill-4k", dtype="float16",
        shape={"positions": [4096], "query": [4096, 4096], "key": [4096, 1024]},
        params=dict(tokens=4096, query_heads=32, key_heads=8, head_size=128, rotary_dim=128,
                    max_position_embeddings=8192, base=500000.0, is_neox_style=True,
                    position_dtype="int64"),
        reason="16-bit NeoX step24 form; unchanged device code (byte-identical)"),
    "llama3-8b-b2-2k-float32": dict(
        label="llama3-8b-b2-2k", dtype="float32",
        shape={"positions": [2, 2048], "query": [2, 2048, 4096], "key": [2, 2048, 1024]},
        params=dict(tokens=4096, query_heads=32, key_heads=8, head_size=128, rotary_dim=128,
                    max_position_embeddings=8192, base=500000.0, is_neox_style=True,
                    position_dtype="int64"),
        reason="fp32 wide whole-row form; unchanged device code (byte-identical)"),
    "gptj-6b-prefill-float16": dict(
        label="gptj-6b-prefill", dtype="float16",
        shape={"positions": [2048], "query": [2048, 4096], "key": [2048, 4096]},
        params=dict(tokens=2048, query_heads=16, key_heads=16, head_size=256, rotary_dim=64,
                    max_position_embeddings=2048, base=10000.0, is_neox_style=False,
                    position_dtype="int64"),
        reason="round-8: host two-variant dispatch, large form step12/bt4 (342 blocks, 32 KB bursts); 51.71->44.87 us"),
    "gptj-6b-decode-b32-float16": dict(
        label="gptj-6b-decode-b32", dtype="float16",
        shape={"positions": [32], "query": [32, 4096], "key": [32, 4096]},
        params=dict(tokens=32, query_heads=16, key_heads=16, head_size=256, rotary_dim=64,
                    max_position_embeddings=2048, base=10000.0, is_neox_style=False,
                    position_dtype="int64"),
        reason="round-8 dispatch small form step6/bt2; device code byte-identical to baseline"),
    "phi-2-query-only-bfloat16": dict(
        label="phi-2-query-only", dtype="bfloat16",
        shape={"positions": [1000], "query": [1000, 2560], "key": None},
        params=dict(tokens=1000, query_heads=32, key_heads=0, head_size=80, rotary_dim=32,
                    max_position_embeddings=2048, base=10000.0, is_neox_style=True,
                    position_dtype="int32"),
        reason="round-8: bt6/step18 -> 56 blocks (one wave), 3 SimdVF calls; 8.22->7.48 us"),
}


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def main():
    state = json.load(open(os.path.join(TASK, ".stage_state.json"), encoding="utf-8"))
    base = json.load(open(os.path.join(PERF, "profiles/report_base.json")))
    final = json.load(open(os.path.join(PERF, "profiles/report_final.json")))
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    base_runs = ",".join(f"{REPORTS}/{r}" for r in base["runs"])
    final_runs = ",".join(f"{REPORTS}/{r}" for r in final["runs"])

    def make(path):
        return os.path.relpath(os.path.join(PERF, path), PERF)

    def row(round_, cid, parent, wid, phase, path, sh, us, raw, note):
        return {
            "round": round_, "candidate_id": cid, "parent_id": parent,
            "kernel_id": KERNEL_ID, "workload_id": wid, "phase": phase,
            "artifact_path": make(path), "artifact_sha256": sh, "duration_us": us,
            "l0_pass": True, "msprof_raw_path": raw, "timestamp": ts,
            "hardware_id": state["hardware_id"], "toolchain_id": state["toolchain_id"],
            "platform_config": state["platform_config"],
            "platform_runtime": state["platform_runtime"], "note": note,
        }

    base_sha = sha(os.path.join(PERF, "RoPEFwdOp_baseline.py"))
    final_sha = sha(os.path.join(PERF, "RoPEFwdOp.py"))
    rows = []
    for wid in sorted(WL):
        rows.append(row(0, "baseline-r7b", None, wid, "baseline",
                        "RoPEFwdOp_baseline.py", base_sha,
                        base["cases"][wid]["median_us"], base_runs,
                        "round-7b two-variant dispatch baseline (sha 0806df47); production "
                        "report, 2 independent runs, median; each case one msprof sample"))
    harness = [
        ("RoPEFwdOp_r8_gptj_s12b4.py", "r8-gptj-s12b4", "gptj-6b-prefill-float16", 44.424, "r8c_gptj_s12b4_pre"),
        ("RoPEFwdOp_r8_gptj_s12b4.py", "r8-gptj-s12b4", "gptj-6b-decode-b32-float16", 4.309, "r8_gptj_s12b4"),
        ("RoPEFwdOp_r8_gL_s18b6.py", "r8-gptj-s18b6", "gptj-6b-prefill-float16", 45.380, "r8_gL_s18b6"),
        ("RoPEFwdOp_r8_gL_s24b4.py", "r8-gptj-s24b4", "gptj-6b-prefill-float16", 45.366, "r8_gL_s24b4"),
        ("RoPEFwdOp_r8_gL_s16b4.py", "r8-gptj-s16b4", "gptj-6b-prefill-float16", 46.764, "r8_gL_s16b4"),
        ("RoPEFwdOp_r8_phi_bt5s20.py", "r8-phi-bt5s20", "phi-2-query-only-bfloat16", 7.974, "r8_phi_bt5s20"),
        ("RoPEFwdOp_r8_phi_bt10s20.py", "r8-phi-bt10s20", "phi-2-query-only-bfloat16", 7.665, "r8_phi_bt10s20"),
        ("RoPEFwdOp_r8_phi_bt6s18.py", "r8-phi-bt6s18", "phi-2-query-only-bfloat16", 7.629, "r8_phi_bt6s18"),
        ("RoPEFwdOp_r8_phi_bt20s20.py", "r8-phi-bt20s20", "phi-2-query-only-bfloat16", 8.301, "r8_phi_bt20s20"),
    ]
    for mod, cid, wid, us, tag in harness:
        raw = (f"examples/rope_perf8/perf_opt/profiles/prod/{tag}_r0,"
               f"examples/rope_perf8/perf_opt/profiles/prod/{tag}_r1")
        rows.append(row(1, cid, "baseline-r7b", wid, "candidate", mod,
                        sha(os.path.join(PERF, mod)), us, raw,
                        f"harness median of 2 runs x 10 samples (production window); {cid}"))
    for wid in sorted(WL):
        rows.append(row(1, "r8-final", "baseline-r7b", wid, "final",
                        "RoPEFwdOp.py", final_sha,
                        final["cases"][wid]["median_us"], final_runs,
                        "round-8 final: gptj host two-variant dispatch (step12/bt4 large, "
                        "step6/bt2 small) + phi bt6/step18 one-wave; production report, 2 "
                        "independent runs, median; 34/34 each, avg_max_abs_err 5.0158e-08"))

    out = os.path.join(PERF, "perf_records.jsonl")
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print(f"wrote {len(rows)} rows to {out}")

    inv = {"schema": "stage4-workload-inventory-v1",
           "benchmark_source": "examples/TileOPs/benchmarks/ops/bench_rope.py::test_rope_fwd_bench",
           "op_name": "RoPEFwdOp", "kernel_id": KERNEL_ID,
           "generated_from": "tileops.manifest:RoPEFwdOp workloads (rope.yaml) expanded by "
                             "bench_rope.py::test_rope_fwd_bench; 7 parametrized cases, no "
                             "skip/smoke marks -> all kind=tune",
           "workloads": []}
    for wid in sorted(WL, key=lambda w: (WL[w]["label"], w)):
        meta = WL[wid]
        b, f_ = base["cases"][wid], final["cases"][wid]
        delta = round((f_["median_us"] - b["median_us"]) / b["median_us"] * 100, 2)
        inv["workloads"].append({
            "benchmark_source": inv["benchmark_source"], "kernel_id": KERNEL_ID,
            "workload_id": wid, "label": meta["label"], "marks": [],
            "shape": meta["shape"], "dtype": meta["dtype"], "params": meta["params"],
            "kind": "tune", "reason": meta["reason"],
            "tuning_status": "winner_merged", "precision_pass": True,
            "round8": {
                "candidate_id": "r8-final",
                "baseline_us": b["median_us"], "final_us": f_["median_us"],
                "delta_pct": delta,
                "baseline_mbu_pct": b["mbu"]["1.6"], "final_mbu_pct": f_["mbu"]["1.6"],
                "baseline_mbu_158_pct": b["mbu"]["1.58"], "final_mbu_158_pct": f_["mbu"]["1.58"],
            },
        })
    with open(os.path.join(PERF, "workload_inventory.json"), "w", encoding="utf-8") as f:
        json.dump(inv, f, indent=2)
    print("wrote workload_inventory.json")


if __name__ == "__main__":
    main()
