"""Build ``workload_inventory.json`` from the measured captures.

    python perf_opt/make_inventory.py

Every number comes from ``profiles/round0/baseline`` (baseline) and
``profiles/round3/final`` (the delivered candidate, byte-identical here), so the
inventory cannot drift from the collector output.  The engine-level conclusion of
this task is "no admissible change" (see ``opt_log.md`` §0-§3), hence
``tuning_status = no_gain`` on every tune workload with the blocked reason.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = ("examples/TileOPs/benchmarks/ops/bench_mla_dense_bwd.py::"
         "test_mla_dense_bwd_bench")
KERNEL_ID = ("tileops/kernels/attention/mla_dense_bwd/"
             "mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel")
SHAPES = {
    "mla-dense-bwd-smoke": dict(B=1, S_q=512, S_kv=512, H=8, D_qk=192, D_v=128),
    "ds-v3-4k": dict(B=1, S_q=4096, S_kv=4096, H=128, D_qk=192, D_v=128),
    "ds-v3-b2-8k": dict(B=2, S_q=8192, S_kv=8192, H=128, D_qk=192, D_v=128),
    "kimi-k2-8k": dict(B=1, S_q=8192, S_kv=8192, H=64, D_qk=192, D_v=128),
    "ds-v2-lite-3k": dict(B=4, S_q=3072, S_kv=3072, H=16, D_qk=192, D_v=128),
}
TUNE = [
    ("ds-v3-b2-8k", "bfloat16", "large", 964.0),
    ("kimi-k2-8k", "bfloat16", "large", 214.0),
    ("ds-v3-4k", "bfloat16", "medium", 218.0),
    ("ds-v3-4k", "float16", "medium", 218.0),
    ("ds-v2-lite-3k", "bfloat16", "small", 65.0),
]
SMOKE_NOTE = {
    "bfloat16": "L0-1 + L1-1 pass; the delivered file is byte-identical to the "
                "production perf_opt kernel (sha256 cc5e7db1...), so its dk/dv/dq "
                "are the production values by construction (verify_parity against "
                "the production copy reports max_abs_diff 0.0 on all three)",
    "float16": "L0-2 + L1-2 pass; see the bfloat16 note (same file, same path)",
}
BLOCKED = (
    "no admissible change in the aux launch region: dropping ZerosLike requires the "
    "kernel to own dq_acc initialisation, which (a) violates the frozen P5 store-atomic "
    "contract (L0-14-prefilled fails 12288/12288) for every plain-store variant and "
    "(b) is unsound across CTAs - each (row block, head) of dq is written by 1..86 "
    "concurrent CTAs (8k mean 43.3) and the 'first write' CTA stores 4.6-85.6 us after "
    "competing atomics, so candidate c1 lost 77.26% of dq cells on ds-v3-4k. Merging "
    "_delta is blocked by data flow (delta is a whole-key-axis reduction; _bwd_main CTAs "
    "see 96 keys and no `o`; inline recompute costs 22.7 GB vs the 1.07 GB the launch "
    "already reads). _dq_land is at 1.506 TB/s (floor 1.512) and out of scope."
)


def capture(tag, case):
    path = HERE / "profiles" / tag / f"{case}.json"
    if not path.is_file():
        raise SystemExit(f"missing capture {path}")
    return json.loads(path.read_text())


def entry(label, dtype, kind, reason, **extra):
    item = {
        "benchmark_source": BENCH,
        "kernel_id": KERNEL_ID,
        "workload_id": f"{label}-{dtype}",
        "label": label,
        "marks": ["smoke"] if kind == "smoke" else ["full"],
        "shape": SHAPES[label],
        "dtype": dtype,
        "params": {"is_causal": True, "sm_scale": None},
        "kind": kind,
        "reason": reason,
    }
    item.update(extra)
    return item


def main():
    items = []
    for dtype in ("bfloat16", "float16"):
        items.append(entry(
            "mla-dense-bwd-smoke", dtype, "smoke",
            "benchmark parameterisation index 0 carries pytest.mark.smoke: precision "
            "regression only, no performance record",
            region="smoke", tuning_status="excluded", precision_pass=True,
            precision_note=SMOKE_NOTE[dtype]))
    for label, dtype, region, expect_us in TUNE:
        case = f"{label}-{dtype}"
        base = capture("round0/baseline", case)
        final = capture("round3/final", case)
        b_us = base["median_us"]
        f_us = final["median_us"]
        items.append(entry(
            label, dtype, "tune",
            BLOCKED,
            region=region, tuning_status="no_gain",
            final_candidate_id="prod-baseline-unchanged",
            baseline_us=b_us, final_us=f_us,
            delta_pct=round((f_us - b_us) / b_us * 100.0, 3),
            expected_saving_us=expect_us,
            target_us=round(b_us - expect_us, 1),
            target_met=False,
            zl_launches_before=int(base["per_call_launches"]),
            zl_launches_after=int(final["per_call_launches"]),
            precision_note=("delivered file sha256 == production perf_opt/_bwd_kernel.py "
                            "sha256 (cc5e7db1...): dk/dv/dq are the production values; "
                            "L0 33/33 and L1 8/8 on the delivered file")))
    payload = {
        "op": "MLADenseBwdOp",
        "project": "mla_dense_bwd",
        "benchmark_source": BENCH,
        "manifest": "examples/TileOPs/tileops/manifest/attention.yaml (MLADenseBwdOp.workloads)",
        "kernel_id": KERNEL_ID,
        "target_kernel": "_bwd_main_kernel",
        "measurement": ("msopprof Task Duration(us), one operator call per capture window "
                        "(T_op = sum of the call's launches: Range x2 + ZerosLike + "
                        "_delta_main + _bwd_main + _dq_land_main); 3 independent processes, "
                        "median"),
        "region_note": (
            "Stage 4 task mla_dense_bwd_aux_perf1 (aux launch region: ZerosLike / _delta / "
            "_dq_land only; tile, GEMM, dk/dv and _dq_land untouched). All five tune "
            "workloads were measured on the baseline and on the delivered candidate; the "
            "delivered candidate is byte-identical to the production perf_opt kernel "
            "because no admissible change exists (opt_log.md §0-§3)."),
        "workloads": items,
    }
    out = HERE / "workload_inventory.json"
    out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"wrote {out} with {len(items)} workloads "
          f"({sum(1 for i in items if i['kind'] == 'tune')} tune / "
          f"{sum(1 for i in items if i['kind'] == 'smoke')} smoke)")


if __name__ == "__main__":
    main()
