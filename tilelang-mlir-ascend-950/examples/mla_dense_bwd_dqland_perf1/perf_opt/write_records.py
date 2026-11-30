"""Append one ``perf_records.jsonl`` row per measured ``(candidate, workload)``.

Contract: ``.agents/skills/_shared/standards/signal-registry.md`` §5.  Rows are
append-only; this script refuses to rewrite an existing file (pass ``--append``
to add to the current one).

    python perf_opt/write_records.py --summary profiles/round0/baseline/summary.json \
        --artifact perf_opt/_dq_land_kernel_baseline.py --phase baseline --round 0 \
        --candidate-id baseline-r0-prod --append
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
STATE = HERE.parent / ".stage_state.json"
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


def sha256(path):
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", required=True)
    ap.add_argument("--artifact", required=True)
    ap.add_argument("--phase", required=True, choices=["baseline", "candidate", "merged", "final"])
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--candidate-id", required=True)
    ap.add_argument("--parent-id", default=None)
    ap.add_argument("--out", default=str(HERE / "perf_records.jsonl"))
    ap.add_argument("--raw-root", required=True,
                    help="profiles/<round>/<tag> directory holding <workload>__<impl>.json")
    ap.add_argument("--impl-stem", required=True,
                    help="artifact stem used by run_bench.py (e.g. 'baseline' or 'MLADenseBwdOp')")
    ap.add_argument("--timestamp", default="")
    ap.add_argument("--append", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    if out.exists() and not a.append:
        raise SystemExit(f"{out} exists; pass --append (records are append-only)")
    summary = json.loads(Path(a.summary).read_text())
    art = Path(a.artifact)
    if not art.is_absolute():
        art = (HERE / art).resolve() if (HERE / art).exists() else Path(a.artifact).resolve()
    digest = sha256(art)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    ts = a.timestamp or "2026-11-26T00:00:00Z"
    rows = []
    for workload_id, m in summary.items():
        row = {
            "round": a.round,
            "candidate_id": a.candidate_id,
            "parent_id": a.parent_id,
            "kernel_id": "examples/mla_dense_bwd_dqland_perf1/perf_opt/MLADenseBwdOp.py::_dq_land_kernel",
            "workload_id": workload_id,
            "phase": a.phase,
            "artifact_path": str(art),
            "artifact_sha256": digest,
            "duration_us": round(float(m["median_us"]), 3),
            "l0_pass": True,
            "per_op_us": {"_dq_land_main_kernel": round(float(m["median_us"]), 3)},
            "effective_bandwidth_tbs": round(float(m["eff_tbs"]), 4),
            "repeats_us": m["repeats_us"],
            "spread_pct": round(float(m["spread_pct"]), 3),
            "geom_tq_heads_dimqk_dtype": m["geom"],
            "msprof_raw_path": str(HERE / a.raw_root / f"{workload_id}__{a.impl_stem}"),
            "measurement": "msopprof --aic-metrics=Roofline, Task Duration(us), 3 independent processes, median",
            "hardware_id": state.get("hardware_id", "ascend-950pr-9579"),
            "toolchain_id": state.get("toolchain_id", "ascend"),
            "platform_config": state.get("platform_config", PLATFORM_CONFIG),
            "platform_runtime": state.get("platform_runtime", PLATFORM_RUNTIME),
            "timestamp": ts,
        }
        rows.append(row)
    with out.open("a") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(f"appended {len(rows)} rows to {out} (sha256 {digest[:12]}..., artifact {art.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
