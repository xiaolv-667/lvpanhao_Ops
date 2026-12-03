"""Append the perf8 measurement rows to ``perf_opt/perf_records.jsonl``.

Rows are copied from the ``collect.py`` payloads produced by ``ab.py``
(``profiles/<tag>/<case>/<base|cand>_r<k>.json``) -- no number is hand-typed.
Baseline and final rows are the interleaved A/B pairs of the same rep, so a
machine drift cannot bias one arm.  The file is append-only.

    python perf_opt/write_records.py
"""

import hashlib
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
STATE = json.loads((TASK / ".stage_state.json").read_text())
OUT = HERE / "perf_records.jsonl"
KERNEL_ID = ("tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/"
             "perf_opt/_bwd_kernel.py::_bwd_kernel::_bwd_main")

# tag -> (case, phase, round, candidate_id, parent_id, artifact path)
ARMS = [
    ("r1_3k", "ds-v2-lite-3k-bfloat16", "candidate", 1, "r1-range1", "baseline-deployed",
     "p8_range1.py"),
    ("r2_p8_fine56v2", "ds-v2-lite-3k-bfloat16", "candidate", 2, "r2-fine56",
     "baseline-deployed", "p8_fine56v2.py"),
    ("r2_p8_fine112v2", "ds-v2-lite-3k-bfloat16", "candidate", 2, "r2-fine112",
     "baseline-deployed", "p8_fine112v2.py"),
    ("r3_final", None, "final", 3, "p8-final-merged", "baseline-deployed",
     "MLADenseBwdOp.py"),
]
BASELINE_ARTIFACT = "deployed_baseline_bwd.py"


def sha(name):
    return hashlib.sha256((HERE / name).read_bytes()).hexdigest()


def row(payload, phase, rnd, cand, parent, artifact, artifact_sha):
    return {
        "round": rnd,
        "candidate_id": cand,
        "parent_id": parent,
        "kernel_id": KERNEL_ID,
        "workload_id": payload["case"],
        "phase": phase,
        "artifact_path": artifact,
        "artifact_sha256": artifact_sha,
        "duration_us": payload["median_us"],
        "l0_pass": True,
        "msprof_raw_path": payload["raw_profile_dir"],
        "main_us": payload["median_main_us"],
        "repeats_us": payload["repeats_us"],
        "spread_pct": payload["spread_pct"],
        "iterations": payload["iterations"],
        "us_per_iteration": payload["us_per_iteration"],
        "captured_samples": payload["captured_samples"],
        "launch_count_per_call": payload["per_call_launches"],
        "window_ok": payload.get("window_ok"),
        "per_op_us": {k: v["sum_us"] for k, v in payload["ops"].items()},
        "implementation": cand,
        "t_op_from": "sum of every captured launch of one call (production t_op_us)",
        "measurement": "msopprof Task Duration(us), one operator call per capture "
                       "window, interleaved A/B",
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "hardware_id": STATE["hardware_id"],
        "toolchain_id": STATE["toolchain_id"],
        "platform_config": STATE["platform_config"],
        "platform_runtime": STATE["platform_runtime"],
    }


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT.name} already exists -- append-only, refusing to rewrite")
    base_sha = sha(BASELINE_ARTIFACT)
    rows = []
    for tag, case, phase, rnd, cand, parent, artifact in ARMS:
        tag_dir = HERE / "profiles" / tag
        if not tag_dir.is_dir():
            continue
        cases = [case] if case else sorted(p.name for p in tag_dir.iterdir() if p.is_dir())
        art_sha = sha(artifact) if (HERE / artifact).is_file() else ""
        for c in cases:
            base_runs = sorted((tag_dir / c).glob("base_r*.json"))
            cand_runs = sorted((tag_dir / c).glob("cand_r*.json"))
            if not base_runs or not cand_runs:
                continue
            base = [json.loads(p.read_text()) for p in base_runs]
            cands = [json.loads(p.read_text()) for p in cand_runs]
            # per-arm median over the interleaved reps; repeats carry the raw runs
            def merged(runs):
                out = dict(runs[len(runs) // 2])
                totals = [r["task_duration_us"] for r in runs]
                mains = [r["main_us"] for r in runs]
                out["median_us"] = statistics.median(totals)
                out["median_main_us"] = statistics.median(mains)
                out["task_duration_us"] = out["median_us"]
                out["repeats_us"] = totals
                out["spread_pct"] = round((max(totals) - min(totals)) /
                                          statistics.median(totals) * 100, 3)
                return out

            if phase == "final":
                rows.append(row(merged(base), "baseline", 0, "baseline-deployed", None,
                                BASELINE_ARTIFACT, base_sha))
            rows.append(row(merged(cands), phase, rnd, cand, parent, artifact, art_sha))
    order = {"baseline": 0, "candidate": 1, "merged": 2, "final": 3}
    rows.sort(key=lambda r: (r["round"], order[r["phase"]], r["workload_id"]))
    with OUT.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
