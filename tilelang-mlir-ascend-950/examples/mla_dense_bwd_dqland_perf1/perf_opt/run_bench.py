"""Batch platform measurement for ``_dq_land`` (Stage 4).

Runs ``collect.py`` ``--repeat`` times in independent processes for every
``(impl, case)`` pair, takes the median ``_dq_land_main`` Task Duration(us) and
writes ``profiles/<tag>/<case>__<impl>.json``.  Never writes
``perf_records.jsonl`` itself (so a repeated measurement cannot duplicate rows);
records are appended separately by ``write_records.py``.

    cd examples/TileOPs && source ../mla_dense_bwd_dqland_perf1/perf_opt/env.sh
    python ../mla_dense_bwd_dqland_perf1/perf_opt/run_bench.py \
        --impl baseline --tag round0/base --cases ds-v3-4k-bfloat16 --repeat 3
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLLECT = HERE / "collect.py"
TILEOPS_ROOT = HERE.parent.parent / "TileOPs"

# workload_id -> (T_q, heads, dim_qk, dtype).  T_q = B*S_q for the dense op and
# sum(q_lens) for the packed op; ``_dq_land`` only sees the flattened
# (T_q, H, D_qk) accumulator, so the two ops map onto the same geometry.
CASES = {
    "mla-dense-bwd-smoke-bfloat16": (512, 8, 192, "bfloat16"),
    "mla-dense-bwd-smoke-float16": (512, 8, 192, "float16"),
    "ds-v3-4k-bfloat16": (4096, 128, 192, "bfloat16"),
    "ds-v3-4k-float16": (4096, 128, 192, "float16"),
    "ds-v3-b2-8k-bfloat16": (16384, 128, 192, "bfloat16"),
    "kimi-k2-8k-bfloat16": (8192, 64, 192, "bfloat16"),
    "ds-v2-lite-3k-bfloat16": (12288, 16, 192, "bfloat16"),
    "ds-v3-8x4k-bfloat16": (32768, 128, 192, "bfloat16"),
    "ds-v3-8x4k-float16": (32768, 128, 192, "float16"),
    "ds-v3-mixed-bfloat16": (32256, 128, 192, "bfloat16"),
    "kimi-k2-4x8k-bfloat16": (32768, 64, 192, "bfloat16"),
    "mla-varlen-bwd-smoke-bfloat16": (640, 8, 192, "bfloat16"),
    "mla-varlen-bwd-smoke-float16": (640, 8, 192, "float16"),
}


def one(impl, case, out_dir, launch_count):
    tq, h, d, dt = CASES[case]
    tag = Path(impl).stem if impl != "baseline" else "baseline"
    out = out_dir / f"{case}__{tag}"
    cmd = [sys.executable, str(COLLECT), "--impl", impl, "--tq", str(tq),
           "--heads", str(h), "--dim_qk", str(d), "--dtype", dt,
           "--out", str(out), "--launch-count", str(launch_count),
           "--json", str(out_dir / f"{case}__{tag}.json")]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(TILEOPS_ROOT))
    if proc.returncode != 0:
        print(proc.stdout[-1200:])
        print(proc.stderr[-1500:])
        raise SystemExit(f"collect failed: {impl} {case}")
    return json.loads((out_dir / f"{case}__{tag}.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--launch-count", type=int, default=3)
    a = ap.parse_args()

    out_dir = HERE / "profiles" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for case in a.cases:
        vals = []
        for _ in range(a.repeat):
            p = one(a.impl, case, out_dir, a.launch_count)
            vals.append(float(p["task_duration_us"]))
        tq, h, d, dt = CASES[case]
        nbytes = 6 * tq * h * d
        med = statistics.median(vals)
        summary[case] = {
            "median_us": med, "repeats_us": vals,
            "spread_pct": (max(vals) - min(vals)) / med * 100,
            "eff_tbs": nbytes / (med * 1e-6) / 1e12,
            "geom": [tq, h, d, dt],
        }
        print(f"{case:34s} med={med:9.2f} us  eff={nbytes / (med * 1e-6) / 1e12:.3f} TB/s "
              f"spread={summary[case]['spread_pct']:.1f}%  {vals}", flush=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
