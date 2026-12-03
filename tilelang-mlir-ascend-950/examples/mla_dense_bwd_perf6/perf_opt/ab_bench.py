"""Interleaved A/B platform measurement for MLADenseBwdOp (task perf6).

Each repetition measures the baseline and the candidate back-to-back in separate
processes, so a slow drift of the machine cannot bias one side.  The metric is
the task platform's ``msopprof`` ``Task Duration(us)`` summed over one operator
call (``T_op`` = Range x2 + ZerosLike + ``_delta_main`` + ``_bwd_main`` +
``_dq_land_main``), and ``main_us`` is the ``_bwd_main`` launch alone.

    cd examples/TileOPs && source ../mla_dense_bwd_perf6/perf_opt/env.sh
    $PY ../mla_dense_bwd_perf6/perf_opt/ab_bench.py --tag round1 --repeat 3

Writes ``profiles/<tag>/<case>/<side>_r<i>.json`` and prints one line per side.
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLLECT = HERE / "collect.py"
TILEOPS_ROOT = HERE.parents[1] / "TileOPs"
BASE = ("/workspace/tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/"
        "attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py")
CASES = ["ds-v3-b2-8k-bfloat16", "ds-v3-4k-bfloat16", "ds-v3-4k-float16",
         "kimi-k2-8k-bfloat16", "ds-v2-lite-3k-bfloat16"]


def one(impl, case, out_dir, tag, metrics="roofline"):
    out = out_dir / tag
    jpath = out_dir / f"{tag}.json"
    cmd = [sys.executable, str(COLLECT), "--impl", str(impl), "--case", case,
           "--out", str(out), "--metrics", metrics, "--json", str(jpath)]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(TILEOPS_ROOT))
    if proc.returncode != 0:
        print(proc.stdout[-2500:])
        print(proc.stderr[-2500:])
        raise SystemExit(f"collect failed: {impl} {case}")
    return json.loads(jpath.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--cand", default=str(HERE / "MLADenseBwdOp.py"))
    ap.add_argument("--cases", default="all")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--metrics", default="roofline")
    a = ap.parse_args()
    cases = CASES if a.cases == "all" else [c.strip() for c in a.cases.split(",")]
    root = HERE / "profiles" / a.tag
    root.mkdir(parents=True, exist_ok=True)
    summary = {}
    for case in cases:
        got = {"base": [], "cand": []}
        for rep in range(a.repeat):
            for side, impl in (("base", a.base), ("cand", a.cand)):
                p = one(impl, case, root / case, f"{side}_r{rep}", a.metrics)
                got[side].append(p)
        row = {}
        for side in ("base", "cand"):
            tops = [p["task_duration_us"] for p in got[side]]
            mains = [p["main_us"] for p in got[side]]
            row[side] = dict(t_op=tops, main=mains,
                             t_op_med=statistics.median(tops),
                             main_med=statistics.median(mains),
                             spread=(max(tops) - min(tops)) / statistics.median(tops) * 100,
                             iterations=got[side][0]["iterations"],
                             pipe=got[side][0]["pipe"],
                             per_op=got[side][0]["ops"])
        row["delta_pct"] = ((row["cand"]["t_op_med"] - row["base"]["t_op_med"])
                            / row["base"]["t_op_med"] * 100)
        summary[case] = row
        print(f"{case:26s} base {row['base']['t_op_med']:10.1f} "
              f"[{min(row['base']['t_op']):.1f}..{max(row['base']['t_op']):.1f}]  "
              f"cand {row['cand']['t_op_med']:10.1f} "
              f"[{min(row['cand']['t_op']):.1f}..{max(row['cand']['t_op']):.1f}]  "
              f"dT_op {row['delta_pct']:+.2f}%  "
              f"main {row['base']['main_med']:.1f}->{row['cand']['main_med']:.1f}  "
              f"spread {row['base']['spread']:.2f}/{row['cand']['spread']:.2f}%", flush=True)
        (root / f"{case}.summary.json").write_text(json.dumps(row, indent=1) + "\n")
    (root / "summary.json").write_text(json.dumps(
        {c: {s: {k: v[s][k] for k in ("t_op_med", "main_med", "spread")}
             for s in ("base", "cand")} | {"delta_pct": v["delta_pct"]}
         for c, v in summary.items()}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
