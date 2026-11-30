"""Platform latency collection for ``_dq_land`` (kernel Task Duration(us)).

Runs msopprof over one ``dq_land_case.py`` process and reports the
``_dq_land_main`` row's ``Task Duration(us)`` -- the task ruleset's kernel
latency convention (no NPU event / host wall clock).

    cd examples/TileOPs && source ../mla_dense_bwd_dqland_perf1/perf_opt/env.sh
    python ../mla_dense_bwd_dqland_perf1/perf_opt/collect.py --impl baseline \
        --tq 16384 --heads 128 --dtype bfloat16 \
        --out ../mla_dense_bwd_dqland_perf1/perf_opt/profiles/round0/b2-8k_baseline
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK_DIR = HERE.parent
TILEOPS_ROOT = TASK_DIR.parent / "TileOPs"


def read_op_rows(out_dir):
    rows = []
    for path in sorted(Path(out_dir).glob("**/OpBasicInfo*.csv")):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                value = row.get("Task Duration(us)")
                if value is None or not value.strip():
                    continue
                rows.append((row.get("Op Name", "").strip(), float(value)))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", default="baseline")
    parser.add_argument("--tq", type=int, required=True)
    parser.add_argument("--heads", type=int, required=True)
    parser.add_argument("--dim_qk", type=int, default=192)
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--scale", type=float, default=-1.0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--launch-count", type=int, default=3)
    parser.add_argument("--warm-up", type=int, default=5)
    parser.add_argument("--metrics", default="Roofline")
    parser.add_argument("--json", default="")
    args = parser.parse_args()

    out = Path(args.out).resolve()
    log_dir = HERE / "logs" / out.parent.name
    log_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)

    script = HERE / "dq_land_case.py"
    cmd = [
        "msopprof",
        f"--output={out}",
        f"--launch-count={args.launch_count}",
        f"--warm-up={args.warm_up}",
        f"--aic-metrics={args.metrics}",
        sys.executable,
        str(script),
        "--impl", args.impl,
        "--tq", str(args.tq),
        "--heads", str(args.heads),
        "--dim_qk", str(args.dim_qk),
        "--dtype", args.dtype,
        "--scale", str(args.scale),
        "--warm-up", "0",
        "--launch-count", str(args.launch_count),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{TILEOPS_ROOT}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=3600)
    (log_dir / f"{out.name}.log").write_text(
        "# " + " ".join(cmd) + "\n" + proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    if proc.returncode != 0:
        print(f"PROFILER_FAIL rc={proc.returncode} log={log_dir / (out.name + '.log')}")
        print(proc.stderr[-2500:])
        return 1
    rows = read_op_rows(out)
    if not rows:
        print(f"NO_ROWS dir={out} log={log_dir / (out.name + '.log')}")
        return 1
    by_op = {}
    for name, value in rows:
        by_op.setdefault(name, []).append(value)
    target = None
    for name in by_op:
        if "dq_land" in name.lower():
            target = name
    payload = {
        "impl": args.impl,
        "tq": args.tq, "heads": args.heads, "dim_qk": args.dim_qk,
        "dtype": args.dtype,
        "target_op": target,
        "rows": {name: {"n": len(vals), "median_us": sorted(vals)[len(vals) // 2],
                        "min_us": min(vals), "all_us": vals}
                 for name, vals in by_op.items()},
    }
    if target is not None:
        payload["task_duration_us"] = payload["rows"][target]["median_us"]
    print(json.dumps(payload, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=2))
    if target is None:
        print("TARGET_NOT_FOUND: captured ops =", sorted(by_op))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
