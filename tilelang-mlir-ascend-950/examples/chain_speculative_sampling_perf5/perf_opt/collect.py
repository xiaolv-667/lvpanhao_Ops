"""Platform latency + per-stage metrics for one impl and one workload.

Runs the platform profiler (``msopprof --aic-metrics=Roofline``) over
``<impl> --case <label>`` and reads the capture it writes.  The three stage
kernels all carry the same op name, so they are identified by launch order
(``main_kernel/0|1|2`` == chain | fold | locate, the order ``__call__`` issues).

Reported per stage: Task Duration(us), the block-level mean of
``aiv_total_cycles`` / ``aiv_vec_ratio`` / ``aiv_scalar_ratio`` /
``aiv_mte2_ratio`` / ``aiv_ub_read_bw_vector``.  ``t_op_us`` is the sum of the
three launches -- the platform's whole-operator metric.

Usage (cwd = examples/TileOPs, after sourcing env-950pr.sh):

  python collect.py --impl perf_opt/ChainSpeculativeSamplingFwdOp.py \
      --label ds-v3-mtp-n3 --out perf_opt/profiles/r0/ds-v3-mtp-n3_r1 \
      --launch-count 15 --warm-up 5 --json <out>.json
"""

import argparse
import csv
import json
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILEOPS_ROOT = HERE.parents[1] / "TileOPs"
STAGES = ["chain", "fold", "locate"]


def stage_dirs(out_dir):
    """``{stage: dir}`` from a capture root, keyed by launch order."""
    found = {}
    for capture in sorted(Path(out_dir).glob("OPPROF_*")):
        for op_dir in sorted(capture.glob("main_kernel")):
            for sub in sorted(op_dir.iterdir()):
                if sub.is_dir() and sub.name.isdigit():
                    found[int(sub.name)] = sub
    return {STAGES[i]: d for i, d in found.items() if i < len(STAGES)}


def read_csv(path, **match):
    rows = []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            if all(str(row.get(k)) == str(v) for k, v in match.items()):
                rows.append(row)
    return rows


def num(row, key):
    v = row.get(key)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def mean(vals):
    vals = [v for v in vals if v is not None]
    return round(statistics.fmean(vals), 6) if vals else None


def stage_metrics(path):
    out = {}
    info = read_csv(next(path.glob("OpBasicInfo*.csv")))
    if info:
        out["duration_us"] = num(info[0], "Task Duration(us)")
        out["block_dim"] = info[0].get("Block Dim")
    pipe = list(csv.DictReader(open(next(path.glob("PipeUtilization*.csv")))))
    arith = list(csv.DictReader(open(next(path.glob("ArithmeticUtilization*.csv")))))
    ub = list(csv.DictReader(open(next(path.glob("MemoryUB*.csv")))))
    for key in ("aiv_time(us)", "aiv_total_cycles", "aiv_vec_ratio",
                "aiv_scalar_ratio", "aiv_mte2_ratio", "aiv_mte2_active_bw(GB/s)"):
        out[key] = mean(num(r, key) for r in pipe)
    out["aiv_vec_simt_vf_ratio"] = mean(num(r, "aiv_vec_simt_vf_ratio") for r in arith)
    out["aiv_ub_read_bw_vector(GB/s)"] = mean(num(r, "aiv_ub_read_bw_vector(GB/s)") for r in ub)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--launch-count", type=int, default=15)
    ap.add_argument("--warm-up", type=int, default=5)
    ap.add_argument("--knobs", default="")
    ap.add_argument("--json", default="")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    if not os.access(out.parent, os.W_OK):
        raise SystemExit(f"parent not writable: {out.parent}")

    script = Path(args.impl).resolve() if args.impl != "baseline" else None
    if script is None:
        raise SystemExit("--impl must be a file path")
    cmd = [
        "msopprof",
        f"--output={out}",
        f"--launch-count={args.launch_count}",
        f"--warm-up={args.warm_up}",
        "--aic-metrics=Roofline",
        sys.executable,
        str(script),
        "--case", args.label,
    ]
    if args.knobs:
        cmd.extend(["--knobs", args.knobs])
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{TILEOPS_ROOT}:{env.get('PYTHONPATH', '')}"
    log_dir = HERE / "logs" / out.parent.name
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{out.name}.log"
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
    log.write_text("# " + " ".join(cmd) + "\n" + proc.stdout + "\n" + proc.stderr)
    if proc.returncode != 0:
        print(f"PROFILER_FAIL rc={proc.returncode} log={log}")
        print(proc.stderr[-2000:])
        return 1
    dirs = stage_dirs(out)
    if not dirs:
        print(f"NO_STAGE_DIRS dir={out} log={log}")
        return 1
    payload = {
        "workload_id": args.label,
        "impl": str(script),
        "knobs": args.knobs,
        "tag": args.tag,
        "raw_profile_dir": str(out),
        "log": str(log),
        "launch_count": args.launch_count,
        "stages": {name: stage_metrics(d) for name, d in dirs.items()},
    }
    payload["t_op_us"] = round(
        sum(s.get("duration_us") or 0.0 for s in payload["stages"].values()), 3)
    print(json.dumps(payload, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(payload, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
