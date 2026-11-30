"""Whole-operator ``T_op`` cross-check: one op call, msopprof per-op Task Duration.

Profiles *one* operator call (``--launch-count 1`` in the harness) with a capture
bound high enough that every launch of that call is captured, then sums the
per-op ``Task Duration(us)`` into ``T_op``.  Used only to report the whole-op
effect of the ``_dq_land`` change; the tuning decision uses the per-kernel row.

    python perf_opt/top_check.py --impl baseline --kind dense \
        --case ds-v3-4k-bfloat16 --inputs /workspace/mla_dense_bwd_opt/inputs/ds-v3-4k-bfloat16.pt \
        --out perf_opt/profiles/top/ds-v3-4k-bfloat16__baseline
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
HARNESS = {
    "dense": TASK_DIR.parent / "mla_dense_bwd_perf3/perf_opt/mla_dense_case.py",
    "varlen": TASK_DIR.parent / "mla_varlen_bwd_perf/perf_opt/mla_bwd_case.py",
}


def rows(out_dir):
    out = []
    for path in sorted(Path(out_dir).glob("**/OpBasicInfo*.csv")):
        with path.open(newline="") as handle:
            for r in csv.DictReader(handle):
                v = r.get("Task Duration(us)")
                if v and v.strip():
                    out.append((r.get("Op Name", "").strip(), float(v)))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--impl", required=True)
    p.add_argument("--kind", choices=list(HARNESS), required=True)
    p.add_argument("--case", required=True)
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--json", default="")
    a = p.parse_args()

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    log_dir = HERE / "logs" / out.parent.name
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "msopprof", f"--output={out}", "--launch-count=64", "--warm-up=0",
        "--aic-metrics=Roofline",
        sys.executable, str(HARNESS[a.kind]),
        "--impl", a.impl, "--inputs", a.inputs, "--case", a.case,
        "--warm-up", "0", "--launch-count", "1",
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{TILEOPS_ROOT}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=3600)
    (log_dir / f"{out.name}.log").write_text(
        "# " + " ".join(cmd) + "\n" + proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    if proc.returncode != 0:
        print("PROFILER_FAIL", proc.returncode)
        print(proc.stderr[-2000:])
        return 1
    got = rows(out)
    if not got:
        print("NO_ROWS", out)
        return 1
    per = {}
    for name, v in got:
        per.setdefault(name, []).append(v)
    t_op = sum(sum(v) for v in per.values())
    payload = {
        "impl": a.impl, "kind": a.kind, "case": a.case,
        "t_op_us": round(t_op, 3),
        "per_op_us": {k: {"n": len(v), "sum_us": round(sum(v), 3)} for k, v in per.items()},
    }
    print(json.dumps(payload, indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
