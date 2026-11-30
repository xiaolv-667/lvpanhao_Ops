"""Generic msopprof wrapper: profile an arbitrary driver command, report rows.

    python perf_opt/collect_cmd.py --out DIR --launch-count 3 --warm-up 5 \
        [--metrics Roofline] -- python perf_opt/probe_flat.py --tile 16384 ...

Prints every captured ``(op, Task Duration(us))`` and, when a ``--match``
substring is given, its median.  Used for probes whose CLI differs from
``d_q_land_case.py``.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILEOPS_ROOT = HERE.parent.parent / "TileOPs"


def read_rows(out_dir):
    rows = []
    for path in sorted(Path(out_dir).glob("**/OpBasicInfo*.csv")):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                v = row.get("Task Duration(us)")
                if v and v.strip():
                    rows.append((row.get("Op Name", "").strip(), float(v)))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--launch-count", type=int, default=3)
    p.add_argument("--warm-up", type=int, default=5)
    p.add_argument("--metrics", default="Roofline")
    p.add_argument("--match", default="")
    p.add_argument("--json", default="")
    p.add_argument("cmd", nargs=argparse.REMAINDER)
    a = p.parse_args()
    cmd = a.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    out = Path(a.out).resolve()
    log_dir = HERE / "logs" / out.parent.name
    log_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    os.chmod(out, 0o700)
    full = ["msopprof", f"--output={out}", f"--launch-count={a.launch_count}",
            f"--warm-up={a.warm_up}", f"--aic-metrics={a.metrics}"] + cmd
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{TILEOPS_ROOT}:{env.get('PYTHONPATH', '')}"
    proc = subprocess.run(full, capture_output=True, text=True, env=env, timeout=3600)
    (log_dir / f"{out.name}.log").write_text(
        "# " + " ".join(full) + "\n" + proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    if proc.returncode != 0:
        print("PROFILER_FAIL", proc.returncode)
        print(proc.stdout[-1500:])
        print(proc.stderr[-2500:])
        return 1
    rows = read_rows(out)
    by = {}
    for name, v in rows:
        by.setdefault(name, []).append(v)
    payload = {"target": a.match,
               "rows": {k: {"n": len(v), "median_us": sorted(v)[len(v) // 2],
                            "min_us": min(v), "all_us": v} for k, v in by.items()}}
    if a.match:
        for k in by:
            if a.match in k:
                payload["task_duration_us"] = sorted(by[k])[len(by[k]) // 2]
    print(json.dumps(payload, indent=2))
    if a.json:
        Path(a.json).write_text(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
