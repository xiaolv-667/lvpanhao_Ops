"""Shared msopprof capture helper (task platform ``ascend-950pr-9579``).

Protocol == the production report (``tileops.benchmark.msprof``):
``msopprof --launch-count=N --warm-up=W`` around one process that launches the
kernel ``W + N`` times, then median of the ``Task Duration(us)`` samples.  This
keeps harness and adjudication numbers on the same axis (round-6 finding: the
round-5 "one launch per capture" harness read 127.5 us on the b2-2k case while
the production protocol reads 120.4 us -- 5.6% of cold-start bias).
"""

import csv
import glob
import os
import shutil
import subprocess
import sys


def parse_durations(out_dir):
    """All ``Task Duration(us)`` samples of every captured kernel."""
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "**", "OpBasicInfo*.csv"),
                                 recursive=True)):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                raw = (row.get("Task Duration(us)") or "").strip()
                name = (row.get("Op Name") or row.get("Op Name(msprof)") or "").strip()
                if raw:
                    rows.append((name, float(raw), path))
    return rows


def run_capture(script, out_dir, *, metrics="BasicInfo", launch_count=10,
                warm_up=5, timeout=3600, cwd=None, env=None):
    """Wrap ``script`` (a python file) in one msopprof window.

    ``script`` must launch the kernel ``warm_up + launch_count`` times and do
    nothing else in the capture window.
    """
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    os.chmod(out_dir, 0o700)
    cmd = [
        "msopprof", f"--output={out_dir}", f"--launch-count={int(launch_count)}",
        f"--warm-up={int(warm_up)}", f"--aic-metrics={metrics}", sys.executable, script,
    ]
    res = subprocess.run(cmd, cwd=cwd or os.getcwd(), env=env or os.environ.copy(),
                         capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(f"msopprof rc={res.returncode}: "
                           f"{res.stdout[-2500:]}{res.stderr[-3000:]}")
    rows = parse_durations(out_dir)
    if not rows:
        raise RuntimeError(f"no OpBasicInfo rows under {out_dir}: "
                           f"{res.stdout[-2000:]}{res.stderr[-2000:]}")
    vals = sorted(v for _, v, _ in rows)
    return {
        "samples": [round(v, 3) for v in vals],
        "median_us": round(vals[len(vals) // 2], 3),
        "min_us": round(vals[0], 3),
        "max_us": round(vals[-1], 3),
        "n": len(vals),
        "ops": sorted({n for n, _, _ in rows}),
    }
