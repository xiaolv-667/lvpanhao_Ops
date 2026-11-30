"""Run one probe_simd_cost variant under msopprof and print Task Duration(us).

    python run_cost.py --variant A [--reps 3]
"""

import argparse
import csv
import glob
import os
import shutil
import statistics
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def capture(variant, out_dir):
    script = os.path.join(HERE, "probe_simd_cost.py")
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    os.chmod(out_dir, 0o700)
    cmd = ["msopprof", f"--output={out_dir}", "--launch-count=1", "--warm-up=0",
           "--kernel-name=main", sys.executable, script, "--variant", variant]
    r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, timeout=1800)
    if r.returncode != 0:
        raise RuntimeError(f"msopprof rc={r.returncode}: {r.stdout[-1500:]}{r.stderr[-2000:]}")
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "**", "OpBasicInfo*.csv"),
                                 recursive=True)):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                raw = (row.get("Task Duration(us)") or "").strip()
                if raw:
                    rows.append(float(raw))
    if not rows:
        raise RuntimeError("no capture")
    return sum(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()
    root = os.path.abspath(args.out_root or os.path.join(
        os.path.dirname(HERE), "profiles", "cost"))
    # warm the JIT cache in a separate process first
    subprocess.run([sys.executable, os.path.join(HERE, "probe_simd_cost.py"),
                    "--variant", args.variant], cwd=HERE, check=True,
                   capture_output=True, text=True, timeout=1800)
    vals = []
    for i in range(args.reps):
        vals.append(capture(args.variant, os.path.join(root, f"{args.variant}_r{i}")))
    med = statistics.median(vals)
    iters = 3 * 64 * 4  # REPS * ROWS * HEADS
    print(f"variant={args.variant} samples={[round(v,3) for v in vals]} "
          f"median_us={med:.3f} ns_per_head_row={med*1e3/iters:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
