"""PipeTimeline capture of the main pass only (perf9 P0-b).

Profiles just ``_bwd_main_kernel`` (``--kernel-name``) with the ``PipeTimeline``
group, so the capture is one launch of one kernel instead of the whole operator
call: the question is *inside* the main pass (burst / gap structure of the AIC
MTE2 stream), not the operator's launch overhead.

    cd examples/TileOPs && source ../mla_dense_bwd_perf9/perf_opt/env.sh
    python ../mla_dense_bwd_perf9/perf_opt/diag_timeline.py \
        --impl baseline --case ds-v3-b2-8k-bfloat16 --tag p0b_base8k
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILEOPS_ROOT = HERE.parents[1] / "TileOPs"
INPUT_CACHE = Path("/workspace/mla_dense_bwd_opt/inputs")
KERNEL = "_bwd_main_kernel"
PER_CALL = 6  # Range x2, ZerosLike, _delta_main, _bwd_main, _dq_land_main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="baseline")
    ap.add_argument("--case", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--metrics", default="PipeTimeline")
    ap.add_argument("--warm-up", type=int, default=3)
    args = ap.parse_args()
    inputs = INPUT_CACHE / f"{args.case}.pt"
    if not inputs.is_file():
        raise SystemExit(f"missing cached inputs {inputs}")
    out = HERE / "profiles" / "diag" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{TILEOPS_ROOT}:{env.get('PYTHONPATH', '')}"
    impl = args.impl if args.impl in ("baseline", "op") else str(Path(args.impl).resolve())
    # one warm call outside the profiler (compile), then capture 1 main launch
    warm = [sys.executable, str(HERE / "mla_dense_case.py"), "--impl", impl,
            "--inputs", str(inputs), "--case", args.case, "--warm-up", "0",
            "--launch-count", "1"]
    proc = subprocess.run(warm, capture_output=True, text=True, env=env, timeout=3600)
    (HERE / "logs" / "diag").mkdir(parents=True, exist_ok=True)
    (HERE / "logs" / "diag" / f"{args.tag}.prewarm.log").write_text(
        proc.stdout + proc.stderr)
    if proc.returncode != 0:
        raise SystemExit(f"prewarm failed: {proc.stderr[-2000:]}")
    cmd = ["msopprof", f"--output={out}", f"--launch-count=1",
           f"--warm-up={(1 + args.warm_up) * PER_CALL}",
           f"--aic-metrics={args.metrics}", f"--kernel-name={KERNEL}",
           sys.executable, str(HERE / "mla_dense_case.py"), "--impl", impl,
           "--inputs", str(inputs), "--case", args.case,
           "--warm-up", str(args.warm_up), "--launch-count", "1"]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=7200)
    (HERE / "logs" / "diag" / f"{args.tag}.log").write_text(
        "# " + " ".join(cmd) + "\n" + proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    print(f"rc={proc.returncode} out={out}")
    if proc.returncode != 0:
        print(proc.stderr[-2000:])
        return 1
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"artifact bytes={total / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
