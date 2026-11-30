#!/usr/bin/env python3
"""Alternating A/B of one accumulation-scheme probe against the **deployed** kernel.

The only legal baseline is the file the wrapper imports:
``examples/TileOPs/.../mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py``
(sha256 ``53967036...``).  ``--impl baseline`` in the harness resolves to exactly
that module, so this driver (a) records both sha256s in the log and (b) refuses
to run when either file moved.  (Recorded failure mode from a previous round:
an MLADense v5 run used a frozen older copy as "baseline", reported -4%, while
production was +28.7%.)

Measured quantity: the platform profiler's summed kernel ``Task Duration(us)``
of one operator call (``T_op``) -- the production report's ``t_op_us`` -- plus
the ``_bwd_main`` part and its pipe shares.  ``--order`` interleaves A and B in
one session so batch drift cannot favour one side.

Usage (paths are absolute, run from anywhere):
    python design_probe_accum_run_ab.py --case ds-v3-mixed-bfloat16 \
        --probe p3_half_atomic --order A,B,B,A
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
DEPLOYED = (
    REPO / "examples/TileOPs/tileops/kernels/attention/mla_varlen_bwd"
    "/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py"
)
DEPLOYED_SHA = "539670365a2081ee1f50ab37a907e344fae95dbd2701753e68efcb3a7417a6b9"
PERF6 = REPO / "examples/mla_varlen_bwd_perf6"
COLLECT = PERF6 / "perf_opt/collect.py"
EVIDENCE = HERE.parent / "evidence/probe_accum"

PROBES = {
    name: HERE / f"design_probe_accum_{name}.py"
    for name in ("p0_no_atomic", "p3_half_atomic", "p2_plain_store", "p1_swap",
                 "p1b_swap_nodq", "p4_double_atomic", "bn128a", "bn128b")
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect(case, impl, tag):
    out = EVIDENCE / case / tag
    if out.exists():
        for stale in out.rglob("*"):
            if stale.is_file():
                stale.unlink()
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(Path(os.environ["PY"])), str(COLLECT), "--impl", str(impl),
           "--case", case, "--out", str(out), "--metrics", "pipe"]
    print(f"[collect] {case} {tag} <- {impl}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    (EVIDENCE / case).mkdir(parents=True, exist_ok=True)
    (EVIDENCE / case / f"{tag}.out").write_text(proc.stdout + "\n--- stderr ---\n"
                                                + proc.stderr)
    if proc.returncode != 0:
        print(proc.stdout[-4000:])
        print(proc.stderr[-4000:])
        raise SystemExit(f"collect failed for {tag}")
    start = proc.stdout.find("{")
    payload = json.loads(proc.stdout[start:])
    (EVIDENCE / case / f"{tag}.json").write_text(json.dumps(payload, indent=1) + "\n")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", default="ds-v3-mixed-bfloat16")
    parser.add_argument("--probe", required=True, choices=sorted(PROBES))
    parser.add_argument("--order", default="A,B,B,A")
    parser.add_argument("--round", default="r1")
    args = parser.parse_args()

    probe = PROBES[args.probe]
    a_sha, b_sha = sha(DEPLOYED), sha(probe)
    if a_sha != DEPLOYED_SHA:
        raise SystemExit(f"A moved: {a_sha} != {DEPLOYED_SHA}")
    print(f"[A] deployed  sha256={a_sha}  {DEPLOYED}")
    print(f"[B] {args.probe} sha256={b_sha}  {probe}")
    if a_sha == b_sha:
        raise SystemExit("A and B are the same bytes")

    rows = []
    for turn, side in enumerate([s.strip() for s in args.order.split(",")]):
        impl = "baseline" if side == "A" else probe
        payload = collect(args.case, impl, f"{args.round}_{args.probe}_{side}{turn}")
        rows.append((side, payload))
        print(f"  {side}{turn}  T_op={payload['task_duration_us']:>12.1f} us  "
              f"main={payload.get('main_us', 0):>12.1f}  "
              f"us/it={payload.get('us_per_iteration', 0):.4f}  "
              f"it={payload.get('iterations')}  ok={payload.get('window_ok')}",
              flush=True)

    def mean(values):
        return sum(values) / len(values)

    def pipes(side):
        out = {}
        for s, payload in rows:
            if s != side:
                continue
            for group, values in (payload.get("pipe") or {}).items():
                for key, value in values.items():
                    if key.endswith("_share"):
                        out.setdefault(f"{group[:3]}_{key[:-6]}", []).append(value)
        return {k: round(mean(v), 4) for k, v in sorted(out.items())}

    a_vals = [p["task_duration_us"] for s, p in rows if s == "A"]
    b_vals = [p["task_duration_us"] for s, p in rows if s == "B"]
    a_main = [p.get("main_us", 0) for s, p in rows if s == "A"]
    b_main = [p.get("main_us", 0) for s, p in rows if s == "B"]

    print(f"\n[{args.case}] probe={args.probe} order={args.order}")
    print(f"  A deployed sha256={a_sha[:12]}  T_op mean={mean(a_vals):.1f} "
          f"({', '.join(f'{v:.1f}' for v in a_vals)})")
    print(f"  B {args.probe:18s} sha256={b_sha[:12]}  T_op mean={mean(b_vals):.1f} "
          f"({', '.join(f'{v:.1f}' for v in b_vals)})")
    d_op = (mean(b_vals) - mean(a_vals)) / mean(a_vals) * 100.0
    d_main = (mean(b_main) - mean(a_main)) / mean(a_main) * 100.0
    print(f"  delta T_op = {d_op:+.2f}%   (main {mean(a_main):.1f} -> "
          f"{mean(b_main):.1f}, {d_main:+.2f}%)")
    print(f"  A pipes {pipes('A')}")
    print(f"  B pipes {pipes('B')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
