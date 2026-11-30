#!/usr/bin/env python3
"""Alternating A/B/B/A of one fill probe against the **deployed** kernel.

The only legal baseline is the file the wrapper imports:
``examples/TileOPs/.../mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py``
(sha256 53967036...).  ``--impl baseline`` in the perf5 harness resolves to
exactly that module, so this driver (a) records both sha256s in the log and
(b) refuses to run when either file moved.

Measured quantity: the platform profiler's summed kernel ``Task Duration(us)``
of one operator call (``T_op``), i.e. the same number the production report
calls ``t_op_us``; ``us/it`` divides the ``_bwd_main`` part by the geometric
iteration count of the case (DESIGN.md 1.6.0 R3).

Usage (from examples/mla_varlen_bwd_perf5, or anywhere - paths are absolute):
    python .../probe_fill/run_ab.py --case ds-v3-8x4k-bfloat16 \
        --probe p12 --order A,B,B,A
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
DEPLOYED = (
    REPO / "examples/TileOPs/tileops/kernels/attention/mla_varlen_bwd"
    "/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py"
)
DEPLOYED_SHA = "539670365a2081ee1f50ab37a907e344fae95dbd2701753e68efcb3a7417a6b9"
PERF5 = REPO / "examples/mla_varlen_bwd_perf5"
COLLECT = PERF5 / "perf_opt/collect.py"
EVIDENCE = HERE.parent / "evidence/probe_fill"

PROBES = {
    "p1": HERE / "design_probe_fill_p1.py",
    "p2": HERE / "design_probe_fill_p2.py",
    "p12": HERE / "design_probe_fill_p12.py",
    "diag": HERE / "design_probe_fill_diag_bytes.py",
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def collect(case, impl, tag):
    """One profiled operator call -> (json payload, out dir)."""
    out = EVIDENCE / case / tag
    if out.exists():
        for stale in out.rglob("*"):
            if stale.is_file():
                stale.unlink()
    out.mkdir(parents=True, exist_ok=True)
    cmd = [str(Path(os.environ["PY"])), str(COLLECT), "--impl", str(impl),
           "--case", case, "--out", str(out), "--metrics", "full"]
    print(f"[collect] {case} {tag} <- {impl}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    if proc.returncode != 0:
        print(proc.stdout[-4000:])
        print(proc.stderr[-4000:])
        raise SystemExit(f"collect failed for {tag}")
    start = proc.stdout.find("{")
    payload = json.loads(proc.stdout[start:])
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    (EVIDENCE / case / f"{tag}.json").write_text(json.dumps(payload, indent=1) + "\n")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", required=True)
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
              f"ok={payload.get('window_ok')}", flush=True)

    a_vals = [p["task_duration_us"] for s, p in rows if s == "A"]
    b_vals = [p["task_duration_us"] for s, p in rows if s == "B"]
    a_main = [p.get("main_us", 0) for s, p in rows if s == "A"]
    b_main = [p.get("main_us", 0) for s, p in rows if s == "B"]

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
        return {k: round(mean(v), 3) for k, v in sorted(out.items())}

    print(f"\n[{args.case}] probe={args.probe} order={args.order}")
    print(f"  A deployed sha256={a_sha[:12]}  T_op mean={mean(a_vals):.1f} "
          f"({', '.join(f'{v:.1f}' for v in a_vals)})")
    print(f"  B {args.probe:10s} sha256={b_sha[:12]}  T_op mean={mean(b_vals):.1f} "
          f"({', '.join(f'{v:.1f}' for v in b_vals)})")
    delta = (mean(b_vals) - mean(a_vals)) / mean(a_vals) * 100.0
    print(f"  delta T_op = {delta:+.2f}%   (main: {mean(a_main):.1f} -> "
          f"{mean(b_main):.1f}, {(mean(b_main) - mean(a_main)) / mean(a_main) * 100:+.2f}%)")
    print(f"  A pipes {pipes('A')}")
    print(f"  B pipes {pipes('B')}")
    verdict = "PASS" if delta <= -5.0 else "BELOW_THRESHOLD"
    print(f"  [{verdict}] threshold = -5.0% on this case")
    return 0


if __name__ == "__main__":
    sys.exit(main())
