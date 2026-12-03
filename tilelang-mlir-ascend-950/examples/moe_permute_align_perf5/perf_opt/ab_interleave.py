"""Interleaved A/B for small shapes: baseline (437bc89a) vs candidate, back to back.

Runs moe_bench_one with --reps 1, alternating variants across rounds, so both arms
share the same thermal/contention window (the production report is one capture per
case per run, and single-capture variance at 5-7 us is ~5-7%).
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get("TILEOPS_950PR_VENV", "/workspace/venv-ascend950") + "/bin/python"
BENCH = os.path.join(HERE, "moe_bench_one.py")
OUT = os.path.join(HERE, "profiles", "experiments")
BASE = os.path.join(HERE, "MoEPermuteAlignFwdOp.py")
CAND = os.path.join(HERE, "MoEPermuteAlignFwdOp_r5_m7.py")

WORKLOADS = ["kimi-k2-t1", "qwen3-235b-t32", "ds-v3-t1", "kimi-k2-t512"]
ROUNDS = 3


def med(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def capture(variant, wl):
    res = subprocess.run(
        [PY, BENCH, "--variant", variant, "--workload", wl, "--reps", "1", "--out-root", OUT],
        capture_output=True, text=True, timeout=1200,
        cwd="/workspace/tilelang-mlir-ascend-950/examples/TileOPs",
    )
    for line in res.stdout.splitlines():
        line = line.strip()
        if line.startswith('{"run"'):
            return json.loads(line)["total_us"]
    raise RuntimeError(res.stderr[-2000:])


out = {}
for wl in WORKLOADS:
    a, b = [], []
    for r in range(ROUNDS):
        a.append(capture(BASE, wl))
        b.append(capture(CAND, wl))
    out[wl] = {"base": a, "cand": b, "base_med": med(a), "cand_med": med(b)}
    print(json.dumps({"wl": wl, **out[wl]}), flush=True)

print("=== summary (interleaved A/B) ===")
for wl, d in out.items():
    delta = 100.0 * (d["cand_med"] - d["base_med"]) / d["base_med"]
    print(f"{wl:20} base={d['base_med']:.3f} cand={d['cand_med']:.3f} delta={delta:+.1f}%")
with open(os.path.join(HERE, "profiles", "ab_interleave.json"), "w") as f:
    json.dump(out, f, indent=2)
