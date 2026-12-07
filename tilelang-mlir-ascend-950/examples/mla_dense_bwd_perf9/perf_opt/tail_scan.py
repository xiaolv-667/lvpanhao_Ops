"""Tail-geometry scan for the persistent-grid candidate (mandatory gate).

The round-1 incident of the previous task (``mlad5`` SIMD block tail) produced a
``dk`` of uniform bf16 ``0x7fff`` on the *last* key block for ``S_kv`` around a
multiple of ``BN = 96`` -- only some ``S_kv``, only the tail block, independent
of the data.  A production-shape check cannot see that class, so every candidate
of this task is scanned over the tail geometry *before* any performance
measurement:

    S_kv in {96k - 64, -32, -16, -8, +8, +16, +32, +64}   (k = 1, 8, 86)
    x B in {1, 2} x H in {1, 4, 128} x 2 seeds

and each cell asserts

1. ``non-finite`` cells of dk / dv / dq == 0,
2. two candidate launches are **bitwise** identical (dk, dv),
3. the candidate's dk / dv are **bitwise** identical to the deployed baseline
   (reported as ULP distance as well; the gate requires <= 1 ULP).

The comparison is an A/B of two kernels on *identical* inputs, so ``lse`` /
``delta`` only have to be well scaled, not to be the true forward statistics.
They are synthetic with the real magnitudes (``lse ~ log(visible)``,
``delta ~ N(0, dim_v)``): the failure class above is data independent, and the
production-shape parity runs (``verify_parity.py``) use the real statistics.

Usage:
    python tail_scan.py [--cand MLADenseBwdOp.py] [--out logs/tailscan/scan.json]
"""

import argparse
import gc
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401  -- registers torch.npu

HERE = Path(__file__).resolve().parent
BASE = Path(
    "/workspace/tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/attention/"
    "mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py"
)
# The deployed production body, and its pre-adoption backup (used as the A/B
# reference once a candidate has been adopted in place).
DEPLOYED = BASE
PRE_BANDPERSIST = BASE.parent.parent / "history_version/_bwd_kernel_pre_bandpersist.py"
BN = 96
K_TILES = (1, 8, 86)  # small / medium / large
OFFSETS = (-64, -32, -16, -8, 8, 16, 32, 64)
BATCHES = (1, 2)
HEADS = (1, 4, 128)
SEEDS = (0, 1)


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def ulp_dist(a, b):
    """Max ULP distance between two equal-dtype tensors (int-monotonic mapping)."""
    if a.dtype == torch.bfloat16:
        ai, bi = a.view(torch.int16), b.view(torch.int16)
        bits = 15
    elif a.dtype == torch.float16:
        ai, bi = a.view(torch.int16), b.view(torch.int16)
        bits = 15
    else:
        ai, bi = a.view(torch.int32), b.view(torch.int32)
        bits = 31
    sign = 1 << bits
    mask = (1 << bits) - 1

    def mono(x):
        x = x.to(torch.int64)
        return torch.where(x >= 0, x, -(x & mask))

    return int((mono(ai) - mono(bi)).abs().max())


def run_one(fn, args, dq_acc, dk, dv, reps=1):
    outs = []
    for _ in range(reps):
        dq_acc.zero_()
        fn(*args, dq_acc, dk, dv)
        torch.npu.synchronize()
        outs.append((dk.clone(), dv.clone(), dq_acc.clone()))
    return outs


def cell(cand, base, seq, batch, heads, seed, tag, dt, dev):
    """One geometry/seed cell: candidate x2 + baseline x1, all assertions."""
    gen = torch.Generator(device=dev).manual_seed(seed * 100003 + seq)
    q = torch.randn((batch, seq, heads, 192), generator=gen, device=dev,
                    dtype=torch.float32).to(dt)
    k = torch.randn((batch, seq, heads, 192), generator=gen, device=dev,
                    dtype=torch.float32).to(dt)
    v = torch.randn((batch, seq, heads, 128), generator=gen, device=dev,
                    dtype=torch.float32).to(dt)
    dout = torch.randn((batch, seq, heads, 128), generator=gen, device=dev,
                       dtype=torch.float32).to(dt)
    lse = (torch.full((batch, heads, seq), math.log(seq), device=dev,
                      dtype=torch.float32)
           + torch.randn((batch, heads, seq), generator=gen, device=dev,
                         dtype=torch.float32))
    delta = (torch.randn((batch, heads, seq), generator=gen, device=dev,
                         dtype=torch.float32) * math.sqrt(128))
    cu = torch.zeros(batch + 1, dtype=torch.int32, device=dev)
    dq_acc = torch.zeros((batch, seq, heads, 192), dtype=torch.float32, device=dev)
    dk = torch.empty((batch, seq, heads, 192), dtype=dt, device=dev)
    dv = torch.empty((batch, seq, heads, 128), dtype=dt, device=dev)
    fn_c = cand._launch(batch, heads, 192, 128, seq, seq, True, 192 ** -0.5, "bfloat16")
    fn_b = base._launch(batch, heads, 192, 128, seq, seq, True, 192 ** -0.5, "bfloat16")
    shared = (q, k, v, dout, lse, delta, cu, cu)
    c1, c2 = run_one(fn_c, shared, dq_acc, dk, dv, reps=2)
    b1 = run_one(fn_b, shared, dq_acc, dk, dv, reps=1)[0]
    nf = sum(int((~torch.isfinite(t)).sum()) for t in c1)
    same = bool(torch.equal(c1[0], c2[0]) and torch.equal(c1[1], c2[1]))
    eq_dk = bool(torch.equal(c1[0], b1[0]))
    eq_dv = bool(torch.equal(c1[1], b1[1]))
    u_dk = 0 if eq_dk else ulp_dist(c1[0], b1[0])
    u_dv = 0 if eq_dv else ulp_dist(c1[1], b1[1])
    dq_gap = float((c1[2] - b1[2]).abs().max())
    ok = (nf == 0 and same and u_dk <= 1 and u_dv <= 1)
    print(f"{'PASS' if ok else 'FAIL'} {tag:28s} nf={nf} repro={same} "
          f"dk={'bit' if eq_dk else f'{u_dk}ulp'} "
          f"dv={'bit' if eq_dv else f'{u_dv}ulp'} "
          f"dq_gap={dq_gap:.2e}", flush=True)
    return dict(case=tag, seq=seq, batch=batch, heads=heads, seed=seed,
                nonfinite=nf, cand_repro=same, dk_bitwise=eq_dk, dv_bitwise=eq_dv,
                dk_ulp=u_dk, dv_ulp=u_dv, dq_absmax_gap=dq_gap, ok=ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=str(HERE / "MLADenseBwdOp.py"))
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--seqs", default="", help="explicit S_kv list (overrides k/offsets)")
    ap.add_argument("--out", default=str(HERE / "logs/tailscan/scan.json"))
    ap.add_argument("--k-tiles", default=",".join(str(k) for k in K_TILES))
    ap.add_argument("--offsets", default=",".join(str(o) for o in OFFSETS))
    ap.add_argument("--batches", default=",".join(str(b) for b in BATCHES))
    ap.add_argument("--heads", default=",".join(str(h) for h in HEADS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    args = ap.parse_args()
    ints = lambda s: [int(x) for x in s.split(",") if x.strip()]  # noqa: E731
    k_tiles, offsets = ints(args.k_tiles), ints(args.offsets)
    batches, heads, seeds = ints(args.batches), ints(args.heads), ints(args.seeds)
    cand = load(args.cand, "tailscan_cand")
    base = load(args.base, "tailscan_base")
    torch.npu.set_device(0)
    dt = torch.bfloat16
    dev = "npu"
    rows = []
    started = time.perf_counter()
    if args.seqs:
        seq_list = ints(args.seqs)
    else:
        seq_list = sorted({s + off for k in k_tiles for s in (96 * k,) for off in offsets})
    for seq in seq_list:
        for nb in batches:
            for nh in heads:
                for sd in seeds:
                    tag = f"S{seq}-B{nb}-H{nh}-s{sd}"
                    try:
                        row = cell(cand, base, seq, nb, nh, sd, tag, dt, dev)
                    except Exception as exc:  # noqa: BLE001 - one cell must not kill the sweep
                        row = dict(case=tag, seq=seq, batch=nb, heads=nh, seed=sd,
                                   nonfinite=-1, cand_repro=False, dk_bitwise=False,
                                   dv_bitwise=False, dk_ulp=-1, dv_ulp=-1,
                                   dq_absmax_gap=-1.0, ok=False,
                                   error=f"{type(exc).__name__}: {exc}"[:300])
                        print(f"FAIL {tag:28s} {row['error']}", flush=True)
                    rows.append(row)
                    gc.collect()
                    torch.npu.empty_cache()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    bad = [r for r in rows if not r["ok"]]
    payload = dict(scanned=len(rows), failed=len(bad), cases=rows,
                   seconds=round(time.perf_counter() - started, 1))
    out.write_text(json.dumps(payload, indent=1) + "\n")
    print(f"[TAILSCAN] {len(rows) - len(bad)}/{len(rows)} cells pass "
          f"({time.perf_counter() - started:.0f} s) -> {out}", flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    raise SystemExit(main())
