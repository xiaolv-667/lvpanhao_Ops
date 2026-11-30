"""Tail-geometry NaN / determinism / ULP probe for the MLADenseBwdOp main pass.

Motivation: the SIMD block-tail cast (``_bwd_kernel.py`` sha ``83f4be75…``,
round S4-residual) produced non-deterministic ``dk`` NaNs on tail geometries
(``S_kv %% 96 != 0``), e.g. ``S=1008, B=1, H=1``.  This probe loads *any*
candidate module by path and reports, per geometry:

* ``dk`` / ``dv`` / ``dq`` non-finite cell counts,
* whether two runs of the same binary on identical inputs are bitwise equal
  (a NaN that moves between runs is uninitialised-memory / OOB, not math),
* optional fp64-golden error (max ULP of ``dk``/``dv`` and ``dq`` rel. err).

Usage (cwd ``examples/TileOPs``, after
``source ../mla_dense_bwd_perf5/perf_opt/env.sh``)::

    $PY ../mla_dense_bwd_perf5/perf_opt/probe_nan_tail.py \
        --impl ../mla_dense_bwd_perf5/perf_opt/_bwd_kernel.py \
        --geom 1:1008:1 --reps 2 --golden
"""

import argparse
import importlib.util
import os
import sys

import torch
import torch_npu  # noqa: F401


def load(path, name="cand"):
    path = os.path.abspath(path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_inputs(B, S_q, S_kv, H, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    q = torch.randn((B, S_q, H, 192), generator=g, dtype=torch.float32).npu().to(dtype)
    k = torch.randn((B, S_kv, H, 192), generator=g, dtype=torch.float32).npu().to(dtype)
    v = torch.randn((B, S_kv, H, 128), generator=g, dtype=torch.float32).npu().to(dtype)
    do = torch.randn((B, S_q, H, 128), generator=g, dtype=torch.float32).npu().to(dtype)
    return q, k, v, do


def run_once(mod, q, k, v, do, lse, delta, B, S_q, S_kv, H, causal, a2_fast, dtype):
    dt_name = "bfloat16" if dtype == torch.bfloat16 else "float16"
    fn = mod._launch(B, H, 192, 128, S_q, S_kv, causal, 192 ** -0.5, dt_name, a2_fast)
    dq = torch.zeros((B, S_q, H, 192), dtype=torch.float32, device="npu")
    # sentinel fill: a *missing* write shows up as 0.0, not as a random NaN
    dk = torch.zeros((B, S_kv, H, 192), dtype=dtype, device="npu")
    dv = torch.zeros((B, S_kv, H, 128), dtype=dtype, device="npu")
    cu = torch.zeros(B + 1, dtype=torch.int32, device="npu")
    fn(q, k, v, do, lse, delta, cu, cu, dq, dk, dv)
    torch.npu.synchronize()
    return dq, dk, dv


def bits(t):
    return t.contiguous().view(torch.int16 if t.dtype in (torch.bfloat16, torch.float16)
                               else torch.int32).cpu()


def crc(t):
    import zlib
    return format(zlib.crc32(bits(t).numpy().tobytes()) & 0xFFFFFFFF, "08x")


def _order_key(t):
    """Monotone integer key of a 16-bit float tensor (exact ULP distance)."""
    u = bits(t).view(torch.int16).to(torch.int32) & 0xFFFF
    return torch.where(u < 0x8000, u, 0xFFFF - u)


def max_ulp(got, gold):
    """Exact max ULP distance between two 16-bit float tensors (inf if non-finite)."""
    if not (torch.isfinite(got.float()).all() and torch.isfinite(gold.float()).all()):
        return float("inf")
    return int((_order_key(got) - _order_key(gold)).abs().max().item())


def nan_rows(t):
    """Per-tile histogram of rows that contain a non-finite cell (tile = 96 kv rows)."""
    bad = ~torch.isfinite(t.float())
    rows = bad.any(-1).any(0).any(-1)  # (S_kv,)
    idx = rows.nonzero().flatten().tolist()
    tiles = {}
    for r in idx:
        tiles.setdefault(r // 96, []).append(r)
    return idx, {t: (min(v), max(v)) for t, v in tiles.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--geom", action="append", default=[],
                    help="B:S_q:S_kv:H[:causal0] (default 1:1008:1008:1)")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--no-fast", action="store_true", help="a2_fast=False (masked arm)")
    ap.add_argument("--golden", action="store_true")
    ap.add_argument("--ref", default="", help="reference kernel module (rollback binary)")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if not args.geom:
        args.geom = ["1:1008:1008:1"]
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    mod = load(args.impl)
    ref_mod = load(args.ref, "ref") if args.ref else None

    worst = 0
    for spec in args.geom:
        parts = spec.split(":")
        B, S_q, S_kv, H = (int(x) for x in parts[:4])
        causal = len(parts) < 5 or parts[4] != "0"
        q, k, v, do = make_inputs(B, S_q, S_kv, H, dtype, args.seed)
        lse, delta = mod._stats_npu(q, k, v, do, causal)
        outs = []
        for rep in range(args.reps):
            outs.append(run_once(mod, q, k, v, do, lse, delta, B, S_q, S_kv, H,
                                 causal, not args.no_fast, dtype))
        dq, dk, dv = outs[0]
        nan_k = int((~torch.isfinite(dk.float())).sum())
        nan_v = int((~torch.isfinite(dv.float())).sum())
        nan_q = int((~torch.isfinite(dq)).sum())
        same = all(torch.equal(bits(outs[0][i]), bits(outs[r][i]))
                   for r in range(1, len(outs)) for i in range(3))
        det = "SAME" if same else "DIFF"
        line = (f"[probe]{args.tag:10s} B={B} S_q={S_q} S_kv={S_kv} H={H} "
                f"causal={int(causal)} fast={int(not args.no_fast)} reps={args.reps} | "
                f"nonfinite dk={nan_k} dv={nan_v} dq={nan_q} | runs {det}"
                f" | crc dk={crc(dk)} dv={crc(dv)}")
        if nan_k:
            rows, tiles = nan_rows(dk)
            line += f"\n         dk bad rows n={len(rows)} tiles(tile->rowspan)={tiles}"
            worst = 1
        if args.golden:
            gdq, gdk, gdv, gdq_acc = mod.golden_bwd_kernel(
                q.cpu(), k.cpu(), v.cpu(), do.cpu(), 192 ** -0.5, causal, dtype)
            atol, rtol = 5e-3, 1.6e-2
            ok = []
            for name, got, gold in (("dk", dk, gdk), ("dv", dv, gdv)):
                a = got.float().cpu()
                b = gold.float().cpu()
                err = (a - b).abs().max().item()
                tol = atol + rtol * b.abs().max().item()
                ok.append((name, err, tol, err <= tol))
            a = dq.cpu()
            b = gdq_acc
            err = (a - b).abs().max().item()
            tol = atol + rtol * b.abs().max().item()
            ok.append(("dq", err, tol, err <= tol))
            line += " | golden " + " ".join(
                f"{n} err={e:.3g}/tol={t:.3g}{'OK' if p else 'BAD'}" for n, e, t, p in ok)
            if not all(p for *_, p in ok):
                worst = max(worst, 2)
        if ref_mod is not None:
            rq, rk, rv = run_once(ref_mod, q, k, v, do, lse, delta, B, S_q, S_kv, H,
                                  causal, not args.no_fast, dtype)
            msg = []
            for name, got, gold in (("dk", dk, rk), ("dv", dv, rv)):
                eq = torch.equal(bits(got), bits(gold))
                msg.append(f"{name}={'SAME' if eq else 'ulp=' + str(max_ulp(got, gold))}")
            dq_eq = torch.equal(dq.cpu(), rq.cpu())
            msg.append(f"dq={'SAME' if dq_eq else 'rel=' + format(float(((dq.cpu() - rq.cpu()).abs().max() / max(float(rq.cpu().abs().max()), 1e-30)).item()), '.2e')}")
            line += " | vs-ref " + " ".join(msg)
            if not (torch.equal(bits(dk), bits(rk)) and torch.equal(bits(dv), bits(rv))):
                worst = max(worst, 3)
        print(line, flush=True)
    return worst


if __name__ == "__main__":
    sys.exit(main())
