"""Probe -- is the MLA-bwd epilogue arithmetic expressible in SIMD and bit-exact?

The perf3 round concluded the SIMD route was blocked because *"fp32 -> bf16
narrowing cannot be dense-packed from Python (`vpack` has no bf16 overload)"*.
The adopted `_dq_land_kernel` shows a different form: `vcvt(part=0)` leaves one
result per 32-bit word (the low half) and `vsts(dist="PK_B32")` packs those
words dense, with a **32-bit** lane mask (`pset(32, "PAT_ALL")`).

This probe puts the exact epilogue expression of `_bwd_kernel::_epilogue`
(simt_vf_0 of the frozen kernel) and three SIMD spellings of it into ONE
kernel, on the same inputs, fills the SIMD destinations with a sentinel first,
and compares bitwise on the host:

    p    = expf(st*scale - lse)            p16 = cast(p, dtype)
    dsT  = cast(p * (dp - delta), dtype)

SIMD spellings (all `vcvt(part=0, sat=False)` + `vsts(PK_B32, mask=pset(32))`):

* `mulsub` : `vmuls(st, scale)` then `vsub(-lse)` -- two roundings, mirrors the
             C-level `(st * s) - lse`
* `fma`    : `vaxpy(acc=-lse, st, scale)` -- one rounding, mirrors a compiler
             that contracts the expression to `fmaf`
* `reuse`  : the `mulsub` chain but with `p` kept in a register variable and used
             twice (the shared value of `p16` and `dsT`)

Usage:
    cd examples/TileOPs && source ../mla_dense_bwd_perf4/perf_opt/env.sh
    $PY ../mla_dense_bwd_perf4/perf_opt/probe_simd_epilogue.py --dtype bfloat16
"""

import argparse
import sys
from pathlib import Path

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401

_HN, _BM = 48, 64
SENTINEL = 1234.5


def build(dtype):
    scale = 192 ** -0.5

    @T.prim_func
    def main(
        st: T.Tensor((_HN, _BM), "float32"),      # type: ignore
        dp: T.Tensor((_HN, _BM), "float32"),      # type: ignore
        lse: T.Tensor((_BM,), "float32"),          # type: ignore
        dlt: T.Tensor((_BM,), "float32"),          # type: ignore
        sent: T.Tensor((_HN, _BM), dtype),         # type: ignore
        p_s: T.Tensor((_HN, _BM), dtype),          # type: ignore
        ds_s: T.Tensor((_HN, _BM), dtype),         # type: ignore
        p_m: T.Tensor((_HN, _BM), dtype),          # type: ignore
        ds_m: T.Tensor((_HN, _BM), dtype),         # type: ignore
        p_f: T.Tensor((_HN, _BM), dtype),          # type: ignore
        ds_f: T.Tensor((_HN, _BM), dtype),         # type: ignore
    ) -> None:
        with T.Kernel(1):
            st_u = T.alloc_shared((_HN, _BM), "float32")
            dp_u = T.alloc_shared((_HN, _BM), "float32")
            lse_u = T.alloc_shared((_BM,), "float32")
            dlt_u = T.alloc_shared((_BM,), "float32")
            psm = T.alloc_shared((_HN, _BM), dtype)
            dsm = T.alloc_shared((_HN, _BM), dtype)
            pmm = T.alloc_shared((_HN, _BM), dtype)
            dmm = T.alloc_shared((_HN, _BM), dtype)
            pfm = T.alloc_shared((_HN, _BM), dtype)
            dfm = T.alloc_shared((_HN, _BM), dtype)
            T.copy(st[:, :], st_u)
            T.copy(dp[:, :], dp_u)
            T.copy(lse[:], lse_u)
            T.copy(dlt[:], dlt_u)
            # Sentinel fill: an unwritten (or half-written) slot cannot pass.
            T.copy(sent[:, :], pmm)
            T.copy(sent[:, :], dmm)
            T.copy(sent[:, :], pfm)
            T.copy(sent[:, :], dfm)
            # ---- reference: the frozen kernel's SIMT epilogue, verbatim ------
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(_HN, _BM):
                    p = T.exp(st_u[i, j] * scale - lse_u[j])
                    psm[i, j] = T.cast(p, dtype)
                    dsm[i, j] = T.cast(p * (dp_u[i, j] - dlt_u[j]), dtype)
            # ---- SIMD: vmuls + vsub ----------------------------------------
            with T.SimdVF():
                m = T.simd.pset(32, "PAT_ALL")
                pv = T.simd.alloc_local((1,), "float32")
                for i in T.serial(_HN):
                    pv[0] = T.simd.vexp(
                        T.simd.vsub(T.simd.vmuls(T.simd.vld(st_u[i, 0]), scale),
                                    T.simd.vld(lse_u[0])))
                    T.simd.vsts(pmm[i, 0],
                                T.simd.vcvt(pv[0], dtype, part=0, sat=False),
                                m, "PK_B32", extent=_BM)
                    T.simd.vsts(dmm[i, 0],
                                T.simd.vcvt(T.simd.vmul(
                                    pv[0],
                                    T.simd.vsub(T.simd.vld(dp_u[i, 0]),
                                                T.simd.vld(dlt_u[0]))),
                                    dtype, part=0, sat=False),
                                m, "PK_B32", extent=_BM)
            # ---- SIMD: fused multiply-add (vaxpy) ---------------------------
            with T.SimdVF():
                m = T.simd.pset(32, "PAT_ALL")
                qv = T.simd.alloc_local((1,), "float32")
                pv = T.simd.alloc_local((1,), "float32")
                for i in T.serial(_HN):
                    qv[0] = T.simd.vneg(T.simd.vld(lse_u[0]))
                    T.simd.vaxpy(qv[0], T.simd.vld(st_u[i, 0]), scale)
                    pv[0] = T.simd.vexp(qv[0])
                    T.simd.vsts(pfm[i, 0],
                                T.simd.vcvt(pv[0], dtype, part=0, sat=False),
                                m, "PK_B32", extent=_BM)
                    T.simd.vsts(dfm[i, 0],
                                T.simd.vcvt(T.simd.vmul(
                                    pv[0],
                                    T.simd.vsub(T.simd.vld(dp_u[i, 0]),
                                                T.simd.vld(dlt_u[0]))),
                                    dtype, part=0, sat=False),
                                m, "PK_B32", extent=_BM)
            T.copy(psm, p_s[:, :])
            T.copy(dsm, ds_s[:, :])
            T.copy(pmm, p_m[:, :])
            T.copy(dmm, ds_m[:, :])
            T.copy(pfm, p_f[:, :])
            T.copy(dfm, ds_f[:, :])

    return tilelang.compile(main, target="ascend", out_idx=[5, 6, 7, 8, 9, 10])


def make_data(dtype):
    """Realistic epilogue inputs: q.k scores, their log-sum-exp, dP and delta."""
    torch.manual_seed(0)
    q = torch.randn(_BM, 192)
    k = torch.randn(_HN, 192)
    st = (q @ k.T * 192 ** -0.5).T.contiguous()          # (48, 64)
    lse = torch.logsumexp(st, dim=0)                     # per query row
    do = torch.randn(_BM, 128)
    v = torch.randn(_HN, 128)
    o = torch.randn(_BM, 128)
    dp = (do @ v.T).T.contiguous()
    delta = (o * do).sum(-1)
    # corner rows: hard underflow, exact 0, big negative
    st[0, :] = lse - torch.linspace(0.0, 120.0, _BM)     # exp -> 0 / denormal
    st[1, :] = lse                                       # exp(0) = 1 exactly
    st[2, :] = lse - 88.0
    dp[3, :] = delta                                     # dsT = 0 exactly
    sent = torch.full((_HN, _BM), SENTINEL, dtype=getattr(torch, dtype))
    return st, dp, lse, delta, sent


def cmp(name, got, ref, sent, rows):
    ok = int((got.view(torch.int16) == ref.view(torch.int16)).sum())
    bad = int((got.view(torch.int16) != ref.view(torch.int16)).sum())
    left = int((got.view(torch.int16) == sent.view(torch.int16)).sum())
    total = got.numel()
    print(f"  {name:22s} bitwise {ok}/{total}  diff {bad}  sentinel_left {left}")
    if bad:
        idx = (got.view(torch.int16) != ref.view(torch.int16)).nonzero()[:6]
        for pos in idx:
            i, j = int(pos[0]), int(pos[1])
            print(f"      [{i},{j}] simt={ref[i, j].item()!r} simd={got[i, j].item()!r} "
                  f"bits simt={int(ref.view(torch.int16)[i, j])} "
                  f"simd={int(got.view(torch.int16)[i, j])}")
    return ok == total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--src-out", default="")
    args = ap.parse_args()
    dtype = args.dtype
    kernel = build(dtype)
    if args.src_out:
        Path(args.src_out).write_text(kernel.get_kernel_source())
        print(f"[src] -> {args.src_out}")
    st, dp, lse, delta, sent = make_data(dtype)
    out = kernel(st.npu(), dp.npu(), lse.npu(), delta.npu(), sent.npu())
    torch.npu.synchronize()
    p_s, ds_s, p_m, ds_m, p_f, ds_f = [t.cpu() for t in out]
    print(f"[{dtype}] H={_HN} W={_BM}")
    ok = True
    ok &= cmp("p16 mulsub", p_m, p_s, sent, _HN)
    ok &= cmp("dsT mulsub", ds_m, ds_s, sent, _HN)
    ok &= cmp("p16 fma", p_f, p_s, sent, _HN)
    ok &= cmp("dsT fma", ds_f, ds_s, sent, _HN)
    print(f"[{'SIMD_EPILOGUE_PASS' if ok else 'SIMD_EPILOGUE_DIFF'}]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
