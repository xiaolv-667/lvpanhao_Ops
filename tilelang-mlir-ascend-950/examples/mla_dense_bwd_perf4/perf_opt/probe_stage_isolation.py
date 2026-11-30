"""Probe 2 -- which stage of the SIMD epilogue diverges from the SIMT path?

Probe 1 (`probe_simd_epilogue.py`) proved the narrowing *is* expressible
(`vcvt(part=0)` + `vsts(PK_B32)` + a 32-bit mask, dense, no sentinel left) and
bit-identical on 3072 synthetic elements.  On the real 4k shape, however,
`dk`/`dv` are **not** bitwise (44 654 / 36 561 cells out of tolerance).

This probe streams a realistic data volume (``--tiles`` x 48 x 64, real
q.k*scale - lse distribution) through *both* spellings and exposes the **fp32**
intermediate as well, so the divergence is localised:

    stage 1  st*scale - lse  ->  expf            (fp32, before any narrowing)
    stage 2  fp32 -> bf16/fp16 narrowing

If the fp32 columns match and the narrow columns do not, the convert is the
culprit; if the fp32 columns already differ, it is the argument/exp.

Usage:
    cd examples/TileOPs && source ../mla_dense_bwd_perf4/perf_opt/env.sh
    $PY ../mla_dense_bwd_perf4/perf_opt/probe_stage_isolation.py --dtype bfloat16
"""

import argparse
import sys
from pathlib import Path

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401

_HN, _BM = 48, 64


def build(dtype, tiles):
    scale = 192 ** -0.5
    rows = tiles * _HN

    @T.prim_func
    def main(
        st: T.Tensor((rows, _BM), "float32"),      # type: ignore
        dp: T.Tensor((rows, _BM), "float32"),      # type: ignore
        lse: T.Tensor((rows, _BM), "float32"),     # type: ignore
        dlt: T.Tensor((rows, _BM), "float32"),     # type: ignore
        p32_s: T.Tensor((rows, _BM), "float32"),   # type: ignore
        p32_m: T.Tensor((rows, _BM), "float32"),   # type: ignore
        q32_s: T.Tensor((rows, _BM), "float32"),   # type: ignore
        q32_m: T.Tensor((rows, _BM), "float32"),   # type: ignore
        p16_s: T.Tensor((rows, _BM), dtype),       # type: ignore
        p16_m: T.Tensor((rows, _BM), dtype),       # type: ignore
        ds_s: T.Tensor((rows, _BM), dtype),        # type: ignore
        ds_m: T.Tensor((rows, _BM), dtype),        # type: ignore
    ) -> None:
        with T.Kernel(1):
            st_u = T.alloc_shared((_HN, _BM), "float32")
            dp_u = T.alloc_shared((_HN, _BM), "float32")
            lse_u = T.alloc_shared((_HN, _BM), "float32")
            dlt_u = T.alloc_shared((_HN, _BM), "float32")
            p32s = T.alloc_shared((_HN, _BM), "float32")
            p32m = T.alloc_shared((_HN, _BM), "float32")
            q32s = T.alloc_shared((_HN, _BM), "float32")
            q32m = T.alloc_shared((_HN, _BM), "float32")
            p16s = T.alloc_shared((_HN, _BM), dtype)
            p16m = T.alloc_shared((_HN, _BM), dtype)
            dss = T.alloc_shared((_HN, _BM), dtype)
            dsm = T.alloc_shared((_HN, _BM), dtype)
            for t in T.serial(tiles):
                r0 = t * _HN
                T.copy(st[r0:r0 + _HN, :], st_u)
                T.copy(dp[r0:r0 + _HN, :], dp_u)
                T.copy(lse[r0:r0 + _HN, :], lse_u)
                T.copy(dlt[r0:r0 + _HN, :], dlt_u)
                # ---- reference: the frozen kernel's SIMT epilogue -----------
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(_HN, _BM):
                        p = T.exp(st_u[i, j] * scale - lse_u[i, j])
                        p32s[i, j] = p
                        q32s[i, j] = p * (dp_u[i, j] - dlt_u[i, j])
                        p16s[i, j] = T.cast(p, dtype)
                        dss[i, j] = T.cast(p * (dp_u[i, j] - dlt_u[i, j]), dtype)
                # ---- SIMD ---------------------------------------------------
                with T.SimdVF():
                    m = T.simd.pset(32, "PAT_ALL")
                    m16 = T.simd.pset(16, "PAT_ALL")
                    pv = T.simd.alloc_local((1,), "float32")
                    qv = T.simd.alloc_local((1,), "float32")
                    for i in T.serial(_HN):
                        pv[0] = T.simd.vexp(
                            T.simd.vsub(T.simd.vmuls(T.simd.vld(st_u[i, 0]), scale),
                                        T.simd.vld(lse_u[i, 0])))
                        qv[0] = T.simd.vmul(
                            pv[0], T.simd.vsub(T.simd.vld(dp_u[i, 0]),
                                               T.simd.vld(dlt_u[i, 0])))
                        T.simd.vsts(p32m[i, 0], pv[0], m, "NORM_B32", extent=_BM)
                        T.simd.vsts(q32m[i, 0], qv[0], m, "NORM_B32", extent=_BM)
                        T.simd.vsts(p16m[i, 0],
                                    T.simd.vcvt(pv[0], dtype, part=0, sat=False,
                                                mask=m16),
                                    m, "PK_B32", extent=_BM)
                        T.simd.vsts(dsm[i, 0],
                                    T.simd.vcvt(qv[0], dtype, part=0, sat=False,
                                                mask=m16),
                                    m, "PK_B32", extent=_BM)
                T.copy(p32s, p32_s[r0:r0 + _HN, :])
                T.copy(p32m, p32_m[r0:r0 + _HN, :])
                T.copy(q32s, q32_s[r0:r0 + _HN, :])
                T.copy(q32m, q32_m[r0:r0 + _HN, :])
                T.copy(p16s, p16_s[r0:r0 + _HN, :])
                T.copy(p16m, p16_m[r0:r0 + _HN, :])
                T.copy(dss, ds_s[r0:r0 + _HN, :])
                T.copy(dsm, ds_m[r0:r0 + _HN, :])

    return tilelang.compile(main, target="ascend",
                            out_idx=[4, 5, 6, 7, 8, 9, 10, 11])


def make_data(dtype, tiles):
    """Real q.k scores + their lse, real dP and delta, plus the corner rows."""
    rows = tiles * _HN
    g = torch.Generator().manual_seed(7)
    st = torch.empty(rows, _BM)
    lse = torch.empty(rows, _BM)
    dp = torch.empty(rows, _BM)
    dlt = torch.empty(rows, _BM)
    scale = 192 ** -0.5
    chunk = 4096
    for r0 in range(0, rows, chunk):
        r1 = min(r0 + chunk, rows)
        q = torch.randn(r1 - r0, 192, generator=g)
        k = torch.randn(_BM, 192, generator=g)
        s = q @ k.T * scale                      # (rows, 64) = q.k * scale
        l = torch.logsumexp(s, dim=-1, keepdim=True)   # per query row
        st[r0:r1] = s
        lse[r0:r1] = l
        do = torch.randn(r1 - r0, 128, generator=g)
        v = torch.randn(_BM, 128, generator=g)
        o = torch.randn(r1 - r0, 128, generator=g)
        dp[r0:r1] = do @ v.T
        dlt[r0:r1] = (o * do).sum(-1, keepdim=True)
    # corners: exp underflow, exp(0), expf boundary, dsT exactly 0
    st[0, :] = lse[0, :] - torch.linspace(0.0, 120.0, _BM)
    st[1, :] = lse[1, :]
    st[2, :] = lse[2, :] - 88.0
    dp[3, :] = dlt[3, :] + 1e-8
    return st, dp, lse, dlt


def cmp(name, got, ref, is_f32):
    if is_f32:
        diff = (got.view(torch.int32) != ref.view(torch.int32))
    else:
        diff = (got.view(torch.int16) != ref.view(torch.int16))
    bad = int(diff.sum())
    print(f"  {name:10s} bitwise {got.numel() - bad}/{got.numel()}  diff {bad}")
    if bad:
        idx = diff.nonzero()[:5]
        for pos in idx:
            i, j = int(pos[0]), int(pos[1])
            print(f"      [{i},{j}] ref={ref[i, j].item()!r} got={got[i, j].item()!r}")
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--tiles", type=int, default=256)
    ap.add_argument("--src-out", default="")
    args = ap.parse_args()
    dtype, tiles = args.dtype, args.tiles
    kernel = build(dtype, tiles)
    if args.src_out:
        Path(args.src_out).write_text(kernel.get_kernel_source())
    st, dp, lse, dlt = make_data(dtype, tiles)
    out = kernel(st.npu(), dp.npu(), lse.npu(), dlt.npu())
    torch.npu.synchronize()
    p32_s, p32_m, q32_s, q32_m, p16_s, p16_m, ds_s, ds_m = [t.cpu() for t in out]
    print(f"[{dtype}] stage isolation over {st.numel()} elements "
          f"({tiles} tiles x {_HN} x {_BM})")
    ok = True
    ok &= cmp("p32", p32_m, p32_s, True)
    ok &= cmp("q32", q32_m, q32_s, True)
    ok &= cmp("p16", p16_m, p16_s, False)
    ok &= cmp("ds16", ds_m, ds_s, False)
    print(f"[{'STAGE_IDENTICAL' if ok else 'STAGE_DIVERGES'}]")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
