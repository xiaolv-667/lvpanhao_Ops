"""Probe 3 -- separate `st*scale - lse` from `exp` inside the epilogue.

Probe 2 (`probe_stage_isolation.py`) localised the divergence to the **fp32
stage**: 4025/786432 elements differ by ~1 ulp *before* any narrowing
(`p16` then differs on 1/786432, `ds16` on 0).  A 1-ulp argument difference is
what a fused multiply-add produces, so this probe separates the two candidates:

    A. argument  `st*scale - lse`   : SIMT `(a*s)-b` vs SIMD `vmuls`+`vsub`
                                      vs SIMD `vaxpy` (fma)
    B. exp       `expf(x)` vs `vexp(x)` **on the identical SIMT argument**

Outputs (all fp32, bitwise-compared on the host):

    a_s  SIMT argument              p_expf  expf(a_s)      (SIMT arm)
    a_m  vmuls+vsub argument        p_vex  vexp(a_s)       (same input -> isolates exp)
    a_f  vaxpy (fma) argument       p_m     vexp(a_m)      (full mulsub chain)
    n_m  bf16 a_m                   p_f     vexp(a_f)      (full fma chain)

Usage:
    cd examples/TileOPs && source ../mla_dense_bwd_perf4/perf_opt/env.sh
    $PY ../mla_dense_bwd_perf4/perf_opt/probe_arg_vs_exp.py --dtype bfloat16
"""

import argparse
import sys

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
        lse: T.Tensor((rows, _BM), "float32"),     # type: ignore
        a_s: T.Tensor((rows, _BM), "float32"),     # type: ignore
        a_m: T.Tensor((rows, _BM), "float32"),     # type: ignore
        a_f: T.Tensor((rows, _BM), "float32"),     # type: ignore
        p_expf: T.Tensor((rows, _BM), "float32"),  # type: ignore
        p_vex: T.Tensor((rows, _BM), "float32"),   # type: ignore
        p_m: T.Tensor((rows, _BM), "float32"),     # type: ignore
        p_f: T.Tensor((rows, _BM), "float32"),     # type: ignore
        n_m: T.Tensor((rows, _BM), dtype),         # type: ignore
    ) -> None:
        with T.Kernel(1):
            st_u = T.alloc_shared((_HN, _BM), "float32")
            lse_u = T.alloc_shared((_HN, _BM), "float32")
            as_u = T.alloc_shared((_HN, _BM), "float32")
            am_u = T.alloc_shared((_HN, _BM), "float32")
            af_u = T.alloc_shared((_HN, _BM), "float32")
            pe_u = T.alloc_shared((_HN, _BM), "float32")
            pv_u = T.alloc_shared((_HN, _BM), "float32")
            pm_u = T.alloc_shared((_HN, _BM), "float32")
            pf_u = T.alloc_shared((_HN, _BM), "float32")
            nm_u = T.alloc_shared((_HN, _BM), dtype)
            for t in T.serial(tiles):
                r0 = t * _HN
                T.copy(st[r0:r0 + _HN, :], st_u)
                T.copy(lse[r0:r0 + _HN, :], lse_u)
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(_HN, _BM):
                        a = st_u[i, j] * scale - lse_u[i, j]
                        as_u[i, j] = a
                        pe_u[i, j] = T.exp(a)
                with T.SimdVF():
                    m = T.simd.pset(32, "PAT_ALL")
                    m16 = T.simd.pset(16, "PAT_ALL")
                    av = T.simd.alloc_local((1,), "float32")
                    for i in T.serial(_HN):
                        # A: the two argument spellings
                        av[0] = T.simd.vsub(
                            T.simd.vmuls(T.simd.vld(st_u[i, 0]), scale), 
                            T.simd.vld(lse_u[i, 0]))
                        T.simd.vsts(am_u[i, 0], av[0], m, "NORM_B32", extent=_BM)
                        # B: exp on the *identical* SIMT argument
                        T.simd.vsts(pv_u[i, 0], T.simd.vexp(T.simd.vld(as_u[i, 0])),
                                    m, "NORM_B32", extent=_BM)
                        # C: full mulsub chain
                        T.simd.vsts(pm_u[i, 0],
                                    T.simd.vexp(T.simd.vld(am_u[i, 0])),
                                    m, "NORM_B32", extent=_BM)
                        T.simd.vsts(nm_u[i, 0],
                                    T.simd.vcvt(T.simd.vexp(T.simd.vld(am_u[i, 0])),
                                                dtype, part=0, sat=False, mask=m16),
                                    m, "PK_B32", extent=_BM)
                with T.SimdVF():
                    m = T.simd.pset(32, "PAT_ALL")
                    qv = T.simd.alloc_local((1,), "float32")
                    for i in T.serial(_HN):
                        qv[0] = T.simd.vneg(T.simd.vld(lse_u[i, 0]))
                        T.simd.vaxpy(qv[0], T.simd.vld(st_u[i, 0]), scale)
                        T.simd.vsts(af_u[i, 0], qv[0], m, "NORM_B32", extent=_BM)
                        T.simd.vsts(pf_u[i, 0], T.simd.vexp(qv[0]),
                                    m, "NORM_B32", extent=_BM)
                T.copy(as_u, a_s[r0:r0 + _HN, :])
                T.copy(am_u, a_m[r0:r0 + _HN, :])
                T.copy(af_u, a_f[r0:r0 + _HN, :])
                T.copy(pe_u, p_expf[r0:r0 + _HN, :])
                T.copy(pv_u, p_vex[r0:r0 + _HN, :])
                T.copy(pm_u, p_m[r0:r0 + _HN, :])
                T.copy(pf_u, p_f[r0:r0 + _HN, :])
                T.copy(nm_u, n_m[r0:r0 + _HN, :])

    return tilelang.compile(main, target="ascend",
                            out_idx=[2, 3, 4, 5, 6, 7, 8, 9])


def make_data(tiles):
    rows = tiles * _HN
    g = torch.Generator().manual_seed(11)
    st = torch.empty(rows, _BM)
    lse = torch.empty(rows, _BM)
    scale = 192 ** -0.5
    for r0 in range(0, rows, 4096):
        r1 = min(r0 + 4096, rows)
        q = torch.randn(r1 - r0, 192, generator=g)
        k = torch.randn(_BM, 192, generator=g)
        s = q @ k.T * scale
        st[r0:r1] = s
        lse[r0:r1] = torch.logsumexp(s, dim=-1, keepdim=True)
    st[0, :] = lse[0, :] - torch.linspace(0.0, 120.0, _BM)
    st[1, :] = lse[1, :]
    st[2, :] = lse[2, :] - 88.0
    return st, lse


def cmp32(name, got, ref):
    bad = int((got.view(torch.int32) != ref.view(torch.int32)).sum())
    print(f"  {name:28s} bitwise {got.numel() - bad}/{got.numel()}  diff {bad}")
    if bad:
        idx = (got.view(torch.int32) != ref.view(torch.int32)).nonzero()[:3]
        for pos in idx:
            i, j = int(pos[0]), int(pos[1])
            print(f"      [{i},{j}] ref={ref[i, j].item()!r} got={got[i, j].item()!r}")
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--tiles", type=int, default=256)
    args = ap.parse_args()
    kernel = build(args.dtype, args.tiles)
    st, lse = make_data(args.tiles)
    out = kernel(st.npu(), lse.npu())
    torch.npu.synchronize()
    a_s, a_m, a_f, p_expf, p_vex, p_m, p_f, n_m = [t.cpu() for t in out]
    print(f"[{args.dtype}] {st.numel()} elements")
    n1 = cmp32("A argument: mulsub vs SIMT", a_m, a_s)
    n2 = cmp32("A argument: fma    vs SIMT", a_f, a_s)
    n3 = cmp32("B exp: vexp(same arg) vs expf", p_vex, p_expf)
    n4 = cmp32("C chain mulsub vs expf-chain", p_m, p_expf)
    n5 = cmp32("C chain fma    vs expf-chain", p_f, p_expf)
    bn = int((n_m.view(torch.int16) !=
              p_expf.to(torch.bfloat16).view(torch.int16)).sum())
    print(f"  narrowed mulsub vs bf16(expf chain) diff {bn}")
    print(f"[{'ARG_MULSUB' if n1 == 0 else ('ARG_FMA' if n2 == 0 else 'ARG_NEITHER')}] "
          f"exp={'SAME' if n3 == 0 else 'DIFF'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
