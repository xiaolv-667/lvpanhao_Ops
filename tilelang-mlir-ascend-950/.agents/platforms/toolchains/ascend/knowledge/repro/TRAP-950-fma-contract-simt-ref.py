"""TRAP-950-fma-contract-simt-ref: a bitwise rewrite must reproduce the fma.

First verified: TileLang ascend 0.1.15 / CANN 9.2.1 / Ascend950PR_9579.

A scalar reference written as `T.exp(st * scale - lse)` inside `T.SimtVF` is
compiled to a **contracted multiply-add** (`-ffp-contract=on`), so a vectorised
rewrite spelled `vmuls` then `vsub` differs from it by 1 ulp in ~0.5% of the
elements -- enough to break a `dk/dv` bitwise contract (44 654 wrong cells at
S=4096) even though `T.simd.vexp` is bit-identical to `expf`.  The fused
spelling `vaxpy(acc = -lse, st, scale)` reproduces the reference exactly.
Separates the stages on realistic data (`q.k*scale` + logsumexp, plus
exp-underflow / exp(0) / -88 corners) over 48x64 tiles.

Run: cd .agents/platforms/toolchains/ascend && source env-950pr.sh && \
     /workspace/venv-ascend950/bin/python knowledge/repro/TRAP-950-fma-contract-simt-ref.py
"""
import sys
import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401

HN, BM = 48, 64

def build(tiles):
    scale = 192 ** -0.5
    rows = tiles * HN

    @T.prim_func
    def main(
        st: T.Tensor((rows, BM), "float32"),      # type: ignore
        lse: T.Tensor((rows, BM), "float32"),     # type: ignore
        a_s: T.Tensor((rows, BM), "float32"),     # type: ignore
        a_m: T.Tensor((rows, BM), "float32"),     # type: ignore
        a_f: T.Tensor((rows, BM), "float32"),     # type: ignore
        p_e: T.Tensor((rows, BM), "float32"),     # type: ignore
        p_v: T.Tensor((rows, BM), "float32"),     # type: ignore
    ) -> None:
        with T.Kernel(1):
            st_u = T.alloc_shared((HN, BM), "float32")
            lse_u = T.alloc_shared((HN, BM), "float32")
            as_u, am_u, af_u = (T.alloc_shared((HN, BM), "float32") for _ in range(3))
            pe_u, pv_u = (T.alloc_shared((HN, BM), "float32") for _ in range(2))
            for t in T.serial(tiles):
                r0 = t * HN
                T.copy(st[r0:r0 + HN, :], st_u)
                T.copy(lse[r0:r0 + HN, :], lse_u)
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(HN, BM):
                        a = st_u[i, j] * scale - lse_u[i, j]
                        as_u[i, j] = a
                        pe_u[i, j] = T.exp(a)
                with T.SimdVF():
                    m = T.simd.pset(32, "PAT_ALL")
                    av = T.simd.alloc_local((1,), "float32")
                    fv = T.simd.alloc_local((1,), "float32")
                    for i in T.serial(HN):
                        T.simd.vsts(am_u[i, 0], T.simd.vsub(
                            T.simd.vmuls(T.simd.vld(st_u[i, 0]), scale),
                            T.simd.vld(lse_u[i, 0])), m, "NORM_B32", extent=BM)
                        fv[0] = T.simd.vneg(T.simd.vld(lse_u[i, 0]))
                        T.simd.vaxpy(fv[0], T.simd.vld(st_u[i, 0]), scale)
                        T.simd.vsts(af_u[i, 0], fv[0], m, "NORM_B32", extent=BM)
                        T.simd.vsts(pv_u[i, 0], T.simd.vexp(T.simd.vld(as_u[i, 0])),
                                    m, "NORM_B32", extent=BM)
                for ub, gm in ((as_u, a_s), (am_u, a_m), (af_u, a_f), (pe_u, p_e), (pv_u, p_v)):
                    T.copy(ub, gm[r0:r0 + HN, :])

    return tilelang.compile(main, target="ascend", out_idx=[2, 3, 4, 5, 6])

def make_data(tiles):
    rows, g, scale = tiles * HN, torch.Generator().manual_seed(11), 192 ** -0.5
    st, lse = torch.empty(rows, BM), torch.empty(rows, BM)
    for r0 in range(0, rows, 4096):
        r1 = min(r0 + 4096, rows)
        s = torch.randn(r1 - r0, 192, generator=g) @ torch.randn(BM, 192, generator=g).T * scale
        st[r0:r1], lse[r0:r1] = s, torch.logsumexp(s, dim=-1, keepdim=True)
    st[0], st[1], st[2] = lse[0] - torch.linspace(0.0, 120.0, BM), lse[1], lse[2] - 88.0
    return st, lse

def ndiff(got, ref):
    return int((got.view(torch.int32) != ref.view(torch.int32)).sum())

def main():
    tiles = 128
    st, lse = make_data(tiles)
    a_s, a_m, a_f, p_e, p_v = [t.cpu() for t in build(tiles)(st.npu(), lse.npu())]
    torch.npu.synchronize()
    n_mulsub, n_fma, n_exp = ndiff(a_m, a_s), ndiff(a_f, a_s), ndiff(p_v, p_e)
    n = st.numel()
    print(f"[{n} elements] A argument: mulsub diff {n_mulsub}, fma diff {n_fma}")
    print(f"exp: vexp(same argument) vs expf diff {n_exp}")
    assert n_mulsub > 0, "the unfused mul+sub spelling must differ from the SIMT reference"
    assert n_fma == 0, "the fused (vaxpy) spelling must be bit-identical"
    assert n_exp == 0, "vexp must be bit-identical to expf on the identical argument"
    print("[TRAP-950-fma-contract-simt-ref] OK")
    return 0
if __name__ == "__main__":
    sys.exit(main())
