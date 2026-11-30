"""Stage-wise SIMD micro-probe for the epilogue expression (debug ladder).

Stage 1: vld/vsts round trip (fp32)
Stage 2: fp32 -> bf16 cast (vcvt + NORM_B16 store)
Stage 3: scale*st - lse  (vmuls, vadd/vneg)
Stage 4: exp of stage 3
Stage 5: full p16 / dsT expression

Compare every stage against torch on the same input.
"""

import functools

import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T

_HN, _BM = 48, 64
_SCALE = 192 ** -0.5


@functools.lru_cache(maxsize=4)
def build():
    dt = "bfloat16"

    @T.prim_func
    def k(st: T.Tensor((_HN, _BM), "float32"), lse: T.Tensor((1, _BM), "float32"),
          o1: T.Tensor((_HN, _BM), "float32"), o2: T.Tensor((_HN, _BM), dt),
          o3: T.Tensor((_HN, _BM), "float32"), o4: T.Tensor((_HN, _BM), "float32"),
          o5: T.Tensor((_HN, _BM), dt)) -> None:
        with T.Kernel(1) as _:
            u = T.alloc_shared((_HN, _BM), "float32")
            l = T.alloc_shared((1, _BM), "float32")
            b = T.alloc_shared((_HN, _BM), dt)
            f = T.alloc_shared((_HN, _BM), "float32")
            T.copy(st, u)
            T.copy(lse, l)
            with T.SimdVF():
                m32 = T.simd.pset(32, "PAT_ALL")
                m16 = T.simd.pset(16, "PAT_ALL")
                for i in T.serial(_HN):
                    # stage 1 -- pure move
                    T.simd.vsts(f[i, 0], T.simd.vld(u[i, 0]), m32, dist="NORM_B32",
                                extent=_BM)
                    # stage 2 -- cast to bf16
                    T.simd.vsts(b[i, 0], T.simd.vcvt(T.simd.vld(u[i, 0]), dt,
                                                     round="ROUND_R"), m16,
                                dist="NORM_B16", extent=_BM)
                    # stage 3 -- st*scale - lse
                    x = T.simd.vmuls(T.simd.vld(u[i, 0]), _SCALE)
                    T.simd.vsts(f[i, 0], T.simd.vadd(x, T.simd.vneg(T.simd.vld(l[0, 0]))),
                                m32, dist="NORM_B32", extent=_BM)
                for i in T.serial(_HN):
                    x = T.simd.vmuls(T.simd.vld(u[i, 0]), _SCALE)
                    x = T.simd.vadd(x, T.simd.vneg(T.simd.vld(l[0, 0])))
                    T.simd.vsts(f[i, 0], T.simd.vexp(x), m32, dist="NORM_B32", extent=_BM)
            T.copy(f, o4)
            T.copy(f, o1)
            T.copy(b, o2)

    return tilelang.compile(k, target="ascend")


def main():
    k = build()
    torch.npu.set_device(0)
    g = torch.Generator().manual_seed(11)
    st = (torch.randn(_HN, _BM, generator=g) * 6.0).float()
    lse = -(torch.rand(1, _BM, generator=g) * 6.0 + 1.0).float()
    stn, lsen = st.npu(), lse.npu()
    o1 = torch.empty(_HN, _BM, dtype=torch.float32).npu()
    o2 = torch.empty(_HN, _BM, dtype=torch.bfloat16).npu()
    o3 = torch.empty(_HN, _BM, dtype=torch.float32).npu()
    o4 = torch.empty(_HN, _BM, dtype=torch.float32).npu()
    o5 = torch.empty(_HN, _BM, dtype=torch.bfloat16).npu()
    k(stn, lsen, o1, o2, o3, o4, o5)
    torch.npu.synchronize()
    ref3 = st * _SCALE - lse
    ref4 = torch.exp(ref3)
    for name, got, ref in (("s1 move", o1.cpu(), st),
                           ("s2 cast", o2.cpu().float(), st),
                           ("s3 sub", o3.cpu(), ref3),
                           ("s4 exp", o4.cpu(), ref4)):
        gap = (got.float() - ref.float()).abs().max().item()
        print(f"{name:9s} max|d|={gap:.3e}")
    print("s3 head:", o3.cpu()[0, :4].tolist(), "ref:", ref3[0, :4].tolist())
    print("s4 head:", o4.cpu()[0, :4].tolist(), "ref:", ref4[0, :4].tolist())


if __name__ == "__main__":
    main()
