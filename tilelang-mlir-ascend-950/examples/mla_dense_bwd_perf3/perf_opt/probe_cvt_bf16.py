"""Focused probe: fp32 -> bf16 narrowing store inside a SIMD_VF block.

The only unknown left for a vectorised epilogue is how ``vcvt`` narrowing plus
``vsts`` place 64 fp32 lanes into 64 bf16 lanes.  Each candidate below writes the
same (48,64) tile through a different (part, dist) combination; every output is
compared against torch's round-to-nearest-even bf16 cast.
"""

import functools

import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T

_HN, _BM = 48, 64


@functools.lru_cache(maxsize=4)
def build():
    dt = "bfloat16"

    @T.prim_func
    def k(x: T.Tensor((_HN, _BM), "float32"),
          o_a: T.Tensor((_HN, _BM), dt), o_b: T.Tensor((_HN, _BM), dt),
          o_c: T.Tensor((_HN, _BM), dt)) -> None:
        with T.Kernel(1) as _:
            u = T.alloc_shared((_HN, _BM), "float32")
            a = T.alloc_shared((_HN, _BM), dt)
            b = T.alloc_shared((_HN, _BM), dt)
            c = T.alloc_shared((_HN, _BM), dt)
            T.copy(x, u)
            with T.SimdVF():
                m32 = T.simd.pset(32, "PAT_ALL")
                m16 = T.simd.pset(16, "PAT_ALL")
                for i in T.serial(_HN):
                    v = T.simd.vld(u[i, 0])
                    # A: header recipe -- cvt(PART_EVEN, mask b32, no sat) -> vpack LOWER
                    cv1 = T.simd.vcvt(v, dt, mask=m32, round="ROUND_R", sat=False, part=0)
                    T.simd.vsts(a[i, 0], T.simd.vpack(cv1, 0), m16, dist="NORM_B16",
                                extent=_BM)
                    # B: same, but default (b16) mask on the cvt
                    cv2 = T.simd.vcvt(v, dt, round="ROUND_R", part=0)
                    T.simd.vsts(b[i, 0], T.simd.vpack(cv2, 0), m16, dist="NORM_B16",
                                extent=_BM)
                    # C: same as A but the HIGHER pack part
                    cv3 = T.simd.vcvt(v, dt, mask=m32, round="ROUND_R", sat=False, part=1)
                    T.simd.vsts(c[i, 0], T.simd.vpack(cv3, 0), m16, dist="NORM_B16",
                                extent=_BM)
            T.copy(a, o_a)
            T.copy(b, o_b)
            T.copy(c, o_c)

    return tilelang.compile(k, target="ascend")


def main():
    k = build()
    torch.npu.set_device(0)
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(_HN, _BM, generator=g) * 4.0).float()
    outs = [torch.empty(_HN, _BM, dtype=torch.bfloat16).npu() for _ in range(3)]
    k(x.npu(), *outs)
    torch.npu.synchronize()
    ref = x.to(torch.bfloat16)
    for name, o in zip("ABC", outs):
        got = o.cpu()
        same = int((got.view(torch.int16) == ref.view(torch.int16)).sum())
        gap = (got.float() - ref.float()).abs().max().item()
        print(f"{name}: bitwise={same}/{ref.numel()} max|d|={gap:.3e} got={got[0,:4].tolist()}")
    print(f"ref: {ref[0,:4].tolist()}")


if __name__ == "__main__":
    main()
