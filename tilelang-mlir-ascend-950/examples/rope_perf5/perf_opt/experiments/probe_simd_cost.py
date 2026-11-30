"""Cost attribution of the rotate primitives (one launch, msopprof).

Runs ``REPS`` copies of a per-head sequence over a UB tile and reports the
captured ``Task Duration(us)`` plus a derived ns/iteration, so the marginal cost
of ``vselr`` / the widening loads / the pack store can be separated instead of
guessed.

    python probe_simd_cost.py --variant A          # prints us
and the wrapper ``run_cost.py`` drives msopprof around it.
"""

import argparse
import sys

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401

ROWS = 64          # rows in the UB tile
DIM = 256          # head pitch (gptj)
HEADS = 4
HALF = 32
REPS = 3           # repeats of the whole tile
DT = "float16"


def build(variant):
    cols = HEADS * DIM

    @T.prim_func
    def main(
        x: T.Tensor((ROWS, cols), DT),
        cs: T.Tensor((ROWS, 64), DT),
        sn: T.Tensor((ROWS, 64), DT),
        idx: T.Tensor((64,), "int32"),
        out: T.Tensor((ROWS, cols), DT),
    ) -> None:
        with T.Kernel(1) as bx:
            x_ub = T.alloc_shared((ROWS, cols), DT)
            cs_ub = T.alloc_shared((ROWS, 64), DT)
            sn_ub = T.alloc_shared((ROWS, 64), DT)
            ix_ub = T.alloc_shared((64,), "int32")
            T.copy(x, x_ub)
            T.copy(cs, cs_ub)
            T.copy(sn, sn_ub)
            T.copy(idx, ix_ub)
            with T.SimdVF():
                m32 = T.simd.update_mask(2 * HALF, 32)
                ix = T.simd.vld(ix_ub[0])
                acc = T.simd.alloc_local((1,), "float32")
                for rep in T.serial(REPS):
                    for i in T.serial(ROWS):
                        c2 = T.simd.vcvt(T.simd.vld(cs_ub[i, 0], dist="UNPK_B16"),
                                         "float32", part=0)
                        s2 = T.simd.vcvt(T.simd.vld(sn_ub[i, 0], dist="UNPK_B16"),
                                         "float32", part=0)
                        for h in T.serial(HEADS):
                            if variant == "A":      # current form: vselr
                                xv = T.simd.vcvt(
                                    T.simd.vld(x_ub[i, h * DIM], dist="UNPK_B16"),
                                    "float32", part=0)
                                xs = T.simd.vselr(xv, ix)
                                acc[0] = T.simd.vmul(xv, c2)
                                T.simd.vmula(acc[0], xs, s2)
                                T.simd.vsts(x_ub[i, h * DIM],
                                            T.simd.vcvt(acc[0], DT, part=0, sat=False),
                                            m32, "PK_B32")
                            elif variant == "B":    # no vselr (numerically meaningless)
                                xv = T.simd.vcvt(
                                    T.simd.vld(x_ub[i, h * DIM], dist="UNPK_B16"),
                                    "float32", part=0)
                                acc[0] = T.simd.vmul(xv, c2)
                                T.simd.vmula(acc[0], xv, s2)
                                T.simd.vsts(x_ub[i, h * DIM],
                                            T.simd.vcvt(acc[0], DT, part=0, sat=False),
                                            m32, "PK_B32")
                            elif variant == "C":    # vselr only (no arith/store)
                                xv = T.simd.vcvt(
                                    T.simd.vld(x_ub[i, h * DIM], dist="UNPK_B16"),
                                    "float32", part=0)
                                xs = T.simd.vselr(xv, ix)
                                acc[0] = T.simd.vmul(xs, c2)
                            elif variant == "D":    # arith only, no vselr, no store
                                xv = T.simd.vcvt(
                                    T.simd.vld(x_ub[i, h * DIM], dist="UNPK_B16"),
                                    "float32", part=0)
                                acc[0] = T.simd.vmul(xv, c2)
                                T.simd.vmula(acc[0], xv, s2)
                            elif variant == "E":    # load+arith+store, no vselr (B minus?)
                                xv = T.simd.vcvt(
                                    T.simd.vld(x_ub[i, h * DIM], dist="UNPK_B16"),
                                    "float32", part=0)
                                acc[0] = T.simd.vmul(xv, c2)
                                T.simd.vsts(x_ub[i, h * DIM],
                                            T.simd.vcvt(acc[0], DT, part=0, sat=False),
                                            m32, "PK_B32")
                            elif variant == "F":    # store only
                                xv = T.simd.vcvt(
                                    T.simd.vld(x_ub[i, h * DIM], dist="UNPK_B16"),
                                    "float32", part=0)
                                T.simd.vsts(x_ub[i, h * DIM],
                                            T.simd.vcvt(xv, DT, part=0, sat=False),
                                            m32, "PK_B32")
            T.copy(x_ub, out)

    return tilelang.compile(main, target="ascend", out_idx=[4])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="A")
    args = ap.parse_args()
    torch.manual_seed(0)
    x = torch.randn(ROWS, HEADS * DIM).to(torch.float16)
    cs = torch.randn(ROWS, 64).abs().to(torch.float16)
    sn = torch.randn(ROWS, 64).to(torch.float16)
    idx = (torch.arange(64) ^ 1).to(torch.int32)
    fn = build(args.variant)
    fn(x.npu(), cs.npu(), sn.npu(), idx.npu())
    torch.npu.synchronize()
    print(f"[ok] variant={args.variant}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
