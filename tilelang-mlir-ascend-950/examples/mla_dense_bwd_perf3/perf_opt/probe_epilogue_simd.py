"""Probe: SIMT vs SIMD form of the MLA-dense-bwd epilogue fast arm.

The epilogue of ``_bwd_kernel`` computes, on one AIV half tile ``(48, 64)``::

    p    = exp(st*scale - lse[j])
    p16  = bf16(p)
    dsT  = bf16(p * (dp - delta[j]))

Today it is a ``T.SimtVF(threads=128)`` loop (one scalar element per
instruction, ``float2`` at best); this probe evaluates the same expression with
the ``T.simd`` vector API and reports

1. **bitwise equality** of both produced tiles (the ``dk``/``dv`` contract), and
2. **per-tile cost** of each form, timed on device with a long serial loop.

    cd examples/TileOPs && source ../mla_dense_bwd_perf3/perf_opt/env.sh
    python ../mla_dense_bwd_perf3/perf_opt/probe_epilogue_simd.py [--repeat 512]
"""

import argparse
import functools

import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T

_HN, _BM = 48, 64           # one AIV's half tile (key rows, query rows)
_SCALE = 192 ** -0.5


@functools.lru_cache(maxsize=8)
def build(repeat: int):
    dt = "bfloat16"

    @T.prim_func
    def k(st: T.Tensor((_HN, _BM), "float32"), dp: T.Tensor((_HN, _BM), "float32"),
          lse: T.Tensor((1, _BM), "float32"), dlt: T.Tensor((1, _BM), "float32"),
          p_simt: T.Tensor((_HN, _BM), dt), ds_simt: T.Tensor((_HN, _BM), dt),
          p_simd: T.Tensor((_HN, _BM), dt), ds_simd: T.Tensor((_HN, _BM), dt)) -> None:
        with T.Kernel(1) as _:
            st_u = T.alloc_shared((_HN, _BM), "float32")
            dp_u = T.alloc_shared((_HN, _BM), "float32")
            lse_u = T.alloc_shared((1, _BM), "float32")
            dlt_u = T.alloc_shared((1, _BM), "float32")
            p16 = T.alloc_shared((_HN, _BM), dt)
            ds = T.alloc_shared((_HN, _BM), dt)
            T.copy(st, st_u)
            T.copy(dp, dp_u)
            T.copy(lse, lse_u)
            T.copy(dlt, dlt_u)
            # ---- current form: SIMT VF, one element per instruction ----------
            for _r in T.serial(repeat):
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(_HN, _BM):
                        p = T.exp(st_u[i, j] * _SCALE - lse_u[0, j])
                        p16[i, j] = T.cast(p, dt)
                        ds[i, j] = T.cast(p * (dp_u[i, j] - dlt_u[0, j]), dt)
            T.copy(p16, p_simt)
            T.copy(ds, ds_simt)
            # ---- candidate form: SIMD vector registers, 64 fp32 lanes --------
            with T.SimdVF():
                m32 = T.simd.pset(32, "PAT_ALL")
                m16 = T.simd.pset(16, "PAT_ALL")
                for _r in T.serial(repeat):
                    for i in T.serial(_HN):
                        x = T.simd.vmuls(T.simd.vld(st_u[i, 0]), _SCALE)
                        x = T.simd.vadd(x, T.simd.vneg(T.simd.vld(lse_u[0, 0])))
                        p = T.simd.vexp(x)
                        T.simd.vsts(p16[i, 0], T.simd.vcvt(p, dt, round="ROUND_R"), m16,
                                    dist="NORM_B16", extent=_BM)
                        d = T.simd.vadd(T.simd.vld(dp_u[i, 0]),
                                        T.simd.vneg(T.simd.vld(dlt_u[0, 0])))
                        T.simd.vsts(ds[i, 0], T.simd.vcvt(T.simd.vmul(p, d), dt,
                                                          round="ROUND_R"), m16,
                                    dist="NORM_B16", extent=_BM)
            T.copy(p16, p_simd)
            T.copy(ds, ds_simd)

    return tilelang.compile(k, target="ascend")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeat", type=int, default=512)
    args = ap.parse_args()
    k = build(args.repeat)
    torch.npu.set_device(0)
    g = torch.Generator().manual_seed(11)
    st = (torch.randn(_HN, _BM, generator=g) * 6.0).float()
    dp = (torch.randn(_HN, _BM, generator=g) * 1.5).float()
    lse = -(torch.rand(_HN and 1, _BM, generator=g) * 6.0 + 1.0).float()
    dlt = (torch.randn(1, _BM, generator=g) * 0.5).float()
    dev = dict(device="npu")
    a = [t.npu() for t in (st, dp, lse, dlt)]
    outs = [torch.empty(_HN, _BM, dtype=torch.bfloat16).npu() for _ in range(4)]
    k(*a, *outs)
    torch.npu.synchronize()
    p_simt, ds_simt, p_simd, ds_simd = [o.cpu() for o in outs]
    ok_p = torch.equal(p_simt.view(torch.int16), p_simd.view(torch.int16))
    ok_ds = torch.equal(ds_simt.view(torch.int16), ds_simd.view(torch.int16))
    print(f"p16 bitwise={ok_p}  dsT bitwise={ok_ds}")
    if not (ok_p and ok_ds):
        gp = (p_simt.float() - p_simd.float()).abs()
        gd = (ds_simt.float() - ds_simd.float()).abs()
        print(f"  max|dp|={float(gp.max()):.3e} bad={int((gp > 0).sum())} | "
              f"max|dds|={float(gd.max()):.3e} bad={int((gd > 0).sum())}")
    # timing: whole call = repeat * (SIMT form + SIMD form); report the split by
    # running each form alone through the same repeat count.
    import time
    for name, sel in (("simt", 0), ("simd", 1)):
        kern = build_single(sel, args.repeat)
        kern(*a, *outs)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            kern(*a, *outs)
        torch.npu.synchronize()
        per = (time.perf_counter() - t0) / 5
        print(f"{name}: {per * 1e3:.3f} ms / {args.repeat} iters = "
              f"{per / args.repeat * 1e6:.3f} us per tile")
    print("[EPILOGUE_SIMD_OK]" if (ok_p and ok_ds) else "[EPILOGUE_SIMD_MISMATCH]")
    return 0 if (ok_p and ok_ds) else 1


@functools.lru_cache(maxsize=8)
def build_single(sel: int, repeat: int):
    dt = "bfloat16"

    @T.prim_func
    def k(st: T.Tensor((_HN, _BM), "float32"), dp: T.Tensor((_HN, _BM), "float32"),
          lse: T.Tensor((1, _BM), "float32"), dlt: T.Tensor((1, _BM), "float32"),
          p16: T.Tensor((_HN, _BM), dt), ds: T.Tensor((_HN, _BM), dt)) -> None:
        with T.Kernel(1) as _:
            st_u = T.alloc_shared((_HN, _BM), "float32")
            dp_u = T.alloc_shared((_HN, _BM), "float32")
            lse_u = T.alloc_shared((1, _BM), "float32")
            dlt_u = T.alloc_shared((1, _BM), "float32")
            po = T.alloc_shared((_HN, _BM), dt)
            dso = T.alloc_shared((_HN, _BM), dt)
            T.copy(st, st_u)
            T.copy(dp, dp_u)
            T.copy(lse, lse_u)
            T.copy(dlt, dlt_u)
            if sel == 0:
                for _r in T.serial(repeat):
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(_HN, _BM):
                            p = T.exp(st_u[i, j] * _SCALE - lse_u[0, j])
                            po[i, j] = T.cast(p, dt)
                            dso[i, j] = T.cast(p * (dp_u[i, j] - dlt_u[0, j]), dt)
            else:
                with T.SimdVF():
                    m16 = T.simd.pset(16, "PAT_ALL")
                    for _r in T.serial(repeat):
                        for i in T.serial(_HN):
                            x = T.simd.vmuls(T.simd.vld(st_u[i, 0]), _SCALE)
                            x = T.simd.vadd(x, T.simd.vneg(T.simd.vld(lse_u[0, 0])))
                            p = T.simd.vexp(x)
                            T.simd.vsts(po[i, 0], T.simd.vcvt(p, dt, round="ROUND_R"), m16,
                                        dist="NORM_B16", extent=_BM)
                            d = T.simd.vadd(T.simd.vld(dp_u[i, 0]),
                                            T.simd.vneg(T.simd.vld(dlt_u[0, 0])))
                            T.simd.vsts(dso[i, 0], T.simd.vcvt(T.simd.vmul(p, d), dt,
                                                               round="ROUND_R"), m16,
                                        dist="NORM_B16", extent=_BM)
            T.copy(po, p16)
            T.copy(dso, ds)

    return tilelang.compile(k, target="ascend")


if __name__ == "__main__":
    raise SystemExit(main())
