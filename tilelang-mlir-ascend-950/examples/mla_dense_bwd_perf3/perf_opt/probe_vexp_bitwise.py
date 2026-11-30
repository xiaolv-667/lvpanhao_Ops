"""Probe: is the SIMD (vector) exp bitwise-identical to the SIMT expf used today?

The Stage-4 kernel's epilogue computes ``p = exp(st*scale - lse)`` inside a
``T.SimtVF`` (scalar ``expf``); ``dk``/``dv`` must stay bit-identical to the
frozen production kernel, so the only admissible vectorisation of that arm is
one whose per-element results are bit-identical.  This probe evaluates the same
inputs twice -- once through ``T.exp`` inside ``T.SimtVF`` (the current path) and
once through ``T.simd.vexp`` (the vector path) -- and reports a bitwise count.

    cd examples/TileOPs && source ../mla_dense_bwd_perf3/perf_opt/env.sh
    python ../mla_dense_bwd_perf3/perf_opt/probe_vexp_bitwise.py
"""

import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T

_N = 4096
_DT = "float32"


import functools


@functools.lru_cache(maxsize=8)
def build():
    @T.prim_func
    def k(x: T.Tensor((_N,), _DT), y_simt: T.Tensor((_N,), _DT), y_simd: T.Tensor((_N,), _DT)) -> None:
        with T.Kernel(1) as _:
            u = T.alloc_shared((_N,), _DT)
            o = T.alloc_shared((_N,), _DT)
            T.copy(x, u)
            with T.SimtVF(threads=128):
                for i in T.Parallel(_N):
                    o[i] = T.exp(u[i])
            T.copy(o, y_simt)
            # SIMD: 64 fp32 lanes per vector register, 64 registers for 4096 elems
            with T.SimdVF():
                all64 = T.simd.pset(32, "PAT_ALL")
                for i in T.serial(_N // 64):
                    T.simd.vsts(o[i * 64], T.simd.vexp(T.simd.vld(u[i * 64])), all64,
                                extent=64)
            T.copy(o, y_simd)

    return tilelang.compile(k, target="ascend")


def main():
    k = build()
    torch.npu.set_device(0)
    gen = torch.Generator().manual_seed(7)
    # realistic range: st*scale - lse with st ~ N(0, D) * scale and lse <= 0
    x = (torch.randn(_N, generator=gen) * 8.0).float()
    x[:64] = torch.tensor([0.0, -0.0, 1e-30, -1e-30, 88.0, -88.0, 87.9, -87.9] + [0.5] * 56)
    xn = x.npu()
    ys = torch.empty(_N, dtype=torch.float32).npu()
    yd = torch.empty(_N, dtype=torch.float32).npu()
    k(xn, ys, yd)
    torch.npu.synchronize()
    a, b = ys.cpu(), yd.cpu()
    same = (a.view(torch.int32) == b.view(torch.int32))
    print(f"simt vs simd exp: bitwise={int(same.sum())}/{_N}  "
          f"max_abs_diff={float((a - b).abs().max()):.3e}")
    if not bool(same.all()):
        bad = (~same).nonzero().flatten()[:8]
        for i in bad.tolist():
            print(f"  idx {i}: x={x[i].item():.8g} simt={a[i].item():.8g} simd={b[i].item():.8g}")
    print("[VEXP_BITWISE_PASS]" if bool(same.all()) else "[VEXP_BITWISE_FAIL]")
    return 0 if bool(same.all()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
