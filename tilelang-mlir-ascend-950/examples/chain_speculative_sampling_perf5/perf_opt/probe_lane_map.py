"""Probe: which element->lane map do the two fold spellings produce, bit for bit?

One 8192-element fp32 tile is streamed to UB, then reduced to 128 per-thread
partial sums two ways -- ``T.SimtVF(threads=128)`` per-lane and ``T.SimdVF``
64-lane registers -- and both are written to GM for comparison against a numpy
reference that accumulates ``x[l], x[l+128], ...`` ascending in fp32.

Usage (cwd = examples/TileOPs, after sourcing env-950pr.sh):
  python probe_lane_map.py
"""

import sys

import numpy as np
import torch  # noqa: E402
import torch_npu  # noqa: F401,E402
import tilelang
import tilelang.ascend.language as T

TILE, THREADS = 8192, 128
PL = TILE // THREADS
BIND = T.simd._bind


def _emit_simd(x_ub, lane, zero):
    """SimdVF lane sums: 64-lane register per 64-thread group, Python-unrolled."""
    for g in range(THREADS // 64):
        v = zero
        for j in range(PL):
            v = BIND(T.simd.vadd(v, T.simd.vld(x_ub[j * THREADS + g * 64])))
        T.evaluate(T.simd.vsts(lane[g * 64], v))


def kern_simt():
    @T.prim_func
    def main(X: T.Tensor((TILE,), "float32"), Y: T.Tensor((THREADS,), "float32")):
        with T.Kernel(1):
            x_ub = T.alloc_shared((TILE,), "float32")
            lane = T.alloc_shared((THREADS,), "float32")
            T.copy(X, x_ub)
            with T.SimtVF(threads=THREADS):
                for l in T.Parallel(THREADS):
                    part = T.alloc_local((1,), "float32")
                    lv = T.alloc_local((4,), "float32")
                    part[0] = T.float32(0)
                    for j in T.serial(PL // 4):
                        for u in T.unroll(4):
                            lv[u] = x_ub[l + (j * 4 + u) * THREADS]
                        for u in T.unroll(4):
                            part[0] = part[0] + lv[u]
                    lane[l] = part[0]
            T.copy(lane, Y)

    return tilelang.compile(main, target="ascend", out_idx=[1])


def kern_simt_reduce():
    @T.prim_func
    def main(X: T.Tensor((TILE,), "float32"), S: T.Tensor((1,), "float32")):
        with T.Kernel(1):
            x_ub = T.alloc_shared((TILE,), "float32")
            T.copy(X, x_ub)
            with T.SimtVF(threads=THREADS):
                can = T.alloc_reducer((1,), "float32", op="sum")
                s = T.alloc_fragment((1,), "float32")
                T.reducer_init(can)
                for l in T.Parallel(THREADS):
                    part = T.alloc_local((1,), "float32")
                    part[0] = T.float32(0)
                    for j in T.serial(PL // 4):
                        for u in T.unroll(4):
                            part[0] = part[0] + x_ub[l + (j * 4 + u) * THREADS]
                    T.reducer_update(can[0], part[0])
                T.finalize_reducer(can, s)
                if T.get_thread_binding() == 0:
                    S[0] = s[0]

    return tilelang.compile(main, target="ascend", out_idx=[1])


def kern_simd_reduce():
    @T.prim_func
    def main(X: T.Tensor((TILE,), "float32"), S: T.Tensor((1,), "float32")):
        with T.Kernel(1):
            x_ub = T.alloc_shared((TILE,), "float32")
            lane = T.alloc_shared((THREADS,), "float32")
            T.copy(X, x_ub)
            with T.SimdVF():
                full = T.simd.pset(32)
                zero = T.simd.vdup(T.float32(0), "float32", full)
                _emit_simd(x_ub, lane, zero)
            with T.SimtVF(threads=THREADS):
                can = T.alloc_reducer((1,), "float32", op="sum")
                s = T.alloc_fragment((1,), "float32")
                T.reducer_init(can)
                for l in T.Parallel(THREADS):
                    T.reducer_update(can[0], lane[l])
                T.finalize_reducer(can, s)
                if T.get_thread_binding() == 0:
                    S[0] = s[0]

    return tilelang.compile(main, target="ascend", out_idx=[1])


def kern_simd():
    @T.prim_func
    def main(X: T.Tensor((TILE,), "float32"), Y: T.Tensor((THREADS,), "float32")):
        with T.Kernel(1):
            x_ub = T.alloc_shared((TILE,), "float32")
            lane = T.alloc_shared((THREADS,), "float32")
            T.copy(X, x_ub)
            with T.SimdVF():
                full = T.simd.pset(32)
                zero = T.simd.vdup(T.float32(0), "float32", full)
                _emit_simd(x_ub, lane, zero)
            T.copy(lane, Y)

    return tilelang.compile(main, target="ascend", out_idx=[1])


def main():
    rng = np.random.default_rng(3)
    x = rng.random(TILE, dtype=np.float32) * np.float32(0.5)
    ref = np.zeros(THREADS, dtype=np.float32)
    for l in range(THREADS):
        acc = np.float32(0)
        for k in range(PL):
            acc = np.float32(acc + x[l + k * THREADS])
        ref[l] = acc
    xt = torch.from_numpy(x).npu()
    got = {}
    for kind, build in (("simt", kern_simt), ("simd", kern_simd)):
        y = build()(xt)
        torch.npu.synchronize()
        got[kind] = y.cpu().numpy()
        same_ref = int((got[kind].view(np.int32) != ref.view(np.int32)).sum())
        print(f"{kind}: lane sums vs reference  diff={same_ref} "
              f"maxabs={np.abs(got[kind] - ref).max():.3g}")
    bad = int((got["simd"].view(np.int32) != got["simt"].view(np.int32)).sum())
    print(f"simd vs simt lane sums: diff={bad} maxabs={np.abs(got['simd'] - got['simt']).max():.3g}")
    red = {}
    for kind, build in (("simt", kern_simt_reduce), ("simd", kern_simd_reduce)):
        y = build()(xt)
        torch.npu.synchronize()
        red[kind] = y.cpu().numpy()[0]
        print(f"{kind}: block sum = {red[kind]!r}")
    rb = int((np.float32(red["simd"]).view(np.int32) != np.float32(red["simt"]).view(np.int32)))
    print(f"block sum bit-diff = {rb}")
    print(f"reference (fp64 exact) = {float(x.astype(np.float64).sum()):.6f}")
    return 0 if (bad == 0 and rb == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
