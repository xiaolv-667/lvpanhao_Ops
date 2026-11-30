#!/usr/bin/env python3
"""Micro-probe: what does a *transposing* L1->L0 operand copy cost on this Cube?

The deployed kernel pays for exactly one such copy per iteration (dQ's A operand,
``asc_copy_l12l0a_transpose``) and the fill probes discovered that the L0B twin
(``asc_copy_l12l0b_transpose``) also exists.  Both are "free" inside the real
kernel only because MTE1 has slack there, which is an upper bound, not a price.
This probe prices them with a fixed instruction stream:

    for t in T.serial(ITERS):
        <copy the B operand: plain, or transposing>
        T.gemm(a_l0a, b_l0b, c_l0c, transpose_B=True, clear_accum=True)

Arms (identical GEMM shape M=96, N=192, K=64, bf16, identical L1 sources):

  ``b_plain``  B tile stored (N,K) -> ``asc_copy_l12l0b``            (NT path)
  ``b_trans``  B tile stored (K,N) -> ``asc_copy_l12l0b_transpose``   (same GEMM)
  ``a_plain``  A tile stored (M,K) -> ``asc_copy_l12l0a``             (no trans_A)
  ``a_trans``  A tile stored (K,M) -> ``asc_copy_l12l0a_transpose``   (trans_A=True)

Every arm issues the same number of DMA descriptors and the same mad; the only
difference is the operand copy flavour, so `time(arm) - time(plain twin)` is the
transposing copy's price per iteration.

Usage:  python design_probe_fill_transpose_cost.py [--iters 2000]
"""

import argparse
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401  -- registers torch.npu

M, N, K = 96, 192, 64  # the dK/dV/dQ GEMM extents of the deployed kernel
DT = "bfloat16"

ARMS = ("b_plain", "b_trans", "a_plain", "a_trans")


def build(arm, iters):
    @T.prim_func
    def main(
        src_nk: T.Tensor((N, K), DT),  # B stored (N, K)  -- the NT L1 tile
        src_kn: T.Tensor((K, N), DT),  # B stored (K, N)  -- the natural L1 tile
        src_mk: T.Tensor((M, K), DT),  # A stored (M, K)  -- K-major L0A source
        src_km: T.Tensor((K, M), DT),  # A stored (K, M)  -- MN-major L0A source
        out: T.Tensor((M, N), "float32"),
    ) -> None:
        with T.Kernel(1) as _bid:
            a_l1_mk = T.alloc_l1((M, K), DT)
            a_l1_km = T.alloc_l1((K, M), DT)
            b_l1_nk = T.alloc_l1((N, K), DT)
            b_l1_kn = T.alloc_l1((K, N), DT)
            a_l0 = T.alloc_l0a((M, K), DT)
            b_l0 = T.alloc_l0b((N, K), DT)
            c_l0 = T.alloc_l0c((M, N), "float32")

            T.copy(src_mk, a_l1_mk)
            T.copy(src_km, a_l1_km)
            T.copy(src_nk, b_l1_nk)
            T.copy(src_kn, b_l1_kn)
            # the non-timed operand is always loaded in plain form
            if arm.startswith("b"):
                T.copy(a_l1_mk, a_l0)
            for _t in T.serial(iters):
                if arm == "b_plain":
                    T.copy(b_l1_nk, b_l0)
                elif arm == "b_trans":
                    # explicit transpose: the source is natural (K, N)
                    T.copy(b_l1_kn, b_l0, transpose=True)
                elif arm == "a_plain":
                    T.copy(a_l1_mk, a_l0)
                    T.copy(b_l1_nk, b_l0)
                else:
                    T.copy(a_l1_km, a_l0, transpose=True)
                    T.copy(b_l1_nk, b_l0)
                T.gemm(a_l0, b_l0, c_l0, transpose_B=True, clear_accum=True)
            T.copy(c_l0, out)

    return tilelang.compile(main, target="ascend")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iters", type=int, default=2000)
    parser.add_argument("--repeat", type=int, default=5)
    args = parser.parse_args()

    torch.npu.set_device(0)
    gen = torch.Generator().manual_seed(0)
    shapes = {"src_nk": (N, K), "src_kn": (K, N), "src_mk": (M, K), "src_km": (K, M)}
    srcs = {name: torch.randn(shape, generator=gen).to(torch.bfloat16).npu()
            for name, shape in shapes.items()}
    out = torch.zeros((M, N), dtype=torch.float32).npu()

    results = {}
    for arm in ARMS:
        fn = build(arm, args.iters)
        args_ = (srcs["src_nk"], srcs["src_kn"], srcs["src_mk"], srcs["src_km"], out)
        fn(*args_)
        torch.npu.synchronize()
        best = float("inf")
        for _ in range(args.repeat):
            start = time.perf_counter()
            fn(*args_)
            torch.npu.synchronize()
            best = min(best, (time.perf_counter() - start) * 1e6)
        results[arm] = best
        print(f"[{arm:8s}] {best:9.1f} us total, {best / args.iters * 1e3:8.1f} ns/iter",
              flush=True)

    print("\n--- marginal price of the transposing operand copy ---")
    for plain, trans, what in (("b_plain", "b_trans", "L1->L0B (dK/dV B operand)"),
                               ("a_plain", "a_trans", "L1->L0A (dQ A operand, trans_A=True)")):
        d = results[trans] - results[plain]
        print(f"  {what:38s} plain {results[plain]:8.1f} us  trans {results[trans]:8.1f} us"
              f"  delta {d:+7.1f} us = {d / args.iters * 1e3:+7.2f} ns/iter"
              f"  ({(results[trans] / results[plain] - 1) * 100:+.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
