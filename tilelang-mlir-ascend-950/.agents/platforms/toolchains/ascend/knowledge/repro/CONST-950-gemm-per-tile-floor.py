#!/usr/bin/env python3
"""CONST-950-gemm-per-tile-floor / VP-950-GEMM-PER-TILE-FLOOR repro.

Entropy: CONST-950-gemm-per-tile-floor (constant), VP-950-GEMM-PER-TILE-FLOOR
(evidence row of task shared_expert_mlp-SharedExpertMLPFwdOp-20261126T105015Z).

First verified: TileLang ascend 0.1.15 + CANN 9.2.1 / Ascend950PR_9579 (dav-3510),
2026-11-26; origin_task shared_expert_mlp perf3 (Stage 4, M-region round).

Fact: on 28 Cube cores a single output tile costs a fixed ``c`` us on top of its
K-loop time, and ``c`` does not depend on how many K steps the tile runs:

    T(k) = ceil(mt*nt/28) * (steps * s + c)

For the 256x256 / bk=128 down GEMM at m=4096, n=7168 (448 blocks = 16.00 waves,
s = 1.256 us per K step) the three measured points give c = 3.2-3.6 us, i.e. the
same order as the platform's per-block launch floor (2.7-3.0 us,
CONST-950-kernel-launch-floor-48blk) plus the fixpipe drain.

``c`` is *per (tile, K loop)*, not per block dispatch: making one block compute
two consecutive N tiles in a serial loop (``nsub=2``, half the blocks) changes
nothing (368.0 vs 368.9 us), and ``num_stages=2`` changes nothing either
(370.0 vs 369.4).  This is why the mid-size prefill case cannot be pushed
towards its compute floor by tiling: 3.3 us x 16 waves = 53 us of its 370 us
are this floor.

Wall clock is used here; the kernels are 210-690 us, so the host offset (<2 us)
is well under the asserted tolerance.

Run from a directory that is NOT the repository root:

    bash -c 'source .agents/platforms/toolchains/ascend/env-950pr.sh && \
             export TILELANG_CACHE_DIR=/tmp/tl-repro && \
             $TILEOPS_950PR_VENV/bin/python \
             .agents/platforms/toolchains/ascend/knowledge/repro/CONST-950-gemm-per-tile-floor.py'
"""
import statistics
import time

import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T

M, N, BM, BN, BK = 4096, 7168, 256, 256, 128
STEPS_PER_US = 2 * BM * BN * BK * 2 / 366e12 * 1e6  # 1.256 us at the measured 366 TF/s peak
WAVES = (M // BM) * (N // BN) // 28


def gemm(m, n, k, bm, bn, bk, ns, nsub=1):
    kt = k // bk
    mt, nto = m // bm, (n // bn) // nsub

    @T.prim_func
    def main(A: T.Tensor((m, k), "bfloat16"), B: T.Tensor((n, k), "bfloat16"),
             C: T.Tensor((m, n), "bfloat16")):
        with T.Kernel(nto * mt) as bid:
            bx, by = bid // mt, bid % mt
            m0 = by * bm
            a1 = T.alloc_l1((bm, bk), "bfloat16")
            b1 = T.alloc_l1((bn, bk), "bfloat16")
            c0 = T.alloc_l0c((bm, bn), "float32")
            T.annotate_buffer_versions({a1: ns, b1: ns})
            for sub in T.serial(nsub):
                n0 = (bx * nsub + sub) * bn
                for step in T.Pipelined(kt, num_stages=ns):
                    k0 = step * bk
                    T.copy(A[m0 : m0 + bm, k0 : k0 + bk], a1)
                    T.copy(B[n0 : n0 + bn, k0 : k0 + bk], b1)
                    T.gemm(a1, b1, c0, transpose_B=True, clear_accum=(step == 0))
                T.copy(c0, C[m0 : m0 + bm, n0 : n0 + bn])

    return tilelang.compile(main, target="ascend", out_idx=-1)


def median_us(fn, args, warmup=6, reps=10):
    for _ in range(warmup):
        fn(*args)
    torch.npu.synchronize()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(*args)
        torch.npu.synchronize()
        ts.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(ts)


torch.manual_seed(0)
a = torch.randn(M, 4096, dtype=torch.bfloat16).npu() * 0.1
b = torch.randn(N, 4096, dtype=torch.bfloat16).npu() * 0.02

print(f"tile {BM}x{BN}x{BK}, blocks={(M // BM) * (N // BN)}, waves={WAVES}")
t = {}
for k in (1024, 2048, 4096):
    fn = gemm(M, N, k, BM, BN, BK, 3)
    t[k] = median_us(fn, (a[:, :k].contiguous(), b[:, :k].contiguous()))
    steps = k // BK
    print(f"  k={k:5d} steps={steps:3d} -> {t[k]:8.2f} us  "
          f"({t[k] / WAVES:6.2f} us/tile)")

# two-point solve for (per-step, per-tile-fixed)
s = (t[4096] - t[1024]) / (WAVES * (32 - 8))
c = t[1024] / WAVES - 8 * s
model = WAVES * (16 * s + c)
err = abs(model - t[2048]) / t[2048]
print(f"fit: per-step {s:.3f} us (peak model {STEPS_PER_US:.3f}), fixed {c:.2f} us/tile")
print(f"model k=2048 -> {model:.2f} us vs measured {t[2048]:.2f} us ({100 * err:+.2f}%)")
assert 2.0 <= c <= 6.0, c
assert err < 0.02, err

# the fixed cost is per (tile, K loop): two tiles per block does not remove it
fn2 = gemm(M, N, 2048, BM, BN, BK, 3, nsub=2)
t2 = median_us(fn2, (a[:, :2048].contiguous(), b[:, :2048].contiguous()))
print(f"nsub=2 (half the blocks, same K loops) -> {t2:.2f} us vs nsub=1 {t[2048]:.2f} us")
assert abs(t2 - t[2048]) < 0.02 * t[2048], (t2, t[2048])

fn3 = gemm(M, N, 2048, BM, BN, BK, 2)
t3 = median_us(fn3, (a[:, :2048].contiguous(), b[:, :2048].contiguous()))
print(f"num_stages=2 -> {t3:.2f} us vs ns=3 {t[2048]:.2f} us (shallower prologue does not help)")
assert abs(t3 - t[2048]) < 0.02 * t[2048], (t3, t[2048])
print("[PASS] CONST-950-gemm-per-tile-floor")
