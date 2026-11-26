#!/usr/bin/env python3
"""PL-950-decode-one-wave / VP-950-DECODE-ONE-WAVE repro.

Entries: PL-950-decode-one-wave (pattern), VP-950-DECODE-ONE-WAVE
(evidence row of task shared_expert_mlp-SharedExpertMLPFwdOp-20261126T105015Z).

First verified: TileLang ascend 0.1.15 + CANN 9.2.1 / Ascend950PR_9579 (dav-3510),
2026-11-26; origin_task shared_expert_mlp perf3 (Stage 4, M-region round).

Facts measured here (fused gated gate/up kernel, `mt = 1`, weights streamed once):

1. ``mt = 1`` means every weight row is read exactly once *whatever* the N tile
   is, so splitting N costs no HBM traffic -- only more resident blocks.  With
   12 blocks on 24 cores the kernel is stream-limited (12 x 116 GB/s); splitting
   S=1536 into 24 tiles of 64 lifts the aggregate rate and the kernel from
   26.97 to 24.66 us (-8.6%, msopprof Task Duration).
2. The split must NOT cross the Cube-core count: 32 blocks (2 waves) is much
   worse than 16 blocks (1 wave) at S=2048 -- measured 56.8 vs 45.7 us wall
   clock, i.e. +24%.  Hence the rule "smallest tile that still fits one wave".

The numbers printed here are wall clock (this repro is about the *ordering* and
the wave boundary, which are far larger than the wall-clock offset on this
shape); the adopted numbers of the task come from msopprof Task Duration.

Run from a directory that is NOT the repository root (the repo's own
``tilelang/`` source tree shadows the installed wheel), e.g. ``cd /tmp``:

    bash -c 'source .agents/platforms/toolchains/ascend/env-950pr.sh && \
             export TILELANG_CACHE_DIR=/tmp/tl-repro && \
             $TILEOPS_950PR_VENV/bin/python \
             .agents/platforms/toolchains/ascend/knowledge/repro/PL-950-decode-one-wave.py'
"""
import statistics
import time

import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T

VL = 64
CORES = 28


def gate_up_fused(m, s, k, bm, bn, bk, ns):
    half = bm // 2

    @T.prim_func
    def main(A: T.Tensor((m, k), "bfloat16"), W: T.Tensor((2 * s, k), "bfloat16"),
             O: T.Tensor((m, s), "bfloat16")):
        with T.Kernel((s // bn) * (m // bm)) as bid:
            m0, n0 = (bid % (m // bm)) * bm, (bid // (m // bm)) * bn
            a1 = T.alloc_l1((bm, bk), "bfloat16")
            bg = T.alloc_l1((bn, bk), "bfloat16")
            bu = T.alloc_l1((bn, bk), "bfloat16")
            cg = T.alloc_l0c((bm, bn), "float32")
            cu = T.alloc_l0c((bm, bn), "float32")
            T.annotate_buffer_versions({a1: ns, bg: ns, bu: ns})
            for step in T.Pipelined(k // bk, num_stages=ns):
                k0 = step * bk
                T.copy(A[m0 : m0 + bm, k0 : k0 + bk], a1)
                T.copy(W[n0 : n0 + bn, k0 : k0 + bk], bg)
                T.copy(W[s + n0 : s + n0 + bn, k0 : k0 + bk], bu)
                T.gemm(a1, bg, cg, transpose_B=True, clear_accum=(step == 0))
                T.gemm(a1, bu, cu, transpose_B=True, clear_accum=(step == 0))
            cv_g = T.alloc_shared((half, bn), "float32")
            cv_u = T.alloc_shared((half, bn), "float32")
            co = T.alloc_shared((half, bn), "bfloat16")
            T.dual_copy(cg, cv_g)
            T.dual_copy(cu, cv_u)
            with T.SimdVF():
                full = T.simd.pset(32)
                one = T.simd.vdup(T.float32(1), "float32", full)
                for r in T.serial(half):
                    for c in T.serial(bn // VL):
                        g = T.simd.vld(cv_g[r, c * VL])
                        u = T.simd.vld(cv_u[r, c * VL])
                        den = T.simd.vadd(one, T.simd.vexp(T.simd.vneg(g, full), full,
                                                           precision="ftz_true"), full)
                        y = T.simd.vdiv(T.simd.vmul(g, u, full), den, full,
                                        precision="ftz_true")
                        T.simd.vsts(co[r, c * VL],
                                    T.simd.vcvt(y, "bfloat16", round="ROUND_R",
                                                sat=False, part=0),
                                    full, dist="PK_B32")
            T.dual_copy(co, O[m0 : m0 + bm, n0 : n0 + bn])

    return tilelang.compile(main, target="ascend", out_idx=-1)


def median_us(fn, args, warmup=8, reps=12):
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


def one_wave_bn(n, cores=CORES):
    """The rule under test: smallest VL-multiple tile with n // bn <= cores."""
    for bn in (VL, 2 * VL, 4 * VL, 8 * VL):
        if n % bn == 0 and n // bn <= cores:
            return bn
    return None


# --- pure rule checks (no device) -------------------------------------------
assert one_wave_bn(1536) == 64          # 24 blocks
assert one_wave_bn(2048) == 128         # 16 blocks (64 -> 32 = 2 waves)
assert one_wave_bn(7168) == 256         # 28 blocks exactly
assert one_wave_bn(5120) == 256         # 20 blocks
assert one_wave_bn(18432) is None       # 36 blocks even at 512 -> ladder tops out
print("rule: S=1536 -> bn 64 (24 blk) | S=2048 -> bn 128 (16 blk) | "
      "H=7168 -> bn 256 (28 blk) | S=18432 -> no override")

# --- measured: finer N tile helps while it still fits one wave --------------
torch.manual_seed(0)
m = 32
for (S, K, pairs) in ((1536, 5120, (128, 64)), (2048, 7168, (64, 128))):
    a = torch.randn(m, K, dtype=torch.bfloat16).npu() * 0.1
    w = torch.randn(2 * S, K, dtype=torch.bfloat16).npu() * 0.02
    res = {}
    for bn in (128, 64):
        fn = gate_up_fused(m, S, K, m, bn, min(128, K), 3)
        res[bn] = median_us(fn, (a, w))
    small, big = pairs
    print(f"m=32 S={S} K={K}: bn=128 -> {res[128]:7.2f} us "
          f"({S // 128} blocks), bn=64 -> {res[64]:7.2f} us ({S // 64} blocks)")
    if S // 64 <= CORES:
        # 24 blocks beat 12 blocks: more streams, same weight traffic
        assert res[64] < 0.95 * res[128], (S, res)
    else:
        # 32 blocks = 2 waves: strictly worse than 16 blocks = 1 wave
        assert res[128] < 0.95 * res[64], (S, res)
print("[PASS] PL-950-decode-one-wave")
