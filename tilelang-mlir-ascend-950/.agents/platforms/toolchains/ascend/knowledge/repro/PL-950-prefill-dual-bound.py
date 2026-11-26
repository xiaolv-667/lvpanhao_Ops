#!/usr/bin/env python3
"""PL-950-prefill-dual-bound / VP-950-PREFILL-DUAL-BOUND repro.

Entry: PL-950-prefill-dual-bound (pattern), VP-950-PREFILL-DUAL-BOUND
(evidence row of task shared_expert_mlp-SharedExpertMLPFwdOp-20261126T105015Z).

First verified: TileLang ascend 0.1.15 + CANN 9.2.1 / Ascend950PR_9579 (dav-3510),
2026-11-26; origin_task shared_expert_mlp perf3 (Stage 4, M-region round).

Fact: for a 16-bit NT GEMM on this platform the per-tile arithmetic intensity is

    AI = 2*bm*bn*bk / ((bm+bn)*bk*2) = bm*bn/(bm+bn)   [FLOP/B]

so with the L0C cap (a 256 KiB fp32 accumulator, i.e. bm*bn <= 65536, or
bm*bn <= 32768 for the two-accumulator fused gated epilogue) the best possible
AI is 128 FLOP/B.  The machine's balance point is L1-fill 2.87 TB/s x
128 FLOP/B = 367 TF/s, and the measured Cube peak is 366 TF/s -- the two pipes
are *equal*, so a prefill GEMM cannot be pushed by tile choice: every tile that
keeps AI = 128 (fused 256x128 and plain 256x256) lands in the same place, and
every narrower tile trades AI for block count and loses.

Measured here (m=4096, S=2048, k=7168 bf16 fused gate/up, 256 blocks):

    256x128 (AI 128, fill 1.88 GB)  and  128x256 (AI 128, fill 2.35 GB)
    are within a few percent of each other, both ~88-90% of the balance point.

Run from a directory that is NOT the repository root:

    bash -c 'source .agents/platforms/toolchains/ascend/env-950pr.sh && \
             export TILELANG_CACHE_DIR=/tmp/tl-repro && \
             $TILEOPS_950PR_VENV/bin/python \
             .agents/platforms/toolchains/ascend/knowledge/repro/PL-950-prefill-dual-bound.py'
"""
import statistics
import time

import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T

VL = 64
FILL_TB = 2.87   # TB/s aggregate L1 fill (CONST-950-gemm-mte2-burst)
PEAK_TF = 366.0  # measured Cube effective peak, TF/s


def ai(bm, bn):
    return bm * bn / (bm + bn)


def fill_gb(m, s, k, bm, bn):
    """Every block reads (bm + 2*bn) x k, blocks = (m/bm)*(s/bn)."""
    return (m // bm) * (s // bn) * (bm + 2 * bn) * k * 2 / 1e9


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


def median_us(fn, args, warmup=5, reps=8):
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


M, S, K = 4096, 2048, 7168
flops = 2 * M * 2 * S * K

# --- pure math: the L0C cap fixes AI = 128 FLOP/B ---------------------------
assert abs(ai(256, 128) - 128.0) < 1e-9        # fused pair, 2 accumulators
assert abs(ai(256, 256) - 128.0) < 1e-9        # plain single accumulator
assert ai(128, 128) == 64.0 and ai(256, 64) < 64.0   # narrower tiles lose
assert 256 * 128 * 4 * 2 <= 262144 and 256 * 256 * 4 <= 262144
assert 512 * 128 * 4 * 2 > 262144                    # what the cap forbids
fill_a, fill_b = fill_gb(M, S, K, 256, 128), fill_gb(M, S, K, 128, 256)
assert fill_a < fill_b, (fill_a, fill_b)
print(f"AI(256,128)=AI(256,256)=128 FLOP/B = balance point "
      f"({FILL_TB} TB/s x 128 = {FILL_TB * 128:.0f} TF/s ~ measured {PEAK_TF:.0f} TF/s)")
print(f"fill: (256,128) {fill_a:.2f} GB vs (128,256) {fill_b:.2f} GB")
print(f"floor: compute {flops / PEAK_TF / 1e12 * 1e6:.0f} us | "
      f"fill {fill_a * 1e3 / FILL_TB:.0f} us")

# --- measured: both AI=128 tiles land in the same place ---------------------
torch.manual_seed(0)
a = torch.randn(M, K, dtype=torch.bfloat16).npu() * 0.1
w = torch.randn(2 * S, K, dtype=torch.bfloat16).npu() * 0.02
t = {}
for bm, bn in ((256, 128), (128, 256)):
    fn = gate_up_fused(M, S, K, bm, bn, 128, 3)
    t[(bm, bn)] = median_us(fn, (a, w))
    tf = flops / t[(bm, bn)] / 1e6
    print(f"  {bm}x{bn}: {t[(bm, bn)]:8.2f} us  {tf:6.1f} TF/s "
          f"({100 * tf / PEAK_TF:.1f}% of the measured peak)")
r = max(t.values()) / min(t.values())
assert r < 1.05, t          # same balance point -> same time
assert max(t.values()) > flops / PEAK_TF / 1e12 * 1e6, t   # never beats the floor
print("[PASS] PL-950-prefill-dual-bound")
