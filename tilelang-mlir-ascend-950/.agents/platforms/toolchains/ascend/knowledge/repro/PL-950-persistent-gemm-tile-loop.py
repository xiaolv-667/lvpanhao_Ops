"""PL-950-persistent-gemm-tile-loop -- minimal before/after repro.

First verified: TileLang ascend 0.1.15 / CANN 9.2.1, Ascend950PR_9579, 2026-11-30.
Origin: shared_expert_mlp-SharedExpertMLPFwdOp-20261130T060342Z (Stage 4 round 4;
down GEMM 369.2 -> 347.6 us, gate/up 738.4 -> 704.0 us, op 1107.6 -> 1051.6 us).

Fact: a GEMM tile loop pays a fixed cost ``c`` per (tile, K loop) -- pipeline
prologue + the L0C accumulator's fixpipe drain -- so ``grid = tiles`` pays it
once per tile.  ``grid = #Cube cores`` with ``pid = bid + w*cores`` and the
L1/L0C buffers declared OUTSIDE the task loop lets tile n+1's first fills and
first GEMM overlap tile n's drain: ``c`` is then paid once per block.  ``nsub``
(a short ``T.serial`` around the pipelined K loop) is not enough -- it leaves
only ``nsub-1`` overlap boundaries per block (origin: -2.7 % vs -5.1 %).

Run from a directory that is NOT the repository root:

    bash -c 'source .agents/platforms/toolchains/ascend/env-950pr.sh && \
             export TILELANG_CACHE_DIR=/tmp/tl-repro && \
             $TILEOPS_950PR_VENV/bin/python \
             .agents/platforms/toolchains/ascend/knowledge/repro/PL-950-persistent-gemm-tile-loop.py'

Asserts: both variants equal ``A @ B^T`` bit-for-bit (scheduling only) and the
persistent one is faster (measured ratio 0.919 on 112 tiles = 4.00 waves).
"""

import statistics
import time
import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T

M, N, K = 2048, 3584, 1024
BM, BN, BK, NS = 256, 256, 128, 3
CORES, DTYPE = 28, "bfloat16"
TILES = (M // BM) * (N // BN)  # 8 * 14 = 112 = 4.00 waves


def build(persistent):
    mt, grid = M // BM, TILES
    nblocks = CORES if persistent else grid

    @T.prim_func
    def main(A: T.Tensor((M, K), DTYPE), B: T.Tensor((N, K), DTYPE),
             C: T.Tensor((M, N), DTYPE)):
        with T.Kernel(nblocks) as bid:
            a1 = T.alloc_l1((BM, BK), DTYPE)
            b1 = T.alloc_l1((BN, BK), DTYPE)
            acc = T.alloc_l0c((BM, BN), "float32")
            T.annotate_buffer_versions({a1: NS, b1: NS})
            nlocal = T.max(T.ceildiv(grid - bid, nblocks), 0) if persistent else 1
            for w in T.serial(nlocal):
                pid = bid + w * nblocks if persistent else bid
                bx, by = pid // mt, pid % mt
                m0, n0 = by * BM, bx * BN
                for step in T.Pipelined(K // BK, num_stages=NS):
                    k0 = step * BK
                    T.copy(A[m0 : m0 + BM, k0 : k0 + BK], a1)
                    T.copy(B[n0 : n0 + BN, k0 : k0 + BK], b1)
                    T.gemm(a1, b1, acc, transpose_B=True, clear_accum=(step == 0))
                T.copy(acc, C[m0 : m0 + BM, n0 : n0 + BN])

    return tilelang.compile(main, target="ascend", out_idx=-1)


def timed(fn, a, b, reps=20):
    fn(a, b)
    torch.npu.synchronize()
    out, samples = None, []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn(a, b)
        torch.npu.synchronize()
        samples.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(samples[len(samples) // 2:]), out


def main():
    torch.manual_seed(0)
    a = torch.randn(M, K, dtype=torch.bfloat16).npu() * 0.1
    b = torch.randn(N, K, dtype=torch.bfloat16).npu() * 0.1
    want = (a.float() @ b.float().t()).to(torch.bfloat16)
    got, us = {}, {}
    for persistent in (False, True):
        us[persistent], got[persistent] = timed(build(persistent), a, b)
        diff = (got[persistent].float() - want.float()).abs().max().item()
        print(f"{'persistent' if persistent else 'grid=tiles':11s} "
              f"grid={CORES if persistent else TILES:3d}  {us[persistent]:8.1f} us  "
              f"max|d| vs fp32-ref = {diff:.3e}")
        assert diff <= 4e-2, diff
    same = (got[False].float() - got[True].float()).abs().max().item()
    ratio = us[True] / us[False]
    print(f"bit-identical max|d| = {same:.3e}, time ratio = {ratio:.3f}")
    assert same == 0.0, f"scheduling change altered the output ({same})"
    assert ratio < 1.0, "persistent grid slower on tiles > cores"
    print("[OK] persistent tile loop reproduces the GEMM bit-for-bit and is faster")

if __name__ == "__main__":
    main()
