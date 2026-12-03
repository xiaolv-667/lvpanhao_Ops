"""Round-1 structural branch: persistent 28-block round-robin grid.

Single optimisation point per branch, selected by the two module flags:

* ``PERSIST_DOWN`` -- the down GEMM (``_gemm_nt_program``) runs ``grid = 28``
  blocks and block ``bid`` walks the tiles ``bid, bid + 28, ...``;
* ``PERSIST_GU``   -- the fused gate/up GEMM (``_gemm_nt_gate_up_program``) does
  the same.

Everything else (tiles, K step, stages, fuse_silu, region dispatch, numerics) is
byte-identical to the baseline artifact ``_baseline_r0.py`` (sha256
``3c5df0fd…``), which this module loads and patches: only the two
``@T.prim_func`` factories and their ``lru_cache`` builders are replaced.

Mechanism under test (PL-950-persistent-grid-round-robin): with ``grid = tiles``
every tile is its own block, so the block prologue/drain is serialised against
the next tile and the inter-wave dispatch gap is paid ``waves - 1`` times.
Declaring the L1/L0C buffers outside a per-block *task loop* lets tile n+1's
first loads and first GEMM overlap tile n's epilogue inside the same block.
"""

import functools
import importlib.util
from pathlib import Path

import tilelang
import tilelang.ascend.language as T

BASE_PATH = Path(__file__).with_name("_baseline_r0.py")
_SPEC = importlib.util.spec_from_file_location("se_mlp_base", BASE_PATH)
base = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(base)

PERSIST_CORES = 28
PERSIST_DOWN = True
PERSIST_GU = True
# Down-pass epilogue: stage L0C -> UB (bf16) -> GM instead of a direct
# L0C -> GM fixpipe store, so the accumulator is released after the (fast)
# on-chip read and the GM write overlaps the next task's K loop.
DOWN_STAGE_UB = False
DOWN_STAGE_VERSIONS = 2

VL = base.VL
L0C_BYTES = base.L0C_BYTES
L1_BYTES = base.L1_BYTES
ITEMSIZE = base.ITEMSIZE
UB_BYTES = base.UB_BYTES
_ceil_div = base._ceil_div
_clamp_block_m = base._clamp_block_m


# ---------------------------------------------------------------------------
# Persistent down / gate GEMM: same body, grid = 28, round-robin task index.
# ---------------------------------------------------------------------------
def _gemm_nt_program(m, n, k, dtype, out_dtype, block_m, block_n, block_k,
                     num_stages, split_k, persist=False):
    c_dtype = out_dtype or dtype
    mt = _ceil_div(m, block_m)
    nt = _ceil_div(n, block_n)
    k_tiles = k // block_k
    k_slice = k_tiles // split_k
    exact_m = m % block_m == 0
    exact_n = n % block_n == 0
    out_shape = (m, n) if split_k == 1 else (split_k, m, n)
    out_dtype_ = c_dtype if split_k == 1 else "float32"
    grid = nt * mt * split_k
    nblocks = PERSIST_CORES if persist else grid
    stage = DOWN_STAGE_UB and split_k == 1 and exact_m and exact_n

    @T.prim_func
    def gemm_nt(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((n, k), dtype),
        C: T.Tensor(out_shape, out_dtype_),
    ):
        with T.Kernel(nblocks) as bid:
            a1 = T.alloc_l1((block_m, block_k), dtype)
            b1 = T.alloc_l1((block_n, block_k), dtype)
            c0 = T.alloc_l0c((block_m, block_n), "float32")
            T.annotate_buffer_versions({a1: num_stages, b1: num_stages})
            cb = T.alloc_shared((block_m // 2, block_n), c_dtype) if stage else None
            if stage:
                T.annotate_buffer_versions({cb: DOWN_STAGE_VERSIONS})

            nlocal = (
                T.max(T.ceildiv(grid - bid, nblocks), 0) if persist else 1
            )
            for w in T.serial(nlocal):
                pid = bid + w * nblocks if persist else bid
                bx = pid // (mt * split_k)  # n tile: slow axis
                by = pid % (mt * split_k) // split_k  # m tile: fast axis
                bz = pid % split_k  # split-K slice: fastest
                m0 = by * block_m
                n0 = bx * block_n
                am = block_m if exact_m else T.min(m - m0, block_m)
                an = block_n if exact_n else T.min(n - n0, block_n)

                for step in T.Pipelined(k_slice, num_stages=num_stages):
                    k0 = (bz * k_slice + step) * block_k
                    T.copy(A[m0 : m0 + am, k0 : k0 + block_k], a1[:am, :])
                    T.copy(B[n0 : n0 + an, k0 : k0 + block_k], b1[:an, :])
                    T.gemm(a1, b1, c0, transpose_B=True, clear_accum=(step == 0))

                if stage:
                    T.dual_copy(c0, cb)
                    T.dual_copy(cb, C[m0 : m0 + block_m, n0 : n0 + block_n])
                elif split_k == 1:
                    T.copy(c0, C[m0 : m0 + am, n0 : n0 + an])
                else:
                    T.copy(c0, C[bz, m0 : m0 + am, n0 : n0 + an])

    return gemm_nt


def _gemm_nt_gate_up_program(m, s, k, dtype, block_m, block_n, block_k,
                             num_stages, persist=False):
    mt = _ceil_div(m, block_m)
    nt = _ceil_div(s, block_n)
    grid = nt * mt
    nblocks = PERSIST_CORES if persist else grid
    half = block_m // 2
    nchunk = block_n // VL

    @T.prim_func
    def gate_up_fused(
        A: T.Tensor((m, k), dtype),
        W: T.Tensor((2 * s, k), dtype),
        OUT: T.Tensor((m, s), dtype),
    ):
        with T.Kernel(nblocks) as bid:
            a1 = T.alloc_l1((block_m, block_k), dtype)
            bg = T.alloc_l1((block_n, block_k), dtype)
            bu = T.alloc_l1((block_n, block_k), dtype)
            cg = T.alloc_l0c((block_m, block_n), "float32")
            cu = T.alloc_l0c((block_m, block_n), "float32")
            cv_g = T.alloc_shared((half, block_n), "float32")
            cv_u = T.alloc_shared((half, block_n), "float32")
            co = T.alloc_shared((half, block_n), dtype)
            T.annotate_buffer_versions({a1: num_stages, bg: num_stages, bu: num_stages})

            nlocal = (
                T.max(T.ceildiv(grid - bid, nblocks), 0) if persist else 1
            )
            for w in T.serial(nlocal):
                pid = bid + w * nblocks if persist else bid
                bx = pid // mt  # n tile: slow axis
                by = pid % mt  # m tile: fast axis
                m0 = by * block_m
                n0 = bx * block_n

                for step in T.Pipelined(k // block_k, num_stages=num_stages):
                    k0 = step * block_k
                    T.copy(A[m0 : m0 + block_m, k0 : k0 + block_k], a1)
                    T.copy(W[n0 : n0 + block_n, k0 : k0 + block_k], bg)
                    T.copy(W[s + n0 : s + n0 + block_n, k0 : k0 + block_k], bu)
                    T.gemm(a1, bg, cg, transpose_B=True, clear_accum=(step == 0))
                    T.gemm(a1, bu, cu, transpose_B=True, clear_accum=(step == 0))

                T.dual_copy(cg, cv_g)
                T.dual_copy(cu, cv_u)
                with T.SimdVF():
                    full = T.simd.pset(32)
                    one = T.simd.vdup(T.float32(1), "float32", full)
                    for r in T.serial(half):
                        for c in T.serial(nchunk):
                            g = T.simd.vld(cv_g[r, c * VL])
                            u = T.simd.vld(cv_u[r, c * VL])
                            num = T.simd.vmul(g, u, full)
                            den = T.simd.vadd(
                                one,
                                T.simd.vexp(T.simd.vneg(g, full), full, precision=base.SFU),
                                full,
                            )
                            y = T.simd.vdiv(num, den, full, precision=base.SFU)
                            T.simd.vsts(
                                co[r, c * VL],
                                T.simd.vcvt(y, dtype, round="ROUND_R", sat=False, part=0),
                                full,
                                dist="PK_B32",
                            )
                T.dual_copy(co, OUT[m0 : m0 + block_m, n0 : n0 + block_n])

    return gate_up_fused


@functools.lru_cache(maxsize=None)
def _build_gemm(m, n, k, dtype, out_dtype, block_m, block_n, block_k, num_stages,
                split_k):
    block_m = _clamp_block_m(m, block_m)
    base._check_tiles(m, n, k, block_m, block_n, block_k, num_stages, split_k, dtype)
    grid = _ceil_div(m, block_m) * _ceil_div(n, block_n) * split_k
    persist = PERSIST_DOWN and split_k == 1 and grid > PERSIST_CORES
    prog = _gemm_nt_program(m, n, k, dtype, out_dtype, block_m, block_n, block_k,
                            num_stages, split_k, persist=persist)
    return tilelang.compile(prog, target="ascend", out_idx=-1)


@functools.lru_cache(maxsize=32)
def _build_gate_up_fused(m, s, k, dtype, block_m, block_n, block_k, num_stages):
    block_m = _clamp_block_m(m, block_m)
    grid = _ceil_div(m, block_m) * _ceil_div(s, block_n)
    if not (PERSIST_GU and grid > PERSIST_CORES):
        return _ORIG_BUILD_GU(m, s, k, dtype, block_m, block_n, block_k, num_stages)
    # Same preconditions the baseline builder enforces (exact tiles, VL-wide
    # epilogue chunks, L0C / L1 / UB budgets).
    for cond, msg in (
        (m % block_m == 0 and s % block_n == 0 and k % block_k == 0,
         f"fused gate/up epilogue needs exact tiles: m={m} s={s} k={k} "
         f"block=({block_m},{block_n},{block_k})"),
        (block_n % VL == 0,
         f"the gated epilogue walks VL={VL}-wide column chunks: block_n={block_n}"),
        (2 * block_m * block_n * 4 <= L0C_BYTES,
         f"L0C overflow: 2 x {block_m}x{block_n} fp32 accumulators = "
         f"{2 * block_m * block_n * 4} > {L0C_BYTES}"),
        ((block_m + 2 * block_n) * block_k * ITEMSIZE[dtype] * num_stages <= L1_BYTES,
         f"L1 overflow: {(block_m + 2 * block_n) * block_k * ITEMSIZE[dtype] * num_stages}"
         f" > {L1_BYTES}"),
        ((2 * block_m * block_n * 4) // 2 + (block_m * block_n * ITEMSIZE[dtype]) // 2
         <= UB_BYTES, "UB footprint over budget"),
    ):
        if not cond:
            raise ValueError(msg)
    prog = _gemm_nt_gate_up_program(m, s, k, dtype, block_m, block_n, block_k,
                                    num_stages, persist=True)
    return tilelang.compile(prog, target="ascend", out_idx=-1)


# Patch only the two factories the kernel class reaches through module globals.
_ORIG_BUILD_GU = base._build_gate_up_fused
base._gemm_nt_program = _gemm_nt_program
base._gemm_nt_gate_up_program = _gemm_nt_gate_up_program
base._build_gemm = _build_gemm
base._build_gate_up_fused = _build_gate_up_fused

SharedExpertMLPKernel = base.SharedExpertMLPKernel
build_kernel = base.build_kernel


def main():
    base.main()


if __name__ == "__main__":
    main()
