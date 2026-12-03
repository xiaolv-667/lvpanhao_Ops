"""Build the self-contained final artifact from ``_baseline_r0.py``.

Single structural change, applied in file (no shim): the two GEMM factories
launch ``grid = min(tiles, 28)`` blocks and block ``bid`` walks the tiles
``bid, bid + 28, ...`` (persistent round-robin), with the L1/L0C buffers and the
epilogue buffers declared outside the task loop.  Everything else -- tiles,
K step, stages, fuse_silu, region dispatch, numerics -- is copied verbatim.

Usage::

    python make_final.py --src ../_baseline_r0.py --dst ../SharedExpertMLPFwdOp.py
"""

import argparse
import ast
from pathlib import Path

HERE = Path(__file__).resolve().parent
PERF_OPT = HERE.parent

OLD_GEMM = '''def _gemm_nt_program(m, n, k, dtype, out_dtype, block_m, block_n, block_k,
                     num_stages, split_k):
    """``C[m, n] = A[m, k] @ B[n, k]^T``; split_k > 1 emits fp32 partials."""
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

    @T.prim_func
    def gemm_nt(
        A: T.Tensor((m, k), dtype),
        B: T.Tensor((n, k), dtype),
        C: T.Tensor(out_shape, out_dtype_),
    ):
        with T.Kernel(grid) as bid:
            bx = bid // (mt * split_k)  # n tile: slow axis
            by = bid % (mt * split_k) // split_k  # m tile: fast axis (A panel in L2)
            bz = bid % split_k  # split-K slice: fastest
            m0 = by * block_m
            n0 = bx * block_n
            am = block_m if exact_m else T.min(m - m0, block_m)
            an = block_n if exact_n else T.min(n - n0, block_n)

            a1 = T.alloc_l1((block_m, block_k), dtype)
            b1 = T.alloc_l1((block_n, block_k), dtype)
            c0 = T.alloc_l0c((block_m, block_n), "float32")
            T.annotate_buffer_versions({a1: num_stages, b1: num_stages})

            for step in T.Pipelined(k_slice, num_stages=num_stages):
                k0 = (bz * k_slice + step) * block_k
                T.copy(A[m0 : m0 + am, k0 : k0 + block_k], a1[:am, :])
                T.copy(B[n0 : n0 + an, k0 : k0 + block_k], b1[:an, :])
                T.gemm(a1, b1, c0, transpose_B=True, clear_accum=(step == 0))

            # fixpipe store: the source region is the whole accumulator, only the
            # destination is truncated (an M-truncated L0C source region makes the
            # backend derive the row pitch from the region -- TRAP-950-l0c-region-
            # store-stride).
            if split_k == 1:
                T.copy(c0, C[m0 : m0 + am, n0 : n0 + an])
            else:
                T.copy(c0, C[bz, m0 : m0 + am, n0 : n0 + an])

    return gemm_nt
'''

NEW_GEMM = '''def _gemm_nt_program(m, n, k, dtype, out_dtype, block_m, block_n, block_k,
                     num_stages, split_k, persist=False):
    """``C[m, n] = A[m, k] @ B[n, k]^T``; split_k > 1 emits fp32 partials.

    ``persist`` (R6, prefill band): launch ``PERSIST_CORES`` blocks and let block
    ``bid`` walk the tiles ``bid, bid + PERSIST_CORES, ...``.  The buffers are
    declared outside the task loop, so tile n+1's first L1 fills and first GEMM
    overlap tile n's fixpipe drain -- the per-tile fixed cost that a
    ``grid = tiles`` launch pays on every tile (CONST-950-gemm-per-tile-floor)
    is then paid once per block instead of once per tile, and the inter-wave
    dispatch gaps disappear.  Only for ``tiles > PERSIST_CORES`` (a persistent
    grid with no second task is pure overhead, PL-950-persistent-grid-round-
    robin) and only on the unsplit path.
    """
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

            nlocal = T.max(T.ceildiv(grid - bid, nblocks), 0) if persist else 1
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

                # fixpipe store: the source region is the whole accumulator, only
                # the destination is truncated (an M-truncated L0C source region
                # makes the backend derive the row pitch from the region --
                # TRAP-950-l0c-region-store-stride).
                if split_k == 1:
                    T.copy(c0, C[m0 : m0 + am, n0 : n0 + an])
                else:
                    T.copy(c0, C[bz, m0 : m0 + am, n0 : n0 + an])

    return gemm_nt
'''

OLD_GU = '''def _gemm_nt_gate_up_program(m, s, k, dtype, block_m, block_n, block_k, num_stages):'''
NEW_GU = '''def _gemm_nt_gate_up_program(m, s, k, dtype, block_m, block_n, block_k, num_stages,
                             persist=False):'''

OLD_GU_BODY = '''    mt = _ceil_div(m, block_m)
    nt = _ceil_div(s, block_n)
    grid = nt * mt
    half = block_m // 2
    nchunk = block_n // VL

    @T.prim_func
    def gate_up_fused(
        A: T.Tensor((m, k), dtype),
        W: T.Tensor((2 * s, k), dtype),
        OUT: T.Tensor((m, s), dtype),
    ):
        with T.Kernel(grid) as bid:
            bx = bid // mt  # n tile: slow axis
            by = bid % mt  # m tile: fast axis
            m0 = by * block_m
            n0 = bx * block_n

            a1 = T.alloc_l1((block_m, block_k), dtype)
            bg = T.alloc_l1((block_n, block_k), dtype)
            bu = T.alloc_l1((block_n, block_k), dtype)
            cg = T.alloc_l0c((block_m, block_n), "float32")
            cu = T.alloc_l0c((block_m, block_n), "float32")
            T.annotate_buffer_versions({a1: num_stages, bg: num_stages, bu: num_stages})

            for step in T.Pipelined(k // block_k, num_stages=num_stages):
                k0 = step * block_k
                T.copy(A[m0 : m0 + block_m, k0 : k0 + block_k], a1)
                T.copy(W[n0 : n0 + block_n, k0 : k0 + block_k], bg)
                T.copy(W[s + n0 : s + n0 + block_n, k0 : k0 + block_k], bu)
                T.gemm(a1, bg, cg, transpose_B=True, clear_accum=(step == 0))
                T.gemm(a1, bu, cu, transpose_B=True, clear_accum=(step == 0))

            cv_g = T.alloc_shared((half, block_n), "float32")
            cv_u = T.alloc_shared((half, block_n), "float32")
            co = T.alloc_shared((half, block_n), dtype)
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
                            T.simd.vexp(T.simd.vneg(g, full), full, precision=SFU),
                            full,
                        )
                        y = T.simd.vdiv(num, den, full, precision=SFU)
                        T.simd.vsts(
                            co[r, c * VL],
                            T.simd.vcvt(y, dtype, round="ROUND_R", sat=False, part=0),
                            full,
                            dist="PK_B32",
                        )
            T.dual_copy(co, OUT[m0 : m0 + block_m, n0 : n0 + block_n])

    return gate_up_fused
'''

NEW_GU_BODY = '''    mt = _ceil_div(m, block_m)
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

            nlocal = T.max(T.ceildiv(grid - bid, nblocks), 0) if persist else 1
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
                                T.simd.vexp(T.simd.vneg(g, full), full, precision=SFU),
                                full,
                            )
                            y = T.simd.vdiv(num, den, full, precision=SFU)
                            T.simd.vsts(
                                co[r, c * VL],
                                T.simd.vcvt(y, dtype, round="ROUND_R", sat=False, part=0),
                                full,
                                dist="PK_B32",
                            )
                T.dual_copy(co, OUT[m0 : m0 + block_m, n0 : n0 + block_n])

    return gate_up_fused
'''

OLD_BUILD_GEMM = '''    prog = _gemm_nt_program(m, n, k, dtype, out_dtype, block_m, block_n, block_k,
                            num_stages, split_k)
    return tilelang.compile(prog, target="ascend", out_idx=-1)'''
NEW_BUILD_GEMM = '''    grid = _ceil_div(m, block_m) * _ceil_div(n, block_n) * split_k
    persist = split_k == 1 and grid > PERSIST_CORES
    prog = _gemm_nt_program(m, n, k, dtype, out_dtype, block_m, block_n, block_k,
                            num_stages, split_k, persist=persist)
    return tilelang.compile(prog, target="ascend", out_idx=-1)'''

OLD_BUILD_GU = '''    prog = _gemm_nt_gate_up_program(m, s, k, dtype, block_m, block_n, block_k,
                                    num_stages)
    return tilelang.compile(prog, target="ascend", out_idx=-1)'''
NEW_BUILD_GU = '''    grid = _ceil_div(m, block_m) * _ceil_div(s, block_n)
    prog = _gemm_nt_gate_up_program(m, s, k, dtype, block_m, block_n, block_k,
                                    num_stages, persist=grid > PERSIST_CORES)
    return tilelang.compile(prog, target="ascend", out_idx=-1)'''

OLD_CORES = '''DECODE_MAX_TOKENS = 64
PREFILL_MIN_TOKENS = 128
CUBE_CORES = 28
'''
NEW_CORES = '''DECODE_MAX_TOKENS = 64
PREFILL_MIN_TOKENS = 128
CUBE_CORES = 28
# R6: a GEMM launch whose tile count exceeds the Cube-core count runs a
# persistent grid of ``PERSIST_CORES`` blocks instead of one block per tile.
PERSIST_CORES = 28
'''


def _sub(text, old, new, what):
    if text.count(old) != 1:
        raise SystemExit(f"anchor not found exactly once: {what} ({text.count(old)})")
    return text.replace(old, new)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(PERF_OPT / "_baseline_r0.py"))
    ap.add_argument("--dst", default=str(PERF_OPT / "SharedExpertMLPFwdOp.py"))
    args = ap.parse_args()

    text = Path(args.src).read_text()
    text = _sub(text, OLD_CORES, NEW_CORES, "PERSIST_CORES")
    text = _sub(text, OLD_GEMM, NEW_GEMM, "_gemm_nt_program")
    text = _sub(text, OLD_GU, NEW_GU, "_gemm_nt_gate_up_program head")
    text = _sub(text, OLD_GU_BODY, NEW_GU_BODY, "_gemm_nt_gate_up_program body")
    text = _sub(text, OLD_BUILD_GEMM, NEW_BUILD_GEMM, "_build_gemm")
    text = _sub(text, OLD_BUILD_GU, NEW_BUILD_GU, "_build_gate_up_fused")
    ast.parse(text)
    Path(args.dst).write_text(text)
    print(f"wrote {args.dst}")


if __name__ == "__main__":
    main()
