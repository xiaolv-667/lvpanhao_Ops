"""``band`` region kernel: one block per (batch, chunk, group, row-band).

For Q=256 / BL=128 a chunk has nlt = 2 row bands.  Instead of one block walking
the whole panel (v2), each block owns one band and writes *all* columns of its
own 128 rows, so the output partition stays disjoint:

  band 0 (rows 0..127):   diagonal band (0,0) + strictly-upper 128-tile -> zeros
  band 1 (rows 128..255): strictly-lower 128-tile (fixpipe) + diagonal band (1,1)

Read requests per chunk grow from 128 KB to 160 KB (C[lt] plus the B slices the
band needs; band 1 needs both B halves), but the block count doubles so that a
chunk that had fewer panels than the 28 Cube cores can fill the machine.

Pure duplication of the v2 body (no helper functions: the TVMScript parser does
not inline plain Python helpers into a ``@T.prim_func`` body).
"""

import functools
import os
import sys

import tilelang
import tilelang.ascend.language as T
import torch


def build(base, zs=8):
    _tile_shape = base._tile_shape
    fallback = base._ssd_chunk_coupling_kernel

    @functools.lru_cache(maxsize=32)
    def _factory(batch, num_chunks, n_groups, chunk_len, d_state, dtype):
        BL, _ = _tile_shape(chunk_len, d_state)
        if chunk_len // BL != 2:
            return fallback(batch, num_chunks, n_groups, chunk_len, d_state, dtype)
        Q, N, G = chunk_len, d_state, n_groups
        S = num_chunks * Q
        nlt = Q // BL
        grid = batch * num_chunks * n_groups * nlt
        c_shape = (batch, S, G, N)
        cb_shape = (batch, num_chunks, G, Q, Q)
        SB = BL // 2
        SH = BL // 4
        zh = zs

        @T.prim_func
        def main(
            C_mat: T.Tensor(c_shape, dtype),
            B_mat: T.Tensor(c_shape, dtype),
            cb: T.Tensor(cb_shape, dtype),
        ):
            with T.Kernel(grid) as bid:
                bcg = bid // nlt
                lt = bid % nlt
                bb = bcg // (num_chunks * G)
                cg = bcg % (num_chunks * G)
                bc = cg // G
                bg = cg % G

                cl1 = T.alloc_l1((BL, N), dtype)
                bl1a = T.alloc_l1((BL, N), dtype)
                bl1b = T.alloc_l1((BL, N), dtype)
                x0 = T.alloc_l0a((BL, N), dtype)
                y0 = T.alloc_l0b((BL, N), dtype)
                x1 = T.alloc_l0a((SB, N), dtype)
                y1 = T.alloc_l0b((SB, N), dtype)
                a1 = T.alloc_l0c((BL, BL), "float32")
                b0 = T.alloc_l0c((SB, SB), "float32")
                b1 = T.alloc_l0c((SB, SB), "float32")
                b2 = T.alloc_l0c((SB, SB), "float32")
                cvh = T.alloc_shared((SH, SB), "float32")
                coh = T.alloc_shared((SH, SB), dtype)
                zq = T.alloc_shared((zh, BL), dtype)
                zc = T.alloc_shared((zh, SB), dtype)

                sid = T.call_extern("int64", "asc_get_sub_block_id")
                cd = T.cast(sid, "int32") * SH

                T.copy(C_mat[bb, bc * Q + lt * BL : bc * Q + lt * BL + BL, bg, 0:N], cl1)
                T.copy(B_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], bl1a)
                T.copy(B_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], bl1b)

                if lt == 0:
                    # ---------------- band 0: rows/cols [0, BL) --------------
                    T.copy(cl1[0:SB, :], x1)
                    T.copy(bl1a[0:SB, :], y1)
                    T.gemm(x1, y1, b0, transpose_B=True, clear_accum=True)
                    T.dual_copy(b0, cvh)
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(SH, SB):
                            coh[i, j] = T.cast(
                                T.reinterpret(
                                    T.bitwise_and(
                                        T.reinterpret(cvh[i, j], "int32"),
                                        -T.cast((j - i) <= cd, "int32"),
                                    ),
                                    "float32",
                                ),
                                dtype,
                            )
                    T.dual_copy(coh, cb[bb, bc, bg, 0:SB, 0:SB])
                    T.copy(cl1[SB : 2 * SB, :], x1)
                    T.copy(bl1a[0:SB, :], y1)
                    T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
                    T.copy(b1, cb[bb, bc, bg, SB : 2 * SB, 0:SB])
                    T.copy(cl1[SB : 2 * SB, :], x1)
                    T.copy(bl1a[SB : 2 * SB, :], y1)
                    T.gemm(x1, y1, b2, transpose_B=True, clear_accum=True)
                    T.dual_copy(b2, cvh)
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(SH, SB):
                            coh[i, j] = T.cast(
                                T.reinterpret(
                                    T.bitwise_and(
                                        T.reinterpret(cvh[i, j], "int32"),
                                        -T.cast((j - i) <= cd, "int32"),
                                    ),
                                    "float32",
                                ),
                                dtype,
                            )
                    T.dual_copy(coh, cb[bb, bc, bg, SB : 2 * SB, SB : 2 * SB])
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(zh, SB):
                            zc[i, j] = T.cast(T.float32(0.0), dtype)
                    for z in range(SB // (2 * zh)):
                        T.dual_copy(zc, cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB])
                    # strictly-upper 128-tile of row band 0 -> exact zeros
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(zh, BL):
                            zq[i, j] = T.cast(T.float32(0.0), dtype)
                    for z in range(BL // (2 * zh)):
                        T.dual_copy(
                            zq, cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, BL : 2 * BL]
                        )
                else:
                    # ---------------- tile (1, 0) + band 1 --------------------
                    T.copy(cl1, x0)
                    T.copy(bl1a, y0)
                    T.gemm(x0, y0, a1, transpose_B=True, clear_accum=True)
                    T.copy(a1, cb[bb, bc, bg, BL : 2 * BL, 0:BL])

                    T.copy(cl1[0:SB, :], x1)
                    T.copy(bl1b[0:SB, :], y1)
                    T.gemm(x1, y1, b0, transpose_B=True, clear_accum=True)
                    T.dual_copy(b0, cvh)
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(SH, SB):
                            coh[i, j] = T.cast(
                                T.reinterpret(
                                    T.bitwise_and(
                                        T.reinterpret(cvh[i, j], "int32"),
                                        -T.cast((j - i) <= cd, "int32"),
                                    ),
                                    "float32",
                                ),
                                dtype,
                            )
                    T.dual_copy(coh, cb[bb, bc, bg, BL : BL + SB, BL : BL + SB])
                    T.copy(cl1[SB : 2 * SB, :], x1)
                    T.copy(bl1b[0:SB, :], y1)
                    T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
                    T.copy(b1, cb[bb, bc, bg, BL + SB : 2 * BL, BL : BL + SB])
                    T.copy(cl1[SB : 2 * SB, :], x1)
                    T.copy(bl1b[SB : 2 * SB, :], y1)
                    T.gemm(x1, y1, b2, transpose_B=True, clear_accum=True)
                    T.dual_copy(b2, cvh)
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(SH, SB):
                            coh[i, j] = T.cast(
                                T.reinterpret(
                                    T.bitwise_and(
                                        T.reinterpret(cvh[i, j], "int32"),
                                        -T.cast((j - i) <= cd, "int32"),
                                    ),
                                    "float32",
                                ),
                                dtype,
                            )
                    T.dual_copy(coh, cb[bb, bc, bg, BL + SB : 2 * BL, BL + SB : 2 * BL])
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(zh, SB):
                            zc[i, j] = T.cast(T.float32(0.0), dtype)
                    for z in range(SB // (2 * zh)):
                        T.dual_copy(
                            zc,
                            cb[bb, bc, bg,
                               BL + z * 2 * zh : BL + (z + 1) * 2 * zh, BL + SB : 2 * BL],
                        )

        return tilelang.compile(main, target="ascend", out_idx=-1)

    return _factory
