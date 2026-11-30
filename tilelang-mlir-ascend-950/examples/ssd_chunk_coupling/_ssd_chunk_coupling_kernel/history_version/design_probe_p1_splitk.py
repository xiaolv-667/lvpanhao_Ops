"""P1 -- split-K over the reduction axis (``d_state``), 2 shards + one reduce pass.

Why ``d_state`` and not the chunk axis
-------------------------------------
The panel's only true reduction axis is ``n`` (``d_state``).  Splitting the
chunk axis (``Q``) into pieces does not create a reduction: the pieces are
disjoint output rows/columns, which is the row-band split (P4) or the column
split (P2).  The prompt's target for P1 (2p7b 32 -> 56-64 concurrent blocks,
780m 16 -> 32-56) is exactly a x2 split of every panel, so P1 below is the
``d_state`` split: block ``sk`` accumulates ``n in [sk*64, sk*64+64)``.

Structure
---------
* kernel 1 (``part``): grid = panels x 2, fp32 partial sums written to a GM
  scratch ``part[2, B, NC, G, Q, Q]`` (the masked cells are written as exact
  zeros by both shards, so the reduce is a pure add);
* kernel 2 (``cb``): grid = panels, one fp32 add + one cast per tile, and the
  strictly-upper 128-tile is written as exact zeros (it is never materialised
  by kernel 1).

Both kernels are launched by the same callable, so ``fn(c, b)`` is still the
operator call and msopprof sums both ``Task Duration`` values.

Byte accounting (per panel, Q=256, fp32 partials)
  baseline : write 128 KB dtype
  kernel 1 : write 3 x 64 KB fp32 + 2 x 16 KB fp32 (upper 64-tiles) = 224 KB
  kernel 2 : read 2 x 224 KB + write 128 KB = 576 KB
  total GM traffic 800 KB vs 128 KB => 6.25x output-side amplification.
"""

import functools
import os
import sys

import tilelang
import tilelang.ascend.language as T

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_common  # noqa: E402

base = probe_common.load_deployed()
golden_ssd_chunk_coupling = base.golden_ssd_chunk_coupling

KSPLIT = 2


def build_p1(base_mod, ksplit=KSPLIT):
    _tile_shape = base_mod._tile_shape
    fallback = base_mod._ssd_chunk_coupling_kernel

    @functools.lru_cache(maxsize=32)
    def factory(batch, num_chunks, n_groups, chunk_len, d_state, dtype):
        BL, _ = _tile_shape(chunk_len, d_state)  # validates chunk_len / d_state
        NH = d_state // ksplit
        if chunk_len // BL != 2 or d_state % (ksplit * 64) != 0:
            return fallback(batch, num_chunks, n_groups, chunk_len, d_state, dtype)

        Q, N, G = chunk_len, d_state, n_groups
        S = num_chunks * Q
        panels = batch * num_chunks * n_groups
        grid1 = panels * ksplit
        grid2 = panels
        c_shape = (batch, S, G, N)
        p_shape = (ksplit, batch, num_chunks, G, Q, Q)
        cb_shape = (batch, num_chunks, G, Q, Q)
        SB = BL // 2
        SH = BL // 4          # 32 rows per AIV half of a 64x64 sub-tile
        zh = 8                # rows of the exact-zero payload buffer

        # ------------------------------------------------------------------
        # kernel 1: one block per (panel, K-shard) -> fp32 partial sums
        # ------------------------------------------------------------------
        @T.prim_func
        def part_kernel(
            C_mat: T.Tensor(c_shape, dtype),
            B_mat: T.Tensor(c_shape, dtype),
            part: T.Tensor(p_shape, "float32"),
        ):
            with T.Kernel(grid1) as bid:
                sk = bid % ksplit
                pid = bid // ksplit
                bb = pid // (num_chunks * G)
                cg = pid % (num_chunks * G)
                bc = cg // G
                bg = cg % G
                n0 = sk * NH

                cl1a = T.alloc_l1((BL, NH), dtype)
                cl1b = T.alloc_l1((BL, NH), dtype)
                bl1a = T.alloc_l1((BL, NH), dtype)
                bl1b = T.alloc_l1((BL, NH), dtype)
                x0 = T.alloc_l0a((BL, NH), dtype)
                y0 = T.alloc_l0b((BL, NH), dtype)
                x1 = T.alloc_l0a((SB, NH), dtype)
                y1 = T.alloc_l0b((SB, NH), dtype)
                a1 = T.alloc_l0c((BL, BL), "float32")
                b0 = T.alloc_l0c((SB, SB), "float32")
                b1 = T.alloc_l0c((SB, SB), "float32")
                b2 = T.alloc_l0c((SB, SB), "float32")
                cvh = T.alloc_shared((SH, SB), "float32")
                cfh = T.alloc_shared((SH, SB), "float32")   # masked fp32 half
                zcf = T.alloc_shared((zh, SB), "float32")   # fp32: part is fp32

                T.copy(C_mat[bb, bc * Q : bc * Q + BL, bg, n0 : n0 + NH], cl1a)
                T.copy(B_mat[bb, bc * Q : bc * Q + BL, bg, n0 : n0 + NH], bl1a)
                sid = T.call_extern("int64", "asc_get_sub_block_id")
                cd = T.cast(sid, "int32") * SH

                # (0,0) corner 64x64 -> masked fp32
                T.copy(cl1a[0:SB, :], x1)
                T.copy(bl1a[0:SB, :], y1)
                T.gemm(x1, y1, b0, transpose_B=True, clear_accum=True)
                T.dual_copy(b0, cvh)
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(SH, SB):
                        cfh[i, j] = T.reinterpret(
                            T.bitwise_and(
                                T.reinterpret(cvh[i, j], "int32"),
                                -T.cast((j - i) <= cd, "int32"),
                            ),
                            "float32",
                        )
                T.dual_copy(cfh, part[sk, bb, bc, bg, 0:SB, 0:SB])
                # (0,1) strictly upper 64x64 of band 0 -> exact zeros
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(zh, SB):
                        zcf[i, j] = T.float32(0.0)
                for z in range(SB // (2 * zh)):
                    T.dual_copy(
                        zcf, part[sk, bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB]
                    )
                # (1,0) strictly lower 64x64 -> fixpipe
                T.copy(cl1a[SB : 2 * SB, :], x1)
                T.copy(bl1a[0:SB, :], y1)
                T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
                T.copy(b1, part[sk, bb, bc, bg, SB : 2 * SB, 0:SB])
                # (1,1) corner 64x64 -> masked fp32
                T.copy(cl1a[SB : 2 * SB, :], x1)
                T.copy(bl1a[SB : 2 * SB, :], y1)
                T.gemm(x1, y1, b2, transpose_B=True, clear_accum=True)
                T.dual_copy(b2, cvh)
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(SH, SB):
                        cfh[i, j] = T.reinterpret(
                            T.bitwise_and(
                                T.reinterpret(cvh[i, j], "int32"),
                                -T.cast((j - i) <= cd, "int32"),
                            ),
                            "float32",
                        )
                T.dual_copy(cfh, part[sk, bb, bc, bg, SB : 2 * SB, SB : 2 * SB])

                T.copy(C_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, n0 : n0 + NH], cl1b)
                T.copy(B_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, n0 : n0 + NH], bl1b)

                # tile (1, 0): strictly lower 128 -> fixpipe
                T.copy(cl1b, x0)
                T.copy(bl1a, y0)
                T.gemm(x0, y0, a1, transpose_B=True, clear_accum=True)
                T.copy(a1, part[sk, bb, bc, bg, BL : 2 * BL, 0:BL])

                # band 1 at rows/cols [BL, 2*BL)
                T.copy(cl1b[0:SB, :], x1)
                T.copy(bl1b[0:SB, :], y1)
                T.gemm(x1, y1, b0, transpose_B=True, clear_accum=True)
                T.dual_copy(b0, cvh)
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(SH, SB):
                        cfh[i, j] = T.reinterpret(
                            T.bitwise_and(
                                T.reinterpret(cvh[i, j], "int32"),
                                -T.cast((j - i) <= cd, "int32"),
                            ),
                            "float32",
                        )
                T.dual_copy(cfh, part[sk, bb, bc, bg, BL : BL + SB, BL : BL + SB])
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(zh, SB):
                        zcf[i, j] = T.float32(0.0)
                for z in range(SB // (2 * zh)):
                    T.dual_copy(
                        zcf,
                        part[sk, bb, bc, bg,
                             BL + z * 2 * zh : BL + (z + 1) * 2 * zh, BL + SB : 2 * BL],
                    )
                T.copy(cl1b[SB : 2 * SB, :], x1)
                T.copy(bl1b[0:SB, :], y1)
                T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
                T.copy(b1, part[sk, bb, bc, bg, BL + SB : 2 * BL, BL : BL + SB])
                T.copy(cl1b[SB : 2 * SB, :], x1)
                T.copy(bl1b[SB : 2 * SB, :], y1)
                T.gemm(x1, y1, b2, transpose_B=True, clear_accum=True)
                T.dual_copy(b2, cvh)
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(SH, SB):
                        cfh[i, j] = T.reinterpret(
                            T.bitwise_and(
                                T.reinterpret(cvh[i, j], "int32"),
                                -T.cast((j - i) <= cd, "int32"),
                            ),
                            "float32",
                        )
                T.dual_copy(cfh, part[sk, bb, bc, bg, BL + SB : 2 * BL, BL + SB : 2 * BL])

        # ------------------------------------------------------------------
        # kernel 2: one block per panel, add ksplit partials, cast, zero the
        # strictly-upper 128-tile.
        # ------------------------------------------------------------------
        @T.prim_func
        def reduce_kernel(part: T.Tensor(p_shape, "float32"), cb: T.Tensor(cb_shape, dtype)):
            with T.Kernel(grid2) as pid:
                bb = pid // (num_chunks * G)
                cg = pid % (num_chunks * G)
                bc = cg // G
                bg = cg % G

                u0 = T.alloc_shared((BL, BL), "float32")
                u1 = T.alloc_shared((BL, BL), "float32")
                uo = T.alloc_shared((BL, BL), dtype)
                uz = T.alloc_shared((BL, BL), dtype)

                # (0,0) diagonal band
                T.copy(part[0, bb, bc, bg, 0:BL, 0:BL], u0)
                T.copy(part[1, bb, bc, bg, 0:BL, 0:BL], u1)
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(BL, BL):
                        uo[i, j] = T.cast(u0[i, j] + u1[i, j], dtype)
                T.copy(uo, cb[bb, bc, bg, 0:BL, 0:BL])
                # (1,0) strictly lower 128-tile
                T.copy(part[0, bb, bc, bg, BL : 2 * BL, 0:BL], u0)
                T.copy(part[1, bb, bc, bg, BL : 2 * BL, 0:BL], u1)
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(BL, BL):
                        uo[i, j] = T.cast(u0[i, j] + u1[i, j], dtype)
                T.copy(uo, cb[bb, bc, bg, BL : 2 * BL, 0:BL])
                # (1,1) diagonal band
                T.copy(part[0, bb, bc, bg, BL : 2 * BL, BL : 2 * BL], u0)
                T.copy(part[1, bb, bc, bg, BL : 2 * BL, BL : 2 * BL], u1)
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(BL, BL):
                        uo[i, j] = T.cast(u0[i, j] + u1[i, j], dtype)
                T.copy(uo, cb[bb, bc, bg, BL : 2 * BL, BL : 2 * BL])
                # strictly-upper 128-tile -> exact zeros (one full-tile store, the
                # same UB->GM path as the summed tiles: the sliced 2:1 dual_copy
                # form raced against the zero fill in the first revision)
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(BL, BL):
                        uz[i, j] = T.cast(T.float32(0.0), dtype)
                T.copy(uz, cb[bb, bc, bg, 0:BL, BL : 2 * BL])

        kpart = tilelang.compile(part_kernel, target="ascend", out_idx=-1)
        kred = tilelang.compile(reduce_kernel, target="ascend", out_idx=-1)

        def call(c_mat, b_mat):
            part = kpart(c_mat, b_mat)
            return kred(part)

        return call

    return factory


_launch = build_p1(base)

if __name__ == "__main__":
    probe_common.main(probe_common.install(base, _launch), "P1 split-K(2) + reduce pass")
