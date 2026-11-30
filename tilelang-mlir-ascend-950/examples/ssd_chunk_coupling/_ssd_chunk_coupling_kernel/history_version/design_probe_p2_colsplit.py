"""P2 -- split the panel along the *output column* axis (``s``), 2 blocks/panel.

The prompt asks for "another split inside the panel along G or N, without
splitting rows".  Both target workloads have ``n_groups = 1`` (structural:
mamba2-780m and mamba2-2p7b are single-group), so a G-split is a no-op there;
the only remaining in-panel axis is the output column ``s`` of
``cb[b, c, g, l, s]``.  This probe implements exactly that:

  block ``cs=0``: columns [0, BL)   -- diagonal band (0,0) + strictly-lower
                                      128-tile (1,0)  => rows [0, 2*BL)
  block ``cs=1``: columns [BL, 2*BL)-- diagonal band (1,1) only, plus the
                                      strictly-upper 128-tile as exact zeros

No reduction is needed (the output partition is disjoint).  Read traffic per
panel grows from 128 KB to 160 KB (1.25x): ``cs=0`` reads C[0:2BL] (64 KB) and
B[0:BL] (32 KB); ``cs=1`` reads C[BL:2BL] and B[BL:2BL] (64 KB).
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


def build_p2(base_mod):
    _tile_shape = base_mod._tile_shape
    fallback = base_mod._ssd_chunk_coupling_kernel

    @functools.lru_cache(maxsize=32)
    def factory(batch, num_chunks, n_groups, chunk_len, d_state, dtype):
        BL, _ = _tile_shape(chunk_len, d_state)
        if chunk_len // BL != 2:
            return fallback(batch, num_chunks, n_groups, chunk_len, d_state, dtype)
        Q, N, G = chunk_len, d_state, n_groups
        S = num_chunks * Q
        panels = batch * num_chunks * n_groups
        grid = panels * 2
        c_shape = (batch, S, G, N)
        cb_shape = (batch, num_chunks, G, Q, Q)
        SB = BL // 2
        SH = BL // 4
        zh = 8

        @T.prim_func
        def main(
            C_mat: T.Tensor(c_shape, dtype),
            B_mat: T.Tensor(c_shape, dtype),
            cb: T.Tensor(cb_shape, dtype),
        ):
            with T.Kernel(grid) as bid:
                cs = bid % 2
                pid = bid // 2
                bb = pid // (num_chunks * G)
                cg = pid % (num_chunks * G)
                bc = cg // G
                bg = cg % G

                cl1 = T.alloc_l1((BL, N), dtype)
                bl1 = T.alloc_l1((BL, N), dtype)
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

                if cs == 0:
                    # ---------------- columns [0, BL) -------------------------
                    T.copy(C_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], cl1)
                    T.copy(B_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], bl1)
                    # (0,0) corner
                    T.copy(cl1[0:SB, :], x1)
                    T.copy(bl1[0:SB, :], y1)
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
                    # (1,0) strictly lower 64
                    T.copy(cl1[SB : 2 * SB, :], x1)
                    T.copy(bl1[0:SB, :], y1)
                    T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
                    T.copy(b1, cb[bb, bc, bg, SB : 2 * SB, 0:SB])
                    # (1,1) corner
                    T.copy(cl1[SB : 2 * SB, :], x1)
                    T.copy(bl1[SB : 2 * SB, :], y1)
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
                    # (0,1) strictly upper 64 -> zeros
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(zh, SB):
                            zc[i, j] = T.cast(T.float32(0.0), dtype)
                    for z in range(SB // (2 * zh)):
                        T.dual_copy(
                            zc, cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB]
                        )
                    # tile (1,0): strictly lower 128
                    T.copy(C_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], cl1)
                    T.copy(cl1, x0)
                    T.copy(bl1, y0)
                    T.gemm(x0, y0, a1, transpose_B=True, clear_accum=True)
                    T.copy(a1, cb[bb, bc, bg, BL : 2 * BL, 0:BL])
                else:
                    # ---------------- columns [BL, 2*BL) ----------------------
                    T.copy(C_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], cl1)
                    T.copy(B_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], bl1)
                    # (0,0) corner of band 1
                    T.copy(cl1[0:SB, :], x1)
                    T.copy(bl1[0:SB, :], y1)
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
                    # (1,0) strictly lower 64 of band 1
                    T.copy(cl1[SB : 2 * SB, :], x1)
                    T.copy(bl1[0:SB, :], y1)
                    T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
                    T.copy(b1, cb[bb, bc, bg, BL + SB : 2 * BL, BL : BL + SB])
                    # (1,1) corner of band 1
                    T.copy(cl1[SB : 2 * SB, :], x1)
                    T.copy(bl1[SB : 2 * SB, :], y1)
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
                    # (0,1) strictly upper 64 of band 1 -> zeros
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(zh, SB):
                            zc[i, j] = T.cast(T.float32(0.0), dtype)
                    for z in range(SB // (2 * zh)):
                        T.dual_copy(
                            zc,
                            cb[bb, bc, bg,
                               BL + z * 2 * zh : BL + (z + 1) * 2 * zh, BL + SB : 2 * BL],
                        )
                    # strictly-upper 128-tile -> exact zeros
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(zh, BL):
                            zq[i, j] = T.cast(T.float32(0.0), dtype)
                    for z in range(BL // (2 * zh)):
                        T.dual_copy(
                            zq, cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, BL : 2 * BL]
                        )

        return tilelang.compile(main, target="ascend", out_idx=-1)

    return factory


_launch = build_p2(base)

if __name__ == "__main__":
    probe_common.main(probe_common.install(base, _launch), "P2 column split (2 blocks/panel)")
