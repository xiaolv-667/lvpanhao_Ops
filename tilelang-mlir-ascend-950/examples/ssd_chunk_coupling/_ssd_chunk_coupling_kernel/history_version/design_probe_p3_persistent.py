"""P3 -- persistent kernel with dynamic task numbering (fixed grid, task loop).

``T.Kernel(NB)`` with ``NB = 28`` (physical Cube cores of Ascend950PR_9579,
``SoCInfo.ai_core_cnt = 28``); block ``bid`` walks the tasks
``bid, bid+NB, bid+2*NB, ...`` (round-robin, ghost-clamped), so a panel is never
started unless a core is free and the 0.57-wave / 1.14-wave tail is replaced by
"some cores run two tasks, others run one".

The task body is the deployed row-panel body verbatim (same buffers, same
tile order, same epilogue); only the block->task mapping changes.
``SSD_CC_P3_NB`` overrides the grid size for a sweep.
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

NB = int(os.environ.get("SSD_CC_P3_NB", "28"))


def build_p3(base_mod, nb=NB):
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
            with T.Kernel(nb) as bid:
                nlocal = T.max(T.ceildiv(panels - bid, nb), 0)

                cl1a = T.alloc_l1((BL, N), dtype)
                cl1b = T.alloc_l1((BL, N), dtype)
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

                for w in T.serial(nlocal):
                    pid = bid + w * nb
                    bb = pid // (num_chunks * G)
                    cg = pid % (num_chunks * G)
                    bc = cg // G
                    bg = cg % G

                    T.copy(C_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], cl1a)
                    T.copy(B_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], bl1a)
                    sid = T.call_extern("int64", "asc_get_sub_block_id")
                    cd = T.cast(sid, "int32") * SH

                    # (0,0) corner 64x64 -> masked
                    T.copy(cl1a[0:SB, :], x1)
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
                    # (1,0) strictly lower 64
                    T.copy(cl1a[SB : 2 * SB, :], x1)
                    T.copy(bl1a[0:SB, :], y1)
                    T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
                    T.copy(b1, cb[bb, bc, bg, SB : 2 * SB, 0:SB])
                    # (1,1) corner
                    T.copy(cl1a[SB : 2 * SB, :], x1)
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
                    # (0,1) strictly upper 64 -> zeros
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(zh, SB):
                            zc[i, j] = T.cast(T.float32(0.0), dtype)
                    for z in range(SB // (2 * zh)):
                        T.dual_copy(
                            zc, cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB]
                        )

                    T.copy(C_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], cl1b)
                    T.copy(B_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], bl1b)

                    # tile (1,0): strictly lower 128
                    T.copy(cl1b, x0)
                    T.copy(bl1a, y0)
                    T.gemm(x0, y0, a1, transpose_B=True, clear_accum=True)
                    T.copy(a1, cb[bb, bc, bg, BL : 2 * BL, 0:BL])

                    # band 1
                    T.copy(cl1b[0:SB, :], x1)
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
                    T.copy(cl1b[SB : 2 * SB, :], x1)
                    T.copy(bl1b[0:SB, :], y1)
                    T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
                    T.copy(b1, cb[bb, bc, bg, BL + SB : 2 * BL, BL : BL + SB])
                    T.copy(cl1b[SB : 2 * SB, :], x1)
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


_launch = build_p3(base)

if __name__ == "__main__":
    probe_common.main(
        probe_common.install(base, _launch), f"P3 persistent (grid={NB}, round-robin tasks)"
    )
