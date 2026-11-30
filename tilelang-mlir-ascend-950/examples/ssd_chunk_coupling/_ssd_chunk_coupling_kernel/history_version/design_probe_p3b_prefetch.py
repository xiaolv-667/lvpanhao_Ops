"""P3b -- persistent task loop **with a depth-2 panel prefetch** (same probe family).

P3 (plain persistent round-robin, 28 blocks) already measured -15.2 % on 2p7b,
but the four cores that own two panels pay two full serial chains: a panel's
first phase is a 128 KB GM->L1 load that nothing can hide when the core has no
other work in flight.  P3b keeps the round-robin task mapping and adds the one
thing P3 lacks: the *next* task's C/B panel is issued into the other L1 slot
before the current task's compute starts, so the load of task W+1 overlaps the
GEMM/epilogue of task W (software pipeline depth 2, no cross-block flags --
every dependency stays inside one block, so the automatic sync is sound).

L1 cost: four C/B half-panel buffers x 2 slots = 8 x 32 KB = 256 KB of the
512 KB L1 (the deployed kernel uses 128 KB).  L0A/L0B/L0C/UB are unchanged.

The slot index is a runtime value (``w % 2``), so the panel buffers are indexed
dynamically; if the toolchain ever scheduled that unsafely, L0's
strictly-upper/diagonal assertions would catch it (they are run before any
timing in this session).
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

                # depth-2 slots: [2, BL, N] x4 = 256 KB of the 512 KB L1
                cls_a = T.alloc_l1((2, BL, N), dtype)
                cls_b = T.alloc_l1((2, BL, N), dtype)
                bls_a = T.alloc_l1((2, BL, N), dtype)
                bls_b = T.alloc_l1((2, BL, N), dtype)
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

                # prologue: task 0 of this block goes into slot 0
                if nlocal > 0:
                    q0 = bid
                    bq = q0 // (num_chunks * G)
                    cq = q0 % (num_chunks * G)
                    kq = cq // G
                    gq = cq % G
                    T.copy(C_mat[bq, kq * Q : kq * Q + BL, gq, 0:N], cls_a[0, :, :])
                    T.copy(B_mat[bq, kq * Q : kq * Q + BL, gq, 0:N], bls_a[0, :, :])
                    T.copy(
                        C_mat[bq, kq * Q + BL : kq * Q + 2 * BL, gq, 0:N],
                        cls_b[0, :, :],
                    )
                    T.copy(
                        B_mat[bq, kq * Q + BL : kq * Q + 2 * BL, gq, 0:N],
                        bls_b[0, :, :],
                    )

                for w in T.serial(nlocal):
                    pid = bid + w * nb
                    bb = pid // (num_chunks * G)
                    cg = pid % (num_chunks * G)
                    bc = cg // G
                    bg = cg % G
                    sl = w % 2
                    sn = (w + 1) % 2

                    # prefetch task W+1 into the other slot (MTE2 issue only; it
                    # overlaps this task's GEMM/epilogue)
                    if w + 1 < nlocal:
                        pn = bid + (w + 1) * nb
                        bn = pn // (num_chunks * G)
                        cn = pn % (num_chunks * G)
                        kn = cn // G
                        gn = cn % G
                        T.copy(
                            C_mat[bn, kn * Q : kn * Q + BL, gn, 0:N],
                            cls_a[sn, :, :],
                        )
                        T.copy(
                            B_mat[bn, kn * Q : kn * Q + BL, gn, 0:N],
                            bls_a[sn, :, :],
                        )
                        T.copy(
                            C_mat[bn, kn * Q + BL : kn * Q + 2 * BL, gn, 0:N],
                            cls_b[sn, :, :],
                        )
                        T.copy(
                            B_mat[bn, kn * Q + BL : kn * Q + 2 * BL, gn, 0:N],
                            bls_b[sn, :, :],
                        )

                    sid = T.call_extern("int64", "asc_get_sub_block_id")
                    cd = T.cast(sid, "int32") * SH

                    # (0,0) corner 64x64 -> masked
                    T.copy(cls_a[sl, 0:SB, :], x1)
                    T.copy(bls_a[sl, 0:SB, :], y1)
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
                    T.copy(cls_a[sl, SB : 2 * SB, :], x1)
                    T.copy(bls_a[sl, 0:SB, :], y1)
                    T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
                    T.copy(b1, cb[bb, bc, bg, SB : 2 * SB, 0:SB])
                    # (1,1) corner
                    T.copy(cls_a[sl, SB : 2 * SB, :], x1)
                    T.copy(bls_a[sl, SB : 2 * SB, :], y1)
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
                    T.copy(cls_b[sl, :, :], x0)
                    T.copy(bls_a[sl, :, :], y0)
                    T.gemm(x0, y0, a1, transpose_B=True, clear_accum=True)
                    T.copy(a1, cb[bb, bc, bg, BL : 2 * BL, 0:BL])

                    # band 1
                    T.copy(cls_b[sl, 0:SB, :], x1)
                    T.copy(bls_b[sl, 0:SB, :], y1)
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
                    T.copy(cls_b[sl, SB : 2 * SB, :], x1)
                    T.copy(bls_b[sl, 0:SB, :], y1)
                    T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
                    T.copy(b1, cb[bb, bc, bg, BL + SB : 2 * BL, BL : BL + SB])
                    T.copy(cls_b[sl, SB : 2 * SB, :], x1)
                    T.copy(bls_b[sl, SB : 2 * SB, :], y1)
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
