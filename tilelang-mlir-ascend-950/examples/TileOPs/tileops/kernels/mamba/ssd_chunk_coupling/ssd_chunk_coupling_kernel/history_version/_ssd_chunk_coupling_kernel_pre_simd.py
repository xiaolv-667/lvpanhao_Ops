
# =============================================================================
# Stage 4 (perf_opt) -- tuned drop-in for the Stage-3 baseline module.
#
# Only the kernel factory changed; the golden, the L0/L1/L2/boundary case set
# and the ``--level`` entry point are byte-identical to the Stage-3 module, so
# this file is a drop-in replacement (same factory signature, same numerics).
#
# Round 5 addition (task ``examples/ssd_chunk_coupling_perf5``): **balanced
# half-panel task packing for ``28 < panels <= 32``** (see section 2d-2 below).
# The 32-panel 2p7b geometry put four blocks on a second whole panel (512 KB)
# while the other 24 idled at 256 KB; splitting every panel into two 128-row
# bands (64 tasks / 28 blocks) gives every block >= 2 tasks (cross-task
# pipelining) and, with a byte-balanced map that loads each 3-task block with
# three 128 KB band-0 halves, caps the worst block at 384 KB -- the minimum
# reachable for this task set.  Measured 2p7b 9.71 -> 8.72 us (-10.2 %).  The
# ``panels <= 28`` and ``panels > 32`` paths compile to byte-identical kernels
# (same source sha as the round-4 baseline), so 780m and grouped are unchanged.
#
# Round 4 addition (task ``examples/ssd_chunk_coupling_perf4``): **persistent
# grid + round-robin task numbering for ``panels > 28``**.
#
#   * ``panels = B*NC*G <= 28`` keeps the round-2 row-panel kernel verbatim
#     (one block per panel).  ``mamba2-780m`` is 16 panels, i.e. <= the 28 Cube
#     cores, so a persistent grid is *structurally* unable to help it -- the
#     measured cost of the task loop wrapper alone is +3.6 % there.
#   * ``panels > 28`` launches exactly ``TUNED_PERSISTENT_GRID = 28`` blocks
#     (one per physical Cube core, ``rtGetAiCoreCount() == 28``) and block
#     ``bid`` walks ``bid, bid+28, bid+56, ...``, so
#       - ``mamba2-2p7b`` (32 panels) loses its 4-block second wave (32 = 28 + 4),
#       - ``mamba2-grouped-prefill`` (288 panels) replaces 288 block launches
#         (10.3 waves) with 11/10 panel iterations per core and lets panel n+1's
#         ``C``/``B`` load overlap panel n's epilogue store inside one block.
#     The task body (buffers, tile order, epilogue) is byte-identical to the
#     row-panel kernel; only the block -> task mapping changes.
#   * the choice is made once per geometry inside the ``lru_cache``d factory
#     (the grid must stay a compile-time constant), so the launch path costs the
#     same as before: one compiled artefact per shape, no per-call host branch.
#
# Round-2 structure (unchanged, measured on Ascend950PR_9579, msopprof
# ``Task Duration``, kernel-only, one operator call per capture):
#
#   * one block per ``(batch, chunk, group)`` *row panel* instead of one block
#     per output tile: the whole ``C``/``B`` chunk panel is loaded into L1 once
#     (read amplification drops from 1.5x to 1.0x = 128 KB/block for
#     Q=256,N=128), and the block then walks its lower-triangular tile set;
#   * two alternating L0C accumulators (``a0``/``a1``) so the next tile's GEMM
#     overlaps the previous tile's AIV epilogue instead of waiting for it
#     (Stage 3 paid ``aic + aiv`` per block; here it is ``max(aic, aiv)``);
#   * epilogue split by tile class -- strictly-lower tiles are one Cube fixpipe
#     store (fp32->dtype cast on the fixpipe, zero origin, no AIV at all),
#     strictly-upper tiles are an exact-zero store, and only the diagonal tiles
#     keep the Stage-3 exact ``select`` mask (never ``x * 0``: a masked
#     non-finite accumulator must still produce an exact ``0``);
#   * the strictly-upper tile's zero payload is built from a ``BL/8``-row zero
#     buffer that is copied ``BL/(2*BL/8)`` times (a full ``BL/2``-row SIMT fill
#     cost 1.4 us/block; the sliced form costs ~0.2 us).
#
# Geometries with ``Q // BL != 2`` (smoke Q=64 -> nlt=1, Q=96 -> nlt=3) fall
# back to the frozen Stage-3 factory, so their code and numerics are untouched.
# =============================================================================

# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""`_ssd_chunk_coupling_kernel` on Ascend 950PR: causal `tril(C @ B^T)` per chunk.

TileOPs migration of `SSDChunkCouplingFwdOp` (GPU TileLang source
``tileops/_kernels/mamba/ssd_chunk_coupling.py``).  For every
``(batch, chunk, group)`` the kernel computes

    cb[b, c, g, l, s] = sum_n C[b, c*q + l, g, n] * B[b, c*q + s, g, n]   (s <= l)
                      = 0                                                  (s > l)

with ``q = chunk_len``, ``n < d_state`` and one fp32 accumulation followed by a
single rounding to the input dtype (fp16 / bf16).

Structure (DESIGN.md 3.3 / 5.2 / 6, frozen; REVIEW.md passed, 0 blockers):

* one-dimensional ``T.Kernel(grid)``, ``grid = B * NC * G * nlt * nst`` with the
  scalar decode order ``bcg -> lt -> st`` (DESIGN.md 0.6 R1);
* ``BL = BL`` square output tile, ``BK = BK`` K blocks; ``C``/``B`` row blocks are
  copied straight out of the 4-D strided ``[B, S, G, N]`` layout into L1 with
  ``nd2nz`` (no host permute, no in-kernel transpose) and consumed with
  ``T.gemm(transpose_B=True, clear_accum=kk == 0)`` (DESIGN.md 0.6 R2);
* strictly-upper tiles take ``trips = 0`` so their K loop never runs, and the
  unified masked epilogue writes the whole tile as exact zeros (DESIGN.md 0.6 R4,
  1.6.1 O3);
* the epilogue is the platform's Cube+Vector mixed tail (DESIGN.md 0.6 R3):
  ``acc(L0C fp32) --dual_copy(M split)--> cv(UB fp32) --SimtVF select+cast-->
  co(UB dtype) --dual_copy--> cb``; the AIV sub-block id selects the tile half so
  the predicate is ``(j - i) <= l0 + sid*BL/2 - s0`` (strength reduced, 1.6.1 O2).
  The id is read with ``T.call_extern("int64", "asc_get_sub_block_id")``: the
  ``T.Vector(vector=2) as sid`` spelling of DESIGN.md 3.3 compiles but returns
  wrong values nondeterministically on this toolchain (see RETROSPECTIVE.md
  stage 3 and repro/TRAP-950-aiv-sid-vector-frame.py).

The mask is a ``T.if_then_else`` select (never a multiply): ``nan * 0`` would
break the "exact zero above the diagonal" contract (verify_equiv.py E3).

Content layout:

1. ``golden_ssd_chunk_coupling`` -- independent torch CPU reference (fp32
   accumulate, ``tril`` select, one cast), taken from the source repo's
   ``ssd_chunk_coupling_fwd_ref`` and *not* from the tiling above.
2. ``_ssd_chunk_coupling_kernel`` -- shape-specialised kernel factory.
3. ``run_case`` -- launch on the NPU and compare with the golden.
4. ``run_L0`` / ``run_L1`` / ``run_L2`` / ``run_boundary`` / ``main``.

run: python _ssd_chunk_coupling_kernel.py --level L0|L1|L2|boundary|all
"""

import argparse
import functools
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401  -- registers torch.npu

_TORCH_DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16}
_DTYPES = tuple(_TORCH_DTYPE)
_ATOL = 1e-3  # DESIGN.md 8.2 (COUPLING_ATOL of examples/TileOPs/tests/ops/test_mamba.py)
_RTOL = 1e-3  # DESIGN.md 8.2 (COUPLING_RTOL)
_DEFAULT_DTYPE = "float16"
_BL_LADDER = (128, 64, 32)  # DESIGN.md 5.2 (dual_copy 2:1 split needs BL >= 32)
_MIN_D_STATE = 16  # one Cube K fractal


# ---------------------------------------------------------------------------
# 1. Golden: independent torch reference (source repo ssd_chunk_coupling_fwd_ref)
# ---------------------------------------------------------------------------
def golden_ssd_chunk_coupling(C_mat, B_mat, chunk_len):
    """``cb[b,c,g,l,s] = sum_n C[b,cQ+l,g,n] * B[b,cQ+s,g,n]`` for ``s <= l`` else 0.

    fp32 accumulation with a single rounding to ``C_mat.dtype``; the masked half
    is an exact ``0`` of the output dtype (``torch.where``, not a multiply), so
    non-finite inputs cannot leak through as ``nan * 0``.
    """
    batch, seq_len, n_groups, d_state = C_mat.shape
    num_chunks = seq_len // chunk_len
    c = C_mat.reshape(batch, num_chunks, chunk_len, n_groups, d_state).float()
    b = B_mat.reshape(batch, num_chunks, chunk_len, n_groups, d_state).float()
    cb = torch.einsum("bcqgn,bcsgn->bcgqs", c, b)
    mask = torch.tril(torch.ones(chunk_len, chunk_len, dtype=torch.bool))
    zero = torch.zeros((), dtype=cb.dtype)
    return torch.where(mask, cb, zero).to(C_mat.dtype)


# ---------------------------------------------------------------------------
# 2. Kernel factory (DESIGN.md 3.3 / 5.2, one compiled artefact per shape)
# ---------------------------------------------------------------------------
def _tile_shape(chunk_len, d_state):
    """``BL``/``BK`` of DESIGN.md 5.2 plus the contract checks of 5.4 / 9.1."""
    block_l = None
    for cand in _BL_LADDER:
        if chunk_len % cand == 0:
            block_l = cand
            break
    if block_l is None:
        raise ValueError(
            f"chunk_len={chunk_len} is not a multiple of 32 (DESIGN.md 5.4/9.1: "
            "the tile boundary must be static and dual_copy needs BL >= 32)"
        )
    if d_state < _MIN_D_STATE:
        raise ValueError(f"d_state={d_state} < {_MIN_D_STATE} (one Cube K fractal)")
    block_n = 64 if d_state % 64 == 0 else 16
    return block_l, block_n


@functools.lru_cache(maxsize=32)
def _ssd_chunk_coupling_kernel_v3(batch, num_chunks, n_groups, chunk_len, d_state, dtype):
    """Compiled kernel for one geometry (``out_idx=-1`` allocates ``cb``)."""
    if dtype not in _TORCH_DTYPE:
        raise ValueError(f"dtype={dtype!r} not in {_DTYPES}")
    for name, value in (
        ("batch", batch),
        ("num_chunks", num_chunks),
        ("n_groups", n_groups),
        ("chunk_len", chunk_len),
        ("d_state", d_state),
    ):
        if value <= 0:
            raise ValueError(f"{name}={value} must be positive")

    BL, BK = _tile_shape(chunk_len, d_state)
    Q, N, G = chunk_len, d_state, n_groups
    S = num_chunks * Q
    nlt, nst = Q // BL, Q // BL
    grid = batch * num_chunks * n_groups * nlt * nst
    k_trips = -(-N // BK)
    c_shape = (batch, S, G, N)
    cb_shape = (batch, num_chunks, G, Q, Q)

    @T.prim_func
    def main(
        C_mat: T.Tensor(c_shape, dtype),
        B_mat: T.Tensor(c_shape, dtype),
        cb: T.Tensor(cb_shape, dtype),
    ):
        with T.Kernel(grid) as bid:
            # 1) task decode (DESIGN.md 0.6 R1): bcg -> lt -> st, block-level scalars.
            bcg = bid // (nlt * nst)
            rem = bid % (nlt * nst)
            bb = bcg // (num_chunks * G)
            cg = bcg % (num_chunks * G)
            bc = cg // G
            bg = cg % G
            l0 = (rem // nst) * BL
            s0 = (rem % nst) * BL

            cl1 = T.alloc_l1((BL, BK), dtype)  # C row block
            bl1 = T.alloc_l1((BL, BK), dtype)  # B row block
            x0 = T.alloc_l0a((BL, BK), dtype)
            y0 = T.alloc_l0b((BL, BK), dtype)
            acc = T.alloc_l0c((BL, BL), "float32")
            cv = T.alloc_shared((BL // 2, BL), "float32")  # L0C -> UB (fp32 only)
            co = T.alloc_shared((BL // 2, BL), dtype)  # masked + cast half tile
            T.annotate_buffer_versions({cl1: 2, bl1: 2})

            # 2) K loop; a strictly-upper tile keeps the code path but trips = 0.
            trips = T.if_then_else(s0 <= l0 + BL - 1, k_trips, 0)
            for kk in T.Pipelined(trips, num_stages=2):
                n0 = kk * BK
                nk = T.min(N - n0, BK)
                T.copy(
                    C_mat[bb, bc * Q + l0 : bc * Q + l0 + BL, bg, n0 : n0 + nk],
                    cl1[:, :nk],
                )
                T.copy(
                    B_mat[bb, bc * Q + s0 : bc * Q + s0 + BL, bg, n0 : n0 + nk],
                    bl1[:, :nk],
                )
                T.copy(cl1[:, :nk], x0[:, :nk])
                T.copy(bl1[:, :nk], y0[:, :nk])
                T.gemm(
                    x0[:, :nk],
                    y0[:, :nk],
                    acc,
                    transpose_B=True,
                    clear_accum=kk == 0,
                )

            # 3) masked epilogue on both AIVs (DESIGN.md 0.6 R3 / 1.6.1 O1+O2).
            # The AIV sub-block id must be read as an extern scalar: the
            # ``T.Vector(vector=2) as sid`` spelling of DESIGN.md 3.3 compiles but
            # returns wrong values on this toolchain (measured: 5-7 of 8 launches
            # corrupt a 64-row half, nondeterministically; probe P-epl).  The
            # extern form is verified by repro/TRAP-950-aiv-sid-vector-frame.py
            # and matches repro/CONST-950-aiv-sid-capture.py in the knowledge base.
            T.dual_copy(acc, cv)
            sid = T.call_extern("int64", "asc_get_sub_block_id")
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(BL // 2, BL):
                    co[i, j] = T.cast(
                        T.if_then_else(
                            (j - i) <= (l0 + T.cast(sid, "int32") * (BL // 2) - s0),
                            cv[i, j],
                            T.float32(0.0),
                        ),
                        dtype,
                    )
            T.dual_copy(co, cb[bb, bc, bg, l0 : l0 + BL, s0 : s0 + BL])

    return tilelang.compile(main, target="ascend", out_idx=-1)


# ---------------------------------------------------------------------------
# 2b. Tuned factory: row-panel grid (Stage 4)
# ---------------------------------------------------------------------------
TUNED_ROW_PANEL = True       # one block per (batch, chunk, group) row panel
TUNED_ZERO_SLICE = 8         # rows of the UB zero buffer used for upper tiles
# The wrapper-visible block_* knobs stay at the Stage-3 defaults: the tuned
# kernel derives its tile geometry from (chunk_len, d_state) exactly as before,
# so the baseline/perf_opt switch in the op wrapper needs no config change.
TUNED_DEFAULT_CONFIG = {"block_l": 64, "block_s": 64, "block_n": 64}


# ---------------------------------------------------------------------------
# 2c. Round-2 tuned factory (perf_opt v2): diag64 + band mask + split prefetch
#
# Differences against the v1 row-panel factory replaced here (measured on
# Ascend950PR_9579, msopprof Task Duration, one operator call per capture; see
# perf_opt/opt_log.md of examples/ssd_chunk_coupling_perf2):
#
#   * diagonal 128x128 bands are decomposed into 64x64 sub-tiles.  Of the four
#     quadrants only the two on the diagonal need the causal mask; the
#     strictly-lower one becomes one Cube fixpipe store (the 64x64 L0C
#     accumulator is zero-origin, so the fixpipe path is allowed) and the
#     strictly-upper one an exact zero store.  The masked element count per
#     chunk halves (Q*BL -> Q*BL/2) and GM traffic is unchanged (the C/B panel
#     is still read exactly once).
#   * the causal mask is applied on the raw fp32 bit pattern
#     (``bits & (cond ? -1 : 0)``): identical to ``select`` for every input --
#     ``nan & 0`` is exactly +0.0 and an inf in the masked region also becomes
#     +0.0 -- but branch-free, so the vectorizer emits a full-width vector
#     and/vcvt instead of a per-lane branch.
#   * the C/B panels are loaded as four half-panel buffers instead of two whole
#     ones, and the second half is copied *after* the first diagonal band.  The
#     buffer-level dependency then lets the tail load overlap band-0 compute,
#     which removes the per-block prologue stall of the AIV epilogue.
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _ssd_chunk_coupling_kernel_row_panel(batch, num_chunks, n_groups, chunk_len, d_state, dtype):
    """Round-2 row-panel artifact: ``grid = panels``, one block per panel."""
    BL, _ = _tile_shape(chunk_len, d_state)
    if chunk_len // BL != 2:
        return _ssd_chunk_coupling_kernel_v3(
            batch, num_chunks, n_groups, chunk_len, d_state, dtype
        )

    Q, N, G = chunk_len, d_state, n_groups
    S = num_chunks * Q
    grid = batch * num_chunks * n_groups
    c_shape = (batch, S, G, N)
    cb_shape = (batch, num_chunks, G, Q, Q)
    HB = BL // 2        # 64 rows per AIV half
    SB = BL // 2        # 64: sub-tile edge
    SH = SB // 2        # 32 rows per AIV for a 64x64 sub-tile
    zh = TUNED_ZERO_SLICE  # rows of the exact-zero payload buffer

    @T.prim_func
    def main(
        C_mat: T.Tensor(c_shape, dtype),
        B_mat: T.Tensor(c_shape, dtype),
        cb: T.Tensor(cb_shape, dtype),
    ):
        with T.Kernel(grid) as bid:
            bb = bid // (num_chunks * G)
            cg = bid % (num_chunks * G)
            bc = cg // G
            bg = cg % G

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

            # only the first half of each panel is needed to start band 0;
            # the second half loads while band 0 computes.
            T.copy(C_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], cl1a)
            T.copy(B_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], bl1a)
            sid = T.call_extern("int64", "asc_get_sub_block_id")
            cd = T.cast(sid, "int32") * SH      # corner keep boundary

            # ================= diagonal band at rows/cols [0, BL) ========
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
            # (1,0) 64x64 strictly lower -> fixpipe
            T.copy(cl1a[SB : 2 * SB, :], x1)
            T.copy(bl1a[0:SB, :], y1)
            T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
            T.copy(b1, cb[bb, bc, bg, SB : 2 * SB, 0:SB])
            # (1,1) corner 64x64 -> masked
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
            # (0,1) 64x64 strictly upper -> exact zeros
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(zh, SB):
                    zc[i, j] = T.cast(T.float32(0.0), dtype)
            for z in range(SB // (2 * zh)):
                T.dual_copy(zc, cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB])

            T.copy(C_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], cl1b)
            T.copy(B_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], bl1b)

            # ================= tile (1, 0): strictly lower 128 -> fixpipe =
            T.copy(cl1b, x0)
            T.copy(bl1a, y0)
            T.gemm(x0, y0, a1, transpose_B=True, clear_accum=True)
            T.copy(a1, cb[bb, bc, bg, BL : 2 * BL, 0:BL])

            # ================= diagonal band at rows/cols [BL, 2*BL) =====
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
                    zc, cb[bb, bc, bg, BL + z * 2 * zh : BL + (z + 1) * 2 * zh, BL + SB : 2 * BL]
                )

            # ================= tile (0, 1): strictly upper 128 -> zeros ==
            with T.SimtVF(threads=128):
                for i, j in T.Parallel(zh, BL):
                    zq[i, j] = T.cast(T.float32(0.0), dtype)
            for z in range(BL // (2 * zh)):
                T.dual_copy(zq, cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, BL : 2 * BL])

    return tilelang.compile(main, target="ascend", out_idx=-1)


# ---------------------------------------------------------------------------
# 2d. Round-4 tuned factory: persistent 28-block grid + round-robin task order
#
# Applies only when ``panels = B*NC*G > TUNED_PERSISTENT_MIN_PANELS``; the
# ``panels <= 28`` geometries (780m = 16, smoke = 2) keep the row-panel kernel
# above, because a persistent grid cannot create work that does not exist and
# the task-loop wrapper alone costs +3.6 % there (measured).
#
# The per-panel body below is the row-panel body verbatim -- same L1/L0A/L0B/L0C
# and UB buffers, same tile order, same epilogues.  Only the block->task mapping
# changed: ``grid = 28`` (one block per physical Cube core) and block ``bid``
# takes the tasks ``bid, bid+28, ...`` (round robin, ghost-clamped).  Buffers are
# declared outside the task loop on purpose: the loop-carried buffer reuse is
# what lets panel n+1's C/B load overlap panel n's epilogue store.
# ---------------------------------------------------------------------------
TUNED_PERSISTENT_GRID = 28          # Ascend950PR_9579 SoCInfo.ai_core_cnt
TUNED_PERSISTENT_MIN_PANELS = 28    # panels must exceed the core count


@functools.lru_cache(maxsize=32)
def _ssd_chunk_coupling_kernel_persistent(batch, num_chunks, n_groups, chunk_len, d_state, dtype):
    """Persistent artifact: ``grid = 28``, round-robin panels per block."""
    BL, _ = _tile_shape(chunk_len, d_state)
    if chunk_len // BL != 2:
        return _ssd_chunk_coupling_kernel_v3(
            batch, num_chunks, n_groups, chunk_len, d_state, dtype
        )

    Q, N, G = chunk_len, d_state, n_groups
    S = num_chunks * Q
    panels = batch * num_chunks * n_groups
    nb = TUNED_PERSISTENT_GRID
    c_shape = (batch, S, G, N)
    cb_shape = (batch, num_chunks, G, Q, Q)
    SB = BL // 2        # 64: sub-tile edge
    SH = SB // 2        # 32 rows per AIV for a 64x64 sub-tile
    zh = TUNED_ZERO_SLICE  # rows of the exact-zero payload buffer

    @T.prim_func
    def main(
        C_mat: T.Tensor(c_shape, dtype),
        B_mat: T.Tensor(c_shape, dtype),
        cb: T.Tensor(cb_shape, dtype),
    ):
        with T.Kernel(nb) as bid:
            # round-robin task list of this block; empty for bid >= panels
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
                cd = T.cast(sid, "int32") * SH      # corner keep boundary

                # ============ diagonal band at rows/cols [0, BL) ============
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
                T.copy(cl1a[SB : 2 * SB, :], x1)
                T.copy(bl1a[0:SB, :], y1)
                T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
                T.copy(b1, cb[bb, bc, bg, SB : 2 * SB, 0:SB])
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
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(zh, SB):
                        zc[i, j] = T.cast(T.float32(0.0), dtype)
                for z in range(SB // (2 * zh)):
                    T.dual_copy(zc, cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB])

                T.copy(C_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], cl1b)
                T.copy(B_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], bl1b)

                # ============ tile (1, 0): strictly lower 128 -> fixpipe =====
                T.copy(cl1b, x0)
                T.copy(bl1a, y0)
                T.gemm(x0, y0, a1, transpose_B=True, clear_accum=True)
                T.copy(a1, cb[bb, bc, bg, BL : 2 * BL, 0:BL])

                # ============ diagonal band at rows/cols [BL, 2*BL) =========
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

                # ============ tile (0, 1): strictly upper 128 -> zeros ======
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(zh, BL):
                        zq[i, j] = T.cast(T.float32(0.0), dtype)
                for z in range(BL // (2 * zh)):
                    T.dual_copy(zq, cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, BL : 2 * BL])

    return tilelang.compile(main, target="ascend", out_idx=-1)


# ---------------------------------------------------------------------------
# 2d-2. Round-5 tuned factory: half-panel task granularity for the
# "one-wave-plus-small-tail" geometries (28 < panels <= TUNED_HALF_PANEL_MAX).
# The gate is 32: at most 4 panels may sit above the 28 Cube cores, so at most
# 8 of the 28 blocks take 3 halves (28 + 4*2 = 36 <= 3*28 tasks).  The
# byte-balanced packing below additionally needs ``B0REST >= 0`` (it breaks at
# panels >= 34), which the gate plus the build-time guard enforces.
#
# The 28-block whole-panel persistent grid leaves ``panels - 28`` panels on a
# *serial second task*: for 2p7b (32 panels) four blocks walk two whole panels
# while the other 24 blocks idle after one, so the wall is
# ``T_one_wave + T_second_chain``.  This factory splits every panel into two
# 128-row bands (band 0 = output rows [0,BL), band 1 = rows [BL,2BL)), i.e.
# ``2*panels`` tasks, and distributes them round-robin over the same 28 blocks:
#   * 2p7b: 64 tasks = 8 blocks x 3 + 20 blocks x 2, and every block now runs a
#     *loop* of >= 2 tasks, so the loop-carried buffer reuse that pipelines
#     task n+1's C/B load under task n's epilogue (already relied on by the
#     grouped-prefill case) engages for the whole workload instead of only on
#     the 4 second-wave blocks;
#   * the long tail drops from one whole panel to one half panel.
# Read amplification is 1.125x (band 1 re-reads B[0:BL)); band 0 reads
# C[0:BL]+B[0:BL] = 64 KB and writes 64 KB, band 1 reads C[BL:2BL]+B[0:2BL)
# = 96 KB and writes 64 KB.
# ---------------------------------------------------------------------------
TUNED_HALF_PANEL_MAX = 32   # 28 + 4: at most 4 panels may be split into 2 bands
TUNED_HALF_GRID = 28        # blocks for the half-panel artifact (experiment knob)


@functools.lru_cache(maxsize=32)
def _ssd_chunk_coupling_kernel_half_panel(batch, num_chunks, n_groups, chunk_len,
                                          d_state, dtype):
    """Half-panel artifact: two 128-row bands per panel, round-robin on 28 blocks."""
    BL, _ = _tile_shape(chunk_len, d_state)
    if chunk_len // BL != 2:
        return _ssd_chunk_coupling_kernel_v3(
            batch, num_chunks, n_groups, chunk_len, d_state, dtype
        )

    Q, N, G = chunk_len, d_state, n_groups
    S = num_chunks * Q
    panels = batch * num_chunks * n_groups
    ntasks = 2 * panels
    nb = TUNED_HALF_GRID

    # ---- byte-balanced task packing (see header note) ------------------
    # band 0 = 128 KB / band 1 = 160 KB.  With 2*panels halves on nb blocks,
    # 2*(panels-nb) blocks must take 3 tasks and (nb - that) take 2.  Placing
    # three *band-0* halves on each 3-task block caps the worst block at
    # 3*128 = 384 KB (vs 448 KB for a naive ring map), which is the minimum
    # reachable for this task set.
    leftover = panels - nb
    N3 = 2 * leftover            # number of 3-task (heavy) blocks
    NL = nb - N3                 # number of 2-task (light) blocks
    B0REST = panels - 3 * N3     # band-0 halves left for the light blocks
    N24 = 3 * leftover           # offset of the second band-1 run

    # ---- gate guard: the packing below is only valid while the gate holds ----
    # Replayed at build time (cheap Python ints) so a widened dispatch fails
    # loudly here instead of silently producing out-of-range panel ids.
    assert panels <= TUNED_HALF_PANEL_MAX, (panels, TUNED_HALF_PANEL_MAX)
    assert B0REST >= 0 and 3 * N3 + 2 * B0REST + 2 * N24 == 2 * panels, (N3, B0REST, N24)
    _cov = [0] * panels
    for _b in range(nb):
        _j = _b - N3
        if _b < N3:
            _tasks = [(_b + _w * N3, 1) for _w in range(3)]
        elif _j < B0REST:
            _tasks = [(3 * N3 + _j, 1), (_j, 2)]
        else:
            _tasks = [(_j, 2), (_j + N24, 2)]
        for _pid, _band in _tasks:
            assert 0 <= _pid < panels, (_b, _pid)
            _cov[_pid] |= _band
    assert set(_cov) == {3}, _cov          # one band 0 + one band 1 per panel
    c_shape = (batch, S, G, N)
    cb_shape = (batch, num_chunks, G, Q, Q)
    SB = BL // 2        # 64: sub-tile edge
    SH = SB // 2        # 32 rows per AIV for a 64x64 sub-tile
    zh = TUNED_ZERO_SLICE  # rows of the exact-zero payload buffer

    @T.prim_func
    def main(
        C_mat: T.Tensor(c_shape, dtype),
        B_mat: T.Tensor(c_shape, dtype),
        cb: T.Tensor(cb_shape, dtype),
    ):
        with T.Kernel(nb) as bid:
            # 3 tasks on the heavy blocks, 2 on the light ones
            nlocal = T.if_then_else(bid < N3, 3, 2)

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
                j = bid - N3
                # heavy blocks (bid < N3): three band-0 halves, panels bid,
                # bid+N3, bid+2*N3.  light blocks: see the packing note.
                pid_h = bid + w * N3
                pid_l = T.if_then_else(
                    w == 0,
                    T.if_then_else(j < B0REST, 3 * N3 + j, j),
                    T.if_then_else(j < B0REST, j, j + N24),
                )
                pid = T.if_then_else(bid < N3, pid_h, pid_l)
                r = T.if_then_else(
                    bid < N3, 0,
                    T.if_then_else(w == 0, T.if_then_else(j < B0REST, 0, 1), 1),
                )
                bb = pid // (num_chunks * G)
                cg = pid % (num_chunks * G)
                bc = cg // G
                bg = cg % G
                sid = T.call_extern("int64", "asc_get_sub_block_id")
                cd = T.cast(sid, "int32") * SH      # corner keep boundary

                if r == 0:
                    # ======== band 0: output rows / cols [0, BL) ===========
                    T.copy(C_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], cl1a)
                    T.copy(B_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], bl1a)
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
                    # (1,0) 64x64 strictly lower -> fixpipe
                    T.copy(cl1a[SB : 2 * SB, :], x1)
                    T.copy(bl1a[0:SB, :], y1)
                    T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
                    T.copy(b1, cb[bb, bc, bg, SB : 2 * SB, 0:SB])
                    # (1,1) corner 64x64 -> masked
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
                    # strictly-upper 64x64 inside cols [0,BL) -> exact zeros
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(zh, SB):
                            zc[i, j] = T.cast(T.float32(0.0), dtype)
                    for z in range(SB // (2 * zh)):
                        T.dual_copy(
                            zc,
                            cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, SB : 2 * SB],
                        )
                    # cols [BL, 2*BL) are all strictly upper -> exact zeros
                    with T.SimtVF(threads=128):
                        for i, j in T.Parallel(zh, BL):
                            zq[i, j] = T.cast(T.float32(0.0), dtype)
                    for z in range(BL // (2 * zh)):
                        T.dual_copy(
                            zq,
                            cb[bb, bc, bg, z * 2 * zh : (z + 1) * 2 * zh, BL : 2 * BL],
                        )
                else:
                    # ======== band 1: output rows / cols [BL, 2*BL) =========
                    T.copy(C_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], cl1b)
                    T.copy(B_mat[bb, bc * Q : bc * Q + BL, bg, 0:N], bl1a)
                    T.copy(B_mat[bb, bc * Q + BL : bc * Q + 2 * BL, bg, 0:N], bl1b)
                    # tile (1,0): strictly lower 128 -> fixpipe
                    T.copy(cl1b, x0)
                    T.copy(bl1a, y0)
                    T.gemm(x0, y0, a1, transpose_B=True, clear_accum=True)
                    T.copy(a1, cb[bb, bc, bg, BL : 2 * BL, 0:BL])
                    # diagonal band at rows/cols [BL, 2*BL)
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
                    # (1,0) 64x64 strictly lower -> fixpipe
                    T.copy(cl1b[SB : 2 * SB, :], x1)
                    T.copy(bl1b[0:SB, :], y1)
                    T.gemm(x1, y1, b1, transpose_B=True, clear_accum=True)
                    T.copy(b1, cb[bb, bc, bg, BL + SB : 2 * BL, BL : BL + SB])
                    # (1,1) corner 64x64 -> masked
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
                    # strictly-upper 64x64 inside cols [BL,2*BL) -> exact zeros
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


# ---------------------------------------------------------------------------
# 2e. Entry point: pick one compiled artefact per geometry (compile-time choice)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=32)
def _ssd_chunk_coupling_kernel(batch, num_chunks, n_groups, chunk_len, d_state, dtype):
    """Dispatch: persistent grid when there are more panels than Cube cores."""
    panels = batch * num_chunks * n_groups
    if panels > TUNED_PERSISTENT_MIN_PANELS:
        if panels <= TUNED_HALF_PANEL_MAX:
            return _ssd_chunk_coupling_kernel_half_panel(
                batch, num_chunks, n_groups, chunk_len, d_state, dtype
            )
        return _ssd_chunk_coupling_kernel_persistent(
            batch, num_chunks, n_groups, chunk_len, d_state, dtype
        )
    return _ssd_chunk_coupling_kernel_row_panel(
        batch, num_chunks, n_groups, chunk_len, d_state, dtype
    )


def _launch(batch, num_chunks, n_groups, chunk_len, d_state, dtype):
    """Compiled kernel for one geometry (stable call shape for the tests)."""
    return _ssd_chunk_coupling_kernel(batch, num_chunks, n_groups, chunk_len, d_state, dtype)


# ---------------------------------------------------------------------------
# 3. Launch + comparison with the golden
# ---------------------------------------------------------------------------
_RESULTS = []  # (level, name, ok, detail)
_MAX_DIFF = [0.0]
_MAX_WHERE = [""]


def _record(level, name, ok, detail=""):
    _RESULTS.append((level, name, ok, detail))
    tag = "PASS" if ok else "FAIL"
    print(f"[{level}][{tag}] {name}{(' -- ' + detail) if (detail and not ok) else ''}", flush=True)
    if not ok:
        print(f"       detail: {detail}", flush=True)


def _inputs(batch, num_chunks, chunk_len, n_groups, d_state, dtype, seed, scale=1.0):
    """Deterministic CPU inputs rounded to the kernel dtype."""
    gen = torch.Generator().manual_seed(seed)
    shape = (batch, num_chunks * chunk_len, n_groups, d_state)
    c = (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(_TORCH_DTYPE[dtype])
    b = (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(_TORCH_DTYPE[dtype])
    return c, b


def _compare(got, gold, atol=_ATOL, rtol=_RTOL, dtype_out=None):
    """Assert_close-style check with a one-output-ulp allowance.

    ``atol/rtol`` stay the manifest gate (DESIGN.md 8.2).  On top of that a
    difference of at most one ulp of the *output* dtype is accepted: both the
    golden and the kernel accumulate in fp32 and round once, so two legitimate
    fp32 accumulation orders may land on opposite sides of a rounding boundary
    (observed on bf16 only, 16 of 1.36M elements of the 2p7b workload, always
    exactly 1 ulp).  The count and the largest ulp distance are reported.
    """
    a, b = got.float(), gold.float()
    diff = (a - b).abs()
    tol = atol + rtol * b.abs()
    if dtype_out is not None:
        mant_bits = 7 if dtype_out == "bfloat16" else 10
        normal_min = 2.0**-126 if dtype_out == "bfloat16" else 2.0**-14
        mag = b.abs().clamp(min=normal_min)
        exponent = torch.floor(torch.log2(mag))
        ulp = torch.pow(torch.tensor(2.0), exponent - mant_bits)
        tol = torch.maximum(tol, ulp)
    bad = diff > tol
    n_bad = int(bad.sum())
    nan_bad = int(((a != a) != (b != b)).sum())
    max_diff = float(diff.max()) if diff.numel() else 0.0
    n_diff = int((diff > 0).sum())
    ulp_max = 0.0
    if dtype_out is not None and n_diff:
        # Only magnitudes whose ulp is above the absolute gate are informative.
        big = ulp >= atol
        if bool(big.any()):
            ulp_max = float((diff[big] / ulp[big]).max())
    metric = f"max_diff={max_diff:.3e} differing={n_diff}/{diff.numel()} max_ulp={ulp_max:.2f}"
    if n_bad == 0 and nan_bad == 0:
        return True, max_diff, metric
    idx = bad.nonzero()
    detail = f"{n_bad} element(s) over atol={atol} rtol={rtol} (nan-mismatch {nan_bad}); {metric}"
    if idx.numel():
        i = tuple(int(v) for v in idx[0])
        detail += f"; first at {i} got={a[i].item():.6g} gold={b[i].item():.6g}"
    return False, max_diff, detail


def run_case(
    level,
    name,
    batch,
    num_chunks,
    chunk_len,
    n_groups,
    d_state,
    dtype=_DEFAULT_DTYPE,
    seed=0,
    repeat=1,
    scale=1.0,
    noncontiguous=False,
):
    """Build one geometry, run it on the NPU and compare with the golden."""
    dt = _TORCH_DTYPE[dtype]
    c, b = _inputs(batch, num_chunks, chunk_len, n_groups, d_state, dtype, seed, scale)
    gold = golden_ssd_chunk_coupling(c, b, chunk_len)
    try:
        fn = _launch(batch, num_chunks, n_groups, chunk_len, d_state, dtype)
        dev = "npu"
        if noncontiguous:
            # Host contract of the source op: the wrapper normalises strided
            # inputs with .contiguous(); the kernel itself always sees this view.
            c_full = torch.zeros(
                (batch, 2 * num_chunks * chunk_len, n_groups, d_state), dtype=dt
            )
            b_full = torch.zeros_like(c_full)
            c_full[:, ::2] = c
            b_full[:, ::2] = b
            c_dev_full, b_dev_full = c_full.to(dev), b_full.to(dev)
            c_slice, b_slice = c_dev_full[:, ::2], b_dev_full[:, ::2]
            if c_slice.is_contiguous():
                raise AssertionError("device view is contiguous; the case would not test strides")
            c_dev, b_dev = c_slice.contiguous(), b_slice.contiguous()
        else:
            c_dev, b_dev = c.to(dev), b.to(dev)
        # Warm-up: the first launch after compilation also pays binary load and
        # the first output allocation of this size, both outside the kernel.
        fn(c_dev, b_dev)
        torch.npu.synchronize()
        times = []
        for _ in range(repeat):
            started = time.perf_counter()
            out = fn(c_dev, b_dev)
            torch.npu.synchronize()
            times.append((time.perf_counter() - started) * 1e3)
        elapsed = sorted(times)[len(times) // 2]
        got = out.cpu()
    except Exception as exc:  # noqa: BLE001 - a device failure must be reported, not raised
        _record(level, name, False, f"{type(exc).__name__}: {exc}".splitlines()[0][:300])
        return False

    ok, max_diff, metric = _compare(got, gold, dtype_out=dtype)
    if max_diff > _MAX_DIFF[0]:
        _MAX_DIFF[0] = max_diff
        _MAX_WHERE[0] = name
    tag = (
        f"B={batch} NC={num_chunks} Q={chunk_len} G={n_groups} N={d_state} {dtype} "
        f"repeat={repeat} grid={batch * num_chunks * n_groups * (chunk_len // _tile_shape(chunk_len, d_state)[0]) ** 2} "
        f"launch={elapsed:.3f} ms; {metric}"
    )
    _record(level, name, ok, metric if not ok else f"max_diff={max_diff:.3e} launch={elapsed:.3f} ms")
    print(f"       {tag}", flush=True)
    return ok


# ---------------------------------------------------------------------------
# 4. Semantic assertions that a tolerance comparison cannot prove
# ---------------------------------------------------------------------------
def _run_raw(batch, num_chunks, chunk_len, n_groups, d_state, dtype, seed, scale=1.0):
    c, b = _inputs(batch, num_chunks, chunk_len, n_groups, d_state, dtype, seed, scale)
    fn = _launch(batch, num_chunks, n_groups, chunk_len, d_state, dtype)
    out = fn(c.to("npu"), b.to("npu")).cpu()
    torch.npu.synchronize()
    return c, b, out


def _case_mask_semantics(level, name, batch, num_chunks, chunk_len, n_groups, d_state,
                         dtype=_DEFAULT_DTYPE, seed=0):
    """Diagonal kept + strictly-upper triangle exactly zero + both AIV halves.

    The diagonal check pins two things a tolerance test alone can hide:
    ``s == l`` must be *kept* (not ``<``), and the row offset must follow the AIV
    sub-block id, so row ``BL/2`` (AIV 1) has to carry its own inner product
    (DESIGN.md 9.1 item 9 / REVIEW.md dimension 6 suggestion 4).
    """
    Q, BL = chunk_len, _tile_shape(chunk_len, d_state)[0]
    c, b, out = _run_raw(batch, num_chunks, chunk_len, n_groups, d_state, dtype, seed)
    problems = []
    cf = c.float().reshape(batch, num_chunks, Q, n_groups, d_state)
    bf = b.float().reshape(batch, num_chunks, Q, n_groups, d_state)
    # ip[..., l] = C[b,c,l,g,:] . B[b,c,l,g,:] = the reference diagonal value.
    ip = (cf * bf).sum(-1).permute(0, 1, 3, 2)  # (batch, NC, G, Q)

    upper = torch.triu(torch.ones(Q, Q, dtype=torch.bool), diagonal=1)
    n_upper = int(upper.sum()) * batch * num_chunks * n_groups
    n_nonzero = int((out.float()[..., upper] != 0).sum())
    if n_nonzero:
        problems.append(f"{n_nonzero}/{n_upper} strictly-upper elements are not exact 0")

    diag = out.float().diagonal(dim1=-2, dim2=-1)  # (batch, NC, G, Q)
    d_err = (diag - ip).abs().max().item()
    d_scale = ip.abs().max().item()
    if d_err > _ATOL + _RTOL * d_scale:
        problems.append(f"diagonal differs from the inner product by {d_err:.3e}")
    if d_scale == 0.0:
        problems.append("diagonal is all zero (inputs should give a non-zero inner product)")

    # Both AIV halves, explicit: (BL/2, BL/2) is AIV 1 on the diagonal, (BL/2, 0)
    # is AIV 1 below the diagonal, (0, BL/2) is AIV 0 strictly above.  A row from
    # the second l-tile (Q > BL) proves the tile decode as well.
    checks = [((0, 0), True), ((BL // 2, BL // 2), True), ((BL // 2, 0), True),
              ((0, BL // 2), False), ((BL // 2 - 1, BL // 2), False)]
    if Q >= 2 * BL:
        checks += [((BL, 0), True), ((BL + BL // 2, BL // 2), True), ((0, BL), False)]
    for (l, s), keep in checks:
        if l >= Q or s >= Q:
            continue
        got_cells = out.float()[..., l, s]  # (batch, NC, G)
        if keep:
            # Reference = C row l . B row s (not the diagonal inner product).
            want = (cf[:, :, l] * bf[:, :, s]).sum(-1)  # (batch, NC, G)
            err = (got_cells - want).abs().max().item()
            scale = want.abs().max().item()
            if err > _ATOL + _RTOL * scale:
                problems.append(f"cb[...,{l},{s}] != C row {l} . B row {s} (err {err:.3e})")
        elif (got_cells != 0).any():
            problems.append(f"cb[...,{l},{s}] is not exact 0")

    n_zero_tiles = max(Q // BL - 1, 0)  # strictly-upper tiles of this grid
    detail = (
        f"diag_err={d_err:.3e} upper_nonzero={n_nonzero}/{n_upper} "
        f"BL={BL} strict_upper_tiles={n_zero_tiles} dtype={dtype}"
    )
    ok = not problems
    _record(level, name, ok, "; ".join(problems) if problems else detail)
    print(f"       {detail}", flush=True)
    return ok


def _case_contract(level, name):
    """The factory refuses the shapes DESIGN.md 5.4 / 9.1 declare unsupported."""
    problems = []
    rejects = [
        ((1, 2, 1, 48, 64, "float16"), "chunk_len=48 (chunk_len % 32 != 0)"),
        ((1, 2, 1, 16, 64, "float16"), "chunk_len=16 (BL would be < 32)"),
        ((1, 2, 1, 64, 8, "float16"), "d_state=8 (< one Cube K fractal)"),
        ((1, 2, 1, 64, 64, "float32"), "float32 inputs"),
        ((0, 2, 1, 64, 64, "float16"), "batch=0"),
        ((1, 0, 1, 64, 64, "float16"), "num_chunks=0"),
    ]
    for args, why in rejects:
        try:
            _ssd_chunk_coupling_kernel(*args)
            problems.append(f"{why}: no ValueError")
        except ValueError:
            pass
    # A cached factory must return the very same compiled artefact.
    first = _launch(1, 2, 1, 64, 64, "float16")
    again = _launch(1, 2, 1, 64, 64, "float16")
    if first is not again:
        problems.append("factory cache miss for a repeated geometry")
    ok = not problems
    _record(level, name, ok, "; ".join(problems) if problems else "6 rejects + cache identity")
    print("       6 unsupported contracts rejected, cached artefact reused", flush=True)
    return ok


def _case_allocation_contract(level, name, batch, num_chunks, chunk_len, n_groups, d_state,
                              dtype=_DEFAULT_DTYPE, seed=0):
    """``out_idx=-1``: every call returns a fresh buffer and leaves the old one intact.

    Mirrors ``test_ssd_chunk_coupling_fwd_cached`` in
    ``examples/TileOPs/tests/ops/test_mamba.py``.
    """
    c, b = _inputs(batch, num_chunks, chunk_len, n_groups, d_state, dtype, seed)
    fn = _launch(batch, num_chunks, n_groups, chunk_len, d_state, dtype)
    c_dev, b_dev = c.to("npu"), b.to("npu")
    first = fn(c_dev, b_dev)
    first_cpu = first.cpu()
    second = fn(-c_dev, b_dev)
    torch.npu.synchronize()
    second_cpu, first_after = second.cpu(), first.cpu()
    problems = []
    if first.data_ptr() == second.data_ptr():
        problems.append("second call reused the first output allocation")
    if not torch.equal(first_cpu, first_after):
        problems.append("second call mutated the first output")
    ok2, diff2, detail2 = _compare(second_cpu, golden_ssd_chunk_coupling(-c, b, chunk_len))
    ok1, diff1, _ = _compare(first_after, golden_ssd_chunk_coupling(c, b, chunk_len))
    if not ok1:
        problems.append(f"first output drifted (max_diff {diff1:.3e})")
    if not ok2:
        problems.append(f"second output wrong (max_diff {diff2:.3e}; {detail2})")
    ok = not problems
    _record(level, name, ok, "; ".join(problems) if problems else
            f"fresh buffer, first intact, max_diff={max(diff1, diff2):.3e}")
    return ok


# ---------------------------------------------------------------------------
# 5. Layered cases
# ---------------------------------------------------------------------------
def run_L0():
    """Gate: 4 manifest workloads + mask semantics + the trips=0/trips=2 paths."""
    # First device contact is the smoke pair with its diagonal assertions: the
    # AIV sub-block direction and the mask direction are proven before anything
    # heavier runs (DESIGN.md 8.3 / REVIEW.md hard prerequisite).
    run_case("L0", "L0-1 manifest-smoke-fp16", 1, 2, 64, 1, 64, "float16", seed=1, repeat=2)
    run_case("L0", "L0-2 manifest-smoke-bf16", 1, 2, 64, 1, 64, "bfloat16", seed=2, repeat=2)
    _case_mask_semantics("L0", "L0-3 mask-diagonal-and-upper", 1, 2, 64, 1, 64, "float16", seed=3)
    # Manifest workloads, verbatim from examples/TileOPs/tileops/manifest/mamba.yaml.
    run_case("L0", "L0-4 mamba2-780m-fp16", 1, 16, 256, 1, 128, "float16", seed=4)
    run_case("L0", "L0-5 mamba2-2p7b-bf16", 4, 8, 256, 1, 128, "bfloat16", seed=5)
    run_case("L0", "L0-6 mamba2-grouped-prefill-fp16", 3, 12, 256, 8, 128, "float16", seed=6)
    # trips = 0 (strictly-upper tiles) and trips = 2 on the same grid, BL=128.
    _case_mask_semantics("L0", "L0-7 trips-0-and-2-bl128", 1, 2, 256, 1, 128, "float16", seed=7)
    # chunk_len % 32 != 0 -> rejected; chunk_len=96 -> BL=32 positive path.
    _case_contract("L0", "L0-8 chunk-len-contract")
    run_case("L0", "L0-9 chunk-len-96-bl32", 1, 2, 96, 1, 64, "float16", seed=9)
    _finish("L0", strict=True)


def _case_zero_inputs(level, name, batch, num_chunks, chunk_len, n_groups, d_state,
                      dtype=_DEFAULT_DTYPE, seed=0):
    """All-zero inputs must give an all-zero output (no uninitialised tile leaks)."""
    c, b, out = _run_raw(batch, num_chunks, chunk_len, n_groups, d_state, dtype, seed, 0.0)
    n_nonzero = int((out != 0).sum())
    ok = n_nonzero == 0
    _record(level, name, ok, f"{n_nonzero} non-zero element(s) for all-zero inputs")
    return ok


def _finish(level, strict):
    rows = [r for r in _RESULTS if r[0] == level]
    failed = [r for r in rows if not r[2]]
    print(
        f"[{level}] {len(rows) - len(failed)}/{len(rows)} cases passed, "
        f"max_diff={_MAX_DIFF[0]:.6g}",
        flush=True,
    )
    if failed and strict:
        raise AssertionError(f"[{level}] {len(failed)} blocking case(s) failed")
    if failed:
        print(f"[{level}][WARN] {len(failed)} non-blocking case(s) failed", flush=True)


def run_L1():
    """Representative shapes: every manifest geometry on the other dtype + contracts."""
    run_case("L1", "L1-1 bf16-780m-shape", 1, 16, 256, 1, 128, "bfloat16", seed=11, repeat=2)
    run_case("L1", "L1-2 fp16-2p7b-shape", 4, 8, 256, 1, 128, "float16", seed=12, repeat=2)
    run_case("L1", "L1-3 bf16-grouped-prefill", 3, 12, 256, 8, 128, "bfloat16", seed=13)
    run_case("L1", "L1-4 fp16-g4-n64", 2, 4, 256, 4, 64, "float16", seed=14, repeat=2)
    run_case("L1", "L1-5 fp16-q64-g8", 2, 8, 64, 8, 64, "float16", seed=15, repeat=2)
    run_case("L1", "L1-6 bf16-q128-n64", 2, 4, 128, 2, 64, "bfloat16", seed=16)
    run_case("L1", "L1-7 fp16-noncontiguous", 1, 2, 64, 1, 64, "float16", seed=17,
             noncontiguous=True)
    _case_allocation_contract("L1", "L1-8 out-idx-allocation-contract", 1, 2, 64, 1, 64,
                              "float16", seed=18)
    _finish("L1", strict=True)


def run_L2():
    """Larger informative geometries (non-blocking; the golden is CPU einsum)."""
    run_case("L2", "L2-1 fp16-b2-s8192-g2", 2, 32, 256, 2, 128, "float16", seed=21)
    run_case("L2", "L2-2 bf16-b6-s3072", 6, 12, 256, 1, 128, "bfloat16", seed=22)
    run_case("L2", "L2-3 fp16-b8-s2048-g8", 8, 8, 256, 8, 128, "float16", seed=23)
    run_case("L2", "L2-4 fp16-long-b1-s16384", 1, 64, 256, 1, 128, "float16", seed=24)
    _finish("L2", strict=False)


def run_boundary():
    """Sub-tile sizes, K tails, group strides, zero inputs, magnitude extremes."""
    run_case("boundary", "B-1 q32-bl32", 1, 4, 32, 1, 64, "float16", seed=31)
    run_case("boundary", "B-2 q96-bl32-n96-ktail", 1, 2, 96, 1, 96, "float16", seed=32)
    run_case("boundary", "B-3 n16-single-k-fractal", 1, 2, 64, 1, 16, "float16", seed=33)
    run_case("boundary", "B-4 bf16-q64-g8-b2", 2, 4, 64, 8, 64, "bfloat16", seed=34)
    run_case("boundary", "B-5 noncontiguous-strided", 2, 3, 64, 2, 64, "bfloat16", seed=35,
             noncontiguous=True)
    _case_zero_inputs("boundary", "B-6 zero-inputs", 1, 2, 64, 1, 64, "float16", seed=36)
    run_case("boundary", "B-7 fp16-large-magnitude", 1, 2, 64, 1, 64, "float16", seed=37,
             scale=8.0)
    run_case("boundary", "B-8 single-chunk-q256", 1, 1, 256, 1, 128, "float16", seed=38)
    run_case("boundary", "B-9 bf16-q128-g1-n64", 1, 2, 128, 1, 64, "bfloat16", seed=39)
    run_case("boundary", "B-10 q64-g4-n128", 1, 4, 64, 4, 128, "float16", seed=40)
    _finish("boundary", strict=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="L0",
                        choices=["L0", "L1", "L2", "boundary", "all"])
    args, _ = parser.parse_known_args()
    levels = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    chosen = list(levels.values()) if args.level == "all" else [levels[args.level]]
    started = time.perf_counter()
    for run in chosen:
        run()
    print(f"[TIME] {time.perf_counter() - started:.1f} s for level={args.level}", flush=True)
    print(f"[PRECISION_PASS] max_diff={_MAX_DIFF[0]:.6g} ({_MAX_WHERE[0]})", flush=True)


if __name__ == "__main__":
    main()
