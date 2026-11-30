# --- round-5 tunables (spliced factory) -------------------------------------
# _SIMD_ILV   : GPT-J (adjacent-pair) SIMD rotate, one 64-lane fp32 register per
#               head-rotary block via vselr lane swap (16-bit, 2*half <= 64).
# _SIMD_SHIFT : small-half NeoX SIMD rotate (phi-2, half < 64): one 64-column
#               register per head, vselr shifts by half lanes (16-bit).
# _PRE_WIDE   : 16-bit NeoX full-half load, one vld + vcvt(part=0/1) per head
#               instead of two vld(UNPK) (needs 2*half == one 16-bit vreg).
_SIMD_ILV = 1
_SIMD_SHIFT = 1
_PRE_WIDE = 1
# Rows per sub-tile for the two new register paths.  A SimdVF call has a fixed
# cost (~0.3-0.6 us measured on 950PR: 6 calls of 48 head-rows each made the
# phi-2 path *slower* than the SIMT fallback), so these paths keep the block's
# row span (hence the block count) and only merge the sub-tiles:
# Measured winners (harness, 950PR): gptj 4 rows over an 8-row block span
# (1024 blocks), phi 3 rows over a 9-row span (112 blocks = two full waves).
_BT_ILV = 4
_BT_SHIFT = 3
_TILE_ELEMS_ILV = 16384
_HPC_ELEMS_ILV = 2048   # column elements one chunk may hold (interleaved path)
_STEP_ILV = 8           # rows one block walks (interleaved path)
_HPC_ELEMS_SHIFT = 2560  # column elements one chunk may hold (small-half path)
_STEP_SHIFT = 9          # rows one block walks (small-half path)
_TILE_ELEMS_PRE = 16384  # UB element budget for the 16-bit NeoX register path
_BT_ROT = 16             # rows per sub-tile for the 16-bit NeoX register path
_HPC_ELEMS_PRE = 2048    # column elements one chunk may hold (16-bit NeoX path)
_SKIP_TBL = 0  # DIAGNOSTIC ONLY: replace the GM cos/sin gather with constants


def _rope_positions_kernel(
    query_heads: int,
    key_heads: int,
    head_size: int,
    rotary_dim: int,
    max_position: int,
    dtype: str,
    position_dtype: str,
    offset_dtype: str | None,
    neox: bool,
    rot_vec: int,
    tail_vec: int,
    row_vec: int,
):
    """The frozen factory: ``(units_per_block, staged)`` returns the compiled program.

    Candidate ``c5`` (Stage 4 tuned): one UB buffer per block walks ``nsub``
    sub-tiles of ``bt`` rows in a two-stage ``T.Pipelined`` loop (``T.copy``
    GM->UB -> one in-place rotate pass -> ``T.copy`` UB->GM), and the cos/sin
    gather for the whole block span is hoisted out of that loop and moved
    ``_TAB_VEC`` columns per lane.

    Structure comes from the measurements in ``perf_opt/opt_log.md``:

    * GM traffic over ``T.copy`` instead of per-lane vector accesses: the same
      payload costs 322 us per-lane (8 B) / 245 us (16 B) vs 124 us over the DMA
      path on 950PR, so the tile must not be moved by the vector pipe.
    * One UB buffer rotated in place (Stage 3 used two buffers and five UB
      passes for one read + one write), and the copied tail columns need no
      handling at all because they are never touched.
    * Bigger blocks: the per-block fixed cost dominates small tiles (a 4-row
      block: 292 us, 16 rows: 206 us, 32 rows: 150 us, 64 rows: 142 us on the
      llama3-8b-b2-2k case), but a block taller than the call's row count would
      starve the 56 vector cores on the decode cases, so the row step is chosen
      from the number of column chunks: few chunks -> taller blocks.
    * The table gather (two guarded 4 B per-lane GM reads with an int64 row
      scale) is the largest single remaining cost when done per sub-tile;
      hoisting it to the block and widening it to 4 columns per lane takes the
      dominant case from 195.7 us to 150.4 us.

    ``units_per_block`` stays the wrapper's pair budget (2048) and is used only
    as a floor for the sub-tile pair count; the tiling itself follows the tuned
    constants above.  ``rot_vec`` / ``tail_vec`` / ``row_vec`` selected CUDA
    access widths and are accepted but unused here; ``staged`` accepts both
    values and compiles this one program.
    """
    if rotary_dim <= 0 or rotary_dim % 2 or rotary_dim > head_size:
        raise ValueError("rotary_dim must be positive, even and <= head_size")
    if query_heads <= 0 or key_heads < 0:
        raise ValueError("query_heads must be positive and key_heads not negative")
    if max_position <= 0:
        raise ValueError("max_position must be positive")
    if dtype not in _TORCH_DTYPE:
        raise ValueError(f"dtype: {dtype!r} is not one of {tuple(_TORCH_DTYPE)}")
    if position_dtype not in ("int32", "int64"):
        raise ValueError(f"position_dtype: {position_dtype!r} is not int32 or int64")
    if offset_dtype not in (None, "int32", "int64"):
        raise ValueError(f"offset_dtype: {offset_dtype!r} is not int32, int64 or None")
    if offset_dtype is not None and not key_heads:
        raise ValueError("offsets: an offsets call also carries a key")

    dim, rotary = head_size, rotary_dim
    half = rotary // 2
    # Register-path selection (compile-time, per geometry).  ``lanes64`` is the
    # fp32 vector width; both new forms rewrite one 64-column window per head.
    wide = _TORCH_DTYPE[dtype].itemsize == 4
    lanes64 = _SIMD_VL
    simd_rot = bool(_SIMD_ROT) and neox and (half % _SIMD_VL == 0)
    # A head base must also be 32 B aligned: the register load/store addresses
    # ``h*dim`` and an unaligned base makes the device reject the access with
    # error 507035 (found by the boundary suite: head_size 65).
    _head_align = (dim * _TORCH_DTYPE[dtype].itemsize) % 32 == 0
    simd_ilv = (bool(_SIMD_ILV) and (not neox) and (not wide) and _head_align
                and 2 * half <= lanes64 and dim >= lanes64)
    simd_shift = (bool(_SIMD_SHIFT) and neox and (not wide) and (not simd_rot)
                  and _head_align and 2 * half <= lanes64 and dim >= lanes64)
    # 16-bit NeoX whose halving is exactly one 16-bit vector register: one
    # full-register load plus ``vcvt(part=0/1)`` replaces two ``vld(UNPK)``.
    simd_wide = bool(_PRE_WIDE) and simd_rot and (not wide) and (2 * half == 2 * lanes64)
    # Heads per column chunk.  The cos/sin gather is per (row block, column
    # chunk), so a wider chunk is the only way to stop every chunk from
    # re-reading the same table rows.  The interleaved path pays for it with a
    # proportionally shorter row step (_STEP_ILV), which keeps bytes per block
    # and the block count (hence the decode case) where they were.
    if simd_ilv:
        _hpc_elems = _HPC_ELEMS_ILV
    elif simd_shift:
        _hpc_elems = _HPC_ELEMS_SHIFT
    elif simd_rot and not wide:
        _hpc_elems = _HPC_ELEMS_PRE
    else:
        _hpc_elems = 1024
    hpc_cap = max(1, _hpc_elems // dim)

    # A 2D UB buffer's row pitch must be a whole number of 32 B sectors, or the
    # device rejects the ``T.copy`` with error 507035 (no compile diagnostic).
    # ``head_size``/``rotary_dim`` may be odd or non-pow2 (65 / 24 / 2), so the
    # staging buffers are padded to the sector while every copy and every lane
    # access still works on the logical ``cols`` / ``half`` extent.
    _sector = 32 // _TORCH_DTYPE[dtype].itemsize

    def _pad(n):
        return max(_sector, ((n + _sector - 1) // _sector) * _sector)

    def _vf_threads(extent):
        """Threads for the in-place rotate VF: the largest power of two <= 256 that
        divides the pass's lane count.

        The rotate pass reads and writes one UB buffer, so the pipeline puts a
        shared-memory sync into it; such a sync can only be lowered when every
        participating warp is fully active, i.e. when the lane count is a whole
        number of warps.  Benchmark geometries have 512..2048 lanes per pass and
        keep 256 threads; odd ones (one key head with rotary_dim 24 -> 48 lanes)
        would otherwise leave a half warp and fail to compile (ThreadSync
        "participating threads are not warp-uniform").
        """
        t = _THREADS
        while t > 1 and extent % t:
            t //= 2
        return t

    def _hpc(heads):
        return max(d for d in range(1, min(hpc_cap, heads) + 1) if heads % d == 0)

    hpc_q = _hpc(query_heads)
    hpc_k = _hpc(key_heads) if key_heads else 0
    cols_q = hpc_q * dim
    cols_k = hpc_k * dim
    cols_max = max(cols_q, cols_k)
    nch_q = query_heads // hpc_q
    nch_k = key_heads // hpc_k if key_heads else 0
    q_width, k_width = query_heads * dim, key_heads * dim
    has_off = offset_dtype is not None
    out_idx = [6, 7] if has_off else [5, 6] if key_heads else [4]
    tvec = _TAB_VEC if (_TAB_VEC > 1 and half % _TAB_VEC == 0) else 1
    rvec = _ROT_VEC if (neox and _ROT_VEC > 1 and half % _ROT_VEC == 0) else 1

    def _program(units_per_block, staged):
        # Rows one block walks: a row block splits into ``nch_q + nch_k`` column
        # chunks, so a geometry with few chunks needs taller blocks to fill the
        # 56 vector cores -- and one with many chunks must keep the blocks small
        # or the decode calls starve.
        units = nch_q + nch_k
        step_target = _STEP_SMALL if units > 5 else _STEP_BIG
        ub_rows = max(1, _TILE_ELEMS // cols_max)
        budget_rows = max(1, int(units_per_block) * _BUDGET_MULT // (hpc_q * half))
        bt = max(1, min(step_target // _SUB_DIV, ub_rows, max(budget_rows, 1)))
        nsub = max(1, (step_target + bt - 1) // bt)
        step = bt * nsub  # rows one block walks
        # Row tiling of the two register paths: merge sub-tiles (the per
        # SimdVF-call fixed cost dominates a small tile) and, for the interleaved
        # path, hold the row span at _STEP_ILV so the wider column chunk does not
        # change the block count.
        ub_ilv = max(1, _TILE_ELEMS_ILV // cols_max)
        if simd_ilv:
            step = _STEP_ILV
            bt = max(1, min(_BT_ILV, ub_ilv, max(budget_rows, 1), step))
            nsub = max(1, (step + bt - 1) // bt)
        elif simd_shift:
            step = _STEP_SHIFT
            bt = max(1, min(_BT_SHIFT, ub_ilv, max(budget_rows, 1), step))
            nsub = max(1, (step + bt - 1) // bt)
        elif simd_rot and not wide:
            # 16-bit NeoX (llama prefill/decode): same per-call argument -- merge
            # the 8 sub-tiles into a few bigger ones.
            bt = max(1, min(_BT_ROT, max(1, _TILE_ELEMS_PRE // cols_max), step_target))
            nsub = max(1, (step_target + bt - 1) // bt)
            step = bt * nsub
        cols_pad = _pad(cols_max)
        half_pad = _pad(half)
        tokens = T.dynamic("num_tokens")
        nrb = T.ceildiv(tokens, step)
        nq = nrb * nch_q
        nblocks = nq + nrb * nch_k

        @T.macro
        def side(X, Y, POS, OFF, COS, SIN, row_ub, cs_ub, sn_ub, x_ub, hpc, cols, rthreads, rb, cb,
                 cs2_ub, sn2_ub, idx_ub):
            """One tensor's column chunk at ``cb`` over ``nsub`` sub-tiles from ``rb``."""
            c0 = cb * cols
            base = rb * step
            with T.SimtVF(threads=_THREADS):
                for i in T.Parallel(step):
                    r = T.min(base + i, tokens - 1)
                    seen = T.cast(POS[r], "int64")
                    if has_off:
                        seen = seen + T.cast(OFF[r], "int64")
                    row_ub[i] = T.cast(T.max(0, T.min(seen, max_position - 1)), "int32")
                if _SKIP_TBL:
                    for i, k in T.Parallel(step, half):
                        cs_ub[i, k] = T.cast(1.0, dtype)
                        sn_ub[i, k] = T.cast(0.0, dtype)
                elif tvec > 1:
                    for i, kk in T.Parallel(step, half // tvec):
                        for v in T.vectorized(tvec):
                            cs_ub[i, kk * tvec + v] = COS[row_ub[i], kk * tvec + v]
                    for i, kk in T.Parallel(step, half // tvec):
                        for v in T.vectorized(tvec):
                            sn_ub[i, kk * tvec + v] = SIN[row_ub[i], kk * tvec + v]
                else:
                    for i, k in T.Parallel(step, half):
                        cs_ub[i, k] = COS[row_ub[i], k]
                    for i, k in T.Parallel(step, half):
                        sn_ub[i, k] = SIN[row_ub[i], k]
                if simd_ilv or simd_shift:
                    # Per-row register pattern built from the staged table rows
                    # (UB reads only): the swap/shift index is row-invariant.
                    for j in T.Parallel(lanes64):
                        if simd_ilv:
                            idx_ub[j] = j ^ 1
                        else:
                            idx_ub[j] = ((j + half) if j < half
                                         else ((j - half) if j < 2 * half else j))
                    for i, j in T.Parallel(step, lanes64):
                        if simd_ilv:
                            kk = j % (2 * half)
                            cs2_ub[i, j] = cs_ub[i, kk // 2]
                            sn2_ub[i, j] = ((-sn_ub[i, kk // 2]) if kk % 2 == 0
                                            else sn_ub[i, kk // 2])
                        else:
                            if j < half:
                                cs2_ub[i, j] = cs_ub[i, j]
                                sn2_ub[i, j] = -sn_ub[i, j]
                            elif j < 2 * half:
                                cs2_ub[i, j] = cs_ub[i, j - half]
                                sn2_ub[i, j] = sn_ub[i, j - half]
                            else:
                                cs2_ub[i, j] = T.cast(1.0, dtype)
                                sn2_ub[i, j] = T.cast(0.0, dtype)
            for s in T.Pipelined(nsub, num_stages=_NUM_STAGES):
                row0 = base + s * bt
                nr = T.min(bt, tokens - row0)
                T.copy(X[row0 : row0 + nr, c0 : c0 + cols], x_ub[0:nr, 0:cols])
                if simd_ilv or simd_shift:
                    # One vld + one vcvt per head: the 64-column window holds the
                    # whole rotated block (GPT-J: 32 pairs) or the lo/hi halves
                    # (NeoX small half); ``vselr`` brings the partner lanes into
                    # place, so the rotate is two arithmetic instructions, and
                    # ``vsts(PK_B32)`` writes the narrowed result dense. The
                    # store mask is a 32-bit lane mask limited to ``2*half`` so
                    # the unrotated columns keep their loaded value.
                    with T.SimdVF():
                        m32 = T.simd.update_mask(2 * half, 32)
                        idx = T.simd.vld(idx_ub[0])
                        acc = T.simd.alloc_local((1,), "float32")
                        for i in T.serial(bt):
                            c2 = T.simd.vcvt(
                                T.simd.vld(cs2_ub[s * bt + i, 0], dist="UNPK_B16"),
                                "float32", part=0)
                            s2 = T.simd.vcvt(
                                T.simd.vld(sn2_ub[s * bt + i, 0], dist="UNPK_B16"),
                                "float32", part=0)
                            for h in T.serial(hpc):
                                xv = T.simd.vcvt(
                                    T.simd.vld(x_ub[i, h * dim], dist="UNPK_B16"),
                                    "float32", part=0)
                                xs = T.simd.vselr(xv, idx)
                                acc[0] = T.simd.vmul(xv, c2)
                                T.simd.vmula(acc[0], xs, s2)
                                T.simd.vsts(
                                    x_ub[i, h * dim],
                                    T.simd.vcvt(acc[0], dtype, part=0, sat=False),
                                    m32, "PK_B32",
                                )
                elif simd_rot:
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        for i in T.serial(bt):
                            for ch in T.serial(half // _SIMD_VL):
                                if wide:
                                    cs = T.simd.vld(cs_ub[s * bt + i, ch * _SIMD_VL])
                                    sn = T.simd.vld(sn_ub[s * bt + i, ch * _SIMD_VL])
                                else:
                                    cs = T.simd.vcvt(T.simd.vld(cs_ub[s * bt + i, ch * _SIMD_VL],
                                                                dist="UNPK_B16"), "float32", part=0)
                                    sn = T.simd.vcvt(T.simd.vld(sn_ub[s * bt + i, ch * _SIMD_VL],
                                                                dist="UNPK_B16"), "float32", part=0)
                                for h in T.serial(hpc):
                                    lo = h * dim + ch * _SIMD_VL
                                    hi = lo + half
                                    if wide:
                                        x_lo = T.simd.vld(x_ub[i, lo])
                                        x_hi = T.simd.vld(x_ub[i, hi])
                                    elif simd_wide:
                                        # One full 16-bit register (2*half columns)
                                        # + two half-selects replaces two loads.
                                        xv = T.simd.vld(x_ub[i, lo])
                                        x_lo = T.simd.vcvt(xv, "float32", part=0)
                                        x_hi = T.simd.vcvt(xv, "float32", part=1)
                                    else:
                                        x_lo = T.simd.vcvt(T.simd.vld(x_ub[i, lo], dist="UNPK_B16"),
                                                           "float32", part=0)
                                        x_hi = T.simd.vcvt(T.simd.vld(x_ub[i, hi], dist="UNPK_B16"),
                                                           "float32", part=0)
                                    r_lo = T.simd.vsub(T.simd.vmul(x_lo, cs), T.simd.vmul(x_hi, sn))
                                    r_hi = T.simd.vadd(T.simd.vmul(x_hi, cs), T.simd.vmul(x_lo, sn))
                                    if wide:
                                        T.simd.vsts(x_ub[i, lo], r_lo)
                                        T.simd.vsts(x_ub[i, hi], r_hi)
                                    else:
                                        T.simd.vsts(x_ub[i, lo],
                                                    T.simd.vcvt(r_lo, dtype, part=0, sat=False),
                                                    mask=full, dist="PK_B32")
                                        T.simd.vsts(x_ub[i, hi],
                                                    T.simd.vcvt(r_hi, dtype, part=0, sat=False),
                                                    mask=full, dist="PK_B32")
                else:
                    with T.SimtVF(threads=rthreads):
                        if rvec > 1:
                            for i, h, kk in T.Parallel(bt, hpc, half // rvec):
                                for v in T.vectorized(rvec):
                                    k = kk * rvec + v
                                    lo = h * dim + k
                                    hi = lo + half
                                    cs = T.cast(cs_ub[s * bt + i, k], "float32")
                                    sn = T.cast(sn_ub[s * bt + i, k], "float32")
                                    x_lo = T.cast(x_ub[i, lo], "float32")
                                    x_hi = T.cast(x_ub[i, hi], "float32")
                                    x_ub[i, lo] = T.cast(x_lo * cs - x_hi * sn, dtype)
                                    x_ub[i, hi] = T.cast(x_hi * cs + x_lo * sn, dtype)
                        else:
                            for i, p in T.Parallel(bt, hpc * half):
                                h = p // half
                                k = p - h * half
                                lo = h * dim + (k if neox else 2 * k)
                                hi = lo + (half if neox else 1)
                                cs = T.cast(cs_ub[s * bt + i, k], "float32")
                                sn = T.cast(sn_ub[s * bt + i, k], "float32")
                                x_lo = T.cast(x_ub[i, lo], "float32")
                                x_hi = T.cast(x_ub[i, hi], "float32")
                                x_ub[i, lo] = T.cast(x_lo * cs - x_hi * sn, dtype)
                                x_ub[i, hi] = T.cast(x_hi * cs + x_lo * sn, dtype)
                T.copy(x_ub[0:nr, 0:cols], Y[row0 : row0 + nr, c0 : c0 + cols])

        if has_off:

            @T.prim_func
            def main(
                positions: T.Tensor((tokens,), position_dtype),
                query: T.Tensor((tokens, q_width), dtype),
                key: T.Tensor((tokens, k_width), dtype),
                offsets: T.Tensor((tokens,), offset_dtype),
                cos_table: T.Tensor((max_position, half), dtype),
                sin_table: T.Tensor((max_position, half), dtype),
                query_out: T.Tensor((tokens, q_width), dtype),
                key_out: T.Tensor((tokens, k_width), dtype),
            ) -> None:
                with T.Kernel(nblocks) as bx:
                    x_ub = T.alloc_shared((bt, cols_pad), dtype)
                    cs_ub = T.alloc_shared((step, half_pad), dtype)
                    sn_ub = T.alloc_shared((step, half_pad), dtype)
                    row_ub = T.alloc_shared((step,), "int32")
                    if simd_ilv or simd_shift:
                        cs2_ub = T.alloc_shared((step, lanes64), dtype)
                        sn2_ub = T.alloc_shared((step, lanes64), dtype)
                        idx_ub = T.alloc_shared((lanes64,), "int32")
                    else:
                        cs2_ub = sn2_ub = idx_ub = None
                    if bx < nq:
                        side(
                            query, query_out, positions, offsets, cos_table, sin_table,
                            row_ub, cs_ub, sn_ub, x_ub, hpc_q, cols_q, _vf_threads(bt * hpc_q * half),
                            bx // nch_q, bx % nch_q, cs2_ub, sn2_ub, idx_ub,
                        )
                    else:
                        t = bx - nq
                        side(
                            key, key_out, positions, offsets, cos_table, sin_table,
                            row_ub, cs_ub, sn_ub, x_ub, hpc_k, cols_k, _vf_threads(bt * hpc_k * half),
                            t // nch_k, t % nch_k, cs2_ub, sn2_ub, idx_ub,
                        )

        elif key_heads:

            @T.prim_func
            def main(
                positions: T.Tensor((tokens,), position_dtype),
                query: T.Tensor((tokens, q_width), dtype),
                key: T.Tensor((tokens, k_width), dtype),
                cos_table: T.Tensor((max_position, half), dtype),
                sin_table: T.Tensor((max_position, half), dtype),
                query_out: T.Tensor((tokens, q_width), dtype),
                key_out: T.Tensor((tokens, k_width), dtype),
            ) -> None:
                with T.Kernel(nblocks) as bx:
                    x_ub = T.alloc_shared((bt, cols_pad), dtype)
                    cs_ub = T.alloc_shared((step, half_pad), dtype)
                    sn_ub = T.alloc_shared((step, half_pad), dtype)
                    row_ub = T.alloc_shared((step,), "int32")
                    if simd_ilv or simd_shift:
                        cs2_ub = T.alloc_shared((step, lanes64), dtype)
                        sn2_ub = T.alloc_shared((step, lanes64), dtype)
                        idx_ub = T.alloc_shared((lanes64,), "int32")
                    else:
                        cs2_ub = sn2_ub = idx_ub = None
                    if bx < nq:
                        side(
                            query, query_out, positions, positions, cos_table, sin_table,
                            row_ub, cs_ub, sn_ub, x_ub, hpc_q, cols_q, _vf_threads(bt * hpc_q * half),
                            bx // nch_q, bx % nch_q, cs2_ub, sn2_ub, idx_ub,
                        )
                    else:
                        t = bx - nq
                        side(
                            key, key_out, positions, positions, cos_table, sin_table,
                            row_ub, cs_ub, sn_ub, x_ub, hpc_k, cols_k, _vf_threads(bt * hpc_k * half),
                            t // nch_k, t % nch_k, cs2_ub, sn2_ub, idx_ub,
                        )

        else:

            @T.prim_func
            def main(
                positions: T.Tensor((tokens,), position_dtype),
                query: T.Tensor((tokens, q_width), dtype),
                cos_table: T.Tensor((max_position, half), dtype),
                sin_table: T.Tensor((max_position, half), dtype),
                query_out: T.Tensor((tokens, q_width), dtype),
            ) -> None:
                with T.Kernel(nblocks) as bx:
                    x_ub = T.alloc_shared((bt, cols_pad), dtype)
                    cs_ub = T.alloc_shared((step, half_pad), dtype)
                    sn_ub = T.alloc_shared((step, half_pad), dtype)
                    row_ub = T.alloc_shared((step,), "int32")
                    if simd_ilv or simd_shift:
                        cs2_ub = T.alloc_shared((step, lanes64), dtype)
                        sn2_ub = T.alloc_shared((step, lanes64), dtype)
                        idx_ub = T.alloc_shared((lanes64,), "int32")
                    else:
                        cs2_ub = sn2_ub = idx_ub = None
                    side(
                        query, query_out, positions, positions, cos_table, sin_table,
                        row_ub, cs_ub, sn_ub, x_ub, hpc_q, cols_q, _vf_threads(bt * hpc_q * half),
                        bx // nch_q, bx % nch_q, cs2_ub, sn2_ub, idx_ub,
                    )

        return tilelang.compile(main, target="ascend", out_idx=out_idx)

    return _program


