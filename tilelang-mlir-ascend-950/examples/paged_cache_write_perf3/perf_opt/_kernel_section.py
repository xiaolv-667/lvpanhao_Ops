# ---------------------------------------------------------------------------
# 2. Kernel: staged row-tile DMA, manual sync on the fp8 scatter, lane store
#    for 16-bit
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=256)
def _build(heads_kv, dim, physical_tokens, in_dtype, cache_dtype, cols, rows):
    """Compile one specialised program; cached per geometry and tile shape."""
    row_width = heads_kv * dim
    quantized = cache_dtype == _FP8_E4M3FN
    cols = cols if (row_width % cols == 0 and cols <= row_width) else row_width
    nchunks = row_width // cols
    tokens = T.dynamic("tokens")
    slot_dtype = "int32" if physical_tokens < 2**31 else "int64"
    # fp8 stores are one byte wide: the vector path cannot widen them, so the
    # quantised build keeps the DMA store (a row segment) while a 16-bit tile big
    # enough to fill the lanes stores straight to GM with no MTE3 drain per row.
    store_dma = quantized or rows * cols < 4096
    # lane count of the conversion pass: the pass is issue bound, so it wants
    # the largest thread domain that still gives every lane a whole 4-element
    # group (measured on the fp8 case: 1024 -> 14.4 us, 2048 -> 11.4 us)
    base_threads = 1024 if (quantized and rows * cols >= 16384) else (
        512 if rows * cols >= 8192 else _THREADS)
    if quantized and _K_THREADS:
        want = min(_K_THREADS, max(32, (rows * cols) // 2))
        threads = 32
        while threads * 2 <= want:
            threads *= 2
    else:
        threads = base_threads
    item = 1 if quantized else 2
    pad = 32 // item
    cols_pad = ((cols + pad - 1) // pad) * pad
    # Manual sync for the quantised DMA-store path (see the module docstring).
    manual = quantized and store_dma
    # Stage this block's slots with one descriptor instead of one scalar GM read
    # per row: the per-row reads ($_K_SLOT_DMA) put ~1/3 of the block's core
    # cycles on the scalar pipe.  A copy narrower than 32 B would be rounded up
    # by the backend (TRAP-950-partial-gm2ub-load), so small tiles keep the
    # per-row reads.
    slot_dma = manual and _K_SLOT_DMA and rows * 8 >= 32
    # The clamp to +-448 before the e4m3 cast is what torch's reference does;
    # the backend's cast already saturates finite values (__ASC_SATFINITE), so
    # the clamp only adds a NaN test and two selects per element.  Kept as a
    # knob until the byte-exact levels confirm the cast reproduces it.
    clamp = _K_CLAMP
    # Probe-only variants of the conversion (attribution of the vector time):
    # "mul" replaces the divide by a multiply, "castonly" drops the fp32 stage.
    # Neither is numerically acceptable; only "div" ships.
    conv = _K_CONV
    store = _K_STORE

    @T.macro
    def load(X, x_ub, rb, cb, eid):
        """Stage this block's rows of one tensor into UB with one descriptor."""
        row0 = rb * rows
        nr = T.min(rows, tokens - row0)
        c0 = cb * cols
        T.copy(X[row0 : row0 + nr, c0 : c0 + cols], x_ub[0:nr, 0:cols])
        if manual:
            T.ascend_set_flag("MTE2_V", eid)

    @T.macro
    def convert(scale, x_ub, x8_ub, eid):
        """Divide by the scale and narrow to e4m3 in the vector pipe."""
        if manual:
            T.ascend_wait_flag("MTE2_V", eid)
        with T.SimtVF(threads=threads):
            if conv == "castonly":
                for i, c in T.Parallel(rows, cols):
                    x8_ub[i, c] = T.cast(x_ub[i, c], cache_dtype)
            elif conv == "mul":
                for i, c in T.Parallel(rows, cols):
                    x8_ub[i, c] = T.cast(
                        T.cast(x_ub[i, c], "float32") * (1.0 / scale), cache_dtype
                    )
            elif _K_CLAMP_MODE == "minmax1":
                # min-then-max: for +-inf this saturates, and it keeps NaN only
                # if the backend's vmin/vmax propagate it (checked by L0-5)
                for i, c in T.Parallel(rows, cols):
                    x8_ub[i, c] = T.cast(
                        T.max(
                            T.min(T.cast(x_ub[i, c], "float32") / scale, _FP8_MAX),
                            -_FP8_MAX,
                        ),
                        cache_dtype,
                    )
            elif _K_CLAMP_MODE == "minmax_nan":
                # same values as torch's clamp with two min/max ops plus one
                # NaN passthrough (the backend's min/max return the non-NaN
                # operand, so a bare min/max chain loses NaN -> 448/-448)
                for i, c in T.Parallel(rows, cols):
                    yf = T.cast(x_ub[i, c], "float32") / scale
                    x8_ub[i, c] = T.cast(
                        T.if_then_else(
                            T.isnan(yf),
                            yf,
                            T.max(T.min(yf, _FP8_MAX), -_FP8_MAX),
                        ),
                        cache_dtype,
                    )
            elif _K_CLAMP_MODE == "minmax2":
                for i, c in T.Parallel(rows, cols):
                    x8_ub[i, c] = T.cast(
                        T.min(
                            T.max(T.cast(x_ub[i, c], "float32") / scale, -_FP8_MAX),
                            _FP8_MAX,
                        ),
                        cache_dtype,
                    )
            elif clamp:
                for i, c in T.Parallel(rows, cols):
                    x8_ub[i, c] = T.cast(
                        T.clamp(
                            T.cast(x_ub[i, c], "float32") / scale, -_FP8_MAX, _FP8_MAX
                        ),
                        cache_dtype,
                    )
            else:
                for i, c in T.Parallel(rows, cols):
                    x8_ub[i, c] = T.cast(
                        T.cast(x_ub[i, c], "float32") / scale, cache_dtype
                    )
        if manual:
            T.ascend_set_flag("V_MTE3", eid)

    @T.macro
    def scatter(XPages, x8_ub, slot_ub, Slots, rb, cb, eid):
        """Store one row segment per named slot; no ordering between rows."""
        row0 = rb * rows
        nr = T.min(rows, tokens - row0)
        one_row = T.min(nr, 1)  # provably 1, but never folded into a literal
        c0 = cb * cols
        if manual:
            T.ascend_wait_flag("V_MTE3", eid)
        if _K_FULLGUARD:
            # full blocks skip the per-row extent test; only the tail carries it
            if row0 + rows <= tokens:
                for i in T.unroll(rows):
                    slot = T.cast(Slots[row0 + i], slot_dtype)
                    if slot >= 0:
                        T.copy(
                            x8_ub[i : i + 1, 0:cols],
                            XPages[slot : slot + one_row, c0 : c0 + cols],
                        )
            else:
                for i in T.unroll(rows):
                    if row0 + i < tokens:
                        slot = T.cast(Slots[row0 + i], slot_dtype)
                        if slot >= 0:
                            T.copy(
                                x8_ub[i : i + 1, 0:cols],
                                XPages[slot : slot + one_row, c0 : c0 + cols],
                            )
            return
        if store == "none":
            # probe only: two descriptors per block, no scatter
            for i in T.unroll(1):
                T.copy(
                    x8_ub[i : i + 1, 0:cols],
                    XPages[(row0 + i) : (row0 + i) + one_row, c0 : c0 + cols],
                )
        elif store == "fixedslot":
            # probe only: same descriptor count, contiguous destinations
            for i in T.unroll(rows):
                T.copy(
                    x8_ub[i : i + 1, 0:cols],
                    XPages[(row0 + i) : (row0 + i) + one_row, c0 : c0 + cols],
                )
        else:
            for i in T.unroll(rows):
                if row0 + i < tokens:
                    if slot_dma:
                        slot = T.cast(slot_ub[i], slot_dtype)
                    else:
                        slot = T.cast(Slots[row0 + i], slot_dtype)
                    if slot >= 0:
                        T.copy(
                            x8_ub[i : i + 1, 0:cols],
                            XPages[slot : slot + one_row, c0 : c0 + cols],
                        )

    if quantized:

        @T.prim_func
        def _fp8(
            K: T.Tensor((tokens, row_width), in_dtype),
            V: T.Tensor((tokens, row_width), in_dtype),
            KPages: T.Tensor((physical_tokens, row_width), cache_dtype),
            VPages: T.Tensor((physical_tokens, row_width), cache_dtype),
            Slots: T.Tensor((tokens,), "int64"),
            KScale: T.Tensor((1,), "float32"),
            VScale: T.Tensor((1,), "float32"),
        ) -> None:
            with T.Kernel(T.ceildiv(tokens, rows) * nchunks) as bx:
                rb = bx // nchunks
                cb = bx % nchunks
                row0 = rb * rows
                nr = T.min(rows, tokens - row0)
                slot_ub = T.alloc_shared((rows,), "int64")
                x_ub_k = T.alloc_shared((rows, cols_pad), in_dtype)
                x8_k = T.alloc_shared((rows, cols_pad), cache_dtype)
                if slot_dma:
                    # issued first so its latency overlaps the row loads
                    T.copy(Slots[row0 : row0 + nr], slot_ub[0:nr])
                    T.ascend_set_flag("MTE2_S", 2)
                if _K_INTERLEAVE:
                    # store K while V converts: the store pipe and the vector
                    # pipe are independent, and the two pools share no buffer
                    x_ub_v = T.alloc_shared((rows, cols_pad), in_dtype)
                    x8_v = T.alloc_shared((rows, cols_pad), cache_dtype)
                    load(K, x_ub_k, rb, cb, 0)
                    load(V, x_ub_v, rb, cb, 1)
                    if slot_dma:
                        T.ascend_wait_flag("MTE2_S", 2)
                    convert(KScale[0], x_ub_k, x8_k, 0)
                    scatter(KPages, x8_k, slot_ub, Slots, rb, cb, 0)
                    convert(VScale[0], x_ub_v, x8_v, 1)
                    scatter(VPages, x8_v, slot_ub, Slots, rb, cb, 1)
                elif _K_HOIST:
                    x_ub_v = T.alloc_shared((rows, cols_pad), in_dtype)
                    x8_v = T.alloc_shared((rows, cols_pad), cache_dtype)
                    load(K, x_ub_k, rb, cb, 0)
                    load(V, x_ub_v, rb, cb, 1)
                    if slot_dma:
                        T.ascend_wait_flag("MTE2_S", 2)
                    convert(KScale[0], x_ub_k, x8_k, 0)
                    convert(VScale[0], x_ub_v, x8_v, 1)
                    scatter(KPages, x8_k, slot_ub, Slots, rb, cb, 0)
                    scatter(VPages, x8_v, slot_ub, Slots, rb, cb, 1)
                else:
                    x_ub_v = T.alloc_shared((rows, cols_pad), in_dtype)
                    x8_v = T.alloc_shared((rows, cols_pad), cache_dtype)
                    load(K, x_ub_k, rb, cb, 0)
                    if slot_dma:
                        T.ascend_wait_flag("MTE2_S", 2)
                    convert(KScale[0], x_ub_k, x8_k, 0)
                    scatter(KPages, x8_k, slot_ub, Slots, rb, cb, 0)
                    load(V, x_ub_v, rb, cb, 1)
                    convert(VScale[0], x_ub_v, x8_v, 1)
                    scatter(VPages, x8_v, slot_ub, Slots, rb, cb, 1)
                if manual:
                    # one drain per block so the rows are on GM before it ends
                    T.ascend_pipe_barrier("PIPE_MTE3")

        if manual:
            return tilelang.compile(
                _fp8,
                target="ascend",
                out_idx=[],
                pass_configs={"tl.enable_auto_schedule": False},
            )
        return tilelang.compile(_fp8, target="ascend", out_idx=[])

    @T.macro
    def one_16bit(X, XPages, Slots, rb, cb, eid):
        """Stage this block's rows of one tensor, convert them, scatter them."""
        row0 = rb * rows
        nr = T.min(rows, tokens - row0)
        one_row = T.min(nr, 1)  # provably 1, but never folded into a literal
        c0 = cb * cols
        x_ub = T.alloc_shared((rows, cols_pad), in_dtype)
        T.copy(X[row0 : row0 + nr, c0 : c0 + cols], x_ub[0:nr, 0:cols])
        if store_dma:
            for i in T.unroll(rows):
                if row0 + i < tokens:
                    slot = T.cast(Slots[row0 + i], slot_dtype)
                    if slot >= 0:
                        T.copy(
                            x_ub[i : i + 1, 0:cols],
                            XPages[slot : slot + one_row, c0 : c0 + cols],
                        )
        else:
            slot_ub = T.alloc_shared((rows,), "int32")
            with T.SimtVF(threads=threads):
                for i in T.Parallel(rows):
                    slot_ub[i] = T.cast(Slots[T.min(row0 + i, tokens - 1)], slot_dtype)
                for i, c in T.Parallel(rows, cols):
                    slot = slot_ub[i]
                    if (row0 + i < tokens) and (slot >= 0):
                        XPages[slot, c0 + c] = x_ub[i, c]

    @T.prim_func
    def _16bit(
        K: T.Tensor((tokens, row_width), in_dtype),
        V: T.Tensor((tokens, row_width), in_dtype),
        KPages: T.Tensor((physical_tokens, row_width), cache_dtype),
        VPages: T.Tensor((physical_tokens, row_width), cache_dtype),
        Slots: T.Tensor((tokens,), "int64"),
    ) -> None:
        with T.Kernel(T.ceildiv(tokens, rows) * nchunks) as bx:
            one_16bit(K, KPages, Slots, bx // nchunks, bx % nchunks, 0)
            one_16bit(V, VPages, Slots, bx // nchunks, bx % nchunks, 1)

    return tilelang.compile(_16bit, target="ascend", out_idx=[])


def _paged_cache_write_kernel(heads_kv, dim, physical_tokens, in_dtype, cache_dtype):
    """Frozen factory: geometry and dtypes in, ``(block_rows, block_cols)`` out."""
    if in_dtype not in _IN_DTYPES:
        raise ValueError(f"dtype: input dtype {in_dtype!r} is not one of {_IN_DTYPES}")
    if cache_dtype != _FP8_E4M3FN and cache_dtype != in_dtype:
        raise ValueError(
            f"dtype: cache dtype {cache_dtype!r} is neither {_FP8_E4M3FN!r} "
            f"nor the input dtype {in_dtype!r}"
        )

    def _func(block_rows, block_cols):
        return _build(
            heads_kv, dim, physical_tokens, in_dtype, cache_dtype, block_cols, block_rows
        )

    return _func


def pick_config(tokens, heads_kv, dim, physical_tokens, in_dtype, cache_dtype):
    """Row-tile height, whole row per DMA.

    16-bit keeps the round-2 policy (``tokens / 32`` rows, capped at 32): it runs
    at the HBM ceiling for prefill and is launch bound below that.

    The quantised build spreads its blocks over the 56 vector cores: it takes the
    smallest whole number of waves and the row tile that fills them (see the
    ``snap`` branch for the measured tile family).
    """
    row_width = heads_kv * dim
    quantized = cache_dtype == _FP8_E4M3FN
    if _K_ROWS_POLICY == "base":
        rows = max(1, -(-tokens // 32))
        rows = min(rows, 48 if quantized else 32)
        rows = min(rows, max(1, tokens // 4))
        if quantized:
            # the conversion pass needs two elements per lane
            rows = max(rows, -(-256 // row_width))
        return rows, row_width
    if not quantized:
        rows = max(1, -(-tokens // 32))
        rows = min(rows, 32)
        rows = min(rows, max(1, tokens // 4))
        return rows, row_width
    waves = max(1, -(-tokens // (_VECTOR_CORES * _FP8_MAX_ROWS)))
    nblocks = _VECTOR_CORES * waves
    rows = max(1, -(-tokens // nblocks))
    rows = min(rows, _FP8_MAX_ROWS)
    if _K_ROWS_POLICY == "snap":
        # Tile family measured fast on 950PR: one row above a multiple of 16
        # leaves every lane a whole number of 4-element groups plus a half
        # group, and keeps the block count inside the wave count.
        # 4096 tokens: 40x512 x 103 blocks -> 11.4 us (37x512 was 39 us,
        # 32x512 15.8 us); 1024 tokens: 24x512 x 43 blocks -> 4.5 us.
        rows = ((rows + 7) // 16) * 16 + 8
        rows = min(rows, _FP8_MAX_ROWS, max(1, tokens))
    return rows, row_width
