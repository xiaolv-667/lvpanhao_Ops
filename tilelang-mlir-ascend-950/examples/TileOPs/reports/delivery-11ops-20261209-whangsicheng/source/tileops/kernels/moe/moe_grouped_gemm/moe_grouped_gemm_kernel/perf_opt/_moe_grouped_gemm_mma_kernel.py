# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""_moe_grouped_gemm_mma_kernel -- M-grouped MoE GEMM on Cube+Vector (Ascend 950PR).

Semantics (the source ``MoEGroupedGemmFwdOp``, DESIGN.md 0.1), per expert ``g``::

    out[rows(g), :] = a[rows(g), :] @ b[g].T (+ bias[g])   ->   act(gate, up)   ->   cast

``a``/``b``/``bias`` share one operand dtype ``D`` in {float16, bfloat16}; the product
accumulates along K in one float32 chain; the gated activation runs in float32 and the
output is cast once, to ``D`` or to float32 when ``out_dtype`` asks for it.  The three
gated activations are the ones ``MoEGroupedGemmFwdOp`` defines:
``silu_and_mul`` / ``gelu_and_mul`` read ``b`` with the gate block stacked over the up
block, ``swigluoai`` reads it interleaved (row ``2j`` gate ``j``, row ``2j+1`` up ``j``)
and keeps ``g * sigmoid(1.702 g) * (u + 1)`` with ``g = min(gate, 7)`` and
``u = clamp(up, -7, 7)``.  The bias is added on the float32 product, before the
activation.

Layouts served (the source ``GemmType`` set; ``layout_metadata`` validity is the
caller's contract and is not checked here):

  * ``masked``: ``a``/``out`` are ``[E, max_m, .]`` slabs, ``layout_metadata[g]`` is the
    valid row count of expert ``g``;
  * ``tight_psum`` / ``aligned_psum``: ``layout_metadata[g]`` is the end row of group
    ``g``; a group starts where the previous one ends (tight) or on the next multiple of
    ``alignment`` (aligned);
  * ``tight_per_row`` / ``aligned_per_row``: ``layout_metadata`` is a non-decreasing
    group id per row; ids ``>= num_groups`` pad the tail.

NPU adaptation (DESIGN.md 0.5/0.6):

  * one-dimensional static grid: one block per row tile (``ceil(rows/block_m) +
    num_groups``, or the ``[E, slab tiles, column tiles]`` cartesian product for
    ``masked``), with the column-tile loop inside for the contiguous layouts;
  * ``find_tile`` locates the block's group with statically bounded scalar reads: a
    serial walk over the group ends for the psum layouts, a fixed-iteration binary
    search over the row ids for ``tight_per_row``, and direct block-index decoding for
    ``masked`` / ``aligned_per_row``;
  * weights stream ``GM -> L1 -> L0B`` with ``l2_cache_ctrl="NOTALLOC_CLEAN"``, gate and
    up in two separate L1 tiles (``b1g``/``b1u``) that reload the single L0B tile;
    ``T.gemm(..., transpose_B=True, clear_accum=ko == 0)`` seeds the float32 L0C
    accumulator with the first K step (bit-exact against a preceding clear);
  * a row tile that runs past its group's rows is aligned back to the last full tile
    (``rsrc = min(r0, span - block_m)``) so A is always read as a full in-bounds tile,
    and the store keeps only ``rsrc + i in [r0, row_end)``;
  * a column tile past the end is aligned back to the last full window
    (``c0 = min(nb * block_n, c_cols - block_n)``); the overlap is recomputed to the same
    value, which is what lets the store carry no column predicate;
  * the K tail is a separate step over statically sized tiles: the pipelined loop spans
    only whole K tiles and the partial one copies into its own ``(block_m, ak)`` L1
    tiles, so the number of valid K columns is a compile-time constant and the narrowed
    extent appears only on the L1->L0 copies and the ``T.gemm`` region (no stale K column
    enters the MMA, and no GM->L1 destination carries a runtime column extent);
  * the epilogue is ``dual_copy(L0C -> UB, N split)`` + ``T.SimtVF`` (bias, activation
    and the single cast on float32) + one ``dual_copy`` per row (UB row -> GM window);
  * ``b0`` is pinned to one buffer version (L0B is exactly 64 KiB at
    ``block_n * block_k == 32768``); ``a1``/``b1g``/``b1u``/``a0`` follow
    ``num_stages``.

Build/run needs the CANN 9.2.1 compile SDK in ``BISHENG_HOME`` and ``ASCEND_HOME_PATH``
(CONST-950-compile-sdk-env).  From this directory::

  BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
  ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
  ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
  <container-path>/python3 _moe_grouped_gemm_mma_kernel.py --level L0
"""

import argparse
import functools
import math
import os
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# On-chip budgets of Ascend950PR_9579 (DESIGN.md 4.4).
L1_CAPACITY = 524288
L0A_CAPACITY = 65536
L0B_CAPACITY = 65536
L0C_CAPACITY = 262144
# The dynamic UB a kernel may use; the artifact leaves 32 KiB of the 248 KiB nominal
# (CONST-950-ub-footprint-from-artifact, DESIGN.md 4.4).
UB_BUDGET = 221184

# MAD fractal height, the smallest legal block_m.
MIN_BLOCK_M = 16
# The gated activations and the one whose b is interleaved (source INTERLEAVED_ACTIVATIONS).
ACTIVATIONS = ("none", "silu_and_mul", "gelu_and_mul", "swigluoai")
INTERLEAVED_ACTIVATIONS = ("swigluoai",)
# gpt-oss swiglu's fixed constants, identical to the source operator's.
SWIGLUOAI_ALPHA = 1.702
SWIGLUOAI_LIMIT = 7.0
INV_SQRT2 = 0.7071067811865476
# |x| taken as saturated in the gelu erf polynomial (source elementwise/_erf.py).
ERF_CLAMP = 3.6
ERF_COEFFS = (
    8.971932411193848,
    -33.1397590637207,
    53.60123062133789,
    -48.02798080444336,
    26.02545738220215,
    -8.488715171813965,
    1.7499406337738037,
    -0.09359221160411835,
    0.11330155283212662,
    0.1387363225221634,
    0.2777777910232544,
)
# ---------------------------------------------------------------------------
# Stage 4 experiment knobs (single-point branches switch ONE of them).
#   L2_CTRL   : L2 policy of the weight stream. "NOTALLOC_CLEAN" = the Stage 3
#               baseline (bypass L2); None = default allocation.
#   SPLIT_L0B : give the gate and the up weight tile their own L0B buffer so the two
#               L1->L0B copies of a K step can overlap with each other and the MMAs.
#               Costs half the L0B element budget per tile (block_n*block_k <= 16384
#               when an activation is fused).
# ---------------------------------------------------------------------------
L2_CTRL = None
SPLIT_L0B = False
#   PERSISTENT: one persistent block per cube core that walks the logical blocks
#               serially (the dense `_gemm_basic_kernel` shape), instead of a
#               one-block-per-tile launch.  grid = min(logical_blocks, CUBE_CORES).
PERSISTENT = True
CUBE_CORES = 28

# (kind, packing, metadata_kind) -> the GemmType string the factory takes.
GEMM_TYPES = {
    ("contiguous", "tight", "physical_psum"): "tight_psum",
    ("contiguous", "tight", "per_row"): "tight_per_row",
    ("contiguous", "aligned", "physical_psum"): "aligned_psum",
    ("contiguous", "aligned", "per_row"): "aligned_per_row",
    ("masked", None, None): "masked",
}
_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}
_TORCH_TO_NAME = {torch.float16: "float16", torch.bfloat16: "bfloat16",
                  torch.float32: "float32"}


def _dtype_name(dtype):
    """'torch.bfloat16' / torch.bfloat16 -> 'bfloat16'."""
    if isinstance(dtype, str):
        return dtype.replace("torch.", "")
    return _TORCH_TO_NAME[dtype]


def _itemsize(dtype):
    """Element size of an operand dtype or of the float32 output the kernel can write."""
    return 4 if _dtype_name(dtype) == "float32" else 2


def _layout_flags(gemm_type):
    """The Python-level branch flags of one GemmType string (source 0.3 step 1)."""
    if gemm_type not in GEMM_TYPES.values():
        raise ValueError(f"unknown gemm_type {gemm_type!r}; expected one of "
                         f"{sorted(GEMM_TYPES.values())}")
    return {
        "masked": gemm_type == "masked",
        "per_row": gemm_type.endswith("per_row"),
        "tight": gemm_type.startswith("tight"),
        "tight_per_row": gemm_type == "tight_per_row",
        "aligned": gemm_type.startswith("aligned"),
    }


# --------------------------------------------------------------------------- #
# Tiling heuristic (DESIGN.md 4.5 / 5.2)
# --------------------------------------------------------------------------- #
def default_config(gemm_type, num_groups, rows, n, k, ab_dtype="bfloat16",
                   activation="none", alignment=1, max_m=0, has_bias=False,
                   cd_dtype=None):
    """``{block_m, block_n, block_k, num_stages, threads}`` for one specialization.

    ``block_m`` is the power of two nearest the mean rows per group, clamped to
    ``[16, 128]``, capped by the row span and -- for an aligned layout -- by
    ``alignment`` so a tile never spans two group segments.  ``block_n`` is the largest
    of 256/128/64 that divides the output width, else 64 with the end-aligned column
    window.  ``block_k`` is the largest of 256/128/64 dividing ``k`` (else 64), capped
    so the single-versioned L0B tile fits.  ``num_stages`` starts at 3 and shrinks to
    fit L1 and the versioned L0A tiles, and never exceeds the K step count.
    """
    flags = _layout_flags(gemm_type)
    masked = flags["masked"]
    aligned = flags["aligned"]
    fused = activation != "none"
    if activation not in ACTIVATIONS:
        raise ValueError(f"unknown activation {activation!r}")
    c_cols = n // 2 if fused else n
    span = max_m if masked else rows
    itemsize = _itemsize(ab_dtype)

    if c_cols < 64:
        raise ValueError(
            f"output width {c_cols} is below the block_n contract (c_cols >= 64); the "
            "end-aligned column window needs at least one full tile"
        )
    if span < MIN_BLOCK_M:
        raise ValueError(f"row span {span} is below the block_m contract (>= 16)")

    est = span if masked else -(-span // num_groups)
    block_m = MIN_BLOCK_M
    while block_m < 128 and block_m * 2 <= est:
        block_m *= 2
    block_m = min(block_m, MIN_BLOCK_M * (span // MIN_BLOCK_M))
    if aligned:
        while alignment % block_m:
            block_m //= 2
    if block_m < MIN_BLOCK_M:
        raise ValueError(f"no legal block_m for alignment {alignment}")

    if c_cols % 256 == 0:
        block_n = 256
    elif c_cols % 128 == 0:
        block_n = 128
    else:
        block_n = 64

    block_k = 64
    for candidate in (256, 128, 64):
        if k % candidate == 0:
            block_k = candidate
            break
    block_k = min(block_k, max(16, (k // 16) * 16))
    l0b_budget = L0B_CAPACITY // 2 if (SPLIT_L0B and fused) else L0B_CAPACITY
    while block_k > 16 and block_n * block_k * itemsize > l0b_budget:
        block_k //= 2
    k_tiles = -(-k // block_k)
    # A partial last tile runs as a separate step, so the pipeline only spans the full
    # ones and never gets more stages than it has steps.
    full_tiles = k_tiles if k % block_k == 0 else k_tiles - 1

    weight_tiles = 2 if fused else 1

    ak_tail = k - full_tiles * block_k

    def l1_bytes(stages):
        total = stages * (block_m + weight_tiles * block_n) * block_k * itemsize
        if ak_tail:
            # One step's worth of statically sized tail tiles.
            total += (block_m + weight_tiles * block_n) * ak_tail * itemsize
        return total

    def l0a_bytes(stages):
        return stages * block_m * block_k * itemsize

    def ub_bytes():
        half = block_m * (block_n // 2)
        accums = 2 if fused else 1
        out_itemsize = _itemsize(cd_dtype or ab_dtype)
        bias_rows = (2 if fused else 1) if has_bias else 0
        interleaved_row = block_n * itemsize if (
            has_bias and activation in INTERLEAVED_ACTIVATIONS) else 0
        return accums * half * 4 + half * out_itemsize \
            + bias_rows * (block_n // 2) * itemsize + interleaved_row

    num_stages = min(3, full_tiles) if full_tiles > 0 else 1
    while num_stages > 1 and (
        l1_bytes(num_stages) > L1_CAPACITY or l0a_bytes(num_stages) > L0A_CAPACITY
    ):
        num_stages -= 1

    config = {"block_m": block_m, "block_n": block_n, "block_k": block_k,
              "num_stages": num_stages, "threads": 128}
    accums = 2 if fused else 1
    assert l1_bytes(num_stages) <= L1_CAPACITY, f"L1 {l1_bytes(num_stages)}"
    assert l0a_bytes(num_stages) <= L0A_CAPACITY, f"L0A {l0a_bytes(num_stages)}"
    assert block_n * block_k * itemsize <= l0b_budget, "L0B tile does not fit"
    assert accums * block_m * block_n * 4 <= L0C_CAPACITY, "L0C accumulators do not fit"
    assert ub_bytes() <= UB_BUDGET, f"UB {ub_bytes()} B exceeds {UB_BUDGET} B"
    return config


# --------------------------------------------------------------------------- #
# Kernel (DESIGN.md 3.3 / 6)
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=64)
def _moe_grouped_gemm_mma_kernel(
    gemm_type, num_groups, n, k, alignment, max_m, activation, ab_dtype, cd_dtype,
    has_bias, rows,
):
    """One specialization per (layout, E, n, k, alignment, max_m, dtype, epilogue, rows).

    ``rows`` is the materialized row count ``P`` of a contiguous layout (``0`` for
    ``masked``); it is a compile-time constant because the one-dimensional grid has to be
    static (DESIGN.md 0.6 RD8).
    """
    flags = _layout_flags(gemm_type)
    masked = flags["masked"]
    per_row = flags["per_row"]
    tight = flags["tight"]
    tight_per_row = flags["tight_per_row"]
    fused = activation != "none"
    if activation not in ACTIVATIONS:
        raise ValueError(f"unknown activation {activation!r}")
    if ab_dtype not in _DTYPES:
        raise ValueError(f"serves float16 and bfloat16 operands, got {ab_dtype}")
    if cd_dtype not in (ab_dtype, "float32"):
        raise ValueError(f"writes {ab_dtype} or float32, got {cd_dtype}")
    c_cols = n // 2 if fused else n
    interleaved = activation in INTERLEAVED_ACTIVATIONS
    # The kernel's view of b: rows [c0, c0 + block_n) of a group in K-major order; an
    # interleaved b takes one [E, c_cols, 2, k] view and its bias the matching flat row.
    b_shape = (num_groups, c_cols, 2, k) if interleaved else (num_groups, n, k)
    bias_shape = (num_groups, 2 * c_cols) if interleaved else (num_groups, n)
    a_shape = (num_groups, max_m, k) if masked else (rows, k)
    c_shape = (num_groups, max_m, c_cols) if masked else (rows, c_cols)
    layout_shape = (rows,) if per_row else (num_groups,)
    # bisect_right over `rows` non-decreasing ids needs ceil(log2(rows + 1)) steps.
    log_rows = max(1, int(rows).bit_length())
    span = max_m if masked else rows

    @functools.lru_cache(maxsize=8)
    def _kernel(block_m, block_n, block_k, num_stages, threads):
        n_tiles = -(-c_cols // block_n)
        k_tiles = -(-k // block_k)
        k_exact = k % block_k == 0
        # The partial last tile is a separate step: statically sized, so the number of
        # valid K columns is a compile-time constant.
        full_tiles = k_tiles if k_exact else k_tiles - 1
        ak_tail = k - full_tiles * block_k
        K_TAIL_START = full_tiles * block_k
        tail_seeds = full_tiles == 0
        slab_tiles = -(-max_m // block_m) if masked else 0
        if masked:
            logical_blocks = num_groups * slab_tiles * n_tiles
        elif per_row and not tight_per_row:
            logical_blocks = -(-rows // block_m)
        else:
            logical_blocks = -(-rows // block_m) + num_groups
        if PERSISTENT:
            grid = min(logical_blocks, CUBE_CORES)
            steps = -(-logical_blocks // grid)
        else:
            grid = logical_blocks
            steps = 1

        def b_tile(B, g, part, c0, ks, extent):
            """The *block_n* gate (*part* 0) or up (*part* 1) rows of group *g*."""
            if interleaved:
                return B[g, c0:c0 + block_n, part, ks:ks + extent]
            row0 = c0 if part == 0 else c_cols + c0
            return B[g, row0:row0 + block_n, ks:ks + extent]

        def f32(value):
            return T.cast(value, "float32")

        def erf_f32(x):
            """erf(x) in float32: the backend's for a float32 result, else the clamped
            polynomial (source elementwise/_erf.py; worst case 1.7e-5)."""
            if cd_dtype == "float32":
                return T.erf(x)
            one = f32(1.0)
            clamped = T.min(T.max(x, f32(-ERF_CLAMP)), f32(ERF_CLAMP))
            w = one - (clamped * f32(1.0 / ERF_CLAMP)) * (clamped * f32(1.0 / ERF_CLAMP))
            acc = f32(ERF_COEFFS[0])
            for coeff in ERF_COEFFS[1:]:
                acc = acc * w + f32(coeff)
            clipped = T.min(T.max(clamped * acc, -one), one)
            return T.if_then_else(T.isnan(x), x, clipped)

        def activate(gate, up):
            """act(gate, up) on float32 operands (DESIGN.md 3.1 (3))."""
            one = f32(1.0)
            if activation == "silu_and_mul":
                return gate * T.sigmoid(gate) * up
            if activation == "swigluoai":
                limit = f32(SWIGLUOAI_LIMIT)
                clamped_gate = T.min(gate, limit)
                clamped_up = T.max(T.min(up, limit), -limit)
                return (clamped_gate * T.sigmoid(f32(SWIGLUOAI_ALPHA) * clamped_gate)
                        * (clamped_up + one))
            half = f32(0.5)
            return half * gate * (one + erf_f32(gate * f32(INV_SQRT2))) * up

        def epilogue(ubg, ubu, bbg, bbu, bib, i, jj):
            """One float32 epilogue value: bias, activation, no cast yet."""
            gate = ubg[i, jj]
            if has_bias:
                gate = gate + (f32(bib[0, 2 * jj]) if interleaved else f32(bbg[0, jj]))
            if not fused:
                return gate
            up = ubu[i, jj]
            if has_bias:
                up = up + (f32(bib[0, 2 * jj + 1]) if interleaved
                           else f32(bbu[0, jj]))
            return activate(gate, up)

        @T.macro
        def tile_body(A, B, layout, C, Bias, bx):
            """One block's work: locate its group, run the K pipeline per column tile,
            apply the epilogue and store the rows the layout defines."""
            a1 = T.alloc_l1((block_m, block_k), ab_dtype)
            b1g = T.alloc_l1((block_n, block_k), ab_dtype)
            a0 = T.alloc_l0a((block_m, block_k), ab_dtype)
            b0 = T.alloc_l0b((block_n, block_k), ab_dtype)
            acc = T.alloc_l0c((block_m, block_n), "float32")
            ubg = T.alloc_shared((block_m, block_n // 2), "float32")
            ob = T.alloc_shared((block_m, block_n // 2), cd_dtype)
            b1u = T.alloc_l1((block_n, block_k), ab_dtype) if fused else None
            # Statically sized tiles for a partial K tail (see the tail step below).
            a1t = T.alloc_l1((block_m, ak_tail), ab_dtype) if not k_exact else None
            b1gt = T.alloc_l1((block_n, ak_tail), ab_dtype) if not k_exact else None
            b1ut = T.alloc_l1((block_n, ak_tail), ab_dtype) if (
                not k_exact and fused) else None
            acc_up = T.alloc_l0c((block_m, block_n), "float32") if fused else None
            # A dedicated L0B for the up weight tile: bn*bk must then be <= 16384.
            b0u = T.alloc_l0b((block_n, block_k), ab_dtype) if (
                fused and SPLIT_L0B) else (b0 if fused else None)
            ubu = T.alloc_shared((block_m, block_n // 2), "float32") if fused else None
            # The bias tiles keep the region rank of their source (a group row is a
            # rank-2 region), because a dual copy needs equal ranks on both sides.
            bbg = T.alloc_shared((1, block_n // 2), ab_dtype) if has_bias else None
            bbu = T.alloc_shared((1, block_n // 2), ab_dtype) if (
                has_bias and fused) else None
            bib = T.alloc_shared((1, block_n), ab_dtype) if (
                has_bias and interleaved) else None
            # Block-level scalars: AIC-side indices must be registers, never UB elements
            # (TRAP-950-ub-index-l1-copy), and each needs its own buffer.
            g_ = T.alloc_local((1,), "int32")
            r0_ = T.alloc_local((1,), "int32")
            re_ = T.alloc_local((1,), "int32")
            rsrc_ = T.alloc_local((1,), "int32")
            seen_ = T.alloc_local((1,), "int32")
            prev_ = T.alloc_local((1,), "int32")
            lo_ = T.alloc_local((1,), "int32")
            hi_ = T.alloc_local((1,), "int32")
            versions = {a1: num_stages, b1g: num_stages, a0: num_stages, b0: 1}
            if fused:
                versions[b1u] = num_stages
                if SPLIT_L0B:
                    versions[b0u] = 1
            if not k_exact:
                # The tail tiles serve one step each, outside the K pipeline.
                versions[a1t] = 1
                versions[b1gt] = 1
                if fused:
                    versions[b1ut] = 1
            T.annotate_buffer_versions(versions)

            for it_ in T.serial(steps):
              bidx_ = it_ * grid + bx
              if bidx_ < logical_blocks:
                # ---- 1: block -> (group, first row, row bound) ------------------
                g_[0] = -1
                if masked:
                    g_[0] = bidx_ // (slab_tiles * n_tiles)
                    r0_[0] = ((bidx_ // n_tiles) % slab_tiles) * block_m
                    re_[0] = T.min(layout[g_[0]], max_m)
                    if r0_[0] >= re_[0]:
                        g_[0] = -1
                elif per_row and not tight_per_row:
                    # Segments start on a multiple of the alignment, which block_m divides,
                    # so one tile holds one group's rows and its padding.
                    r0_[0] = bidx_ * block_m
                    g_[0] = layout[r0_[0]]
                    re_[0] = rows
                    if g_[0] >= num_groups:
                        g_[0] = -1
                else:
                    seen_[0] = 0
                    prev_[0] = 0
                    for gg in T.serial(num_groups):
                        if g_[0] < 0:
                            if tight_per_row:
                                # bisect_right over the non-decreasing ids: the first row
                                # whose id exceeds gg ends group gg (DESIGN.md 0.6 RD6).
                                lo_[0] = 0
                                hi_[0] = rows
                                for _step in T.serial(log_rows):
                                    if lo_[0] < hi_[0]:
                                        mid = (lo_[0] + hi_[0]) // 2
                                        if layout[mid] <= gg:
                                            lo_[0] = mid + 1
                                        else:
                                            hi_[0] = mid
                                end = lo_[0]
                                start = prev_[0]
                            else:
                                end = layout[gg]
                                start = prev_[0] if tight else (
                                    T.ceildiv(prev_[0], alignment) * alignment)
                            tiles = T.ceildiv(T.max(end - start, 0), block_m)
                            if bidx_ < seen_[0] + tiles:
                                g_[0] = gg
                                r0_[0] = start + (bidx_ - seen_[0]) * block_m
                                re_[0] = end
                            seen_[0] = seen_[0] + tiles
                            prev_[0] = end

                if g_[0] >= 0:
                    # Row window aligned back into the row span, so A is a full in-bounds
                    # tile and the guard below keeps only this group's rows.
                    rsrc_[0] = T.min(r0_[0], span - block_m)
                    for nbi in T.serial(1 if masked else n_tiles):
                        nb = (bidx_ % n_tiles) if masked else nbi
                        # Column window aligned back to the last full one (no column
                        # predicate on the store; the overlap recomputes to the same value).
                        c0 = T.min(nb * block_n, c_cols - block_n)
                        # Full K tiles run the pipeline; a partial last tile is a separate
                        # step over statically sized tail tiles (a runtime column extent on a
                        # GM->L1 destination would not satisfy the OOB padding contract).
                        if full_tiles > 0:
                            for ko in T.Pipelined(full_tiles, num_stages=num_stages):
                                ks = ko * block_k
                                if masked:
                                    T.copy(A[g_[0], rsrc_[0]:rsrc_[0] + block_m,
                                             ks:ks + block_k], a1)
                                else:
                                    T.copy(A[rsrc_[0]:rsrc_[0] + block_m,
                                             ks:ks + block_k], a1)
                                T.copy(b_tile(B, g_[0], 0, c0, ks, block_k), b1g,
                                       l2_cache_ctrl=L2_CTRL)
                                T.copy(a1, a0)
                                T.copy(b1g, b0)
                                T.gemm(a0, b0, acc, transpose_B=True,
                                       clear_accum=(ko == 0))
                                if fused:
                                    T.copy(b_tile(B, g_[0], 1, c0, ks, block_k), b1u,
                                           l2_cache_ctrl=L2_CTRL)
                                    T.copy(b1u, b0u)
                                    T.gemm(a0, b0u, acc_up, transpose_B=True,
                                           clear_accum=(ko == 0))
                        if not k_exact:
                            # K tail: only the valid columns reach L0A/L0B, so no stale
                            # element of the tiles enters the MMA.
                            ks = K_TAIL_START
                            if masked:
                                T.copy(A[g_[0], rsrc_[0]:rsrc_[0] + block_m,
                                         ks:ks + ak_tail], a1t)
                            else:
                                T.copy(A[rsrc_[0]:rsrc_[0] + block_m, ks:ks + ak_tail], a1t)
                            T.copy(b_tile(B, g_[0], 0, c0, ks, ak_tail), b1gt,
                                   l2_cache_ctrl=L2_CTRL)
                            T.copy(a1t, a0[:, :ak_tail])
                            T.copy(b1gt, b0[:, :ak_tail])
                            T.gemm(a0[:, :ak_tail], b0[:, :ak_tail], acc,
                                   transpose_B=True, clear_accum=tail_seeds)
                            if fused:
                                T.copy(b_tile(B, g_[0], 1, c0, ks, ak_tail), b1ut,
                                       l2_cache_ctrl=L2_CTRL)
                                T.copy(b1ut, b0u[:, :ak_tail])
                                T.gemm(a0[:, :ak_tail], b0u[:, :ak_tail], acc_up,
                                       transpose_B=True, clear_accum=tail_seeds)

                        # ---- 2: L0C -> UB (N split) and the float32 epilogue ---------
                        T.dual_copy(acc, ubg)
                        if fused:
                            T.dual_copy(acc_up, ubu)
                        if has_bias:
                            if interleaved:
                                # [c0, c0 + block_n) x {gate, up} as one flat span: each AIV
                                # receives its own half's interleaved pairs.
                                T.dual_copy(Bias[g_[0], 2 * c0:2 * c0 + 2 * block_n], bib)
                            else:
                                T.dual_copy(Bias[g_[0], c0:c0 + block_n], bbg)
                                if fused:
                                    T.dual_copy(
                                        Bias[g_[0], c_cols + c0:c_cols + c0 + block_n], bbu)
                        with T.SimtVF(threads=threads):
                            for i, jj in T.Parallel(block_m, block_n // 2):
                                ob[i, jj] = T.Cast(
                                    cd_dtype, epilogue(ubg, ubu, bbg, bbu, bib, i, jj))
                        # ---- 3: one full-window store per defined row ---------------
                        for mi in T.serial(block_m):
                            if rsrc_[0] + mi >= r0_[0]:
                                if rsrc_[0] + mi < re_[0]:
                                    if masked:
                                        T.dual_copy(ob[mi, :], C[g_[0], rsrc_[0] + mi,
                                                                 c0:c0 + block_n])
                                    else:
                                        T.dual_copy(ob[mi, :], C[rsrc_[0] + mi,
                                                                 c0:c0 + block_n])

        if has_bias:

            @T.prim_func
            def main(
                A: T.Tensor(a_shape, ab_dtype),
                B: T.Tensor(b_shape, ab_dtype),
                layout: T.Tensor(layout_shape, "int32"),
                C: T.Tensor(c_shape, cd_dtype),
                Bias: T.Tensor(bias_shape, ab_dtype),
            ):
                with T.Kernel(grid) as bx:
                    tile_body(A, B, layout, C, Bias, bx)

        else:

            @T.prim_func
            def main(
                A: T.Tensor(a_shape, ab_dtype),
                B: T.Tensor(b_shape, ab_dtype),
                layout: T.Tensor(layout_shape, "int32"),
                C: T.Tensor(c_shape, cd_dtype),
            ):
                with T.Kernel(grid) as bx:
                    tile_body(A, B, layout, C, None, bx)

        return tilelang.compile(main, target="ascend", out_idx=[])

    return _kernel


# --------------------------------------------------------------------------- #
# Public call (the source MoEGroupedGemmMMAKernel.forward contract)
# --------------------------------------------------------------------------- #
def _spec_value(value):
    """A spec field's plain value: enum members carry ``.value``, strings are themselves."""
    return getattr(value, "value", value)


def forward(a, b, layout_metadata, layout, out=None, *, bias=None, out_dtype=None,
            activation=None, config=None):
    """Run the grouped GEMM in place and return ``out``.

    Args:
        a: ``(P, K)`` contiguous rows, or ``(E, max_m, K)`` for a masked layout.
        b: ``(E, width, K)`` with ``width = N`` or ``2 * N`` under a gated activation.
        layout_metadata: int32 metadata of ``layout`` (validity is the caller's).
        layout: the call's layout spec -- ``kind``, and for a contiguous layout
            ``packing`` / ``metadata_kind`` / ``alignment``; ``max_m`` for masked.
        out: optional output buffer; ``None`` allocates one.
        bias: optional ``(E, width)`` per-expert bias, added before the activation.
        out_dtype: ``None`` / the operand dtype / ``torch.float32``.
        activation: ``None``, ``"silu_and_mul"``, ``"gelu_and_mul"``, ``"swigluoai"``.
        config: optional ``{block_m, block_n, block_k, num_stages, threads}`` override.
    """
    act = "none" if activation in (None, "none") else activation
    fused = act != "none"
    masked = _spec_value(layout.kind) == "masked"
    num_groups, n, k = int(b.shape[0]), int(b.shape[1]), int(b.shape[2])
    c_cols = n // 2 if fused else n
    if masked:
        gemm_type = GEMM_TYPES[("masked", None, None)]
        packing = metadata_kind = None
        alignment = 1
        max_m = int(layout.max_m)
        rows = 0
        lead = (num_groups, max_m)
    else:
        packing = _spec_value(layout.packing)
        metadata_kind = _spec_value(layout.metadata_kind)
        alignment = int(getattr(layout, "alignment", 1))
        max_m = 0
        rows = int(a.shape[0])
        lead = (rows,)
        gemm_type = GEMM_TYPES[("contiguous", packing, metadata_kind)]
    ab_dtype = _dtype_name(a.dtype)
    cd_dtype = ab_dtype if out_dtype is None else _dtype_name(out_dtype)
    if cd_dtype not in (ab_dtype, "float32"):
        raise TypeError(f"writes the operand dtype or float32, got {out_dtype}")
    has_bias = bias is not None
    if out is None:
        out = torch.empty((*lead, c_cols), dtype=(a.dtype if out_dtype is None else out_dtype),
                          device=a.device)
    if out.numel() == 0:
        return out
    cfg = default_config(gemm_type, num_groups, rows, n, k, ab_dtype, act, alignment,
                         max_m, has_bias, cd_dtype) if config is None else dict(config)
    kernel = _moe_grouped_gemm_mma_kernel(
        gemm_type, num_groups, n, k, alignment, max_m, act, ab_dtype, cd_dtype,
        has_bias, rows,
    )(**cfg)
    # The kernel's own view of an interleaved b: [E, c_cols, 2, k]; its bias [E, 2 c_cols].
    b_arg = b if not (act in INTERLEAVED_ACTIVATIONS) else b.view(num_groups, c_cols, 2, k)
    if has_bias:
        kernel(a, b_arg, layout_metadata, out, bias.reshape(num_groups, n))
    else:
        kernel(a, b_arg, layout_metadata, out)
    return out


# --------------------------------------------------------------------------- #
# Golden reference (DESIGN.md 8.1) -- independent of the kernel
# --------------------------------------------------------------------------- #
def _gated_activation_f32(gate_up, activation):
    """``act(gate, up)`` of a float32 ``[..., width]`` product, still in float32.

    ``silu_and_mul`` / ``gelu_and_mul`` read the gate block first and the up block
    second; ``swigluoai`` reads them interleaved (element ``2j`` gate ``j``, ``2j + 1``
    up ``j``) with its fixed alpha and limit.  Everything stays float32: the caller
    casts once, to the output dtype.
    """
    if activation == "swigluoai":
        gate = gate_up[..., ::2].clamp(max=SWIGLUOAI_LIMIT)
        up = gate_up[..., 1::2].clamp(min=-SWIGLUOAI_LIMIT, max=SWIGLUOAI_LIMIT)
        return (up + 1.0) * gate * torch.sigmoid(SWIGLUOAI_ALPHA * gate)
    gate, up = gate_up.chunk(2, dim=-1)
    if activation == "silu_and_mul":
        return torch.nn.functional.silu(gate) * up
    if activation == "gelu_and_mul":
        return torch.nn.functional.gelu(gate) * up
    raise ValueError(f"unknown gated activation: {activation!r}")


def golden_moe_grouped_gemm(a, b, layout_metadata, layout, out_dtype=None, activation=None,
                            bias=None):
    """``out[rows of g] = a[rows of g] @ b[g].T (+ bias[g])`` then act then one cast.

    The reference is the source operator's semantics (DESIGN.md 0.1), not the kernel's
    algorithm: one float32 matmul per expert over that expert's rows, the bias added in
    float32, the gated activation in float32, and a single cast to ``out_dtype`` at the
    end.  Rows the layout leaves undefined keep zero here and are excluded from the
    comparison by :func:`defined_rows`.  Pure PyTorch: runs on CPU with CPU tensors.
    """
    out_dtype = a.dtype if out_dtype is None else out_dtype
    fused = activation not in (None, "none")
    num_groups, n, _k = b.shape
    c_cols = n // 2 if fused else n
    out = torch.zeros(*a.shape[:-1], n, dtype=torch.float32, device=a.device)
    meta = [int(v) for v in layout_metadata.reshape(-1).tolist()]

    def product(rows, g):
        result = rows.float() @ b[g].float().transpose(0, 1)
        return result if bias is None else result + bias[g].float()

    kind = _spec_value(layout.kind)
    if kind == "masked":
        for g, count in enumerate(meta):
            if count > 0:
                out[g, :count] = product(a[g, :count], g)
    elif _spec_value(layout.metadata_kind) == "per_row":
        ids = layout_metadata.long()
        for g in range(num_groups):
            selected = ids == g
            if bool(selected.any()):
                out[selected] = product(a[selected], g)
    else:
        start = 0
        for g, end in enumerate(meta):
            start = -(-start // layout.alignment) * layout.alignment
            if end > start:
                out[start:end] = product(a[start:end], g)
            start = end
    if fused:
        out = _gated_activation_f32(out, activation)
    return out.to(out_dtype)


def defined_rows(layout, layout_metadata, num_rows, num_groups):
    """Bool mask over the rows the layout defines an output for.

    Written from the layout contract only (DESIGN.md 0.1): a masked slab's rows past its
    count and an aligned layout's padding rows are undefined, and a per-row layout marks
    a padding row with ``num_groups``.
    """
    meta = [int(v) for v in layout_metadata.reshape(-1).tolist()]
    kind = _spec_value(layout.kind)
    if kind == "masked":
        max_m = int(layout.max_m)
        mask = torch.zeros(num_groups, max_m, dtype=torch.bool)
        for g, count in enumerate(meta):
            mask[g, :min(count, max_m)] = True
        return mask
    if _spec_value(layout.metadata_kind) == "per_row":
        return layout_metadata < num_groups
    mask = torch.zeros(num_rows, dtype=torch.bool)
    start = 0
    for end in meta:
        start = -(-start // layout.alignment) * layout.alignment
        mask[start:end] = True
        start = end
    return mask


# --------------------------------------------------------------------------- #
# Layout specs, case inputs and the tiling one case resolves to
# --------------------------------------------------------------------------- #
class LayoutSpec:
    """Duck-typed stand-in for the harness layout specs (same attribute names)."""

    def __init__(self, kind, packing=None, metadata_kind=None, alignment=1, max_m=0):
        self.kind = kind
        self.packing = packing
        self.metadata_kind = metadata_kind
        self.alignment = alignment
        self.max_m = max_m


def tight_psum():
    return LayoutSpec("contiguous", "tight", "physical_psum", 1)


def tight_per_row():
    return LayoutSpec("contiguous", "tight", "per_row", 1)


def aligned_psum(alignment=128):
    return LayoutSpec("contiguous", "aligned", "physical_psum", alignment)


def aligned_per_row(alignment=128):
    return LayoutSpec("contiguous", "aligned", "per_row", alignment)


def masked(max_m):
    return LayoutSpec("masked", None, None, 1, max_m)


def gemm_type_of(layout):
    """The factory's GemmType string of a layout spec (the source's ``_TYPES`` table)."""
    kind = _spec_value(layout.kind)
    if kind == "masked":
        return GEMM_TYPES[("masked", None, None)]
    return GEMM_TYPES[(kind, _spec_value(layout.packing), _spec_value(layout.metadata_kind))]


def case_config(layout, sizes, k, n, dtype="bfloat16", activation=None,
                out_dtype=None, with_bias=False):
    """The tiling heuristic's answer for one case (DESIGN.md 4.5)."""
    kind = _spec_value(layout.kind)
    fused = activation not in (None, "none")
    return default_config(
        gemm_type_of(layout), len(sizes), case_span(layout, sizes)[0],
        2 * n if fused else n, k, _dtype_name(dtype), activation or "none",
        int(getattr(layout, "alignment", 1)) if kind != "masked" else 1,
        int(layout.max_m) if kind == "masked" else 0, with_bias,
        _dtype_name(dtype) if out_dtype is None else _dtype_name(out_dtype))


def balanced_sizes(rows, groups):
    """``rows`` split as evenly as possible over ``groups`` groups (the harness's split)."""
    return [rows // groups + (1 if i < rows % groups else 0) for i in range(groups)]


def case_span(layout, sizes):
    """``(rows, layout_metadata)`` of one admissible instance with these group sizes.

    Tight rows pack end to end; an aligned group starts on the next multiple of the
    alignment; an aligned per-row layout pads each group to the alignment and closes with
    one unassigned tile; a masked slab records each group's count.
    """
    kind = _spec_value(layout.kind)
    if kind == "masked":
        return len(sizes) * int(layout.max_m), [int(s) for s in sizes]
    align = max(1, int(getattr(layout, "alignment", 1)))
    packing = _spec_value(layout.packing)
    per_row = _spec_value(layout.metadata_kind) == "per_row"
    if packing == "tight":
        rows = sum(sizes)
        if per_row:
            return rows, [g for g, size in enumerate(sizes) for _ in range(size)]
        ends, start = [], 0
        for size in sizes:
            start += size
            ends.append(start)
        return rows, ends
    if per_row:
        ids = []
        for g, size in enumerate(sizes):
            ids += [g] * (-(-size // align) * align)
        return len(ids) + align, ids + [len(sizes)] * align
    ends, start = [], 0
    for size in sizes:
        start = -(-start // align) * align + size
        ends.append(start)
    return -(-start // align) * align, ends


def _sample_rows(rows):
    """The rows a case measures its scale on: the first 64, in float32."""
    return rows.reshape(-1, rows.shape[-1])[:64].float()


def _spread(rows, weights, std):
    """Scale *weights* in place so a sampled product with group 0's weights has std *std*.

    The GPU workload's ``gen_inputs`` scales the operands the same way: a small scale keeps
    a long fp32 accumulation finite, while ``swigluoai``'s clamp at 7 needs gate and up to
    reach it (the manifest scales the product to std 4 there).
    """
    weights.mul_(std / (_sample_rows(rows) @ weights[0].float().transpose(0, 1)).std().item())


def make_case_tensors(layout, sizes, k, n, dtype, activation, with_bias, seed,
                      device="cpu"):
    """``(a, b, layout_metadata, bias, rows)`` of one case, built on *device*."""
    experts = len(sizes)
    fused = activation not in (None, "none")
    width = 2 * n if fused else n
    rows, metadata = case_span(layout, sizes)
    tdtype = _DTYPES[_dtype_name(dtype)]
    torch.manual_seed(seed)
    a_shape = (experts, int(layout.max_m), k) if _spec_value(layout.kind) == "masked" \
        else (rows, k)
    a = torch.randn(*a_shape, dtype=tdtype, device=device)
    b = torch.randn(experts, width, k, dtype=tdtype, device=device)
    a.mul_(0.02)
    b.mul_(0.02)
    if with_bias and activation != "swigluoai":
        # A product at std 1 stands above the 1e-1 atol beside a standard-normal bias.
        _spread(a, b, 1.0)
    if activation == "swigluoai":
        _spread(a, b, 4.0)
    bias = torch.randn(experts, width, dtype=tdtype, device=device) if with_bias else None
    meta = torch.tensor(metadata, dtype=torch.int32, device=device)
    return a, b, meta, bias, rows


def _out_shape(layout, sizes, n, rows):
    if _spec_value(layout.kind) == "masked":
        return (len(sizes), int(layout.max_m), n)
    return (rows, n)


def _tolerances(out_dtype_name):
    """The harness bounds: fp32 (1e-3, 1e-2), operand dtype (2e-2, 1e-1)."""
    return (1e-3, 1e-2) if out_dtype_name == "float32" else (2e-2, 1e-1)


def run_case(layout, sizes, k, n, dtype="bfloat16", activation=None, out_dtype=None,
             with_bias=False, seed=0, tag="", config=None, poison=None,
             ref_device="cpu"):
    """Run one case on the device and compare the defined rows against the golden.

    Args:
        poison: when set, ``out`` is prefilled with this value and every row the layout
            leaves undefined must still hold it afterwards.
        ref_device: ``"cpu"`` runs the golden on CPU copies (the independent path);
            ``"npu"`` runs the same golden on the device tensors (used for the manifest
            shapes, whose weights do not fit a second host copy).
    """
    kind = _spec_value(layout.kind)
    fused = activation not in (None, "none")
    out_name = _dtype_name(dtype) if out_dtype is None else _dtype_name(out_dtype)
    atol, rtol = _tolerances(out_name)
    label = (f"{tag} " if tag else "") + (
        f"{kind}" if kind == "masked" else
        f"{_spec_value(layout.packing)}/{_spec_value(layout.metadata_kind)}"
        f" align={getattr(layout, 'alignment', 1)}"
    ) + (f" E={len(sizes)} k={k} N={n} {_dtype_name(dtype)}"
         f" {activation or 'none'}{' bias' if with_bias else ''}")
    cfg = case_config(layout, sizes, k, n, dtype, activation, out_dtype,
                      with_bias) if config is None else dict(config)
    # The CPU reference path builds the case on the host (its golden needs host tensors);
    # the device path never materializes a host copy, which the manifest weights forbid.
    build_device = "npu" if ref_device == "npu" else "cpu"
    a, b, meta, bias, rows = make_case_tensors(layout, sizes, k, n, dtype, activation,
                                               with_bias, seed, build_device)
    dev_a = a if build_device == "npu" else a.npu()
    dev_b = b if build_device == "npu" else b.npu()
    dev_meta = meta if build_device == "npu" else meta.npu()
    dev_bias = None if bias is None else (bias if build_device == "npu" else bias.npu())
    out_dtype_t = torch.float32 if out_name == "float32" else _DTYPES[out_name]
    shape = _out_shape(layout, sizes, n, rows)
    if poison is None:
        out = torch.empty(shape, dtype=out_dtype_t, device="npu")
    else:
        out = torch.full(shape, float(poison), dtype=out_dtype_t, device="npu")
    started = time.perf_counter()
    returned = forward(dev_a, dev_b, dev_meta, layout, out=out, bias=dev_bias,
                       out_dtype=None if out_dtype is None else out_dtype_t,
                       activation=activation, config=cfg)
    torch.npu.synchronize()
    kernel_ms = (time.perf_counter() - started) * 1e3
    assert returned is out, f"{label}: forward must return the caller's buffer"

    mask = defined_rows(layout, meta, rows, len(sizes))
    if ref_device == "cpu":
        got = out.cpu()
        ref = golden_moe_grouped_gemm(a, b, meta, layout, out_dtype=out_dtype_t,
                                      activation=activation, bias=bias)
        mask_dev, cmp_device = mask, "cpu"
    else:
        got = out
        ref = golden_moe_grouped_gemm(dev_a, dev_b, dev_meta, layout,
                                      out_dtype=out_dtype_t, activation=activation,
                                      bias=dev_bias)
        mask_dev, cmp_device = mask.npu(), "npu"
    got_rows = got.reshape(-1, got.shape[-1])[mask_dev.reshape(-1)].float()
    ref_rows = ref.reshape(-1, ref.shape[-1])[mask_dev.reshape(-1)].float()
    diff = (got_rows - ref_rows).abs()
    max_abs = float(diff.max()) if diff.numel() else 0.0
    absmax = float(ref_rows.abs().max()) if ref_rows.numel() else 0.0
    max_rel = float((diff / ref_rows.abs().clamp_min(max(atol, 1e-30))).max()) \
        if diff.numel() else 0.0
    eps = 2.0 ** (-10 if _dtype_name(dtype) == "float16" else -8)
    ulp = max_abs / (eps * max(absmax, 1.0))
    detail = ""
    try:
        torch.testing.assert_close(got_rows, ref_rows, atol=atol, rtol=rtol)
        ok = True
    except AssertionError as exc:
        ok = False
        detail = " | ".join(str(exc).splitlines()[:6])
    undefined_rows = 0
    if poison is not None:
        flat = got.reshape(-1, got.shape[-1])
        keep = flat[~mask_dev.reshape(-1)]
        undefined_rows = int(keep.shape[0])
        assert bool(torch.all(keep == float(poison))), (
            f"{label}: the kernel rewrote {undefined_rows} undefined row(s)")
    if cmp_device == "npu":
        del got, ref
    print(f"  {'OK  ' if ok else 'FAIL'} {label}: max_abs={max_abs:.6g} "
          f"max_rel={max_rel:.3e} absmax={absmax:.4g} envelope_ulp={ulp:.3f} "
          f"block={cfg} wall={kernel_ms:.1f}ms atol={atol:g} rtol={rtol:g}"
          + (f" undefined_rows={undefined_rows}" if poison is not None else ""))
    del dev_a, dev_b, dev_meta, dev_bias, out, a, b, meta, bias
    torch.npu.empty_cache()
    if not ok:
        raise AssertionError(f"{label}: max_abs={max_abs:.6g} exceeds atol={atol:g}/"
                             f"rtol={rtol:g} (absmax={absmax:.4g}); {detail}")
    return {"label": label, "max_abs": max_abs, "max_rel": max_rel, "absmax": absmax,
            "ulp": ulp, "kernel_ms": kernel_ms, "block": cfg}


def run_determinism(layout, sizes, k, n, dtype="bfloat16", activation=None,
                    out_dtype=None, with_bias=False, seed=0, tag=""):
    """Call the kernel twice on one input and require bitwise-identical outputs.

    Two calls that agree exclude a loop-carried race in the tile pipeline (the
    CONST-950-task-loop-copy-placement discriminator); a rounding difference could only
    come from a K order that changed between calls, which this kernel cannot do.
    """
    cfg = case_config(layout, sizes, k, n, dtype, activation, out_dtype, with_bias)
    a, b, meta, bias, rows = make_case_tensors(layout, sizes, k, n, dtype, activation,
                                               with_bias, seed, "npu")
    out_name = _dtype_name(dtype) if out_dtype is None else _dtype_name(out_dtype)
    out_dtype_t = torch.float32 if out_name == "float32" else _DTYPES[out_name]
    shape = _out_shape(layout, sizes, n, rows)
    outputs = []
    started = time.perf_counter()
    for _ in range(2):
        out = torch.empty(shape, dtype=out_dtype_t, device="npu")
        forward(a, b, meta, layout, out=out, bias=bias, out_dtype=out_dtype,
                activation=activation, config=cfg)
        torch.npu.synchronize()
        outputs.append(out)
    wall_ms = (time.perf_counter() - started) * 1e3 / 2
    same = bool(torch.equal(outputs[0], outputs[1]))
    label = (f"{tag} " if tag else "") + (
        f"E={len(sizes)} k={k} N={n} {_dtype_name(dtype)} {activation or 'none'}"
        f"{' bias' if with_bias else ''}")
    print(f"  {'OK  ' if same else 'FAIL'} determinism {label}: "
          f"bitwise_identical={same} wall={wall_ms:.1f}ms block={cfg}")
    del a, b, meta, bias, outputs
    torch.npu.empty_cache()
    if not same:
        raise AssertionError(f"{label}: two calls on one input differ")
    return {"label": label, "same": same, "wall_ms": wall_ms, "block": cfg}


# --------------------------------------------------------------------------- #
# L0 (blocking): the smoke shapes, the three activations, the column window
# --------------------------------------------------------------------------- #
L0_CASES = (
    ("smoke-tight-psum-p600-bf16",
     dict(layout=tight_psum(), sizes=balanced_sizes(600, 6), k=512, n=256,
          dtype="bfloat16", seed=1)),
    ("smoke-tight-psum-p600-fp16",
     dict(layout=tight_psum(), sizes=balanced_sizes(600, 6), k=512, n=256,
          dtype="float16", seed=2)),
    ("masked-max_m128-bf16",
     dict(layout=masked(128), sizes=[128, 64, 96, 128, 32, 0], k=512, n=256,
          dtype="bfloat16", seed=3)),
    ("tight-psum-n200-column-window-bf16",
     dict(layout=tight_psum(), sizes=balanced_sizes(200, 4), k=512, n=200,
          dtype="bfloat16", seed=4)),
    ("tight-psum-silu-bias-n192-bf16",
     dict(layout=tight_psum(), sizes=balanced_sizes(600, 6), k=512, n=192,
          dtype="bfloat16", activation="silu_and_mul", with_bias=True, seed=5)),
    ("tight-psum-gelu-n192-bf16",
     dict(layout=tight_psum(), sizes=balanced_sizes(600, 6), k=512, n=192,
          dtype="bfloat16", activation="gelu_and_mul", seed=6)),
    ("tight-psum-swigluoai-bias-n192-bf16",
     dict(layout=tight_psum(), sizes=balanced_sizes(600, 6), k=512, n=192,
          dtype="bfloat16", activation="swigluoai", with_bias=True, seed=7)),
)


def run_L0():
    results = [run_case(ref_device="cpu", **case) for _, case in L0_CASES]
    print(f"  L0: {len(results)} cases, max_abs={max(r['max_abs'] for r in results):.6g}")
    return results


# --------------------------------------------------------------------------- #
# L1 (blocking): the manifest's four representative workloads (DESIGN.md 8.4)
# --------------------------------------------------------------------------- #
L1_CASES = (
    ("W2-ds-v3-decode-mlp-up-bf16",
     dict(layout=tight_psum(), sizes=balanced_sizes(4096, 256), k=7168, n=4096,
          dtype="bfloat16", seed=11)),
    ("W2-ds-v3-decode-mlp-up-fp16",
     dict(layout=tight_psum(), sizes=balanced_sizes(4096, 256), k=7168, n=4096,
          dtype="float16", seed=12)),
    ("W3-ds-v3-decode-swiglu-bf16",
     dict(layout=tight_psum(), sizes=balanced_sizes(4096, 256), k=7168, n=2048,
          dtype="bfloat16", activation="silu_and_mul", seed=13)),
    ("W4-ds-v3-decode-down-fp32-bf16",
     dict(layout=tight_psum(), sizes=balanced_sizes(4096, 256), k=2048, n=7168,
          dtype="bfloat16", out_dtype=torch.float32, seed=14)),
    ("W5-gpt-oss-120b-t64-up-swigluoai-bias-bf16",
     dict(layout=tight_psum(), sizes=balanced_sizes(256, 128), k=2880, n=2880,
          dtype="bfloat16", activation="swigluoai", with_bias=True, seed=15)),
)


def run_L1():
    results = [run_case(ref_device="npu", **case) for _, case in L1_CASES]
    print(f"  L1: {len(results)} cases, max_abs={max(r['max_abs'] for r in results):.6g}")
    return results


# --------------------------------------------------------------------------- #
# L2 (informational): the five manifest workloads twice, bitwise compared
# --------------------------------------------------------------------------- #
def run_L2():
    warnings = []
    for name, case in L1_CASES:
        try:
            run_determinism(tag=name, **case)
        except Exception as exc:  # noqa: BLE001 - informational layer
            warnings.append(f"{name}: {exc}")
            print(f"  WARN L2 {name}: {exc}")
    if warnings:
        print(f"  L2 finished with {len(warnings)} warning(s)")
    else:
        print("  L2: 5 workloads are bitwise reproducible across calls")
    return warnings


# --------------------------------------------------------------------------- #
# Boundary (informational): empty and uneven groups, tails, poison, fp32 epilogues
# --------------------------------------------------------------------------- #
BOUNDARY_CASES = (
    ("uneven-groups-tight-psum-poison",
     dict(layout=tight_psum(), sizes=[100, 0, 300, 128, 7, 64], k=512, n=256,
          dtype="bfloat16", seed=21, poison=1e4)),
    ("uneven-groups-aligned-psum-poison",
     dict(layout=aligned_psum(128), sizes=[100, 0, 300, 128, 7, 64], k=512, n=256,
          dtype="bfloat16", seed=22, poison=1e4)),
    ("uneven-groups-aligned-per-row-poison",
     dict(layout=aligned_per_row(128), sizes=[100, 0, 300, 128, 7, 64], k=512, n=256,
          dtype="bfloat16", seed=23, poison=1e4)),
    ("uneven-groups-tight-per-row",
     dict(layout=tight_per_row(), sizes=[100, 0, 300, 128, 7, 64], k=1024, n=2048,
          dtype="float16", seed=24)),
    ("uneven-groups-tight-per-row-bias",
     dict(layout=tight_per_row(), sizes=[100, 0, 300, 128, 7, 64], k=512, n=256,
          dtype="bfloat16", with_bias=True, seed=25)),
    ("k-tail-k1000",
     dict(layout=tight_psum(), sizes=[60, 60, 60], k=1000, n=256, dtype="bfloat16",
          seed=26)),
    ("column-window-n100",
     dict(layout=tight_psum(), sizes=balanced_sizes(96, 3), k=256, n=100,
          dtype="bfloat16", seed=27)),
    ("masked-max_m256-count33",
     dict(layout=masked(256), sizes=[33, 256, 0, 128], k=512, n=256, dtype="bfloat16",
          seed=28, poison=1e4)),
    ("masked-swigluoai-bias",
     dict(layout=masked(256), sizes=[100, 0, 256, 33], k=512, n=256, dtype="bfloat16",
          activation="swigluoai", with_bias=True, seed=29, poison=1e4)),
    ("minimal-rows16-single-group",
     dict(layout=tight_psum(), sizes=[16], k=128, n=256, dtype="bfloat16", seed=30)),
    # A one-row group closes the span, so its row tile has to be aligned back to the last
    # full window (rsrc = min(r0, span - block_m)); the guard must then keep that one row
    # and nothing else, and the padded rows must stay poisoned (DESIGN.md 8.3, "single row").
    ("single-row-last-group-tight-psum-poison",
     dict(layout=tight_psum(), sizes=[100, 0, 300, 128, 64, 1], k=512, n=256,
          dtype="bfloat16", seed=35, poison=1e4)),
    ("fp32-out-silu-bias",
     dict(layout=tight_psum(), sizes=balanced_sizes(200, 4), k=512, n=192,
          dtype="bfloat16", out_dtype=torch.float32, activation="silu_and_mul",
          with_bias=True, seed=31)),
    ("fp32-out-gelu-bias",
     dict(layout=tight_psum(), sizes=balanced_sizes(200, 4), k=512, n=192,
          dtype="bfloat16", out_dtype=torch.float32, activation="gelu_and_mul",
          with_bias=True, seed=32)),
    ("fp32-out-swigluoai-bias",
     dict(layout=tight_psum(), sizes=balanced_sizes(200, 4), k=512, n=192,
          dtype="bfloat16", out_dtype=torch.float32, activation="swigluoai",
          with_bias=True, seed=33)),
    ("fp16-silu-bias-aligned-psum",
     dict(layout=aligned_psum(128), sizes=[100, 0, 300, 128, 7, 64], k=512, n=256,
          dtype="float16", activation="silu_and_mul", with_bias=True, seed=34)),
)


def run_boundary():
    warnings = []

    def attempt(name, case):
        try:
            run_case(tag=name, ref_device="cpu", **case)
        except Exception as exc:  # noqa: BLE001 - non-blocking layer
            warnings.append(f"{name}: {exc}")
            print(f"  WARN {name}: {exc}")

    for name, case in BOUNDARY_CASES:
        attempt(name, case)

    # The same rows through the tight psum and the tight per-row metadata must agree
    # exactly: the two layouts describe one physical row order.
    try:
        sizes = [100, 0, 300, 128, 7, 64]
        k, n = 512, 256
        torch.manual_seed(41)
        a = (torch.randn(sum(sizes), k, dtype=torch.bfloat16) * 0.5)
        b = (torch.randn(6, n, k, dtype=torch.bfloat16) * 0.5)
        dev_a, dev_b = a.npu(), b.npu()
        rows, psum = case_span(tight_psum(), sizes)
        _, ids = case_span(tight_per_row(), sizes)
        counts = torch.tensor(psum, dtype=torch.int32)
        row_ids = torch.tensor(ids, dtype=torch.int32)
        out_psum = forward(dev_a, dev_b, counts.npu(), tight_psum())
        out_ids = forward(dev_a, dev_b, row_ids.npu(), tight_per_row())
        torch.npu.synchronize()
        same = bool(torch.equal(out_psum, out_ids))
        print(f"  {'OK  ' if same else 'FAIL'} tight per-row equals tight psum: "
              f"bitwise_identical={same}")
        del a, b, dev_a, dev_b, out_psum, out_ids
        torch.npu.empty_cache()
        if not same:
            warnings.append("tight per-row differs from tight psum")
    except Exception as exc:  # noqa: BLE001
        warnings.append(f"per-row/psum agreement: {exc}")
        print(f"  WARN per-row/psum agreement: {exc}")

    if warnings:
        print(f"  boundary finished with {len(warnings)} warning(s)")
    else:
        print("  boundary: all cases passed")
    return warnings


def _check_environment():
    """Note the compile-SDK variables the ascend build needs (CONST-950-compile-sdk-env)."""
    missing = [var for var in ("BISHENG_HOME", "ASCEND_HOME_PATH", "ASCEND_RUNTIME_ROOT")
               if not os.environ.get(var)]
    if missing:
        print("  note: unset environment variable(s) "
              f"{', '.join(missing)}; the CANN 9.2.1 compile SDK combination "
              "(BISHENG_HOME + ASCEND_HOME_PATH) is required to build the kernel")


def main():
    parser = argparse.ArgumentParser()
    levels = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "Boundary": run_boundary}
    parser.add_argument("--level", default="L0", choices=[*levels, "all"])
    args, _ = parser.parse_known_args()
    _check_environment()
    selected = (list(levels.items()) if args.level == "all"
                else [(args.level, levels[args.level])])
    for name, run in selected:
        print(f"[{name}]")
        run()
        print(f"  {name}: done")
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
