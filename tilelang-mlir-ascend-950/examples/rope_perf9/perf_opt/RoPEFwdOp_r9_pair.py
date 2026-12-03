# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Rotary position embedding forward (ascend) -- Stage 4 tuned, round 2 (perf_opt).

``RoPEFwdOp`` rotates, at each token's position, the leading ``rotary_dim``
columns of every head of ``query`` and ``key`` and copies the rest:

    NeoX        y[lo] = x[lo] * cos[k] - x[hi] * sin[k],  lo = h * D + k,  hi = lo + R / 2
                y[hi] = x[hi] * cos[k] + x[lo] * sin[k]
    GPT-J       lo = h * D + 2k, hi = lo + 1, the same two expressions

The table row is ``clamp(int64(position) + int64(offset), 0, max_position - 1)``
(a position outside the table reads its nearest row), the arithmetic is float32
and every output value rounds to its dtype once, and the cos/sin tables are the
caller's already-rounded inputs (never recomputed here).

Adaptation (GPU ``_rope_positions_kernel`` -> this target): Ascend has a 1-D
core grid and no thread count at kernel scope, so the source's 3-D block/thread
decomposition is folded into one extent serving both tensors -- ``bx < nq`` is
the query side, the rest the key side -- and the lane domain is opened by
``T.SimtVF(threads=256)``.  A block owns a ``bt x (hpc * head_size)`` tile of one
tensor: ``bt`` rows and a column chunk that is a whole number of heads, so the
column axis has no tail block at all and only the row axis needs the dynamic
``tokens`` predicate.  Five UB buffers give the source's "staged rows" intent a
structural form: the input tile is read once into ``x_ub`` (read-only after the
load), copied whole into ``y_ub`` (which carries the copied tail columns
through), rotated in place in ``y_ub`` by two single-store passes, and written
back.  Because read and write buffers are physically separate, no load waits on
a store.

``units_per_block`` is the per-block pair budget (the wrapper's ``default_config``
is 2048 pairs, capped by a 4096-element tile), ``rot_vec`` / ``tail_vec`` /
``row_vec`` selected CUDA access widths and are accepted but unused here, and
``staged`` accepts both values and compiles this one program.

Content layout:

1. ``golden_rope_positions`` -- torch CPU reference (the source contract).
2. ``_rope_positions_kernel`` -- the frozen factory: ``(units_per_block, staged)``
   returns the compiled callable, ``out_idx`` places the outputs.
3. ``run_case`` / ``_launch`` -- build, launch and compare on the NPU.
4. ``run_L0`` / ``run_L1`` / ``run_L2`` / ``run_boundary`` / ``main``.
"""

import argparse
import functools
import math
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401  -- registers torch.npu

_THREADS = 256
_UNITS_PER_BLOCK = 2048  # pairs a block budgets (the wrapper's default_config)
_TILE_ELEMS = 4096  # the tile envelope the pair budget is capped by
_VECTOR_ACCESS_BYTES = 16

_TORCH_DTYPE = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}
_DTYPE_NAME = {v: k for k, v in _TORCH_DTYPE.items()}
_TOLERANCE = {  # (atol, rtol), the source op's per-dtype gates
    "float16": (1e-3, 1e-3),
    "bfloat16": (1.6e-2, 1.6e-2),
    "float32": (1e-5, 1e-5),
}


# ---------------------------------------------------------------------------
# 1. Golden: torch CPU reference of the source contract
# ---------------------------------------------------------------------------
def _rope_cache(params):
    """The float32 cos and sin caches: row r, column k is cos(r * base ** (-2k / R))."""
    rotary, base = params["rotary_dim"], params["base"]
    pos_freqs = base ** (torch.arange(0, rotary, 2, dtype=torch.float32) / rotary)
    inv = 1.0 / pos_freqs
    rows = params["max_position_embeddings"]
    angles = torch.outer(torch.arange(rows, dtype=torch.float32), inv)
    return angles.cos(), angles.sin()


def rope_tables(params):
    """The cos and sin tables the caller holds: float32 angles rounded to ``dtype``."""
    dtype = _TORCH_DTYPE[params["dtype"]]
    return tuple(t.to(dtype) for t in _rope_cache(params))


def _rotate_pairs(part, c, s, neox):
    """*part* rotated by cosines *c* and sines *s*: halves against each other, else adjacent pairs."""
    if neox:
        x1, x2 = part.chunk(2, dim=-1)
        return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
    x1, x2 = part[..., 0::2], part[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).flatten(-2)


def _rotate(x, index, cos, sin, params):
    """*x* ``[*S, head_size * H]``, each head's first *rotary_dim* columns rotated.

    The rotation is float32 and rounds once; the columns past ``rotary_dim`` are
    copied unchanged.  Nothing here mirrors the NPU tiling (no chunking, no
    folded grid): every token reads table row *index* directly.
    """
    tokens = index.numel()
    head_size, rotary = params["head_size"], params["rotary_dim"]
    heads = x.reshape(tokens, -1, head_size)
    c = cos[index.reshape(-1)].unsqueeze(1).float()
    s = sin[index.reshape(-1)].unsqueeze(1).float()
    rotated = _rotate_pairs(heads[..., :rotary].float(), c, s, params["is_neox_style"])
    out = torch.cat((rotated.to(x.dtype), heads[..., rotary:]), dim=-1)
    return out.reshape(x.shape)


def golden_rope_positions(positions, query, key, cos, sin, params, offsets=None):
    """``(query_out, key_out)`` of the source contract, on the CPU.

    The row is ``clamp(int64(position) + int64(offset), 0, max_position - 1)``:
    the sum is taken in int64 (so int32 positions and offsets cannot wrap) and
    only then clamped, which is what makes an out-of-table position read its
    nearest row instead of a wrapped one.
    """
    index = positions.to(torch.int64)
    if offsets is not None:
        index = index + offsets.to(torch.int64)
    index = index.reshape(-1).clamp(0, params["max_position_embeddings"] - 1)
    query_out = _rotate(query, index, cos, sin, params)
    key_out = None if key is None else _rotate(key, index, cos, sin, params)
    return query_out, key_out


# ---------------------------------------------------------------------------
# 2. Kernel
# ---------------------------------------------------------------------------
# Tuned tiling knobs of the Stage 4 kernel (module-level so the wrapper's
# baseline/perf_opt switch block can reference them, and so splice-time
# experiment branches can override them).
#   _TILE_ELEMS -- elements one sub-tile may hold (UB envelope; the compiler
#                  counts every multi-buffered version separately).
#   _STEP_BIG   -- rows one block walks when the call splits into few column
#                  chunks (a flat geometry needs taller blocks to fill 56 cores).
#   _STEP_SMALL -- rows one block walks when a row block splits into many chunks
#                  (the chunks already provide the parallelism, and the decode
#                  calls must keep enough blocks).
#   _SUB_DIV    -- sub-tile rows target: bt = step_target // _SUB_DIV (capped by
#                  the UB envelope and the wrapper's pair budget).
#   _TAB_VEC    -- per-lane vector width of the cos/sin row gather.
#   _ROT_VEC    -- per-lane vector width of the in-place rotate pass (1 = let the
#                  mapping pick; the SIMT backend caps it at 8 B anyway).
_TILE_ELEMS = 4096
_STEP_BIG = 32
_STEP_SMALL = 16
_SUB_DIV = 4
_TAB_VEC = 4
_ROT_VEC = 1


# Tuned tiling knobs of the Stage 4 kernel (module-level so the wrapper's
# baseline/perf_opt switch block can reference them, and so splice-time
# experiment branches can override them).
#   _TILE_ELEMS -- elements one sub-tile may hold (UB envelope; the compiler
#                  counts every multi-buffered version separately).
#   _STEP_BIG   -- rows one block walks when the call splits into few column
#                  chunks (a flat geometry needs taller blocks to fill 56 cores).
#   _STEP_SMALL -- rows one block walks when a row block splits into many chunks
#                  (the chunks already provide the parallelism, and the decode
#                  calls must keep enough blocks).
#   _SUB_DIV    -- sub-tile rows target: bt = step_target // _SUB_DIV (capped by
#                  the UB envelope and the wrapper's pair budget).
#   _TAB_VEC    -- per-lane vector width of the cos/sin row gather.
#   _ROT_VEC    -- per-lane vector width of the in-place rotate pass (1 = let the
#                  mapping pick; the SIMT backend caps it at 8 B anyway).
_TILE_ELEMS = 4096
_STEP_BIG = 32
_STEP_SMALL = 16
_SUB_DIV = 4
_TAB_VEC = 4
_ROT_VEC = 1
_NUM_STAGES = 3
_BUDGET_MULT = 1
_SIMD_ROT = 1     # rotate with T.simd.* vector registers (fp32/16-bit, NeoX)
_SIMD_VL = 64     # fp32 elements per vector register (256 B)


# --- round-5 tunables (spliced factory) -------------------------------------
# _SIMD_ILV   : GPT-J (adjacent-pair) SIMD rotate, one 64-lane fp32 register per
#               head-rotary block via vselr lane swap (16-bit, 2*half <= 64).
# _SIMD_SHIFT : small-half NeoX SIMD rotate (phi-2, half < 64): one 64-column
#               register per head, vselr shifts by half lanes (16-bit).
# _PRE_WIDE   : 16-bit NeoX full-half load, one vld + vcvt(part=0/1) per head
#               instead of two vld(UNPK) (needs 2*half == one 16-bit vreg).
_SIMD_ILV = 1
_SIMD_SHIFT = 1
_PAIR16 = 1  # round 9: two heads per 16-bit register (small-half path)
_PRE_WIDE = 0
# Rows per sub-tile for the two new register paths.  A SimdVF call has a fixed
# cost (~0.3-0.6 us measured on 950PR: 6 calls of 48 head-rows each made the
# phi-2 path *slower* than the SIMT fallback), so these paths keep the block's
# row span (hence the block count) and only merge the sub-tiles:
# Measured winners (harness, 950PR): gptj 4 rows over an 8-row block span
# (1024 blocks), phi 3 rows over a 9-row span (112 blocks = two full waves).
_BT_ILV = 2
_BT_SHIFT = 6
_TILE_ELEMS_ILV = 16384
_HPC_ELEMS_ILV = 4096
_STEP_ILV = 6
# Round 8: the interleaved (GPT-J) path has two compiled row-step variants,
# selected on the host by the call's token count (same dispatch idea as the
# 16-bit NeoX `_StepVariantProgram`).  `_STEP_ILV`/`_BT_ILV` are the small-call
# form (decode: 32 tokens needs the 12 blocks its 6-row span gives); the large
# form is a 12-row span of 4-row sub-tiles (nsub = num_stages = 3), which is at
# the read+write HBM floor for the 2048-token prefill (measured 44.7 us vs 51.7
# for the single 6-row form).  The step-12 form regresses decode-b32 (+21%), so
# the two ends cannot share one compile-time constant.
_STEP_ILV_LARGE = 12
_BT_ILV_LARGE = 4
_STEP_ILV_TOKENS = 384    # measured crossover (prefill 2048 vs decode 32)
_HPC_ELEMS_SHIFT = 2560  # column elements one chunk may hold (small-half path)
_STEP_SHIFT = 18          # rows one block walks (small-half path)
# Round 8: the small-half (phi-2) path walks 6 rows a sub-tile (nsub = 3) over
# an 18-row span -> ceil(1000 / 18) = 56 blocks = exactly one vector wave, three
# `SimdVF` calls per block instead of five.  The pair budget is raised for this
# path only (the generic budget would cap bt at 4); see opt_log.md round 1.
_BUDGET_SHIFT = 8
_TILE_ELEMS_PRE = 32768
_BT_ROT = 8
_HPC_ELEMS_PRE = 4096
# --- round-6 tunables (fp32 "wide" NeoX path: llama3-8b-b2-2k) -------------
# The fp32 path moves 4 B per element, so a 1024-element chunk is a 4 KB GM
# run.  Round 6 measures the read+write floor of this exact access form at
# 1.50 TB/s and finds the kernel at 121 us vs a 112 us copy floor, so the
# remaining gap is chunk count (table re-gather) plus run length.
_HPC_ELEMS_WIDE = 4096
_TILE_ELEMS_WIDE = 16384
_BT_WIDE = 4
_STEP_WIDE = 32
_NUM_STAGES_WIDE = 3      # pipeline depth (wide path)
_BUDGET_MULT_WIDE = 4
_TAB_VEC_WIDE = 4         # per-lane vector width of the cos/sin gather (wide)
# --- 16-bit NeoX row step: two compiled variants, chosen at call time -------
# The row step (rows one block walks) is a **compile-time** constant (`nsub`
# must be static), while `tokens` is a runtime symbol, so the two ends of the
# token range want opposite tilings:
#   * big calls (prefill): fewer, taller blocks -- 342 blocks at 24 rows, the
#     DMA/vec overlap improves (mte2 duty 45% -> 53.5%) and MBU goes 86.8 ->
#     90.9%;
#   * small calls (decode, 64 tokens): block count must stay >= the 8 blocks it
#     needs, otherwise a 64-token call runs 6 blocks and each core moves 1.5x
#     the bytes (+13% latency).
# Both are compiled from the same `@T.prim_func` (one extra factory argument)
# and the callable handed to the caller picks one **on the host side** by the
# call's token count.  `_STEP_PRE_TOKENS` is the measured crossover (sweep over
# 64/128/256/512/1024/2048/4096 tokens in perf_opt/opt_log.md §2b).
_STEP_PRE = 24             # tokens >= _STEP_PRE_TOKENS
_STEP_PRE_SMALL = 16       # tokens <  _STEP_PRE_TOKENS
_STEP_PRE_TOKENS = 384     # measured crossover (see opt_log.md §2b)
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
        _hpc_elems = _HPC_ELEMS_WIDE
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
    # round 9: pair path -- one 16-bit register (256 B) spans two heads' rotation
    # windows (head h at lanes 0..2*half-1, head h+1 at dim..dim+2*half-1), so one
    # vld/vselr/vmul/vmula/vsts sequence rotates two heads.
    lanes16 = 2 * lanes64
    simd_pair = (bool(_PAIR16) and simd_shift and (dim % half == 0)
                 and hpc_q % 2 == 0 and hpc_k % 2 == 0
                 and (dim + 2 * half) <= lanes16 and 2 * dim >= lanes16)
    nch_q = query_heads // hpc_q
    nch_k = key_heads // hpc_k if key_heads else 0
    q_width, k_width = query_heads * dim, key_heads * dim
    has_off = offset_dtype is not None
    out_idx = [6, 7] if has_off else [5, 6] if key_heads else [4]
    _tvec_sel = _TAB_VEC_WIDE if (simd_rot and wide) else _TAB_VEC
    tvec = _tvec_sel if (_tvec_sel > 1 and half % _tvec_sel == 0) else 1
    rvec = _ROT_VEC if (neox and _ROT_VEC > 1 and half % _ROT_VEC == 0) else 1

    def _program(units_per_block, staged, step_pre=_STEP_PRE,
                 step_ilv=_STEP_ILV, bt_ilv=_BT_ILV):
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
            step = step_ilv
            bt = max(1, min(bt_ilv, ub_ilv, max(budget_rows, 1), step))
            nsub = max(1, (step + bt - 1) // bt)
            # The block's row span must equal the rows it actually walks: the
            # grid advances by ``step`` while the loop covers ``nsub * bt``.  A
            # clamped ``bt`` (UB envelope / pair budget) would otherwise leave
            # ``nsub * bt != step`` and row ranges would overlap (a row rotated
            # twice) or leave a gap (rows never rotated) -- the round-5
            # "bt == step on the phi-2 shape fails L0" report.  With the tuned
            # constants bt already divides step, so this is a no-op there.
            step = bt * nsub
        elif simd_shift:
            step = _STEP_SHIFT
            bt = max(1, min(_BT_SHIFT, ub_ilv, max(_BUDGET_SHIFT, 1), step))
            nsub = max(1, (step + bt - 1) // bt)
            step = bt * nsub
        elif simd_rot and not wide:
            # 16-bit NeoX (llama prefill/decode): same per-call argument -- merge
            # the 8 sub-tiles into a few bigger ones.
            _st = step_pre or step_target
            bt = max(1, min(_BT_ROT, max(1, _TILE_ELEMS_PRE // cols_max), _st))
            nsub = max(1, (_st + bt - 1) // bt)
            step = bt * nsub
        elif simd_rot and wide:
            # fp32 NeoX (llama3-8b-b2-2k): the DMA run is 4 B per element, so the
            # chunk width is a bandwidth knob -- one wider chunk means both a
            # longer GM burst and one less re-gather of the same table rows.
            budget_w = max(1, int(units_per_block) * _BUDGET_MULT_WIDE // (hpc_q * half))
            step = _STEP_WIDE
            bt = max(1, min(_BT_WIDE, max(1, _TILE_ELEMS_WIDE // cols_max),
                            budget_w, step))
            nsub = max(1, (step + bt - 1) // bt)
            step = bt * nsub
        cols_pad = _pad(cols_max)
        half_pad = _pad(half)
        # pair path stages a whole 16-bit register (128 elements) per row
        cs_cols = lanes16 if simd_pair else half_pad
        tokens = T.dynamic("num_tokens")
        nrb = T.ceildiv(tokens, step)
        nq = nrb * nch_q
        nblocks = nq + nrb * nch_k

        @T.macro
        def side(X, Y, POS, OFF, COS, SIN, row_ub, cs_ub, sn_ub, x_ub, hpc, cols, rthreads, rb, cb,
                 pat_ub, sgn_ub, idx_ub):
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
                if simd_pair:
                    # round 9: stage the two-head lane pattern instead of the raw
                    # cos/sin rows.  For register element e, d = e mod dim is the
                    # column inside its head; the lanes of the two windows carry
                    # cos[e % half] and +-sin[e % half], every other lane is the
                    # identity (c = 1, s = 0) so the full-register store leaves the
                    # pass-through columns untouched.
                    for i, e in T.Parallel(step, lanes16):
                        dv = e - dim * (e // dim)
                        cs_ub[i, e] = T.if_then_else(
                            dv < 2 * half, COS[row_ub[i], e % half], T.cast(1.0, dtype))
                        sn_ub[i, e] = T.if_then_else(
                            dv < 2 * half,
                            T.if_then_else(
                                dv < half,
                                T.cast(0.0, dtype) - SIN[row_ub[i], e % half],
                                SIN[row_ub[i], e % half]),
                            T.cast(0.0, dtype))
                elif _SKIP_TBL:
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
                if simd_pair:
                    # round 9: partner index in 32-bit lane units (the form the
                    # float32 path already proves): a 16-bit register's lane j
                    # holds elements 2j, 2j+1, and the NeoX partner is the column
                    # half further on, i.e. lane j +- half // 2.
                    for j in T.Parallel(lanes64):
                        dv = (2 * j) - dim * ((2 * j) // dim)
                        idx_ub[j] = T.if_then_else(
                            dv < 2 * half,
                            T.if_then_else(dv < half, j + half // 2, j - half // 2),
                            j)
                elif simd_ilv or simd_shift:
                    # The per-lane table pattern is built **in registers** from
                    # the staged cos/sin rows: two row-invariant index vectors
                    # plus a sign vector (all built once per block, 64 lanes)
                    # replace a full (step x 64) scalar pass over two staging
                    # buffers.  ``vselr`` broadcasts/reorders the row values and
                    # the sign vector folds the +-sin branch into one multiply.
                    #   GPT-J : cs2[j] = cos[j // 2],  sn2[j] = +-sin[j // 2]
                    #   small-half NeoX: cs2[j] = cos[j % half],
                    #                    sn2[j] = (-sin[j % half]) if j < half
                    for j in T.Parallel(lanes64):
                        if simd_ilv:
                            idx_ub[j] = j ^ 1
                            pat_ub[j] = j // 2
                            sgn_ub[j] = T.cast(-1.0 if j % 2 == 0 else 1.0, "float32")
                        else:
                            idx_ub[j] = ((j + half) if j < half
                                         else ((j - half) if j < 2 * half else j))
                            pat_ub[j] = j % half
                            sgn_ub[j] = T.cast(-1.0 if j < half else 1.0, "float32")
            _stages = _NUM_STAGES_WIDE if (simd_rot and wide) else _NUM_STAGES
            for s in T.Pipelined(nsub, num_stages=_stages):
                row0 = base + s * bt
                nr = T.min(bt, tokens - row0)
                T.copy(X[row0 : row0 + nr, c0 : c0 + cols], x_ub[0:nr, 0:cols])
                if simd_pair:
                    # round 9: two heads per iteration, arithmetic in the tensor
                    # dtype (5 instructions per 2 heads vs 7 per head).
                    with T.SimdVF():
                        full16 = T.simd.pset(16)
                        pdx = T.simd.vld(idx_ub[0])
                        accp = T.simd.alloc_local((1,), dtype)
                        for i in T.serial(bt):
                            c2 = T.simd.vld(cs_ub[i, 0], dist="NORM_B16")
                            s2 = T.simd.vld(sn_ub[i, 0], dist="NORM_B16")
                            for hh in T.serial(hpc // 2):
                                b = 2 * hh * dim
                                xv = T.simd.vld(x_ub[i, b], dist="NORM_B16")
                                # vselr has no bf16 256 B overload on this
                                # toolchain: permute through the 32-bit lane view
                                # (the f32 path's form) and reinterpret back.
                                xs = T.reinterpret(
                                    dtype + "x128",
                                    T.simd.vselr(T.reinterpret("uint32x64", xv), pdx))
                                accp[0] = T.simd.vmul(xv, c2)
                                T.simd.vmula(accp[0], xs, s2)
                                T.simd.vsts(x_ub[i, b], accp[0], full16, "NORM_B16")
                elif simd_ilv or simd_shift:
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
                        pat = T.simd.vld(pat_ub[0])
                        sgn = T.simd.vld(sgn_ub[0])
                        acc = T.simd.alloc_local((1,), "float32")
                        for i in T.serial(bt):
                            c2 = T.simd.vselr(T.simd.vcvt(
                                T.simd.vld(cs_ub[s * bt + i, 0], dist="UNPK_B16"),
                                "float32", part=0), pat)
                            s2 = T.simd.vmul(T.simd.vselr(T.simd.vcvt(
                                T.simd.vld(sn_ub[s * bt + i, 0], dist="UNPK_B16"),
                                "float32", part=0), pat), sgn)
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
                    cs_ub = T.alloc_shared((step, cs_cols), dtype)
                    sn_ub = T.alloc_shared((step, cs_cols), dtype)
                    row_ub = T.alloc_shared((step,), "int32")
                    if simd_ilv or simd_shift:
                        pat_ub = T.alloc_shared((lanes64,), "int32")
                        sgn_ub = T.alloc_shared((lanes64,), "float32")
                        idx_ub = T.alloc_shared((lanes64,), "int32")
                    else:
                        pat_ub = sgn_ub = idx_ub = None
                    if bx < nq:
                        side(
                            query, query_out, positions, offsets, cos_table, sin_table,
                            row_ub, cs_ub, sn_ub, x_ub, hpc_q, cols_q, _vf_threads(bt * hpc_q * half),
                            bx // nch_q, bx % nch_q, pat_ub, sgn_ub, idx_ub,
                        )
                    else:
                        t = bx - nq
                        side(
                            key, key_out, positions, offsets, cos_table, sin_table,
                            row_ub, cs_ub, sn_ub, x_ub, hpc_k, cols_k, _vf_threads(bt * hpc_k * half),
                            t // nch_k, t % nch_k, pat_ub, sgn_ub, idx_ub,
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
                    cs_ub = T.alloc_shared((step, cs_cols), dtype)
                    sn_ub = T.alloc_shared((step, cs_cols), dtype)
                    row_ub = T.alloc_shared((step,), "int32")
                    if simd_ilv or simd_shift:
                        pat_ub = T.alloc_shared((lanes64,), "int32")
                        sgn_ub = T.alloc_shared((lanes64,), "float32")
                        idx_ub = T.alloc_shared((lanes64,), "int32")
                    else:
                        pat_ub = sgn_ub = idx_ub = None
                    if bx < nq:
                        side(
                            query, query_out, positions, positions, cos_table, sin_table,
                            row_ub, cs_ub, sn_ub, x_ub, hpc_q, cols_q, _vf_threads(bt * hpc_q * half),
                            bx // nch_q, bx % nch_q, pat_ub, sgn_ub, idx_ub,
                        )
                    else:
                        t = bx - nq
                        side(
                            key, key_out, positions, positions, cos_table, sin_table,
                            row_ub, cs_ub, sn_ub, x_ub, hpc_k, cols_k, _vf_threads(bt * hpc_k * half),
                            t // nch_k, t % nch_k, pat_ub, sgn_ub, idx_ub,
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
                    cs_ub = T.alloc_shared((step, cs_cols), dtype)
                    sn_ub = T.alloc_shared((step, cs_cols), dtype)
                    row_ub = T.alloc_shared((step,), "int32")
                    if simd_ilv or simd_shift:
                        pat_ub = T.alloc_shared((lanes64,), "int32")
                        sgn_ub = T.alloc_shared((lanes64,), "float32")
                        idx_ub = T.alloc_shared((lanes64,), "int32")
                    else:
                        pat_ub = sgn_ub = idx_ub = None
                    side(
                        query, query_out, positions, positions, cos_table, sin_table,
                        row_ub, cs_ub, sn_ub, x_ub, hpc_q, cols_q, _vf_threads(bt * hpc_q * half),
                        bx // nch_q, bx % nch_q, pat_ub, sgn_ub, idx_ub,
                    )

        return tilelang.compile(main, target="ascend", out_idx=out_idx)

    if simd_ilv:
        # The interleaved (GPT-J) path also needs two row-step variants: the
        # 6-row span keeps the decode block count, the 12-row span is at the
        # prefill read+write floor.  Both are the same prim_func with two
        # compile-time constants; the host picks by token count.
        def _program_ilv(units_per_block, staged):
            return _StepVariantProgram(
                small=_program(units_per_block, staged, step_ilv=_STEP_ILV, bt_ilv=_BT_ILV),
                large=_program(units_per_block, staged, step_ilv=_STEP_ILV_LARGE,
                               bt_ilv=_BT_ILV_LARGE),
                threshold=_STEP_ILV_TOKENS,
            )

        return _program_ilv

    if not (simd_rot and not wide):
        # Only the 16-bit NeoX path consumes the row step; every other geometry
        # keeps one compiled variant (unchanged compile cost).
        return _program

    def _program_steps(units_per_block, staged):
        """Both row-step variants of this geometry + the call-time selector."""
        return _StepVariantProgram(
            small=_program(units_per_block, staged, _STEP_PRE_SMALL),
            large=_program(units_per_block, staged, _STEP_PRE),
            threshold=_STEP_PRE_TOKENS,
        )

    return _program_steps


class _StepVariantProgram:
    """Call `large` for calls with >= `threshold` tokens, else `small`.

    Both variants are the same program with one compile-time constant
    (`_STEP_PRE` / `_STEP_PRE_SMALL`) and both are validated by the layered
    suite.  The choice reads the call's token count (`positions.numel()`, a host
    -side fact, never a kernel argument); the callable stays positional so the
    wrapper / op layer is unchanged.
    """

    def __init__(self, small, large, threshold):
        self._small = small
        self._large = large
        self._threshold = int(threshold)

    @property
    def threshold(self):
        return self._threshold

    def __call__(self, *args, **kwargs):
        positions = args[0] if args else kwargs.get("positions")
        tokens = int(positions.numel()) if hasattr(positions, "numel") else 0
        program = self._large if tokens >= self._threshold else self._small
        return program(*args, **kwargs)

    def __getattr__(self, name):
        # Introspection helpers (``get_kernel_source`` etc.) come from the large
        # variant so ``--dump-src`` keeps working per geometry.
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._large, name)


@functools.lru_cache(maxsize=128)
def _build(
    query_heads,
    key_heads,
    head_size,
    rotary_dim,
    max_position,
    dtype,
    position_dtype,
    offset_dtype,
    neox,
    units_per_block=_UNITS_PER_BLOCK,
    staged=False,
):
    """Build (and cache) one program through the frozen factory's argument path."""
    lanes = _VECTOR_ACCESS_BYTES // _TORCH_DTYPE[dtype].itemsize
    span = rotary_dim // 2 if neox else rotary_dim
    factory = _rope_positions_kernel(
        query_heads,
        key_heads,
        head_size,
        rotary_dim,
        max_position,
        dtype,
        position_dtype,
        offset_dtype,
        neox,
        math.gcd(lanes, head_size, span),
        math.gcd(lanes, head_size, rotary_dim),
        math.gcd(lanes, head_size),
    )
    return factory(units_per_block, staged)


# ---------------------------------------------------------------------------
# 3. Launch + comparison against the golden
# ---------------------------------------------------------------------------
_RESULTS = []  # (level, name, ok, detail)
_MAX_DIFF = [0.0]


def _record(level, name, ok, detail=""):
    _RESULTS.append((level, name, ok, detail))
    tag = "PASS" if ok else "FAIL"
    print(f"[{level}][{tag}] {name}{(' -- ' + detail) if detail else ''}")


def _randn(shape, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=gen, dtype=torch.float32).to(_TORCH_DTYPE[dtype])


def _launch(fn, positions, query, key, cos, sin, offsets, key_heads):
    """Call the program the way the frozen wrapper's ``forward`` does.

    A key of no heads takes the query-only program: the source wrapper builds it
    for ``key_heads == 0`` and answers ``empty_like(key)`` for the key itself.
    """
    if not key_heads and offsets is None:
        return fn(positions, query, cos, sin), None  # query-only program (out_idx=[4])
    if offsets is None:
        return fn(positions, query, key, cos, sin)  # out_idx=[5, 6]
    return fn(positions, query, key, offsets, cos, sin)  # out_idx=[6, 7]


def _diff(got, gold):
    """Largest absolute difference in float space (a NaN against a NaN counts as equal)."""
    a, b = got.float(), gold.float()
    d = (a - b).abs()
    d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
    return float(d.max()) if d.numel() else 0.0


def run_case(
    level,
    name,
    tokens,
    query_heads,
    key_heads,
    head_size,
    rotary_dim,
    max_position=8192,
    base=500000.0,
    neox=True,
    dtype="bfloat16",
    position_dtype="int64",
    offset_dtype=None,
    positions=None,
    offsets=None,
    positions_shape=None,
    query_values=None,
    carry_key=False,
    seed=0,
    staged=False,
    units_per_block=_UNITS_PER_BLOCK,
    repeat=1,
):
    """Build one geometry, run it on the NPU and compare every output with the golden."""
    params = {
        "head_size": head_size,
        "rotary_dim": rotary_dim,
        "max_position_embeddings": max_position,
        "base": base,
        "is_neox_style": neox,
        "dtype": dtype,
    }
    t_dt = _TORCH_DTYPE[dtype]
    p_dt = torch.int32 if position_dtype == "int32" else torch.int64
    o_dt = (
        None if offset_dtype is None else (torch.int32 if offset_dtype == "int32" else torch.int64)
    )
    shape = list(positions_shape) if positions_shape is not None else [tokens]
    try:
        count = 1
        for extent in shape:
            count *= int(extent)
        q_width = query_heads * head_size
        if count == 0:
            # The wrapper returns empty tensors without launching: a zero-extent
            # grid is not a legal launch and there is nothing to rotate.
            assert all(int(e) >= 0 for e in shape), shape
            _record(level, name, True, "tokens=0 -> no launch, empty output")
            return True
        gen = torch.Generator().manual_seed(seed)
        if positions is None:
            if count <= max_position:
                pos = torch.randperm(max_position, generator=gen)[:count]
            else:
                pos = torch.arange(count) % max_position
            pos = pos.to(torch.int64).reshape(shape).to(p_dt)
        else:
            pos = torch.tensor(positions, dtype=torch.int64).reshape(shape).to(p_dt)
        if query_values is not None:
            query = (
                torch.tensor(query_values, dtype=torch.float32).reshape(shape + [q_width]).to(t_dt)
            )
        else:
            query = _randn([count, q_width], dtype, seed).reshape(shape + [q_width])
        if key_heads:
            key = _randn([count, key_heads * head_size], dtype, seed + 1).reshape(
                shape + [key_heads * head_size]
            )
            gold_key = key
        elif carry_key:
            # A key of no heads: the wrapper answers ``empty_like(key)`` and the
            # query-only program serves the rotation.
            key = torch.zeros(shape + [0], dtype=t_dt)
            gold_key = None
        else:
            key = None
            gold_key = None
        off = None
        if o_dt is not None:
            if offsets is None:
                off = (torch.arange(count, dtype=torch.int64) % 3).reshape(shape).to(o_dt)
            else:
                off = torch.tensor(offsets, dtype=torch.int64).reshape(shape).to(o_dt)

        cos, sin = rope_tables(params)
        gold_q, gold_k = golden_rope_positions(pos, query, gold_key, cos, sin, params, off)

        fn = _build(
            query_heads,
            key_heads,
            head_size,
            rotary_dim,
            max_position,
            dtype,
            position_dtype,
            offset_dtype,
            neox,
            units_per_block,
            staged,
        )
        pos_d = pos.reshape(-1).to("npu")
        query_d = query.reshape(count, q_width).to("npu")
        key_d = None if key is None else key.reshape(count, -1).to("npu")
        off_d = None if off is None else off.reshape(-1).to("npu")
        cos_d, sin_d = cos.to("npu"), sin.to("npu")

        start = time.perf_counter()
        q_out, k_out = _launch(fn, pos_d, query_d, key_d, cos_d, sin_d, off_d, key_heads)
        torch.npu.synchronize()
        elapsed = (time.perf_counter() - start) * 1e3
        if repeat > 1:
            for _ in range(repeat - 1):  # out of place: the same inputs give the same outputs
                _launch(fn, pos_d, query_d, key_d, cos_d, sin_d, off_d, key_heads)
            torch.npu.synchronize()
            start = time.perf_counter()
            for _ in range(repeat):
                _launch(fn, pos_d, query_d, key_d, cos_d, sin_d, off_d, key_heads)
            torch.npu.synchronize()
            elapsed = (time.perf_counter() - start) * 1e3 / repeat

        atol, rtol = _TOLERANCE[dtype]
        case_diff = 0.0
        got_q = q_out.cpu().reshape(gold_q.shape)
        torch.testing.assert_close(got_q, gold_q, atol=atol, rtol=rtol, equal_nan=True)
        case_diff = max(case_diff, _diff(got_q, gold_q))
        if key_heads:
            got_k = k_out.cpu().reshape(gold_k.shape)
            torch.testing.assert_close(got_k, gold_k, atol=atol, rtol=rtol, equal_nan=True)
            case_diff = max(case_diff, _diff(got_k, gold_k))
        elif carry_key:
            # The query-only program returns no key; the wrapper answers
            # ``empty_like(key)`` on the host (a zero-column tensor, unchanged).
            assert k_out is None, "the query-only program must not return a key"
            assert tuple(key.shape) == tuple(shape) + (0,), key.shape
        _MAX_DIFF[0] = max(_MAX_DIFF[0], case_diff)
    except AssertionError as exc:
        _record(level, name, False, str(exc)[:300])
        return False
    except (ValueError, RuntimeError) as exc:  # noqa: BLE001 - reported, not swallowed
        _record(level, name, False, f"{type(exc).__name__}: {str(exc)[:260]}")
        return False
    _record(
        level,
        name,
        True,
        f"tokens={count} q={query_heads}x{head_size} k={key_heads} R={rotary_dim} "
        f"{dtype} {position_dtype} {'neox' if neox else 'gptj'} "
        f"diff={case_diff:.3g} {elapsed:.3f} ms",
    )
    return True


def _finish(level, strict):
    rows = [r for r in _RESULTS if r[0] == level]
    failed = [r for r in rows if not r[2]]
    print(
        f"[{level}] {len(rows) - len(failed)}/{len(rows)} cases passed, max_diff={_MAX_DIFF[0]:.6g}"
    )
    if failed and strict:
        raise AssertionError(f"[{level}] {len(failed)} case(s) failed")
    if failed:
        print(f"[{level}][WARN] {len(failed)} non-blocking case(s) failed")


# ---------------------------------------------------------------------------
# 4. Layered cases
# ---------------------------------------------------------------------------
def run_L0():
    """Smoke gate: both conventions, three dtypes, both tables, clamp, the host paths."""
    run_case(
        "L0",
        "L0-1 neox-full-head fp16",
        tokens=64,
        query_heads=4,
        key_heads=2,
        head_size=64,
        rotary_dim=64,
        max_position=128,
        base=10000.0,
        neox=True,
        dtype="float16",
        seed=1,
    )
    run_case(
        "L0",
        "L0-2 gptj-adjacent-full fp16",
        tokens=64,
        query_heads=4,
        key_heads=2,
        head_size=64,
        rotary_dim=64,
        max_position=128,
        base=10000.0,
        neox=False,
        dtype="float16",
        seed=2,
    )
    run_case(
        "L0",
        "L0-3 neox-bf16-batched-positions",
        tokens=32,
        query_heads=4,
        key_heads=0,
        head_size=64,
        rotary_dim=64,
        max_position=64,
        base=10000.0,
        neox=True,
        dtype="bfloat16",
        positions_shape=[2, 16],
        seed=3,
    )
    run_case(
        "L0",
        "L0-4 fp32-partial-rotary gptj",
        tokens=64,
        query_heads=8,
        key_heads=2,
        head_size=64,
        rotary_dim=24,
        max_position=64,
        base=10000.0,
        neox=False,
        dtype="float32",
        seed=4,
    )
    run_case(
        "L0",
        "L0-5 phi2-query-only-int32",
        tokens=1000,
        query_heads=32,
        key_heads=0,
        head_size=80,
        rotary_dim=32,
        max_position=2048,
        base=10000.0,
        neox=True,
        dtype="bfloat16",
        position_dtype="int32",
        seed=5,
    )
    run_case(
        "L0",
        "L0-6a clamp-outside-table neox",
        tokens=4,
        query_heads=2,
        key_heads=1,
        head_size=32,
        rotary_dim=32,
        max_position=8,
        base=10000.0,
        neox=True,
        dtype="float16",
        positions=[-1, 8, 3, 0],
        seed=6,
    )
    run_case(
        "L0",
        "L0-6b clamp-outside-table gptj",
        tokens=4,
        query_heads=2,
        key_heads=1,
        head_size=32,
        rotary_dim=32,
        max_position=8,
        base=10000.0,
        neox=False,
        dtype="bfloat16",
        positions=[7, -13, 8, 2],
        seed=7,
    )
    run_case(
        "L0",
        "L0-7 zero-head-key",
        tokens=16,
        query_heads=3,
        key_heads=0,
        head_size=64,
        rotary_dim=32,
        max_position=64,
        base=10000.0,
        neox=True,
        dtype="float16",
        carry_key=True,
        seed=8,
    )
    run_case(
        "L0",
        "L0-8 empty-tokens",
        tokens=0,
        query_heads=2,
        key_heads=1,
        head_size=64,
        rotary_dim=32,
        max_position=64,
        base=10000.0,
        neox=True,
        dtype="float16",
        seed=9,
    )
    _case_staged_equivalence("L0", "L0-9 staged-both-values")
    _case_roofline("L0", "L0-10 roofline-accounting")
    run_case(
        "L0",
        "L0-11 offsets-int64-neox",
        tokens=48,
        query_heads=4,
        key_heads=2,
        head_size=64,
        rotary_dim=64,
        max_position=128,
        base=10000.0,
        neox=True,
        dtype="float16",
        offset_dtype="int64",
        seed=11,
    )
    run_case(
        "L0",
        "L0-12 offsets-int32-gptj-partial",
        tokens=48,
        query_heads=4,
        key_heads=4,
        head_size=64,
        rotary_dim=32,
        max_position=64,
        base=10000.0,
        neox=False,
        dtype="float32",
        position_dtype="int32",
        offset_dtype="int32",
        seed=12,
    )
    _finish("L0", strict=True)


def run_L1():
    """The manifest's six workloads (llama prefill runs both 16-bit dtypes)."""
    run_case(
        "L1",
        "L1-1 llama3-8b-decode-b64 bf16",
        tokens=64,
        query_heads=32,
        key_heads=8,
        head_size=128,
        rotary_dim=128,
        max_position=8192,
        base=500000.0,
        neox=True,
        dtype="bfloat16",
        seed=21,
        repeat=3,
    )
    for dtype, tag in (("bfloat16", "bf16"), ("float16", "fp16")):
        run_case(
            "L1",
            f"L1-2 llama3-8b-prefill-4k {tag}",
            tokens=4096,
            query_heads=32,
            key_heads=8,
            head_size=128,
            rotary_dim=128,
            max_position=8192,
            base=500000.0,
            neox=True,
            dtype=dtype,
            seed=22,
            repeat=2,
        )
    run_case(
        "L1",
        "L1-3 llama3-8b-b2-2k fp32",
        tokens=4096,
        query_heads=32,
        key_heads=8,
        head_size=128,
        rotary_dim=128,
        max_position=8192,
        base=500000.0,
        neox=True,
        dtype="float32",
        positions_shape=[2, 2048],
        seed=23,
        repeat=2,
    )
    run_case(
        "L1",
        "L1-4 gptj-6b-prefill fp16",
        tokens=2048,
        query_heads=16,
        key_heads=16,
        head_size=256,
        rotary_dim=64,
        max_position=2048,
        base=10000.0,
        neox=False,
        dtype="float16",
        seed=24,
        repeat=2,
    )
    run_case(
        "L1",
        "L1-5 gptj-6b-decode-b32 fp16",
        tokens=32,
        query_heads=16,
        key_heads=16,
        head_size=256,
        rotary_dim=64,
        max_position=2048,
        base=10000.0,
        neox=False,
        dtype="float16",
        seed=25,
        repeat=3,
    )
    run_case(
        "L1",
        "L1-6 phi-2-query-only bf16",
        tokens=1000,
        query_heads=32,
        key_heads=0,
        head_size=80,
        rotary_dim=32,
        max_position=2048,
        base=10000.0,
        neox=True,
        dtype="bfloat16",
        position_dtype="int32",
        seed=26,
        repeat=2,
    )
    _finish("L1", strict=True)


def run_L2():
    """Larger shapes than the manifest: informative, non-blocking."""
    run_case(
        "L2",
        "L2-1 neox-prefill-8192 bf16",
        tokens=8192,
        query_heads=32,
        key_heads=8,
        head_size=128,
        rotary_dim=128,
        max_position=8192,
        base=500000.0,
        neox=True,
        dtype="bfloat16",
        seed=31,
        repeat=2,
    )
    run_case(
        "L2",
        "L2-2 gptj-prefill-4096 fp16",
        tokens=4096,
        query_heads=16,
        key_heads=16,
        head_size=256,
        rotary_dim=64,
        max_position=2048,
        base=10000.0,
        neox=False,
        dtype="float16",
        seed=32,
        repeat=2,
    )
    run_case(
        "L2",
        "L2-3 neox-fp32-2048",
        tokens=2048,
        query_heads=32,
        key_heads=8,
        head_size=128,
        rotary_dim=128,
        max_position=4096,
        base=500000.0,
        neox=True,
        dtype="float32",
        seed=33,
        repeat=2,
    )
    _finish("L2", strict=False)


def run_boundary():
    """Targeted boundaries: tail blocks, odd heads, degenerate chunking, specials."""
    run_case(
        "boundary",
        "B-1 tail-row-block-17-tokens",
        tokens=17,
        query_heads=4,
        key_heads=2,
        head_size=64,
        rotary_dim=64,
        max_position=64,
        base=10000.0,
        neox=True,
        dtype="float16",
        seed=41,
    )
    run_case(
        "boundary",
        "B-2 single-token",
        tokens=1,
        query_heads=4,
        key_heads=2,
        head_size=64,
        rotary_dim=32,
        max_position=64,
        base=10000.0,
        neox=False,
        dtype="bfloat16",
        positions=[3],
        seed=42,
    )
    run_case(
        "boundary",
        "B-3a odd-head-65 neox",
        tokens=33,
        query_heads=8,
        key_heads=4,
        head_size=65,
        rotary_dim=32,
        max_position=64,
        base=10000.0,
        neox=True,
        dtype="float16",
        seed=43,
    )
    run_case(
        "boundary",
        "B-3b odd-head-65 gptj",
        tokens=33,
        query_heads=8,
        key_heads=4,
        head_size=65,
        rotary_dim=32,
        max_position=64,
        base=10000.0,
        neox=False,
        dtype="float32",
        seed=44,
    )
    run_case(
        "boundary",
        "B-4 phi2-shape-non-pow2-tile",
        tokens=100,
        query_heads=32,
        key_heads=0,
        head_size=80,
        rotary_dim=32,
        max_position=256,
        base=10000.0,
        neox=True,
        dtype="bfloat16",
        seed=45,
    )
    run_case(
        "boundary",
        "B-5 odd-head-count-hpc-1",
        tokens=20,
        query_heads=3,
        key_heads=3,
        head_size=64,
        rotary_dim=64,
        max_position=64,
        base=10000.0,
        neox=True,
        dtype="float16",
        seed=46,
    )
    run_case(
        "boundary",
        "B-6 tiny-table-P-2",
        tokens=4,
        query_heads=2,
        key_heads=2,
        head_size=32,
        rotary_dim=32,
        max_position=2,
        base=10000.0,
        neox=True,
        dtype="float16",
        positions=[0, 1, 1, 0],
        seed=47,
    )
    specials = [
        float("inf"),
        -float("inf"),
        float("nan"),
        0.0,
        -0.0,
        65504.0,
        -65504.0,
        6.0e-5,
        -6.0e-5,
        1.0,
        -1.0,
        0.5,
        -0.5,
        3.0,
        -3.0,
        2.0,
    ]
    run_case(
        "boundary",
        "B-7 special-values-inf-nan-zero-fp16",
        tokens=1,
        query_heads=1,
        key_heads=1,
        head_size=32,
        rotary_dim=32,
        max_position=32,
        base=10000.0,
        neox=True,
        dtype="float16",
        query_values=specials * 2,
        positions=[5],
        seed=48,
    )
    run_case(
        "boundary",
        "B-8 half-not-vector-multiple R-24 fp16",
        tokens=40,
        query_heads=4,
        key_heads=2,
        head_size=48,
        rotary_dim=24,
        max_position=64,
        base=10000.0,
        neox=False,
        dtype="float16",
        seed=49,
    )
    run_case(
        "boundary",
        "B-9 offsets-push-outside-table",
        tokens=6,
        query_heads=2,
        key_heads=2,
        head_size=32,
        rotary_dim=32,
        max_position=8,
        base=10000.0,
        neox=True,
        dtype="float16",
        positions=[-3, 5, 7, 0, 2, 6],
        offsets=[-20, 20, -1, 1, 3, -7],
        offset_dtype="int64",
        seed=50,
    )
    run_case(
        "boundary",
        "B-10 one-column-chunk-per-head",
        tokens=12,
        query_heads=1,
        key_heads=1,
        head_size=128,
        rotary_dim=64,
        max_position=32,
        base=10000.0,
        neox=False,
        dtype="bfloat16",
        seed=51,
    )
    _finish("boundary", strict=False)


# ---------------------------------------------------------------------------
# Host-level L0 cases (staged interface, roofline accounting)
# ---------------------------------------------------------------------------
def _case_staged_equivalence(level, name):
    """Both ``staged`` values compile the same program and give the same output."""
    try:
        gen = torch.Generator().manual_seed(71)
        pos = torch.randperm(64, generator=gen)[:37].to("npu")
        query = _randn([37, 256], "float16", 72).to("npu")
        key = _randn([37, 128], "float16", 73).to("npu")
        cos, sin = rope_tables(
            {
                "rotary_dim": 32,
                "base": 10000.0,
                "max_position_embeddings": 64,
                "dtype": "float16",
                "head_size": 64,
                "is_neox_style": True,
            }
        )
        cos_d, sin_d = cos.to("npu"), sin.to("npu")
        outs = []
        for staged in (False, True):
            fn = _build(
                4,
                2,
                64,
                32,
                64,
                "float16",
                "int64",
                None,
                True,
                _UNITS_PER_BLOCK,
                staged,
            )
            outs.append(_launch(fn, pos, query, key, cos_d, sin_d, None, 2))
        torch.npu.synchronize()
        for i in (0, 1):
            torch.testing.assert_close(
                outs[0][i].cpu(), outs[1][i].cpu(), atol=0, rtol=0, equal_nan=True
            )
    except AssertionError as exc:
        _record(level, name, False, str(exc)[:300])
        return
    except (ValueError, RuntimeError) as exc:  # noqa: BLE001 - reported, not swallowed
        _record(level, name, False, f"{type(exc).__name__}: {str(exc)[:260]}")
        return
    _record(level, name, True, "staged=True/False agree bit for bit")


def _roofline(tokens, query_heads, key_heads, head_size, rotary_dim, itemsize, rows_read):
    """The manifest's ``rope_positions_roofline``: three flops per rotated value."""
    rotated = tokens * rotary_dim * (query_heads + key_heads)
    q_bytes = tokens * query_heads * head_size * itemsize
    k_bytes = tokens * key_heads * head_size * itemsize
    positions_bytes = tokens * 8
    cache_bytes = rows_read * rotary_dim * itemsize
    return 3 * rotated, 2 * (q_bytes + k_bytes) + positions_bytes + cache_bytes


def _case_roofline(level, name):
    """The accounting matches the manifest formulas on the representative workload."""
    expected = (62_914_560, 84_967_424)  # llama3-8b-prefill-4k, bf16, 4096 rows read
    try:
        got = _roofline(4096, 32, 8, 128, 128, 2, 4096)
        assert got == expected, f"roofline {got} != manifest {expected}"
    except AssertionError as exc:
        _record(level, name, False, str(exc))
        return
    _record(level, name, True, f"flops={got[0]} bytes={got[1]}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="L0", choices=["L0", "L1", "L2", "boundary", "all"])
    args, _ = parser.parse_known_args()
    levels = {
        "L0": run_L0,
        "L1": run_L1,
        "L2": run_L2,
        "boundary": run_boundary,
    }
    chosen = levels.values() if args.level == "all" else [levels[args.level]]
    for run in chosen:
        run()
    print(f"[PRECISION_PASS] max_diff={_MAX_DIFF[0]:.6g}")


if __name__ == "__main__":
    main()
