# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""Dense BSHD grouped-query attention forward for Ascend950PR (TileLang ascend, SIMD).

Semantics (DESIGN.md 0.1): query head ``h`` reads KV head ``h // (H/H_kv)``;
query row ``i`` sits at KV position ``i + (S_kv - S_q)`` (bottom-right aligned),
so the causal mask, the logit softcap and the score scale are all read against
that position::

    s[i, j]  = sum_d q[b, i, h, d] * k[b, j, r(h), d]
    z[i, j]  = softcap * tanh(sm_scale * s[i, j] / softcap)   (softcap == 0: sm_scale * s)
    V(i)     = {j : j < S_kv and (j <= i + S_kv - S_q if is_causal)}
    o[b,i,h,:] = sum_{j in V(i)} softmax_j(z)[i, j] * v[b, j, r(h), :]

Accumulation is float32 and the output is written back in the input dtype.  No
window (`GQADenseWSKernel.refusal` in the GPU source rejects windowed calls) and
no RoPE: rotation belongs to ``_gqa_dense_rope_qk_kernel``, the sliding-window
region to the third migrated function.  Unlike the GPU source, any query length
is served, ``S_q == 1`` included (DESIGN.md 0.1 "region contract").

Migration of the GPU kernel ``_gqa_dense_ws_kernel`` (SM90 WGMMA + TMA, two
warp-specialized consumers) to ``simd`` per the frozen DESIGN.md revision 2:

- R1 (no Cube/L0 access in ``simd``): the two GEMMs become 2-D vector MAC
  regions -- ``lane = (row, key)`` for QK^T with a serial contraction over ``d``
  and ``lane = (row, D)`` for PV with a serial contraction over ``j``.  The
  form switches on ``ROWS`` at trace time (DESIGN 1.6.3, measured table):
  QK uses the 2-D tile for ``ROWS >= 4`` and the per-row form below that; PV
  uses the 2-D tile for ``ROWS >= 2`` and the per-row form at ``ROWS == 1``.
- R2 (``T.Kernel`` is 1-D): a fixed vector-core grid plus an in-core grid-stride
  task loop; one task = (batch, KV head, head slice of ``HG`` query heads,
  q-tile of ``BM`` rows) -> ``ROWS = HG * BM`` output rows share one K/V tile.
- R3 (row statistics): per-row ``alloc_reducer`` / ``reducer_init`` /
  ``reducer_update`` / ``finalize_reducer``.  The batched reducer
  (``alloc_reducer((ROWS,))``) silently broadcasts row 0 at ``ROWS`` 2 and 6 on
  this toolchain (DESIGN 1.6.2 item 4, 9.1 risk 6), and the clamped ``BM`` puts
  decode calls exactly in that range, so only the per-row form is used.  The
  high-level 2-D shared->shared ``T.reduce_*`` path is avoided
  (TRAP-950-simd-shared-reduce).
- R4 (copy): block ``T.copy`` region copies -- static extent for a whole key
  chunk, runtime extent plus explicit zero fill for a tail chunk, runtime Q/O
  extents for a partial q-tile.
- R5 (shape specialisation): ``S_q``/``S_kv`` are factory keys (the platform has
  no verified ``T.dynamic`` + dynamic loop extent path); ``HG`` and
  ``ROWS_TARGET`` come from the integer host cost model (DESIGN 5.2).

Correctness constraints carried over verbatim (each has a negative control in
``verify_equiv.py``): the mask is the score's *initial value* and precedes the
QK contraction (``-inf`` plus a finite product stays ``-inf``; TRAP-950-mla-mask-
branch-and-order); the softcap keeps ``-inf`` (``capped = c`` would unmask every
masked key); ``p = exp2(score * scale - m * scale)`` with ``LOG2E`` folded into
``scale``; the normalisation is a reciprocal multiply; the row max is monotonic
and clamped at ``-1e38`` so a fully masked row yields ``p = l = 0`` instead of
NaN.  Tail key chunks clear both ``k_ub`` and ``v_ub`` (``p = 0`` times junk is
still a poisoning ``0 * inf``/``0 * NaN``), and invalid query rows are
zero-filled *and* masked by ``(rr % BM) < rows``.

Backend adaptations relative to the GPU source (all documented in DESIGN 0.2,
4.6, 9.1 risk 11): ``Sq``/``Skv`` are inserted after ``D`` as factory keys; the
GPU ``pass_configs``/nvcc flags have no ascend equivalent (DESIGN 7.3); and the
platform rule mandates ``tilelang.compile(..., target="ascend", out_idx=...)``
instead of the ``tilelang.jit`` decorator, with ``functools.lru_cache`` playing
the role of the GPU ``lru_cache(maxsize=32)``.  ``block_M``/``block_N``/``nsK``/
``nsV``/``threads`` of the GPU signature are gone: the tile shape is fixed by
DESIGN 5.2 and the thread domain lives in ``T.SimtVF(threads=128)``.

Two implementation-level deviations from DESIGN 3.3, both measured on this
toolchain and annotated at the code site: the Q tile copy sits inside the key
chunk loop behind ``if c == 0`` (the loop-carried WAR on ``q_ub`` is otherwise
unsynchronised and a core running two tasks corrupts its first task), and the
whole key-chunk body is one ``T.SimtVF`` region instead of one region per step
(same form as design probe P5).

Build/run needs the CANN 9.2.x compile SDK in ``BISHENG_HOME`` and
``ASCEND_HOME_PATH`` with the 9.1.0 runtime in ``ASCEND_RUNTIME_ROOT``
(repro/CONST-950-compile-sdk-env.py checks it)::

    cd examples/gqa_dense/_gqa_dense_ws_kernel
    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    <container-path>/python3 _gqa_dense_ws_kernel.py --level all

Levels: ``--level L0`` (gate) / ``L1`` / ``L2`` / ``boundary`` / ``all``.
"""

import argparse
import functools
import math

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# Programming mode: simd (T.SimtVF + T.Parallel + alloc_reducer, no L1/L0/L0C).

# Vector cores observed on Ascend950PR_9579 via torch.npu.get_device_properties
# (probe P1: cube 28 / vector 56); this kernel only uses vector cores.
VECTOR_CORES = 56
# Cube cores of the same part (torch.npu.get_device_properties: cube_core_num).
# The cube path's grid is bounded by this, not by VECTOR_CORES.
CUBE_CORES = 28
# Thread domain of every T.SimtVF block (DESIGN 5.3, probe P3a/P3b at 128).
THREADS = 128
# UB capacity of this platform (statectl platform -> design_budget.capacity_bytes.UB).
UB_BYTES = 253952
LOG2E = 1.4426950408889634
NEG_BIG = -1e38
# Per-core bandwidth anchor used by the host cost model only: the L2 measurement
# of CASE-moe-post-permute-migration on this hardware (547.9 GB/s over 56 cores).
PER_CORE_BW = 547.9e9 / VECTOR_CORES

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}

# Harness tolerance (examples/TileOPs/tests/ops/test_gqa_dense.py), output "o".
_O_ATOL = {torch.float16: 4e-3, torch.bfloat16: 2e-2}


# --------------------------------------------------------------------------- #
# Reference implementation (CPU, independent of the kernel)
# --------------------------------------------------------------------------- #
def golden_gqa_dense(q, k, v, *, is_causal, sm_scale=None, softcap=0.0):
    """PyTorch reference: materialise one batch's scores, compute in float32.

    Independent of the kernel by construction: the whole key axis of a row is
    used at once (no online chunking, no lane mapping, no head-slice split), so
    the numbers are those of the un-split softmax.  Mirrors
    ``gqa_dense_ref`` of the frozen harness workload (fp32 scores, masked fill at
    ``-inf``, softmax over the key axis, output in the input dtype).
    """
    batch, seq_len_q, heads, dim = q.shape
    seq_len_kv, heads_kv = k.shape[1], k.shape[2]
    groups = heads // heads_kv
    scale = dim**-0.5 if sm_scale is None else sm_scale
    softcap = 0.0 if softcap is None else float(softcap)
    offset = seq_len_kv - seq_len_q
    q_pos = torch.arange(seq_len_q, device=q.device)[:, None] + offset
    k_pos = torch.arange(seq_len_kv, device=q.device)[None, :]
    mask = torch.ones((seq_len_q, seq_len_kv), device=q.device, dtype=torch.bool)
    if is_causal:
        mask &= k_pos <= q_pos
    # Unwindowed: a non-causal call masks nothing (DESIGN 5.4 item 3).
    visible = is_causal

    out = torch.empty_like(q)
    for bi in range(batch):
        q_b = q[bi].transpose(0, 1).float().reshape(heads_kv, groups, seq_len_q, dim)
        k_b = k[bi].transpose(0, 1).float().unsqueeze(1)
        v_b = v[bi].transpose(0, 1).float().unsqueeze(1)
        scores = torch.matmul(q_b, k_b.transpose(-2, -1)) * scale
        if softcap > 0:
            scores = softcap * torch.tanh(scores / softcap)
        if visible:
            scores = scores.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[bi] = (
            torch.matmul(probs, v_b).reshape(heads, seq_len_q, dim).transpose(0, 1).to(q.dtype)
        )
    return out.contiguous()


# --------------------------------------------------------------------------- #
# Host cost model (DESIGN 5.2): pure integer/float arithmetic on shape metadata
# --------------------------------------------------------------------------- #
# Measured per-core MAC rates (GMAC/s/core) from history_version/design_probe_2.py
# (BN=128, D=128), reported in DESIGN 1.6.3.  Form switch is part of the model.
_QK_TILE = {64: 3.543, 32: 3.372, 16: 3.098, 8: 2.673, 6: 2.450, 4: 2.089}
_QK_ROW = {4: 1.560, 2: 1.539, 1: 1.151}
_PV_TILE = {64: 6.063, 32: 5.986, 16: 5.499, 8: 4.697, 6: 4.396, 4: 4.054, 2: 3.293}
_PV_ROW = {2: 1.954, 1: 2.033}
SOFTMAX_OPS = 6
_ROWS_TARGETS = (64, 32, 16, 8, 4)
# Stage 4 branch OP-tiling: cube-aware rate table.  The QK contraction of the
# cube program (L1 -> L0A/L0B -> T.gemm -> L0C) measured 20.7 / 35.6 / 91.2 /
# 156.8 GMAC/s/core at ROWS 1 / 2 / 4 / 8 (probe `cubeQK`, two reproducible
# runs), i.e. 26-59x the SIMD 2-D region; the PV contraction stays on the vector
# unit and `dual_copy`'s 2:1 M-split leaves ROWS/2 rows per AIV, so its rate is
# the measured `_PV_TILE[ROWS/2]` and it runs on 2 x CUBE_CORES AIVs.
_QK_CUBE = {1: 20.7, 2: 35.6, 4: 91.2, 8: 156.8}
CUBE_CORES = 28


def _nearest(table, rows):
    key = min(table, key=lambda k: abs(k - rows))
    return table[key]


def _bn_for(D, bm, rows, Skv, Sq, hg):
    """Key-chunk width of a tile (Stage 3 value, widened on the cube path)."""
    bn = 128 if D <= 128 else 64
    if _cube_eligible(bm, rows, Skv, bn, Sq, hg):
        wide = 256 if D <= 128 else 128
        if _cube_eligible(bm, rows, Skv, wide, Sq, hg):
            bn = wide
    return bn


def _ub_bytes(rows, bn, dim, elem):
    """Allocated UB bytes of one task's buffers (DESIGN 4.5)."""
    return (
        rows * dim * elem  # q_ub
        + bn * dim * elem  # k_ub
        + bn * dim * elem  # v_ub
        + rows * bn * 4  # s2d
        + rows * dim * 4  # acc_o
        + rows * dim * elem  # out_ub
        + rows * 5 * 4  # m/ms/l/resc/inv
    )


def _estimate(B, Sq, Skv, H, Hkv, D, elem, hg, rows_target, is_causal):
    """Roofline estimate of one (HG, ROWS_TARGET) candidate (DESIGN 5.2)."""
    groups = H // Hkv
    bm = max(1, min(rows_target // hg, Sq))  # clamped by the compile-time S_q
    rows = hg * bm
    bn = _bn_for(D, bm, rows, Skv, Sq, hg)
    offset = Skv - Sq
    nqb = (Sq + bm - 1) // bm
    tiles_per_kv = groups // hg
    tasks = B * Hkv * tiles_per_kv * nqb
    cores = min(VECTOR_CORES, tasks)
    keys = 0
    for _t in range(tiles_per_kv):
        for qt in range(nqb):
            last = min(qt * bm + bm - 1, Sq - 1)
            seen = min(Skv, last + offset + 1) if is_causal else Skv
            keys += ((max(seen, 0) + bn - 1) // bn) * bn
    keys *= B * Hkv
    kv_bytes = keys * D * 2 * elem
    qo_bytes = 2 * B * Sq * H * D * elem
    vis_rows = sum(min(Skv, i + offset + 1) if is_causal else Skv for i in range(Sq))
    scores = B * H * max(vis_rows, 0)
    mac = scores * D
    # Only the wide (bm > 1) family is ranked with cube rates.  The one-row-per-head
    # family keeps the Stage 3 SIMD-rate ranking: its cube tile is already fixed by
    # `_cube_eligible` in the factory, and the cube model's 1-row-per-AIV PV
    # extrapolation over-rates it (gemma: Stage 3 pick HG=2/ROWS=2 measured 2173.5 us
    # against 2327.8 us for the cube-model pick HG=4/ROWS=4, Round 2 arm `wide`).
    cube = _cube_eligible(bm, rows, Skv, bn, Sq, hg) and bm > 1 and cores >= CUBE_CORES
    if cube:
        cores = min(CUBE_CORES, tasks)
        qk_rate = _nearest(_QK_CUBE, rows)
        pv_rate = _nearest(_PV_TILE, max(rows // 2, 1))
        pv_cores = 2 * cores
    else:
        qk_rate = _nearest(_QK_TILE if rows >= 4 else _QK_ROW, rows)
        pv_rate = _nearest(_PV_TILE if rows >= 2 else _PV_ROW, rows)
        pv_cores = cores
    t_traffic = (kv_bytes + qo_bytes) / (PER_CORE_BW * cores)
    t_issue = (
        mac / (cores * qk_rate * 1e9)
        + mac / (pv_cores * pv_rate * 1e9)
        + scores * SOFTMAX_OPS / (pv_cores * pv_rate * 1e9)
    )
    return {
        "HG": hg,
        "ROWS_TARGET": rows_target,
        "BM": bm,
        "ROWS": rows,
        "BN": bn,
        "TASKS": tasks,
        "LB": max(t_traffic, t_issue),
        "TRAFFIC": (kv_bytes + qo_bytes) / 1e6,
        "UB": _ub_bytes(rows, bn, D, elem),
        "CUBE": cube,
    }


def _choose_tiles(B, Sq, Skv, H, Hkv, D, elem, is_causal):
    """Pick (HG, ROWS_TARGET) minimising the roofline lower bound, UB permitting.

    ``HG`` ranges over the divisors of ``G = H/H_kv`` that do not exceed
    ``ROWS_TARGET``, so ``G % HG == 0`` and ``ROWS = HG * BM <= ROWS_TARGET``
    hold by construction (DESIGN 5.4 item 4).  Ties break towards less traffic.
    """
    groups = H // Hkv
    cands = [hg for hg in {1, 2, 4, 8, 16, 32, 64, groups} if groups % hg == 0 and hg <= 64]
    best_simd = None
    best_cube = None
    for hg in sorted(cands):
        for rt in _ROWS_TARGETS:
            est = _estimate(B, Sq, Skv, H, Hkv, D, elem, hg, rt, is_causal)
            if est["UB"] > UB_BYTES:
                continue
            if est["CUBE"]:
                # The cube program needs a full grid: below CUBE_CORES blocks the
                # measured cost was 2.2x the model (qwen3-30b, 16 blocks: 653 us
                # against 292 us predicted), so such a tile is not a cube win.
                if est["TASKS"] < CUBE_CORES:
                    continue
                if best_cube is None or ((est["LB"], est["TRAFFIC"])
                                         < (best_cube["LB"], best_cube["TRAFFIC"])):
                    best_cube = est
            elif best_simd is None or ((est["LB"], est["TRAFFIC"])
                                       < (best_simd["LB"], best_simd["TRAFFIC"])):
                best_simd = est
    # Stage 4 branch OP-tiling: the Stage 3 enumeration only reached the
    # one-query-row-per-head (bm == 1) tile through ROWS_TARGET >= 16, i.e. only
    # for decode calls; _ROWS_TARGETS now also carries 8 and 4 so a prefill call
    # can be re-tiled onto the cube shape (bm == 1 with HG = G, or hg == 1 with
    # ROWS = BM).  The model carries no per-chunk fixed cost for the cube program
    # (two GEMM launches, two dual copies, the per-row reducers), so a cube tile
    # is only trusted when it predicts at least a 1.25x win.
    if best_cube is not None and (best_simd is None or best_cube["LB"] <= 0.8 * best_simd["LB"]):
        return best_cube
    return best_simd if best_simd is not None else best_cube


# --------------------------------------------------------------------------- #
# Cube (T.gemm) path -- Stage 4 candidate OP-cube
# --------------------------------------------------------------------------- #
# Why: the pure-SIMD 2-D region MAC measured on this toolchain runs at
# 1.5-3.5 GMAC/s/core (probe_forms.py / CONST-950-simd-mac-rate-by-rows), while
# a plain elementwise fp16 FMA tops out at 6.0 GFMA/s/core -- the vector unit is
# the wall, not the data layout.  The same tile geometry through L1 -> L0A/L0B ->
# T.gemm -> L0C measures 91 GMAC/s/core at ROWS=4 and 157 at ROWS=8 (probe
# `cubeQK`, 2 reproducible runs), i.e. 40-70x the SIMD contraction.
#
# Structure (one task = one query row x `ROWS` query heads sharing one KV head):
#   per key chunk:  K[bn,D] -> L1 -> L0B, V[bn,D] -> L1 as (D,bn) (transposing
#   GM->L1 copy) -> L0B, Q[ROWS,D] -> L1 -> L0A (first chunk only),
#   T.gemm(Q,K^T) -> L0C[ROWS,bn] fp32, L0C -> UB (M-split dual copy: one row
#   half per AIV), vector softmax on the half (per-row reducers), P -> L1 (M-split
#   dual copy, ND->NZ), T.gemm(P,V) -> L0C[ROWS,D], L0C -> UB, accumulate
#   acc = acc*resc + pv.  Epilogue: reciprocal + cast + M-split store.
#
# Applicability (`bm == 1`): with one query row per head tile every row of the
# tile shares the query position q0, so the score mask is row-uniform and the
# M-split halves need no cross-AIV row reduction.  `Skv % bn == 0` keeps every
# key chunk full (the transposing GM->L1 V copy has no runtime-narrow form).
# Everything else falls back to the SIMD program above, unchanged.
def _cube_eligible(bm, rows, Skv, bn, Sq=None, hg=None):
    """Cube-QK path applies when the tile maps onto the per-AIV row split.

    ``bm == 1`` puts one query row per head in the tile, so the whole tile is a
    contiguous (heads, D) GM slice and every row shares the query position q0 --
    the mask is row-uniform and both AIV halves are interchangeable.  ``rows % 2
    == 0`` is the M-split of the L0C -> UB dual copy and ``Skv % bn == 0`` keeps
    every key chunk full.  Tiles wider than one query row per head need the AIV
    id to place the epilogue store, which the auto-scheduled mixed kernel does
    not expose; they stay on the SIMD program.

    Stage 4 branch OP-tiling adds the ``rows >= 4`` floor: at ``rows == 2`` the
    M-split leaves one row per AIV, so the PV contraction falls back to the
    per-row form (2.03 GMAC/s/core) and the measured end-to-end result is a
    regression (qwen3-30b 653 us vs 627 us on SIMD, round 1 of the probe task).

    Stage 4 branch OP-wide adds the second admissible tile shape: ``hg == 1``
    with ``rows == bm`` (and ``Sq % bm == 0``), i.e. a block of consecutive query
    rows of one head.  It used to be excluded because the causal mask needs each
    row's query position and the M-split does not say which half an AIV owns;
    ``T.MixedKernel(blocks, sids=2) as (bx, sid)`` binds that id
    (``asc_get_sub_block_id()``) and ``probe_subblock.py`` measured the split:
    AIV ``k`` owns tile rows ``[k*H2, (k+1)*H2)``, so ``row = sid*H2 + rr`` is
    exact.  Wider tiles also raise the PV rate: the contraction runs on
    ``rows/2`` rows per AIV (2.03 / 3.29 / 4.05 / 4.70 / 5.50 GMAC/s/core at
    1 / 2 / 4 / 8 / 16 rows per AIV).
    """
    if rows % 2 or Skv % bn or rows < 2:
        return False
    if bm == 1:
        return True
    return hg == 1 and rows == bm and Sq is not None and Sq % bm == 0


_r5_cand = ['threads=512@H2>=8 (3 sites)', 'ub-reduce@H2>=8', 'sum2stage@H2>=8']
def _build_cube_program(
    B, H, Hkv, D, Sq, Skv, is_causal, softcap, score_scale, use_softcap, scale,
    dtype, rows, bn, nch, nqb, per_kv, tasks, blocks, steps, offset, hg, groups, bm,
):
    """Compile the cube-QK + SIMD-PV program for one call shape.

    The QK contraction moves to the Cube unit (L1 -> L0A/L0B -> T.gemm -> L0C,
    measured 91 GMAC/s/core at ROWS=4 vs 2.1 for the SIMD 2-D region); the
    online-softmax vector stage and the PV contraction stay in SIMD because the
    platform has no working UB -> L1 path for a tile narrower than 16 rows
    (probe_copy_paths.py: plain T.copy is mis-lowered, dual_copy rejects
    ROWS % 16 != 0), which covers the decode tile width 4-8.

    L0C -> UB is an M-split dual copy, i.e. each AIV owns half of the tile rows,
    so the row statistics (max/sum) never cross AIVs.
    """
    H2 = rows // 2  # rows per AIV
    # r5 G2a (lane-group widening): the SIMT-VF pipe is 97 % busy on the
    # pathological shapes while its throughput sits well below peak, because a
    # region of 512 threads interleaves more independent lane groups per
    # issue slot (same mechanism measured on this toolchain in
    # examples/mla_varlen_opt_r5: threads 128/256/512/1024 -> 1.00/1.42/1.72/1.87x).
    # Narrow tiles (H2 < 8) keep the verified 128-thread domain.
    threads = 512 if H2 >= 8 else THREADS
    rows_v_last = None  # filled at runtime per task (partial q-tile)

    @T.prim_func
    def cube_main(
        Q: T.Tensor((B, Sq, H, D), dtype),
        K: T.Tensor((B, Skv, Hkv, D), dtype),
        V: T.Tensor((B, Skv, Hkv, D), dtype),
        O: T.Tensor((B, Sq, H, D), dtype),
    ):
        # `T.MixedKernel(..., sids=2)` is the documented frame that binds the AIV
        # subblock id (`asc_get_sub_block_id()` -> `sid`); the body stays flat and
        # the compiler still splits it into AIC / AIV regions.  `sid` is needed to
        # turn the per-AIV row index into a tile row: dual_copy's M-split gives
        # AIV `sid` the rows `[sid*H2, (sid+1)*H2)` (probe_subblock.py measured it).
        with T.MixedKernel(blocks, sids=2) as (bx, sid):
            # ---- L1 / L0: Q x K^T on the Cube unit --------------------------
            q1 = T.alloc_l1((rows, D), dtype)
            k1 = T.alloc_l1((bn, D), dtype)
            qa = T.alloc_l0a((rows, D), dtype)
            ka = T.alloc_l0b((bn, D), dtype)
            s_c = T.alloc_l0c((rows, bn), "float32")
            # ---- UB: per-AIV half tiles ------------------------------------
            s_ub = T.alloc_shared((H2, bn), "float32")
            v_ub = T.alloc_shared((bn, D), dtype)
            acc = T.alloc_shared((H2, D), "float32")
            o_ub = T.alloc_shared((H2, D), dtype)
            m_ub = T.alloc_shared((H2,), "float32")
            ms_ub = T.alloc_shared((H2,), "float32")
            l_ub = T.alloc_shared((H2,), "float32")
            resc_ub = T.alloc_shared((H2,), "float32")
            inv_ub = T.alloc_shared((H2,), "float32")
            psum = T.alloc_shared((H2, 16), "float32")  # r5 G3c4 partial sums
            NTP = 16
            rowred_ub = T.alloc_shared((H2,), "float32")  # r5 G3c2 reduce sink

            for step in T.serial(steps):
                task = step * blocks + bx
                if task < tasks:
                    b = task // (Hkv * per_kv)
                    rem = task % (Hkv * per_kv)
                    r = rem // per_kv
                    rem2 = rem % per_kv
                    t = rem2 // nqb
                    qt = rem2 % nqb
                    q0 = qt * bm
                    rows_v = T.min(bm, Sq - q0)
                    h0 = r * groups + t * hg

                    with T.SimtVF(threads=threads):
                        for rr in T.Parallel(H2):
                            m_ub[rr] = -T.infinity("float32")
                            l_ub[rr] = T.float32(0)
                            resc_ub[rr] = T.float32(1)
                        for rr, d in T.Parallel(H2, D):
                            acc[rr, d] = T.float32(0)

                    if is_causal:
                        limit = T.min(nch, T.ceildiv(q0 + bm + offset, bn))
                    else:
                        limit = nch

                    for c in T.serial(nch):
                        if c < limit:
                            t0 = c * bn
                            # Q: `hg` heads x `bm` query rows at q0, one head per
                            # copy (each head's rows are contiguous in BSHD).
                            # Inside the chunk loop under `c == 0` for the
                            # loop-carried WAR reason recorded in the SIMD program.
                            if c == 0:
                                if hg == 1:
                                    T.copy(Q[b, q0 : q0 + rows_v, h0, :], q1[:rows_v, :])
                                else:
                                    for hh in T.serial(hg):
                                        T.copy(
                                            Q[b, q0 : q0 + rows_v, h0 + hh, :],
                                            q1[hh * bm : hh * bm + rows_v, :],
                                        )
                                T.copy(q1, qa)
                            T.copy(K[b, t0 : t0 + bn, r, :], k1)
                            T.copy(k1, ka)
                            T.gemm(qa, ka, s_c, transpose_B=True, clear_accum=True)
                            T.dual_copy(s_c, s_ub)  # L0C -> UB, M-split
                            T.copy(V[b, t0 : t0 + bn, r, :], v_ub)

                            # Whole-chunk visibility for every row of the tile
                            # (the tile's first row is the earliest position).
                            if is_causal:
                                full_visible = t0 + bn <= q0 + offset + 1
                            else:
                                full_visible = True

                            with T.SimtVF(threads=threads):
                                if use_softcap:
                                    if full_visible:
                                        for rr, j in T.Parallel(H2, bn):
                                            s_ub[rr, j] = T.float32(softcap) * T.tanh(
                                                s_ub[rr, j] * T.float32(score_scale / softcap)
                                            )
                                    else:
                                        for rr, j in T.Parallel(H2, bn):
                                            rg = sid * H2 + rr
                                            capped = T.float32(softcap) * T.tanh(
                                                s_ub[rr, j] * T.float32(score_scale / softcap)
                                            )
                                            s_ub[rr, j] = T.if_then_else(
                                                ((rg % bm) < rows_v)
                                                and (j <= q0 + (rg % bm) + offset - t0),
                                                capped,
                                                -T.infinity("float32"),
                                            )
                                else:
                                    if not full_visible:
                                        for rr, j in T.Parallel(H2, bn):
                                            rg = sid * H2 + rr
                                            s_ub[rr, j] = T.if_then_else(
                                                ((rg % bm) < rows_v)
                                                and (j <= q0 + (rg % bm) + offset - t0),
                                                s_ub[rr, j],
                                                -T.infinity("float32"),
                                            )

                                # r5 G3c2: direct UB row reduce
                                # (PL-950-simdvf-direct-ub-reduce / CONST-950-row-reducer-
                                # epoch-cost: the per-row collector epochs are the single
                                # largest fixed item in a chunk step; the library reduce with a
                                # rank-1 (H2,) destination does all rows in one call).
                                if H2 >= 8:
                                    T.reduce_max(s_ub, rowred_ub, dim=-1, clear=True)
                                    for rr in T.Parallel(H2):
                                        mprev = m_ub[rr]
                                        mnew = T.max(
                                            T.max(rowred_ub[rr], mprev), T.float32(NEG_BIG)
                                        )
                                        resc_ub[rr] = T.exp2(mprev * scale - mnew * scale)
                                        m_ub[rr] = mnew
                                        ms_ub[rr] = mnew * scale
                                else:
                                    # (per-row reducers: the batched form is silently
                                    # wrong at 2 rows, and H2 is 2 for the G=4 calls)
                                    for rr in T.serial(H2):
                                        mx = T.alloc_reducer((1,), "float32", op="max")
                                        mrow = T.alloc_fragment((1,), "float32")
                                        T.reducer_init(mx)
                                        for j in T.Parallel(bn):
                                            T.reducer_update(mx[0], s_ub[rr, j])
                                        T.finalize_reducer(mx, mrow)
                                        for _ in T.Parallel(1):
                                            mprev = m_ub[rr]
                                            mnew = T.max(T.max(mrow[0], mprev), T.float32(NEG_BIG))
                                            resc_ub[rr] = T.exp2(mprev * scale - mnew * scale)
                                            m_ub[rr] = mnew
                                            ms_ub[rr] = mnew * scale

                                for rr, j in T.Parallel(H2, bn):
                                    s_ub[rr, j] = T.exp2(s_ub[rr, j] * scale - ms_ub[rr])

                                # r5 G3c4: two-stage per-row denominator, no
                                # collective epochs. `T.reduce_sum(s_ub, dst, dim=-1)`
                                # mis-maps odd rows on this toolchain (r5 diag: rows 1,3,5,...
                                # divide by a stale sum), so the row sum is staged through a
                                # (H2, NTP) partial buffer: NTP lanes per row each add a
                                # contiguous run, then NTP serial adds per row.
                                if H2 >= 8:
                                    for rr, tp in T.Parallel(H2, NTP):
                                        psum[rr, tp] = T.float32(0)
                                    for jo in T.serial(bn // NTP):
                                        for rr, tp in T.Parallel(H2, NTP):
                                            psum[rr, tp] = psum[rr, tp] + s_ub[
                                                rr, tp * (bn // NTP) + jo
                                            ]
                                    for rr in T.Parallel(H2):
                                        l_ub[rr] = l_ub[rr] * resc_ub[rr]
                                    for t in T.serial(NTP):
                                        for rr in T.Parallel(H2):
                                            l_ub[rr] = l_ub[rr] + psum[rr, t]
                                else:
                                    for rr in T.serial(H2):
                                        sm = T.alloc_reducer((1,), "float32", op="sum")
                                        srow = T.alloc_fragment((1,), "float32")
                                        T.reducer_init(sm)
                                        for j in T.Parallel(bn):
                                            T.reducer_update(sm[0], s_ub[rr, j])
                                        T.finalize_reducer(sm, srow)
                                        for _ in T.Parallel(1):
                                            l_ub[rr] = l_ub[rr] * resc_ub[rr] + srow[0]

                                # 4 independent partial accumulators (bn % 4 == 0): a
                                # single chain per thread would be latency bound.
                                accf0 = T.alloc_fragment((H2, D), "float32")
                                accf1 = T.alloc_fragment((H2, D), "float32")
                                accf2 = T.alloc_fragment((H2, D), "float32")
                                accf3 = T.alloc_fragment((H2, D), "float32")
                                for rr, d in T.Parallel(H2, D):
                                    accf0[rr, d] = T.float32(0)
                                    accf1[rr, d] = T.float32(0)
                                    accf2[rr, d] = T.float32(0)
                                    accf3[rr, d] = T.float32(0)
                                for jb in T.serial(bn // 4):
                                    for rr, d in T.Parallel(H2, D):
                                        accf0[rr, d] = accf0[rr, d] + s_ub[rr, jb * 4] * T.cast(
                                            v_ub[jb * 4, d], "float32"
                                        )
                                    for rr, d in T.Parallel(H2, D):
                                        accf1[rr, d] = accf1[rr, d] + s_ub[rr, jb * 4 + 1] * T.cast(
                                            v_ub[jb * 4 + 1, d], "float32"
                                        )
                                    for rr, d in T.Parallel(H2, D):
                                        accf2[rr, d] = accf2[rr, d] + s_ub[rr, jb * 4 + 2] * T.cast(
                                            v_ub[jb * 4 + 2, d], "float32"
                                        )
                                    for rr, d in T.Parallel(H2, D):
                                        accf3[rr, d] = accf3[rr, d] + s_ub[rr, jb * 4 + 3] * T.cast(
                                            v_ub[jb * 4 + 3, d], "float32"
                                        )
                                for rr, d in T.Parallel(H2, D):
                                    acc[rr, d] = (
                                        acc[rr, d] * resc_ub[rr]
                                        + accf0[rr, d]
                                        + accf1[rr, d]
                                        + accf2[rr, d]
                                        + accf3[rr, d]
                                    )

                    with T.SimtVF(threads=threads):
                        for rr in T.Parallel(H2):
                            inv_ub[rr] = T.if_then_else(
                                l_ub[rr] > T.float32(0),
                                T.float32(1) / l_ub[rr],
                                T.float32(0),
                            )
                        for rr, d in T.Parallel(H2, D):
                            o_ub[rr, d] = T.cast(acc[rr, d] * inv_ub[rr], dtype)
                    if bm == 1:
                        # The tile is `rows` consecutive heads at one query row, a
                        # contiguous (rows, D) GM slice; the M-split dual copy maps
                        # each AIV half onto its own head rows.
                        T.dual_copy(o_ub, O[b, q0, h0 : h0 + rows, :])
                    else:
                        # hg == 1, rows == bm: `rows` consecutive query rows of one
                        # head (strided GM region).  Each AIV stores its own half at
                        # the tile rows it owns, so no dual copy is involved.
                        T.copy(o_ub, O[b, q0 + sid * H2 : q0 + sid * H2 + H2, h0, :])

    return tilelang.compile(cube_main, target="ascend", out_idx=[3])





# --------------------------------------------------------------------------- #
# Kernel
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=64)
def _gqa_dense_ws_kernel(
    B,
    H,
    Hkv,
    D,
    Sq,
    Skv,
    is_causal,
    sm_scale,
    softcap,
    dtype,
    hg=None,
    rows_target=None,
):
    """Program factory for one call shape; returns a callable over (q, k, v).

    Signature: the GPU source's ``(B, H, Hkv, D, is_causal, sm_scale, softcap,
    dtype, ...)`` with ``Sq``/``Skv`` inserted after ``D`` because this platform
    has no verified dynamic-extent path (DESIGN 0.2, 4.6).  ``hg``/
    ``rows_target`` override the host cost model (Stage 4 knobs, DESIGN 5.2).
    """
    if isinstance(dtype, torch.dtype):
        dtype = _TORCH_TO_TL[dtype]
    softcap = 0.0 if softcap is None else float(softcap)
    elem = 2
    est = _choose_tiles(B, Sq, Skv, H, Hkv, D, elem, is_causal)
    if est is None:
        raise ValueError(f"no UB-feasible tile for {(B, Sq, Skv, H, Hkv, D, dtype)}")
    groups = H // Hkv
    hg = est["HG"] if hg is None else int(hg)
    rows_target = est["ROWS_TARGET"] if rows_target is None else int(rows_target)
    if groups % hg or hg > rows_target:
        raise ValueError(f"HG={hg} must divide G={groups} and be <= ROWS_TARGET={rows_target}")

    bm = max(1, min(rows_target // hg, Sq))
    rows = hg * bm
    # Stage 4 branch OP-bn: a wider key chunk on the cube path halves the
    # per-chunk fixed cost (two GEMM launches, two dual copies, the row
    # reducers) and doubles the vector lane count per softmax pass.  `_bn_for`
    # keeps the Stage 3 width for every SIMD tile.
    bn = _bn_for(D, bm, rows, Skv, Sq, hg)
    nch = (Skv + bn - 1) // bn
    nqb = (Sq + bm - 1) // bm
    tiles_per_kv = groups // hg
    per_kv = tiles_per_kv * nqb
    tasks = B * Hkv * per_kv
    blocks = min(VECTOR_CORES, tasks)
    steps = (tasks + blocks - 1) // blocks
    offset = Skv - Sq
    # Form switch on the tile row count (DESIGN 1.6.3: measured fastest per ROWS).
    qk_tile_form = rows >= 4
    pv_tile_form = rows >= 2
    if _ub_bytes(rows, bn, D, elem) > UB_BYTES:
        raise ValueError(f"UB budget exceeded by tile ROWS={rows} BN={bn} D={D}")

    score_scale = D**-0.5 if sm_scale is None else float(sm_scale)
    use_softcap = softcap > 0.0
    # exp2 path: LOG2E folded into the scale, and with a softcap the cap is
    # applied to the unscaled logit (so the exponent scale is LOG2E only).
    scale = LOG2E if use_softcap else score_scale * LOG2E

    # Stage 4 candidate OP-cube: when the tile is one query row per head the
    # score mask is row-uniform, so the cube+vector pipeline (see
    # _build_cube_program) applies.  Its grid is bounded by the Cube core count.
    if _cube_eligible(bm, rows, Skv, bn, Sq, hg):
        cube_blocks = min(CUBE_CORES, tasks)
        return _build_cube_program(
            B=B,
            H=H,
            Hkv=Hkv,
            D=D,
            Sq=Sq,
            Skv=Skv,
            is_causal=is_causal,
            softcap=softcap,
            score_scale=score_scale,
            use_softcap=use_softcap,
            scale=scale,
            dtype=dtype,
            rows=rows,
            bn=bn,
            nch=nch,
            nqb=nqb,
            per_kv=per_kv,
            tasks=tasks,
            blocks=cube_blocks,
            steps=(tasks + cube_blocks - 1) // cube_blocks,
            offset=offset,
            hg=hg,
            groups=groups,
            bm=bm,
        )

    @T.prim_func
    def main(
        Q: T.Tensor((B, Sq, H, D), dtype),
        K: T.Tensor((B, Skv, Hkv, D), dtype),
        V: T.Tensor((B, Skv, Hkv, D), dtype),
        O: T.Tensor((B, Sq, H, D), dtype),
    ):
        with T.Kernel(blocks) as bx:
            # UB buffers (DESIGN 4.3).  Every row width (D, BN) is a multiple of
            # 32 elements, so no row base breaks the alignment rule
            # (TRAP-950-ub-row-stride-align).
            q_ub = T.alloc_shared((rows, D), dtype)
            k_ub = T.alloc_shared((bn, D), dtype)
            v_ub = T.alloc_shared((bn, D), dtype)
            s2d = T.alloc_shared((rows, bn), "float32")
            acc_o = T.alloc_shared((rows, D), "float32")
            out_ub = T.alloc_shared((rows, D), dtype)
            m_ub = T.alloc_shared((rows,), "float32")
            ms_ub = T.alloc_shared((rows,), "float32")
            l_ub = T.alloc_shared((rows,), "float32")
            resc_ub = T.alloc_shared((rows,), "float32")
            inv_ub = T.alloc_shared((rows,), "float32")

            for step in T.serial(steps):
                task = step * blocks + bx
                if task < tasks:
                    # ---- task decode: (batch, KV head, head slice, q-tile) ----
                    # Pure TIR expressions, never T.alloc_local: a local buffer
                    # read inside a T.SimtVF block is rejected by this frontend
                    # (CONST-950-simt-scalar-guard-forms border note 1, DESIGN
                    # 9.1 risk 7), and q0/rows are consumed by the VF mask.
                    b = task // (Hkv * per_kv)
                    rem = task % (Hkv * per_kv)
                    r = rem // per_kv
                    rem2 = rem % per_kv
                    t = rem2 // nqb
                    qt = rem2 % nqb
                    q0 = qt * bm
                    rows_v = T.min(bm, Sq - q0)
                    h0 = r * groups + t * hg

                    # ---- online-softmax state ----
                    with T.SimtVF(threads=THREADS):
                        for rr in T.Parallel(rows):
                            m_ub[rr] = -T.infinity("float32")
                            l_ub[rr] = T.float32(0)
                            resc_ub[rr] = T.float32(1)
                        for rr, d in T.Parallel(rows, D):
                            acc_o[rr, d] = T.float32(0)

                    # Causal scan stops at this tile's last row; non-causal scans
                    # the request (both are compile-time branches).
                    if is_causal:
                        limit = T.min(nch, T.ceildiv(q0 + bm + offset, bn))
                    else:
                        limit = nch

                    for c in T.serial(nch):
                        if c < limit:
                            t0 = c * bn
                            valid = T.min(bn, Skv - t0)
                            # ---- Q tile (first chunk only) ----
                            # The Q copy sits *inside* the chunk loop guarded by
                            # `c == 0`, not before the loop as DESIGN 3.3 draws it:
                            # the task loop reuses `q_ub`, and this toolchain's
                            # InsertSync hoists the notify of the loop-carried
                            # "VF reads q_ub -> MTE2 writes q_ub" pair out of the
                            # task loop, so a core running two tasks overwrote Q
                            # while the first task was still computing it
                            # (measured: identical calls differed by 3.6 and every
                            # first-task tile was wrong).  Inside the chunk loop the
                            # same pair is paired per iteration like K/V, and the
                            # results become bit-identical across reruns.  Cost: one
                            # gated copy per task, no extra traffic.
                            if c == 0:
                                if hg == 1:
                                    T.copy(Q[b, q0 : q0 + rows_v, h0, :], q_ub[:rows_v, :])
                                else:
                                    for hh in T.serial(hg):
                                        T.copy(
                                            Q[b, q0 : q0 + rows_v, h0 + hh, :],
                                            q_ub[hh * bm : hh * bm + rows_v, :],
                                        )
                                # Invalid rows of a partial q-tile are never
                                # written back, but they must not carry junk into
                                # the QK product either: zero them (the row
                                # predicate below masks them to -inf anyway).
                                if rows_v < bm:
                                    with T.SimtVF(threads=THREADS):
                                        for rr, d in T.Parallel(rows, D):
                                            if (rr % bm) >= rows_v:
                                                q_ub[rr, d] = T.cast(0, dtype)
                            T.copy(K[b, t0 : t0 + valid, r, :], k_ub[:valid, :])
                            T.copy(V[b, t0 : t0 + valid, r, :], v_ub[:valid, :])
                            # Tail chunk: rows past `valid` are never loaded, so
                            # clear both K and V -- a masked key must contribute
                            # exactly p = 0, not 0 * junk (DESIGN 5.4 item 2).
                            if valid < bn:
                                with T.SimtVF(threads=THREADS):
                                    for j, d in T.Parallel(bn, D):
                                        if j >= valid:
                                            k_ub[j, d] = T.cast(0, dtype)
                                            v_ub[j, d] = T.cast(0, dtype)

                            # Whole-chunk visibility: two sufficient conditions,
                            # one per compile-time branch (DESIGN 5.4 item 3).
                            if is_causal:
                                full_visible = t0 + bn <= q0 + offset + 1
                            else:
                                full_visible = valid == bn

                            # One VF region per key chunk: steps (1)-(7) stay inside
                            # a single T.SimtVF so the cross-lane dependencies of
                            # DESIGN 7.2 (score tile write -> PV read, row scalar
                            # write -> 2-D row read) are ordered by the region's
                            # program order.  Splitting them into one region per
                            # step is measurably wrong once a core runs several
                            # tasks (a 160x270/G=4 case with 2 steps per core loses
                            # all but the last row of a tile), so the chunk body is
                            # kept as one region -- the form probe P5 verified.
                            with T.SimtVF(threads=THREADS):
                                # (1) mask = the score's initial value.  This must
                                # precede the contraction: -inf + finite = -inf.
                                if full_visible:
                                    for rr, j in T.Parallel(rows, bn):
                                        s2d[rr, j] = T.float32(0)
                                else:
                                    for rr, j in T.Parallel(rows, bn):
                                        if is_causal:
                                            cond = (
                                                ((rr % bm) < rows_v)
                                                and (j < valid)
                                                and (j <= q0 + (rr % bm) + offset - t0)
                                            )
                                        else:
                                            cond = ((rr % bm) < rows_v) and (j < valid)
                                        s2d[rr, j] = T.if_then_else(
                                            cond,
                                            T.float32(0),
                                            -T.infinity("float32"),
                                        )

                                # (2) QK^T: lane = (row, key), contraction over d.
                                if qk_tile_form:
                                    for d in T.serial(D):
                                        for rr, j in T.Parallel(rows, bn):
                                            s2d[rr, j] = s2d[rr, j] + T.cast(
                                                q_ub[rr, d], "float32"
                                            ) * T.cast(k_ub[j, d], "float32")
                                else:
                                    # ROWS <= 2: the per-row form is faster and the
                                    # 1 x BN tile has no row reuse to amortise
                                    # (DESIGN 1.6.3).
                                    for rr in T.serial(rows):
                                        srow_v = T.alloc_fragment((bn,), "float32")
                                        for j in T.Parallel(bn):
                                            srow_v[j] = s2d[rr, j]
                                        for d in T.serial(D):
                                            for j in T.Parallel(bn):
                                                srow_v[j] = srow_v[j] + T.cast(
                                                    q_ub[rr, d], "float32"
                                                ) * T.cast(k_ub[j, d], "float32")
                                        for j in T.Parallel(bn):
                                            s2d[rr, j] = srow_v[j]

                                # (3) softcap, keeping -inf (a plain cap would map
                                # -inf to -c and unmask every masked key).
                                if use_softcap:
                                    if full_visible:
                                        for rr, j in T.Parallel(rows, bn):
                                            s2d[rr, j] = T.float32(softcap) * T.tanh(
                                                s2d[rr, j] * T.float32(score_scale / softcap)
                                            )
                                    else:
                                        for rr, j in T.Parallel(rows, bn):
                                            capped = T.float32(softcap) * T.tanh(
                                                s2d[rr, j] * T.float32(score_scale / softcap)
                                            )
                                            s2d[rr, j] = T.if_then_else(
                                                s2d[rr, j] == -T.infinity("float32"),
                                                -T.infinity("float32"),
                                                capped,
                                            )

                                # (4) per-row running max, rescale factor, m * scale.
                                # Per-row reducers: the batched form is silently
                                # wrong at ROWS 2 and 6 on this toolchain (DESIGN
                                # 1.6.2 #4), and the clamped BM puts decode calls
                                # exactly in that range.
                                for rr in T.serial(rows):
                                    mx = T.alloc_reducer((1,), "float32", op="max")
                                    mrow = T.alloc_fragment((1,), "float32")
                                    T.reducer_init(mx)
                                    for j in T.Parallel(bn):
                                        T.reducer_update(mx[0], s2d[rr, j])
                                    T.finalize_reducer(mx, mrow)
                                    for _ in T.Parallel(1):
                                        mprev = m_ub[rr]
                                        mnew = T.max(
                                            T.max(mrow[0], mprev), T.float32(NEG_BIG)
                                        )
                                        resc_ub[rr] = T.exp2(mprev * scale - mnew * scale)
                                        m_ub[rr] = mnew
                                        ms_ub[rr] = mnew * scale

                                # (5) probabilities in one 2-D pass (exp2, LOG2E folded).
                                for rr, j in T.Parallel(rows, bn):
                                    s2d[rr, j] = T.exp2(s2d[rr, j] * scale - ms_ub[rr])

                                # (6) per-row denominator, rescaled before the addition.
                                for rr in T.serial(rows):
                                    sm = T.alloc_reducer((1,), "float32", op="sum")
                                    srow = T.alloc_fragment((1,), "float32")
                                    T.reducer_init(sm)
                                    for j in T.Parallel(bn):
                                        T.reducer_update(sm[0], s2d[rr, j])
                                    T.finalize_reducer(sm, srow)
                                    for _ in T.Parallel(1):
                                        l_ub[rr] = l_ub[rr] * resc_ub[rr] + srow[0]

                                # (7) rescale the running output, then PV: lane = (row, D).
                                accf = T.alloc_fragment((rows, D), "float32")
                                for rr, d in T.Parallel(rows, D):
                                    accf[rr, d] = acc_o[rr, d] * resc_ub[rr]
                                if pv_tile_form:
                                    for j in T.serial(bn):
                                        for rr, d in T.Parallel(rows, D):
                                            accf[rr, d] = accf[rr, d] + s2d[rr, j] * T.cast(
                                                v_ub[j, d], "float32"
                                            )
                                else:
                                    # ROWS == 1: lane = D over one row (DESIGN 1.6.3).
                                    for rr in T.serial(rows):
                                        for j in T.serial(bn):
                                            for d in T.Parallel(D):
                                                accf[rr, d] = accf[
                                                    rr, d
                                                ] + s2d[rr, j] * T.cast(v_ub[j, d], "float32")
                                for rr, d in T.Parallel(rows, D):
                                    acc_o[rr, d] = accf[rr, d]

                    # ---- epilogue: reciprocal, cast, write back ----
                    with T.SimtVF(threads=THREADS):
                        for rr in T.Parallel(rows):
                            inv_ub[rr] = T.if_then_else(
                                l_ub[rr] > T.float32(0),
                                T.float32(1) / l_ub[rr],
                                T.float32(0),
                            )
                        for rr, d in T.Parallel(rows, D):
                            out_ub[rr, d] = T.cast(acc_o[rr, d] * inv_ub[rr], dtype)
                    if hg == 1:
                        T.copy(out_ub[:rows_v, :], O[b, q0 : q0 + rows_v, h0, :])
                    else:
                        for hh in T.serial(hg):
                            T.copy(
                                out_ub[hh * bm : hh * bm + rows_v, :],
                                O[b, q0 : q0 + rows_v, h0 + hh, :],
                            )

    return tilelang.compile(main, target="ascend", out_idx=[3])


# --------------------------------------------------------------------------- #
# Precision comparison
# --------------------------------------------------------------------------- #
def run_case(
    name,
    B,
    Sq,
    Skv,
    H,
    Hkv,
    D,
    dtype,
    is_causal,
    sm_scale=None,
    softcap=0.0,
    qk_scale=1.0,
    seed=0,
):
    """Build the inputs, run the kernel on the device, compare with the golden."""
    gen = torch.Generator().manual_seed(seed + len(name))
    q = torch.randn(B, Sq, H, D, generator=gen, dtype=torch.float32)
    k = torch.randn(B, Skv, Hkv, D, generator=gen, dtype=torch.float32)
    v = torch.randn(B, Skv, Hkv, D, generator=gen, dtype=torch.float32)
    if qk_scale != 1.0:
        # Large-logit case of the harness suite (decoder split combination).
        q = q * qk_scale
        k = k * qk_scale
    q, k, v = q.to(dtype), k.to(dtype), v.to(dtype)

    want = golden_gqa_dense(q, k, v, is_causal=is_causal, sm_scale=sm_scale, softcap=softcap)

    sm_scale_arg = None if sm_scale is None else float(sm_scale)
    prog = _gqa_dense_ws_kernel(
        B, H, Hkv, D, Sq, Skv, bool(is_causal), sm_scale_arg, float(softcap), _TORCH_TO_TL[dtype]
    )
    got = prog(q.to("npu"), k.to("npu"), v.to("npu")).cpu()
    if got.dtype != dtype:
        raise AssertionError(f"{name}: output dtype {got.dtype} != {dtype}")
    if tuple(got.shape) != tuple(want.shape):
        raise AssertionError(f"{name}: output shape {tuple(got.shape)} != {tuple(want.shape)}")

    tol = _O_ATOL[dtype]
    diff = (got.to(torch.float64) - want.to(torch.float64)).abs()
    max_abs = diff.max().item() if diff.numel() else 0.0
    bad = diff > (tol + tol * want.to(torch.float64).abs())
    n_bad = int(bad.sum().item())
    print(
        f"  OK {name}: B={B} S_q={Sq} S_kv={Skv} H={H} H_kv={Hkv} D={D} {dtype} "
        f"causal={is_causal} softcap={softcap} scale={sm_scale_arg} | "
        f"max_abs={max_abs:.3e} (atol=rtol={tol:.1e})",
        flush=True,
    )
    if n_bad:
        raise AssertionError(
            f"{name}: {n_bad}/{bad.numel()} elements exceed atol=rtol={tol:.1e} "
            f"(max_abs_diff={max_abs:.6e})"
        )
    return max_abs


# L0 gate (DESIGN 8.3): every compile-time branch (is_causal, use_softcap,
# sm_scale, dtype, G > ROWS_TARGET) gets a non-divisible / tail shape, so no
# branch is present-but-unreached.
_L0_CASES = {
    "l0-smoke-bf16": dict(B=1, Sq=160, Skv=270, H=8, Hkv=2, D=128, dtype=torch.bfloat16, is_causal=True),
    "l0-smoke-fp16": dict(B=1, Sq=160, Skv=270, H=8, Hkv=2, D=128, dtype=torch.float16, is_causal=True),
    "l0-decode-bf16": dict(B=2, Sq=1, Skv=512, H=8, Hkv=2, D=128, dtype=torch.bfloat16, is_causal=True),
    "l0-decode-fp16": dict(B=2, Sq=1, Skv=512, H=8, Hkv=2, D=128, dtype=torch.float16, is_causal=True),
    "l0-explicit-scale": dict(
        B=1, Sq=160, Skv=270, H=8, Hkv=2, D=128, dtype=torch.float16, is_causal=True, sm_scale=0.125
    ),
    "l0-noncausal-tail": dict(
        B=1, Sq=160, Skv=270, H=8, Hkv=2, D=128, dtype=torch.bfloat16, is_causal=False
    ),
    "l0-noncausal-short": dict(
        B=1, Sq=17, Skv=70, H=4, Hkv=2, D=64, dtype=torch.bfloat16, is_causal=False
    ),
    "l0-softcap-square": dict(
        B=2, Sq=64, Skv=64, H=4, Hkv=1, D=64, dtype=torch.bfloat16, is_causal=True, softcap=2.0
    ),
    "l0-softcap-tail": dict(
        B=2, Sq=1, Skv=2049, H=8, Hkv=2, D=128, dtype=torch.bfloat16, is_causal=True, softcap=50.0
    ),
    "l0-large-logits": dict(
        B=2, Sq=1, Skv=2048, H=8, Hkv=2, D=128, dtype=torch.bfloat16, is_causal=True, qk_scale=4.0
    ),
    "l0-group72": dict(B=2, Sq=1, Skv=2048, H=72, Hkv=1, D=64, dtype=torch.bfloat16, is_causal=True),
    "l0-group71-d256": dict(
        B=2, Sq=1, Skv=2048, H=142, Hkv=2, D=256, dtype=torch.float16, is_causal=True
    ),
    "l0-full-square": dict(B=1, Sq=896, Skv=896, H=8, Hkv=2, D=128, dtype=torch.float16, is_causal=True),
    "l0-chunked-prefill": dict(
        B=2, Sq=128, Skv=2048, H=32, Hkv=8, D=128, dtype=torch.bfloat16, is_causal=True
    ),
    "l0-short-rows": dict(B=4, Sq=3, Skv=100, H=4, Hkv=2, D=64, dtype=torch.float16, is_causal=True),
    "l0-single-token": dict(B=1, Sq=1, Skv=1, H=1, Hkv=1, D=64, dtype=torch.float16, is_causal=True),
}

# L1: the manifest workloads (DESIGN 8.3 hands these to the layered suite).
_L1_CASES = {
    "l1-w1-decode": dict(B=2, Sq=1, Skv=512, H=8, Hkv=2, D=128, dtype=torch.bfloat16, is_causal=True),
    "l1-w2-llama8b": dict(
        B=32, Sq=1, Skv=4096, H=32, Hkv=8, D=128, dtype=torch.bfloat16, is_causal=True
    ),
    "l1-w3-llama70b": dict(
        B=16, Sq=1, Skv=4096, H=64, Hkv=8, D=128, dtype=torch.float16, is_causal=True
    ),
    "l1-w4-qwen30b": dict(
        B=1, Sq=1, Skv=4096, H=32, Hkv=4, D=128, dtype=torch.bfloat16, is_causal=True
    ),
    "l1-w5-gemma2b": dict(B=16, Sq=1, Skv=8192, H=8, Hkv=1, D=256, dtype=torch.bfloat16, is_causal=True),
    "l1-w6-softcap": dict(
        B=32, Sq=1, Skv=4096, H=32, Hkv=8, D=128, dtype=torch.bfloat16, is_causal=True, softcap=50.0
    ),
    "l1-w7-prefill": dict(B=1, Sq=256, Skv=1792, H=8, Hkv=2, D=128, dtype=torch.bfloat16, is_causal=True),
    "l1-w8-chunked": dict(B=1, Sq=128, Skv=2048, H=32, Hkv=8, D=128, dtype=torch.float16, is_causal=True),
    "l1-w8-noncausal": dict(
        B=1, Sq=128, Skv=2048, H=32, Hkv=8, D=128, dtype=torch.bfloat16, is_causal=False
    ),
}

# L2: larger prefill tiles (advisory; a failure here does not block the stage).
_L2_CASES = {
    "l2-prefill-512": dict(B=1, Sq=512, Skv=512, H=8, Hkv=2, D=128, dtype=torch.bfloat16, is_causal=True),
    "l2-noncausal-d64": dict(
        B=2, Sq=256, Skv=1024, H=16, Hkv=4, D=64, dtype=torch.bfloat16, is_causal=False
    ),
}

# Boundary: single token, tile edges, group tail, D=256 with a non-causal tail.
_BOUNDARY_CASES = {
    "bnd-two-tokens": dict(B=1, Sq=2, Skv=2, H=2, Hkv=1, D=64, dtype=torch.bfloat16, is_causal=True),
    "bnd-kv-block-plus-one": dict(
        B=1, Sq=128, Skv=129, H=2, Hkv=1, D=128, dtype=torch.float16, is_causal=False
    ),
    "bnd-q-over-bm": dict(B=1, Sq=65, Skv=65, H=4, Hkv=4, D=64, dtype=torch.bfloat16, is_causal=True),
    "bnd-d256-noncausal": dict(
        B=3, Sq=5, Skv=200, H=2, Hkv=1, D=256, dtype=torch.float16, is_causal=False
    ),
    "bnd-decode-scale": dict(
        B=1, Sq=1, Skv=300, H=4, Hkv=2, D=128, dtype=torch.float16, is_causal=True, sm_scale=0.3
    ),
}


_CASE_FILTER = [None]


def _run_level(level, cases):
    only = _CASE_FILTER[0]
    results = {}
    for name, kwargs in cases.items():
        if only and only not in name:
            continue
        results[name] = run_case(name, **kwargs)
    if not results:
        raise AssertionError(f"{level}: no case matched filter {only!r}")
    worst = max(results.items(), key=lambda kv: kv[1])
    print(
        f"[{level}] {len(results)} cases passed | worst max_abs={worst[1]:.3e} ({worst[0]})",
        flush=True,
    )
    return results


def run_L0():
    return _run_level("L0", _L0_CASES)


def run_L1():
    return _run_level("L1", _L1_CASES)


def run_L2():
    return _run_level("L2", _L2_CASES)


def run_boundary():
    return _run_level("boundary", _BOUNDARY_CASES)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="L0", choices=["L0", "L1", "L2", "boundary", "all"])
    parser.add_argument("--case", default=None, help="run only cases whose name contains this")
    args, _ = parser.parse_known_args()
    _CASE_FILTER[0] = args.case
    checks = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    for key, run in checks.items() if args.level == "all" else [(args.level, checks[args.level])]:
        run()
        print(f"[{key}] PASS", flush=True)
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
