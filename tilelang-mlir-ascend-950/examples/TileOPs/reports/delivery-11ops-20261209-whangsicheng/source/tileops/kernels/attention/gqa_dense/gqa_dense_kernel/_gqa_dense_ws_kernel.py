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
_ROWS_TARGETS = (64, 32, 16)


def _nearest(table, rows):
    key = min(table, key=lambda k: abs(k - rows))
    return table[key]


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
    bn = 128 if D <= 128 else 64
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
    qk_rate = _nearest(_QK_TILE if rows >= 4 else _QK_ROW, rows)
    pv_rate = _nearest(_PV_TILE if rows >= 2 else _PV_ROW, rows)
    t_traffic = (kv_bytes + qo_bytes) / (PER_CORE_BW * cores)
    t_issue = (
        mac / (cores * qk_rate * 1e9)
        + mac / (cores * pv_rate * 1e9)
        + scores * SOFTMAX_OPS / (cores * pv_rate * 1e9)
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
    }


def _choose_tiles(B, Sq, Skv, H, Hkv, D, elem, is_causal):
    """Pick (HG, ROWS_TARGET) minimising the roofline lower bound, UB permitting.

    ``HG`` ranges over the divisors of ``G = H/H_kv`` that do not exceed
    ``ROWS_TARGET``, so ``G % HG == 0`` and ``ROWS = HG * BM <= ROWS_TARGET``
    hold by construction (DESIGN 5.4 item 4).  Ties break towards less traffic.
    """
    groups = H // Hkv
    cands = [hg for hg in {1, 2, 4, 8, 16, 32, 64, groups} if groups % hg == 0 and hg <= 64]
    best = None
    for hg in sorted(cands):
        for rt in _ROWS_TARGETS:
            est = _estimate(B, Sq, Skv, H, Hkv, D, elem, hg, rt, is_causal)
            if est["UB"] > UB_BYTES:
                continue
            if best is None or (est["LB"], est["TRAFFIC"]) < (best["LB"], best["TRAFFIC"]):
                best = est
    return best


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
    bn = 128 if D <= 128 else 64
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
                                for rr, d in T.Parallel(rows, D):
                                    acc_o[rr, d] = acc_o[rr, d] * resc_ub[rr]
                                if pv_tile_form:
                                    for j in T.serial(bn):
                                        for rr, d in T.Parallel(rows, D):
                                            acc_o[rr, d] = acc_o[rr, d] + s2d[rr, j] * T.cast(
                                                v_ub[j, d], "float32"
                                            )
                                else:
                                    # ROWS == 1: lane = D over one row (DESIGN 1.6.3).
                                    for rr in T.serial(rows):
                                        for j in T.serial(bn):
                                            for d in T.Parallel(D):
                                                acc_o[rr, d] = acc_o[
                                                    rr, d
                                                ] + s2d[rr, j] * T.cast(v_ub[j, d], "float32")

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
