# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""Dense **sliding-window** grouped-query attention forward, Ascend950PR (TileLang ascend, ``simd``).

Third and last function of the ``gqa_dense`` migration.  Semantics (DESIGN.md 0.1): square
``S_q == S_kv = S``, BSHD, query head ``h`` reads KV head ``r(h) = h // (H / H_kv)``, and
query row ``i`` sits at KV position ``p_i = i`` (bottom-right aligned with ``Delta = 0``)::

    s[i, j]  = sum_d q[b, i, h, d] * k[b, j, r(h), d]
    z[i, j]  = softcap * tanh(sm_scale * s[i, j] / softcap)     (softcap == 0: sm_scale * s)
    V(i)     = {j : j < S
                    and (j <= p_i                       if is_causal)
                    and (j >= p_i - window_size_left    if window_size_left  >= 0)
                    and (j <= p_i + window_size_right   if window_size_right >= 0)}
    o[b,i,h,:] = softmax_{j in V(i)}(z)[i, j] * v[b, j, r(h), :]      (float32 accumulate)
    lse[b,h,i] = log2( sum_{j in V(i)} exp(z[i, j]) )                 (float32, log2 base)

``-1`` on either window bound means "that side unbounded".  The causal branch of the GPU
source ignores ``window_size_right`` (``j <= p_i`` is stricter) but the **left bound applies
in the causal and the non-causal branch alike** -- the single most invisible semantic trap of
this function (DESIGN 9.1 risk 15 / negative control X1).  Output ``o`` is written back in the
input dtype; ``lse`` is a second output tensor of shape ``(B, H, S)`` -- note the head axis,
so each ``(b, h)`` writes one contiguous 1-D run.

Migration of the GPU kernel ``_gqa_sw_fwd_wgmma_pipelined_kernel`` (SM90 WGMMA + TMA +
``T.Pipelined``) to ``simd`` per the frozen DESIGN.md:

- R1 (no Cube / L0 access under ``simd``): the two GEMMs become 2-D vector MAC regions --
  ``lane = (row, key)`` for QK^T with a serial contraction over ``d`` and ``lane = (row, D)``
  for PV with a serial contraction over ``j``.  Same MAC count, different summation grouping.
- R2 (``T.Kernel`` is 1-D): a fixed vector-core grid plus an in-core grid-stride task loop;
  one task = ``(batch, KV head, query head, q-tile of BM rows)`` (``hg = 1``, DESIGN 5.2).
- R3 (row statistics): per-row ``alloc_reducer`` / ``reducer_init`` / ``reducer_update`` /
  ``finalize_reducer``.  The batched form ``alloc_reducer((ROWS,))`` silently broadcasts row 0
  at ``ROWS`` 2 and 6 on this toolchain (function 1 measurement), and the high-level 2-D
  shared->shared ``T.reduce_*`` path has a known output-layout defect
  (TRAP-950-simd-shared-reduce).
- R4 (copy): block ``T.copy`` region copies -- static extent for a whole key chunk, runtime
  extent plus explicit double zero-fill (both ``k_ub`` **and** ``v_ub``) for a tail chunk,
  runtime Q/O extents for a partial q-tile.
- R5 (shape specialisation): ``S``, ``BM``, ``BN``, both window bounds, ``is_causal``,
  ``sm_scale``, ``softcap`` and the dtype are factory keys.  There is no verified
  ``T.dynamic`` + dynamic-extent path on this platform (DESIGN 4.6), so every loop bound is a
  compile-time constant plus a runtime guard: ``for off in T.serial(NCH)`` with
  ``if off < nblk`` -- never ``T.serial(nblk)``.
- R6 (window-specific): one unified visibility predicate assembled at trace time from three
  compile-time switches, used as the score's *initial value*; scan bounds
  ``k_start = max(0, q0 - W_L) // BN`` (floor -- a ``ceil`` drops visible keys, X4) and
  ``k_end`` per the causal / right / unbounded branch.  Whole-chunk visibility ``fv`` is a
  sufficient condition assembled from the same switches and skips the predicate entirely.
- R7 (``lse`` as the second output): ``tilelang.compile(..., out_idx=[3, 4])``; the epilogue
  computes ``(l > 0) ? log2(l) + ms : -inf`` inside the VF region and copies ``rows_v``
  entries, so a tail tile never spills into the neighbouring head's run.

Implementation-level deviations from DESIGN.md 3.3 (each annotated at the code site, all
measured on this toolchain):

1. **One ``T.SimtVF`` region per key chunk, not five.**  DESIGN 3.3 draws steps (1)-(7) as
   five ``T.SimtVF`` blocks; DESIGN 1.6.2 / 9.2 and REVIEW S1 require the merged form.  Split
   regions lose all but the last row of a tile once a core runs several tasks (function 1
   measurement) and ``T.sync_threads`` cannot be used to paper over it: a call outside a
   ``T.SimtVF`` block is rejected by bisheng (``simt_callee function can only be called by
   simt_vf``).  The per-row reducers therefore also live inside the single region.
2. **The Q tile copy sits inside the key-chunk loop behind ``if off == 0``**, not before the
   loop as DESIGN 3.3 draws it: this toolchain's InsertSync hoists the notify of the
   loop-carried "VF reads ``q_ub`` -> MTE2 writes ``q_ub``" pair out of the *task* loop, so a
   core running two tasks let the second task overwrite Q while the first was still using it
   (function 1: identical calls differed by 3.6).  Inside the chunk loop the pair is matched
   per iteration like K/V.  Cost: one gated copy per task, no extra traffic.
3. **The ``(BM, BN)`` candidate set is narrowed to the three combos with a *measured*
   per-pair cost** (DESIGN 5.2's ``PER_PAIR_NS`` table).  DESIGN's ``BM_SET x BN_SET`` grid also
   contains ``(64,32)``, ``(64,128)``, ``(32,128)``; there is no measured per-pair constant for
   them, so entering them would mean an unverified extrapolation.  With the measured three the
   model reproduces every selection in DESIGN 5.2 (``(32,32)`` for the narrow-window, diagonal
   and batch workloads, ``(64,64)`` for ``wide-window-2048``).
4. **No ``W_L >= 0 or W_R >= 0`` gate** (DESIGN 4.6 lists it as a factory assert).  The unified
   predicate and the scan bounds already express the unwindowed cases exactly
   (``k_start = 0``, ``k_end`` = causal / ``NCH``), so the kernel serves them too; op-level
   routing still sends unwindowed calls to ``_gqa_dense_ws_kernel``.  Relaxing the assert keeps
   the L0 matrix able to *reach* "pure causal, no window" and "non-causal, full attention",
   which is what makes the left-bound and ``k_start`` defects reachable at all.
5. **Single-version K/V** (DESIGN 6.3): no ``T.annotate_buffer_versions``.  Explicit overlap is
   a Stage 4 candidate; it would need a UB-capacity gate for ``D=256 / BM=64`` (DESIGN 9.1
   risk 5), which is moot while the buffers are single-versioned.  ``num_stages`` is accepted
   and ignored for interface compatibility with the GPU tiling callable.
6. **``BM`` is never narrowed below 4 rows**, i.e. DESIGN 5.2's ``bm = min(bm, S)`` is not
   applied.  With ``ROWS <= 2`` *and* ``BN == 32`` this toolchain leaves the upper part of
   each ``(ROWS, D)`` row unwritten inside a VF region: the state initialiser does not zero
   it, the epilogue then casts uninitialised UB, and the output row carries NaN (measured at
   ``D=64``: 32 of 64 lanes NaN for ``ROWS=1``; reproduced by the design probe itself, and
   clean at ``BN=64`` or ``ROWS >= 4``).  Keeping ``BM`` at its cost-model value makes every
   call ``ROWS >= 4``; a tiny ``S`` simply runs one q-tile whose tail rows are masked by
   ``rows_v`` and never written back.

Build/run needs the CANN 9.2.x compile SDK in ``BISHENG_HOME`` / ``ASCEND_HOME_PATH`` with the
9.1.0 runtime in ``ASCEND_RUNTIME_ROOT``; the platform's ``execution.precision_command``
interpreter (``/usr/local/python3.11.15/bin/python3``) has no ``tilelang`` installed, so the
locked task environment is used (same as functions 1 and 2)::

    cd examples/gqa_dense/_gqa_sw_fwd_wgmma_pipelined_kernel
    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    <container-path>/python3 _gqa_sw_fwd_wgmma_pipelined_kernel.py --level all

Levels: ``--level L0`` (gate) / ``L1`` / ``L2`` / ``boundary`` / ``all``; ``--case NAME``
filters by substring.
"""

import argparse
import functools
import math

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# Programming mode: simd (T.SimtVF + T.Parallel + alloc_reducer; no L1/L0/L0C allocation).
MODE = "simd"

# Vector cores observed on Ascend950PR_9579 via torch.npu.get_device_properties
# (DESIGN 5.5 probe P1: cube 28 / vector 56).  This kernel only uses vector cores.
VECTOR_CORES = 56
# Thread domain of every T.SimtVF block (DESIGN 5.3, probe P3a/P3b at 128).
THREADS = 128
# UB capacity of this platform (statectl platform -> design_budget.capacity_bytes.UB).
UB_BYTES = 253952
# Candidate filter margin: README of DESIGN 4.5 reserves room for alignment padding;
# REVIEW S7 showed the "+11 KiB worst case" bookkeeping can exceed UB, so the
# conservative 11 072 B reserve is subtracted here (REVIEW S7 option 1).
UB_MARGIN_BYTES = 11072
LOG2E = 1.4426950408889634
NEG_BIG = -1e38
# The local score tile is always float32 (DESIGN 0.1: accum_dtype = "float", and this
# kernel keeps the probabilities in float32 rather than down-casting to 16 bit).
SCORE_DTYPE = "float32"
# Bandwidth anchor of the host cost model only: the L2 measurement of
# CASE-moe-post-permute-migration on this hardware (547.9 GB/s over the full machine).
MACHINE_BW = 547.9e9

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}

# Harness tolerances (examples/TileOPs/tests/ops/test_gqa_dense.py): output "o" by dtype,
# plus this kernel's own "lse" contract (DESIGN 8.2).
_O_ATOL = {torch.float16: 4e-3, torch.bfloat16: 2e-2}
_LSE_ATOL, _LSE_RTOL = 2e-2, 2e-3


# --------------------------------------------------------------------------- #
# Reference implementation (CPU / device tensors, independent of the kernel)
# --------------------------------------------------------------------------- #
def golden_gqa_sw(q, k, v, *, is_causal, window_size_left, window_size_right,
                  sm_scale=None, softcap=0.0):
    """PyTorch reference: materialise one batch's scores, compute in float32.

    Independent of the kernel by construction: the whole key axis of a row is used at once
    (no online chunking, no lane mapping, no window scan pruning), so the numbers are those
    of the un-split softmax.  Mirrors ``gqa_dense_ref`` of the frozen harness workload
    (``examples/TileOPs/tileops/workloads/attention.py``), which applies **both** window
    bounds unconditionally, and adds the ``lse`` output.

    ``lse = log2(sum_j exp(z_ij))``: with ``l = sum_j exp(z - m)`` the identity
    ``log2(l) + m * LOG2E`` holds, which is exactly what the source computes from
    ``logsum`` and ``scores_max`` (``dense.py`` lines 886-887 / 906-908).
    """
    batch, seq_len, heads, dim = q.shape
    heads_kv = k.shape[2]
    groups = heads // heads_kv
    scale = dim**-0.5 if sm_scale is None else float(sm_scale)
    softcap = 0.0 if softcap is None else float(softcap)

    # Window predicate, bottom-right aligned with Delta = S_q - S_kv = 0 (square contract).
    q_pos = torch.arange(seq_len, device=q.device)[:, None]
    k_pos = torch.arange(seq_len, device=q.device)[None, :]
    vis = torch.ones((seq_len, seq_len), dtype=torch.bool, device=q.device)
    if is_causal:
        vis &= k_pos <= q_pos
    if window_size_left is not None and window_size_left >= 0:
        vis &= k_pos >= q_pos - window_size_left
    if window_size_right is not None and window_size_right >= 0:
        vis &= k_pos <= q_pos + window_size_right  # redundant under is_causal (DESIGN E3)

    out = torch.empty_like(q)
    lse = torch.empty((batch, heads, seq_len), dtype=torch.float32, device=q.device)
    for bi in range(batch):
        # (H_kv, G, S, D) / (H_kv, 1, S, D): one batch at a time keeps the materialised
        # score tensor at G * S * S floats per KV head.
        q_b = q[bi].transpose(0, 1).float().reshape(heads_kv, groups, seq_len, dim)
        k_b = k[bi].transpose(0, 1).float().unsqueeze(1)
        v_b = v[bi].transpose(0, 1).float().unsqueeze(1)
        logits = torch.matmul(q_b, k_b.transpose(-2, -1)) * scale
        if softcap > 0:
            logits = softcap * torch.tanh(logits / softcap)
        logits = logits.masked_fill(~vis, float("-inf"))
        m = logits.max(dim=-1, keepdim=True).values
        p = torch.exp(logits - m)
        l = p.sum(dim=-1, keepdim=True)
        out[bi] = (
            (torch.matmul(p, v_b) / l)
            .reshape(heads, seq_len, dim)
            .transpose(0, 1)
            .to(q.dtype)
        )
        # log2 of the un-normalised denominator plus the (scaled) row max; a fully masked
        # row gives log2(0) = -inf, which is the source's behaviour as well.
        lse[bi] = (torch.log2(l.squeeze(-1)) + m.squeeze(-1) * LOG2E).reshape(heads, seq_len)
    return out.contiguous(), lse.contiguous()


# Literal-name alias for the stage gate's `golden_{op}` convention.
golden__gqa_sw_fwd_wgmma_pipelined_kernel = golden_gqa_sw

# --------------------------------------------------------------------------- #
# Host cost model (DESIGN 5.2): pure integer/float arithmetic on shape metadata
# --------------------------------------------------------------------------- #
# Measured per-scanned-pair cost in ns (DESIGN 5.2, probe P4 at D=128 over 56 busy
# cores).  Only these three combos have a measured constant, so only these three enter
# the candidate set (deviation 3 in the module docstring).
PER_PAIR_NS = {(64, 64): 1.3728, (32, 64): 1.4594, (32, 32): 1.7567}
# Fixed launch/loop floor of the same tiling with the arithmetic removed (probe P3).
SKELETON_US = 19.3
# Candidates within this band of the best lower bound break the tie towards the
# smaller UB footprint (DESIGN 5.2).
TIE_BAND = 1.02


def _bn_align(bn):
    """Round an explicit BN up to the 32-element UB row-width granularity."""
    return -(-int(bn) // 32) * 32


def _ub_bytes(bm, bn, dim, elem=2):
    """Allocated UB bytes of one task's buffers (DESIGN 4.5, hg = 1 so ROWS = BM)."""
    return (
        bm * dim * elem  # q_ub
        + 2 * bn * dim * elem  # k_ub + v_ub (single version, DESIGN 6.3)
        + bm * bn * 4  # s2d
        + bm * dim * 4  # acc_o
        + bm * dim * elem  # out_ub
        + bm * 5 * 4  # m / ms / l / resc / inv
        + bm * 4  # lse_ub
    )


def _scan_bounds(q0, seq_len, bm, bn, nch, is_causal, wl, wr):
    """Window scan bounds of one q-tile (DESIGN 0.6 R6), as Python integers.

    ``k_start`` floors: a ceil would drop the keys in ``[q0 - W_L, ceil(...) * BN)``
    (negative control X4, 51.9% of elements out of tolerance).
    """
    k_start = max(0, q0 - wl) // bn if wl >= 0 else 0
    if is_causal:
        k_end = -(-min(seq_len, q0 + bm) // bn)
    elif wr >= 0:
        k_end = -(-min(seq_len, q0 + bm + wr) // bn)
    else:
        k_end = nch
    return k_start, k_end


def _shape_cost(B, seq_len, H, D, bm, bn, is_causal, wl, wr, elem=2):
    """Roofline lower bound of one (BM, BN) candidate (DESIGN 5.2)."""
    nch = -(-seq_len // bn)
    nqb = -(-seq_len // bm)
    pairs = 0  # scanned (row, key) lanes: what the two MAC loops actually execute
    keys = 0  # scanned key rows: the K/V traffic
    row_sum = 0
    for qt in range(nqb):
        q0 = qt * bm
        rows_v = min(bm, seq_len - q0)
        k_start, k_end = _scan_bounds(q0, seq_len, bm, bn, nch, is_causal, wl, wr)
        nblk = max(k_end - k_start, 0)
        pairs += rows_v * nblk * bn
        keys += nblk * bn
        row_sum += rows_v
    tasks = B * H * nqb
    cores = min(VECTOR_CORES, tasks)
    # hg = 1: every query head loads its KV head's chunks itself.
    traffic = B * H * (row_sum * (2 * D * elem + 4) + keys * D * elem * 2)
    per_pair_ns = PER_PAIR_NS[(bm, bn)] * (D / 128.0)  # D > 128 extrapolates linearly
    t_issue = pairs * per_pair_ns / 1000.0 * (VECTOR_CORES / cores)
    t_flow = traffic / MACHINE_BW * 1e6 * (VECTOR_CORES / cores)
    return {
        "BM": bm,
        "BN": bn,
        "TASKS": tasks,
        "PAIRS": pairs,
        "TRAFFIC_MB": traffic / 1e6,
        "T_ISSUE_US": t_issue,
        "T_FLOW_US": t_flow,
        "LB_US": max(t_issue, t_flow, SKELETON_US),
        "UB": _ub_bytes(bm, bn, D, elem),
    }


def _choose_tile(B, seq_len, H, D, is_causal, wl, wr, elem=2):
    """Pick (BM, BN) minimising the roofline lower bound; ties go to the smaller UB."""
    cands = []
    for bm, bn in sorted(PER_PAIR_NS, reverse=True):  # deterministic candidate order
        if _ub_bytes(bm, bn, D, elem) > UB_BYTES - UB_MARGIN_BYTES:
            continue
        cands.append(_shape_cost(B, seq_len, H, D, bm, bn, is_causal, wl, wr, elem))
    if not cands:
        raise ValueError(f"no UB-feasible tile for S={seq_len} D={D} elem={elem}")
    best = min(c["LB_US"] for c in cands)
    band = [c for c in cands if c["LB_US"] <= best * TIE_BAND]
    return min(band, key=lambda c: (c["UB"], c["LB_US"]))


# --------------------------------------------------------------------------- #
# Kernel
# --------------------------------------------------------------------------- #
def _build_program(
    B, H, Hkv, S, D, dtype, is_causal, wl, wr, sm_scale, softcap, bm, bn
):
    """Build the prim_func for one (shape, flags, tile) combination.

    One task = (batch, KV head, query head, q-tile); ``hg = 1`` (DESIGN 5.2), so the
    ``ROWS`` of the UB score tile is exactly ``BM``.
    """
    groups = H // Hkv
    rows = bm
    nch = (S + bn - 1) // bn
    nqb = (S + bm - 1) // bm
    per_kv = groups * nqb
    tasks = B * Hkv * per_kv
    blocks = min(VECTOR_CORES, tasks)
    steps = (tasks + blocks - 1) // blocks
    score_scale = D**-0.5 if sm_scale is None else float(sm_scale)
    use_softcap = softcap > 0.0
    # exp2 path: LOG2E is folded into the scale; with a softcap the cap is applied to the
    # unscaled logit, so the exponent scale is LOG2E alone (dense.py lines 742-744).
    scale = LOG2E if use_softcap else score_scale * LOG2E
    has_left = wl >= 0
    has_right = wr >= 0

    @T.prim_func
    def main(
        Q: T.Tensor((B, S, H, D), dtype),
        K: T.Tensor((B, S, Hkv, D), dtype),
        V: T.Tensor((B, S, Hkv, D), dtype),
        O: T.Tensor((B, S, H, D), dtype),
        LSE: T.Tensor((B, H, S), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            # UB buffers (DESIGN 4.3).  Every 2-D row width (D, BN) is a multiple of 32
            # elements, so no row base breaks the alignment rule
            # (TRAP-950-ub-row-stride-align).
            q_ub = T.alloc_shared((rows, D), dtype)
            k_ub = T.alloc_shared((bn, D), dtype)
            v_ub = T.alloc_shared((bn, D), dtype)
            s2d = T.alloc_shared((rows, bn), SCORE_DTYPE)
            acc_o = T.alloc_shared((rows, D), SCORE_DTYPE)
            out_ub = T.alloc_shared((rows, D), dtype)
            m_ub = T.alloc_shared((rows,), SCORE_DTYPE)
            ms_ub = T.alloc_shared((rows,), SCORE_DTYPE)
            l_ub = T.alloc_shared((rows,), SCORE_DTYPE)
            resc_ub = T.alloc_shared((rows,), SCORE_DTYPE)
            inv_ub = T.alloc_shared((rows,), SCORE_DTYPE)
            lse_ub = T.alloc_shared((rows,), SCORE_DTYPE)

            for step in T.serial(steps):
                task = step * blocks + bx
                if task < tasks:
                    # ---- task decode: (batch, KV head, query head, q-tile) ----
                    # Pure TIR expressions, never T.alloc_local: a local buffer read inside
                    # a T.SimtVF block is rejected by this frontend
                    # (CONST-950-simt-scalar-guard-forms border note 1, DESIGN 9.1 risk 7),
                    # and q0/rows_v feed the VF predicate below.
                    b = task // (Hkv * per_kv)
                    rem = task % (Hkv * per_kv)
                    r = rem // per_kv
                    rem2 = rem % per_kv
                    t = rem2 // nqb
                    qt = rem2 % nqb
                    q0 = qt * bm
                    rows_v = T.min(bm, S - q0)
                    h0 = r * groups + t

                    # ---- online-softmax state ----
                    with T.SimtVF(threads=THREADS):
                        for rr in T.Parallel(rows):
                            m_ub[rr] = -T.infinity(SCORE_DTYPE)
                            l_ub[rr] = T.float32(0)
                            resc_ub[rr] = T.float32(1)
                        for rr, d in T.Parallel(rows, D):
                            acc_o[rr, d] = T.float32(0)

                    # ---- window scan bounds (DESIGN 0.6 R6) ----
                    if has_left:
                        k_start = T.max(0, q0 - wl) // bn
                    else:
                        k_start = 0
                    if is_causal:
                        k_end = T.ceildiv(T.min(S, q0 + bm), bn)
                    elif has_right:
                        k_end = T.ceildiv(T.min(S, q0 + bm + wr), bn)
                    else:
                        k_end = nch
                    nblk = T.max(k_end - k_start, 0)

                    # Compile-time upper bound plus a runtime guard: this platform has no
                    # verified dynamic loop extent (DESIGN 0.6 R5, 9.1 risk 8).
                    for off in T.serial(nch):
                        if off < nblk:
                            c = k_start + off
                            t0 = c * bn
                            valid = T.min(bn, S - t0)

                            # ---- Q tile (first chunk only) ----
                            # Inside the chunk loop, guarded by `off == 0` (deviation 2):
                            # a loop-external Q copy lets InsertSync hoist the notify of
                            # the loop-carried "VF reads q_ub -> MTE2 writes q_ub" pair out
                            # of the *task* loop, so a core running two tasks overwrote Q
                            # while the first task was still computing it.  Inside the
                            # chunk loop the pair is matched per iteration like K/V.
                            if off == 0:
                                T.copy(Q[b, q0 : q0 + rows_v, h0, :], q_ub[:rows_v, :])
                                # Invalid rows of a partial q-tile are never written back,
                                # but they must not carry uninitialised UB into the QK
                                # product either (the row predicate masks them anyway).
                                if rows_v < bm:
                                    with T.SimtVF(threads=THREADS):
                                        for rr, d in T.Parallel(rows, D):
                                            if rr >= rows_v:
                                                q_ub[rr, d] = T.cast(0, dtype)
                            T.copy(K[b, t0 : t0 + valid, r, :], k_ub[:valid, :])
                            T.copy(V[b, t0 : t0 + valid, r, :], v_ub[:valid, :])
                            # Tail chunk: rows past `valid` are never loaded, so clear
                            # BOTH K and V -- a masked key must contribute exactly p = 0,
                            # not 0 * junk (DESIGN 5.4 item 2; clearing only V leaves
                            # "-inf + NaN" poisoning the row max).
                            if valid < bn:
                                with T.SimtVF(threads=THREADS):
                                    for j, d in T.Parallel(bn, D):
                                        if j >= valid:
                                            k_ub[j, d] = T.cast(0, dtype)
                                            v_ub[j, d] = T.cast(0, dtype)

                            # ---- whole-chunk visibility (a *sufficient* condition) ----
                            # Per compile-time branch; every term is a runtime comparison,
                            # so `if fv:` is a runtime branch and both arms are traced.
                            fv = valid == bn
                            if is_causal:
                                # causal: keys must all be at or below the tile's first row
                                fv = fv and (t0 + bn <= q0 + 1)
                            elif has_right:
                                fv = fv and (t0 + bn - 1 <= q0 + wr)
                            if has_left:
                                # left: the earliest key must still be visible to the last
                                # row of the tile
                                fv = fv and (t0 >= q0 + bm - 1 - wl)

                            # ---- one VF region per key chunk (deviation 1) ----
                            # Steps (1)-(7) stay inside a single T.SimtVF so the cross-lane
                            # dependencies of DESIGN 7.2 (score tile write -> PV read, row
                            # scalar write -> 2-D row read) are ordered by the region's
                            # program order; the per-row reducers live here too.  Splitting
                            # them into one region per step loses all but the last row of a
                            # tile once a core runs several tasks, and T.sync_threads cannot
                            # compensate (outside a T.SimtVF it is rejected by bisheng:
                            # "simt_callee function can only be called by simt_vf").
                            with T.SimtVF(threads=THREADS):
                                # (1) the window predicate IS the score's initial value; it
                                # must precede the contraction so that -inf + finite = -inf
                                # (TRAP-950-mla-mask-branch-and-order).
                                if fv:
                                    for rr, j in T.Parallel(rows, bn):
                                        s2d[rr, j] = T.float32(0)
                                else:
                                    for rr, j in T.Parallel(rows, bn):
                                        cond = (rr < rows_v) and (j < valid)
                                        if is_causal:
                                            cond = cond and (t0 + j <= q0 + rr)
                                        # The left bound applies in BOTH branches: the
                                        # source writes its left_mask in the causal and in
                                        # the non-causal window branch alike.  Omitting it
                                        # here is exactly negative control X1 (74.8% of the
                                        # elements out of tolerance).
                                        if has_left:
                                            cond = cond and (t0 + j >= q0 + rr - wl)
                                        # The right bound is redundant under is_causal
                                        # (j <= i is stricter than j <= i + W_R), so it is
                                        # only emitted for the non-causal branch (E3).
                                        if (not is_causal) and has_right:
                                            cond = cond and (t0 + j <= q0 + rr + wr)
                                        s2d[rr, j] = T.if_then_else(
                                            cond,
                                            T.float32(0),
                                            -T.infinity(SCORE_DTYPE),
                                        )

                                # (2) QK^T: lane = (row, key), contraction over d.
                                for d in T.serial(D):
                                    for rr, j in T.Parallel(rows, bn):
                                        s2d[rr, j] = s2d[rr, j] + T.cast(
                                            q_ub[rr, d], SCORE_DTYPE
                                        ) * T.cast(k_ub[j, d], SCORE_DTYPE)

                                # (3) softcap, keeping -inf: a plain cap maps -inf to -c and
                                # unmasks every masked key (X3: 99.7%).
                                if use_softcap:
                                    if fv:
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
                                                s2d[rr, j] == -T.infinity(SCORE_DTYPE),
                                                -T.infinity(SCORE_DTYPE),
                                                capped,
                                            )

                                # (4) per-row running max / rescale factor / m * scale.
                                # Per-row reducers only: the batched form
                                # alloc_reducer((ROWS,)) silently broadcasts row 0 at ROWS 2
                                # and 6 on this toolchain (function 1 measurement).
                                for rr in T.serial(rows):
                                    mx = T.alloc_reducer((1,), SCORE_DTYPE, op="max")
                                    mrow = T.alloc_fragment((1,), SCORE_DTYPE)
                                    T.reducer_init(mx)
                                    for j in T.Parallel(bn):
                                        T.reducer_update(mx[0], s2d[rr, j])
                                    T.finalize_reducer(mx, mrow)
                                    for _ in T.Parallel(1):
                                        mprev = m_ub[rr]
                                        # Monotonic (reduce_max(clear=False) in the source)
                                        # and clamped so exp2(prev - curr) never evaluates
                                        # exp2(-inf - (-inf)) = NaN (E9 / X6).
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
                                    sm = T.alloc_reducer((1,), SCORE_DTYPE, op="sum")
                                    srow = T.alloc_fragment((1,), SCORE_DTYPE)
                                    T.reducer_init(sm)
                                    for j in T.Parallel(bn):
                                        T.reducer_update(sm[0], s2d[rr, j])
                                    T.finalize_reducer(sm, srow)
                                    for _ in T.Parallel(1):
                                        l_ub[rr] = l_ub[rr] * resc_ub[rr] + srow[0]

                                # (7) rescale the running output, then PV: lane = (row, D).
                                accf = T.alloc_fragment((rows, D), SCORE_DTYPE)
                                for rr, d in T.Parallel(rows, D):
                                    accf[rr, d] = acc_o[rr, d] * resc_ub[rr]
                                for j in T.serial(bn):
                                    for rr, d in T.Parallel(rows, D):
                                        accf[rr, d] = accf[rr, d] + s2d[rr, j] * T.cast(
                                            v_ub[j, d], SCORE_DTYPE
                                        )
                                for rr, d in T.Parallel(rows, D):
                                    acc_o[rr, d] = accf[rr, d]

                    # ---- epilogue: reciprocal, cast, lse, write back ----
                    with T.SimtVF(threads=THREADS):
                        for rr in T.Parallel(rows):
                            # A fully masked row (only reachable for the invalid rows of a
                            # partial q-tile) gives l = 0 -> inv = 0 and lse = -inf, never
                            # NaN; such rows are not written back either.
                            inv_ub[rr] = T.if_then_else(
                                l_ub[rr] > T.float32(0),
                                T.float32(1) / l_ub[rr],
                                T.float32(0),
                            )
                            lse_ub[rr] = T.if_then_else(
                                l_ub[rr] > T.float32(0),
                                T.log2(l_ub[rr]) + ms_ub[rr],
                                -T.infinity(SCORE_DTYPE),
                            )
                        for rr, d in T.Parallel(rows, D):
                            out_ub[rr, d] = T.cast(acc_o[rr, d] * inv_ub[rr], dtype)
                    # Dynamic extents: `rows_v` rows only, so a tail tile never spills into
                    # the neighbouring (b, h) run of either output (DESIGN 9.2).
                    T.copy(out_ub[:rows_v, :], O[b, q0 : q0 + rows_v, h0, :])
                    T.copy(lse_ub[:rows_v], LSE[b, h0, q0 : q0 + rows_v])

    return main


@functools.lru_cache(maxsize=64)
def _compile(B, H, Hkv, S, D, dtype, is_causal, wl, wr, sm_scale, softcap, bm, bn, explicit):
    """Compile one (shape, flags, tile) program, with or without platform-allocated outputs."""
    main = _build_program(B, H, Hkv, S, D, dtype, is_causal, wl, wr, sm_scale, softcap, bm, bn)
    # out_idx=[3, 4]: O and LSE are allocated by the platform, exactly as in the GPU
    # source (DESIGN 0.6 R7).  The `explicit` variant is a test instrument only.
    return tilelang.compile(main, target="ascend", out_idx=[] if explicit else [3, 4])


@functools.lru_cache(maxsize=64)
def _gqa_sw_fwd_wgmma_pipelined_kernel(
    batch,
    heads,
    heads_kv,
    seq_len,
    dim,
    is_causal,
    window_size_left,
    window_size_right,
    sm_scale=None,
    softcap=0.0,
    dtype="float16",
):
    """Program factory for one call shape; returns a tiling callable over ``(q, k, v)``.

    The first eleven parameters and their order are those of the GPU source
    ``_gqa_sw_fwd_wgmma_pipelined_kernel`` (``dense.py`` line 729).  Backend adaptations
    (DESIGN 0.2, 4.7, 9.1 risk 11):

    * the returned callable is ``_tiling(block_m=None, block_n=None, num_stages=None)``;
      ``None`` means "the host cost model chooses" (DESIGN 5.2), while an explicit pair
      keeps Stage 4 able to override the tile without touching the kernel;
    * ``threads`` of the GPU signature is gone -- the thread domain lives in
      ``T.SimtVF(threads=128)`` and ``T.Kernel`` takes no ``threads`` on this platform;
    * ``num_stages`` is accepted and ignored: K/V are single-versioned (DESIGN 6.3).
    """
    if isinstance(dtype, torch.dtype):
        dtype = _TORCH_TO_TL[dtype]
    is_causal = bool(is_causal)
    wl = int(window_size_left)
    wr = int(window_size_right)
    sm_scale = None if sm_scale is None else float(sm_scale)
    softcap = 0.0 if softcap is None else float(softcap)

    # Shape contract (DESIGN 4.6).  The square contract is structural -- there is only one
    # `seq_len` -- and the region routing lives in the op layer; the `W_L >= 0 or W_R >= 0`
    # gate of DESIGN 4.6 is deliberately not enforced here (deviation 4 in the docstring).
    if not (batch > 0 and seq_len > 0 and heads > 0 and heads_kv > 0 and dim > 0):
        raise ValueError(
            f"invalid shape B={batch} S={seq_len} H={heads} H_kv={heads_kv} D={dim}"
        )
    if heads % heads_kv:
        raise ValueError(f"H={heads} must be a multiple of H_kv={heads_kv}")
    if wl < -1 or wr < -1:
        raise ValueError(f"window bounds must be >= -1, got ({wl}, {wr})")
    if dim % 32:
        # DESIGN 9.1 risk 9: a row width that is not a multiple of 32 elements risks
        # ERR00100; the padding fallback is not implemented yet, so reject loudly.
        raise ValueError(f"D={dim} must be a multiple of 32 (UB row-stride alignment)")
    if softcap < 0:
        raise ValueError(f"softcap must be >= 0, got {softcap}")
    if sm_scale is not None and not (-math.inf < sm_scale < math.inf):
        raise ValueError(f"sm_scale must be finite, got {sm_scale}")

    est = _choose_tile(batch, seq_len, heads, dim, is_causal, wl, wr)

    def _tiling(block_m=None, block_n=None, num_stages=None):
        bm = est["BM"] if block_m is None else int(block_m)
        bn = est["BN"] if block_n is None else _bn_align(block_n)
        # DESIGN 5.2 narrows BM to the compile-time sequence length ("bm = min(bm, S)").
        # That is deliberately NOT done here (deviation 5): with BM < 4 the tile's ROWS is
        # 1 or 2, and on this toolchain a 2-D (ROWS, D) region at ROWS <= 2 together with
        # BN == 32 leaves the upper part of each row untouched -- the state initialiser
        # never zeroes it, so the epilogue writes uninitialised UB through the cast and the
        # output row carries NaN (measured, and reproduced by the design probe itself:
        # bm=1/BN=32 -> 32 of 64 lanes NaN, bm=1/BN=64 clean, bm>=4/BN=32 clean).  Keeping
        # BM at its cost-model value makes ROWS >= 4 for every call; a tiny S then simply
        # runs a single q-tile whose tail rows are masked by `rows_v`.
        bm = max(bm, 4)
        if bn < 32:
            raise ValueError(f"BN={bn} must be >= 32 (UB row-stride alignment)")
        if _ub_bytes(bm, bn, dim) > UB_BYTES:
            raise ValueError(f"UB budget exceeded by tile BM={bm} BN={bn} D={dim}")
        return _compile(
            batch, heads, heads_kv, seq_len, dim, dtype, is_causal, wl, wr,
            sm_scale, softcap, bm, bn, False,
        )

    return _tiling

# --------------------------------------------------------------------------- #
# Precision comparison
# --------------------------------------------------------------------------- #
SENTINEL = -777.0


def _plan(B, S, H, Hkv, D, is_causal, wl, wr):
    """Resolved tiling of one case: the coverage table is computed, never claimed."""
    est = _choose_tile(B, S, H, D, is_causal, wl, wr)
    bm = max(est["BM"], 4)  # deviation 5: never below 4 rows (see _tiling)
    bn = est["BN"]
    nqb = -(-S // bm)
    tasks = B * H * nqb
    blocks = min(VECTOR_CORES, tasks)
    return {
        "BM": bm,
        "BN": bn,
        "ROWS": bm,
        "NQB": nqb,
        "TASKS": tasks,
        "BLOCKS": blocks,
        "STEPS": -(-tasks // blocks),
        "UB": _ub_bytes(bm, bn, D),
    }


def _make_inputs(name, B, S, H, Hkv, D, dtype, seed=0, qk_scale=1.0):
    """Build one case's tensors (BSHD), mirroring the harness generator."""
    gen = torch.Generator().manual_seed(seed + len(name))
    q = torch.randn(B, S, H, D, generator=gen, dtype=torch.float32)
    k = torch.randn(B, S, Hkv, D, generator=gen, dtype=torch.float32)
    v = torch.randn(B, S, Hkv, D, generator=gen, dtype=torch.float32)
    if qk_scale != 1.0:
        # Large-logit case (harness "decoder split combination" style).
        q, k = q * qk_scale, k * qk_scale
    return q.to(dtype), k.to(dtype), v.to(dtype)


def _diff(got, want, atol, rtol):
    """Compare in float64; ``-inf == -inf`` counts as agreement, NaN as a failure.

    Returns ``(max_abs, n_bad, n_nan, n_sign_mismatch)``.  A NaN in ``got`` can never be
    "within tolerance", so it is counted separately and always fails the case.
    """
    g = got.to(torch.float64)
    w = want.to(torch.float64)
    n_nan = int(torch.isnan(g).sum().item())
    g_fin, w_fin = torch.isfinite(g), torch.isfinite(w)
    same_inf = (~g_fin) & (~w_fin) & (torch.isneginf(g) == torch.isneginf(w))
    n_sign = int((((~g_fin) & (~w_fin)) & ~same_inf).sum().item())
    d = (g - w).abs()
    d = torch.where(torch.isnan(d), torch.zeros_like(d), d)
    d = torch.where(same_inf, torch.zeros_like(d), d)
    max_abs = d.max().item() if d.numel() else 0.0
    n_bad = int((d > (atol + rtol * w.abs())).sum().item())
    return max_abs, n_bad, n_nan, n_sign


def run_case(
    name,
    B,
    S,
    H,
    Hkv,
    D,
    dtype=torch.float16,
    is_causal=True,
    window_size_left=-1,
    window_size_right=-1,
    sm_scale=None,
    softcap=0.0,
    qk_scale=1.0,
    seed=0,
):
    """Build the inputs, run the kernel on the device, compare both outputs with the golden."""
    wl, wr = int(window_size_left), int(window_size_right)
    q, k, v = _make_inputs(name, B, S, H, Hkv, D, dtype, seed, qk_scale)
    want_o, want_lse = golden_gqa_sw(
        q, k, v, is_causal=is_causal, window_size_left=wl, window_size_right=wr,
        sm_scale=sm_scale, softcap=softcap,
    )
    if not torch.isfinite(want_lse).all():
        raise AssertionError(f"{name}: the golden lse is not finite; case is not well posed")

    plan = _plan(B, S, H, Hkv, D, is_causal, wl, wr)
    prog = _gqa_sw_fwd_wgmma_pipelined_kernel(
        B, H, Hkv, S, D, bool(is_causal), wl, wr,
        None if sm_scale is None else float(sm_scale), float(softcap), dtype,
    )()
    qn, kn, vn = q.npu(), k.npu(), v.npu()
    got_o, got_lse = prog(qn, kn, vn)
    got_o = got_o.cpu()
    got_lse = got_lse.cpu().float()

    if got_o.dtype != dtype:
        raise AssertionError(f"{name}: output dtype {got_o.dtype} != {dtype}")
    if tuple(got_o.shape) != (B, S, H, D):
        raise AssertionError(f"{name}: o shape {tuple(got_o.shape)} != {(B, S, H, D)}")
    if got_lse.dtype != torch.float32 or tuple(got_lse.shape) != (B, H, S):
        raise AssertionError(
            f"{name}: lse is {got_lse.dtype} {tuple(got_lse.shape)}, want float32 {(B, H, S)}"
        )

    tol = _O_ATOL[dtype]
    o_max, o_bad, o_nan, o_sign = _diff(got_o, want_o, tol, tol)
    l_max, l_bad, l_nan, l_sign = _diff(got_lse, want_lse, _LSE_ATOL, _LSE_RTOL)

    # Determinism: a core that runs more than one task is the exposure condition of the
    # loop-carried WAR on q_ub (deviation 2), whose signature is "the same call twice
    # differs" rather than a rounding-level deviation.
    rerun = ""
    if plan["STEPS"] > 1:
        again_o, again_lse = prog(qn, kn, vn)
        same = torch.equal(again_o.cpu(), got_o) and torch.equal(
            again_lse.cpu().float(), got_lse
        )
        rerun = " rerun=identical" if same else " rerun=DIFFERS"
        if not same:
            o_bad += 1  # force the failure path with a clear message
            rerun += " (nondeterministic: loop-carried WAR on an in-core buffer)"

    print(
        f"  OK {name}: B={B} S={S} H={H} H_kv={Hkv} D={D} {dtype} causal={is_causal} "
        f"W=({wl},{wr}) softcap={softcap} scale={sm_scale} | "
        f"BM={plan['BM']} BN={plan['BN']} tasks={plan['TASKS']}/{plan['BLOCKS']}x"
        f"{plan['STEPS']} UB={plan['UB']} | "
        f"o max_abs={o_max:.3e} lse max_abs={l_max:.3e}{rerun}",
        flush=True,
    )
    if o_nan or l_nan:
        raise AssertionError(f"{name}: NaN in the output (o {o_nan}, lse {l_nan} elements)")
    # Every *valid* row of a legal square window sees at least one key (j = i is always
    # visible), so both outputs must be finite everywhere; the only all-masked rows are the
    # invalid tail rows of a partial q-tile, and those are never written back (asserted by
    # the sentinel write-coverage check below).
    if not torch.isfinite(got_o).all() or not torch.isfinite(got_lse).all():
        raise AssertionError(
            f"{name}: non-finite output in a written region (o "
            f"{int((~torch.isfinite(got_o)).sum())}, lse "
            f"{int((~torch.isfinite(got_lse)).sum())})"
        )
    if o_sign or l_sign:
        raise AssertionError(f"{name}: infinities with the wrong sign ({o_sign}/{l_sign})")
    if o_bad:
        raise AssertionError(
            f"{name}: o {o_bad}/{got_o.numel()} elements exceed atol=rtol={tol:.1e} "
            f"(max_abs_diff={o_max:.6e})"
        )
    if l_bad:
        raise AssertionError(
            f"{name}: lse {l_bad}/{got_lse.numel()} elements exceed "
            f"atol={_LSE_ATOL:.1e} rtol={_LSE_RTOL:.1e} (max_abs_diff={l_max:.6e})"
        )
    return max(o_max, l_max)


def run_write_coverage(name, **kw):
    """Every element of both outputs is written, and only within its own (b, h) run.

    The deliverable compiles with ``out_idx=[3, 4]``, so the outputs cannot be pre-filled
    through it.  This variant compiles the identical prim_func with ``out_idx=[]`` and
    caller-provided outputs (the same instrument as function 2's explicit-output check).
    """
    B, S, H, Hkv, D = (kw[k] for k in ("B", "S", "H", "Hkv", "D"))
    dtype = kw.get("dtype", torch.float16)
    is_causal = kw.get("is_causal", True)
    wl, wr = int(kw.get("window_size_left", -1)), int(kw.get("window_size_right", -1))
    sm_scale = kw.get("sm_scale")
    softcap = float(kw.get("softcap", 0.0))
    q, k, v = _make_inputs(name, B, S, H, Hkv, D, dtype, kw.get("seed", 0),
                           kw.get("qk_scale", 1.0))
    want_o, want_lse = golden_gqa_sw(
        q, k, v, is_causal=is_causal, window_size_left=wl, window_size_right=wr,
        sm_scale=sm_scale, softcap=softcap,
    )
    est = _choose_tile(B, S, H, D, is_causal, wl, wr)
    bm = max(est["BM"], 4)  # deviation 5: never below 4 rows (see _tiling)
    bn = est["BN"]
    prog = _compile(
        B, H, Hkv, S, D, _TORCH_TO_TL[dtype], bool(is_causal), wl, wr,
        None if sm_scale is None else float(sm_scale), softcap, bm, bn, True,
    )
    o_out = torch.full((B, S, H, D), SENTINEL, dtype=torch.float32).to(dtype).npu()
    lse_out = torch.full((B, H, S), SENTINEL, dtype=torch.float32).npu()
    prog(q.npu(), k.npu(), v.npu(), o_out, lse_out)
    got_o, got_lse = o_out.cpu(), lse_out.cpu().float()
    left = int((got_o == SENTINEL).sum().item() + (got_lse == SENTINEL).sum().item())
    if left:
        raise AssertionError(
            f"{name}: {left} output elements were never written "
            f"(o {(got_o == SENTINEL).sum().item()}, lse {(got_lse == SENTINEL).sum().item()})"
        )
    tol = _O_ATOL[dtype]
    o_max, o_bad, o_nan, o_sign = _diff(got_o, want_o, tol, tol)
    l_max, l_bad, l_nan, l_sign = _diff(got_lse, want_lse, _LSE_ATOL, _LSE_RTOL)
    print(
        f"  OK {name}: write coverage (0 sentinel left) | o max_abs={o_max:.3e} "
        f"lse max_abs={l_max:.3e}",
        flush=True,
    )
    if o_bad or l_bad or o_nan or l_nan or o_sign or l_sign:
        raise AssertionError(
            f"{name}: coverage variant mismatch o_bad={o_bad} l_bad={l_bad} "
            f"nan={o_nan + l_nan} sign={o_sign + l_sign}"
        )
    return max(o_max, l_max)


# --------------------------------------------------------------------------- #
# Case suites
# --------------------------------------------------------------------------- #
# L0 gate (DESIGN 8.3 + the parameter-coverage matrix of that section).  Every compile-time
# switch -- is_causal, the four window-bound combinations, use_softcap, sm_scale, dtype,
# D in {32,64,128,256} -- gets a non-divisible / window-edge shape, plus S < BN, S = 1,
# a prime S, an all-visible (wide window) run and a multi-task core (tasks >> BLOCKS).
_L0_CASES = {
    # harness sliding-window main case: S = 270 is not a multiple of BM/BN, the first
    # tiles start at k_start = 0 and later ones at k_start > 0, rows_v = 14 on the tail tile
    "l0-window-left-fp16": dict(
        B=1, S=270, H=8, Hkv=2, D=128, dtype=torch.float16,
        is_causal=True, window_size_left=64, window_size_right=0,
    ),
    # same shape, bf16 + softcap + explicit scale (the harness test configuration)
    "l0-window-left-bf16-softcap": dict(
        B=1, S=270, H=8, Hkv=2, D=128, dtype=torch.bfloat16,
        is_causal=True, window_size_left=64, window_size_right=0,
        sm_scale=0.125, softcap=2.0,
    ),
    # non-causal + BOTH bounds: the decisive case for the left bound firing in the
    # non-causal branch as well (negative control X1)
    "l0-noncausal-both-bounds": dict(
        B=1, S=270, H=8, Hkv=2, D=128, dtype=torch.float16,
        is_causal=False, window_size_left=64, window_size_right=32, softcap=2.0,
    ),
    # right bound only (k_start = 0 branch, k_end from W_R)
    "l0-noncausal-right-only": dict(
        B=1, S=300, H=4, Hkv=2, D=128, dtype=torch.float16,
        is_causal=False, window_size_left=-1, window_size_right=64,
    ),
    # left bound only, non-causal (k_end = NCH branch)
    "l0-noncausal-left-only": dict(
        B=2, S=512, H=8, Hkv=2, D=128, dtype=torch.bfloat16,
        is_causal=False, window_size_left=32, window_size_right=-1,
    ),
    # prime S: the last key chunk holds exactly one key
    "l0-prime-s271": dict(
        B=1, S=271, H=8, Hkv=2, D=128, dtype=torch.float16,
        is_causal=True, window_size_left=64, window_size_right=0,
    ),
    # diagonal-only window: one visible key per row (the -1e38 clamp entry point)
    "l0-diagonal-only": dict(
        B=1, S=160, H=4, Hkv=1, D=64, dtype=torch.float16,
        is_causal=True, window_size_left=0, window_size_right=0,
    ),
    # wide window (W_L > S): every chunk is fully visible -> the fv fast path
    "l0-wide-window-all-visible": dict(
        B=1, S=128, H=4, Hkv=2, D=64, dtype=torch.bfloat16,
        is_causal=True, window_size_left=1000, window_size_right=-1,
    ),
    # S < BN (single key chunk) with D = 32, the smallest legal row width
    "l0-tiny-s17-d32": dict(
        B=2, S=17, H=4, Hkv=2, D=32, dtype=torch.float16,
        is_causal=True, window_size_left=4, window_size_right=0,
    ),
    # single token: tasks = 1, k_start = k_end - 1
    "l0-single-token": dict(
        B=1, S=1, H=1, Hkv=1, D=64, dtype=torch.float16,
        is_causal=True, window_size_left=0, window_size_right=0,
    ),
    # D = 256 candidate set + softcap + a narrow window
    "l0-d256-narrow-softcap": dict(
        B=1, S=300, H=4, Hkv=1, D=256, dtype=torch.float16,
        is_causal=True, window_size_left=16, window_size_right=0, softcap=8.0,
    ),
    # pure causal, no window at all (deviation 4: the unified predicate serves it)
    "l0-pure-causal": dict(
        B=1, S=270, H=8, Hkv=2, D=128, dtype=torch.float16,
        is_causal=True, window_size_left=-1, window_size_right=-1,
    ),
    # non-causal, unbounded on both sides: full attention
    "l0-noncausal-full": dict(
        B=1, S=200, H=4, Hkv=2, D=64, dtype=torch.bfloat16,
        is_causal=False, window_size_left=-1, window_size_right=-1,
    ),
    # the manifest window workload: tasks = 512 over 56 cores = 10 steps, i.e. the
    # multi-task core that exposes the q_ub WAR (deviation 2) and the split-VF defect
    "l0-manifest-2k": dict(
        B=1, S=2048, H=8, Hkv=2, D=128, dtype=torch.float16,
        is_causal=True, window_size_left=64, window_size_right=0,
    ),
    # wide window at full length: the (64,64) selection and the fv path
    "l0-wide-2048": dict(
        B=1, S=2048, H=8, Hkv=2, D=128, dtype=torch.float16,
        is_causal=True, window_size_left=2048, window_size_right=-1,
    ),
}

# L1: the manifest window workload in both dtypes, the harness's four sliding-window
# configurations, and medium prefill / batched shapes.
_L1_CASES = {
    "l1-manifest-2k-bf16": dict(
        B=1, S=2048, H=8, Hkv=2, D=128, dtype=torch.bfloat16,
        is_causal=True, window_size_left=64, window_size_right=0,
    ),
    "l1-harness-causal": dict(
        B=1, S=270, H=8, Hkv=2, D=128, dtype=torch.float16,
        is_causal=True, window_size_left=64, window_size_right=0,
        sm_scale=0.125, softcap=2.0,
    ),
    "l1-harness-noncausal": dict(
        B=1, S=270, H=8, Hkv=2, D=128, dtype=torch.float16,
        is_causal=False, window_size_left=64, window_size_right=32,
        sm_scale=0.125, softcap=2.0,
    ),
    "l1-batched-1k": dict(
        B=2, S=1024, H=16, Hkv=4, D=128, dtype=torch.float16,
        is_causal=True, window_size_left=128, window_size_right=0,
    ),
    "l1-noncausal-1k": dict(
        B=1, S=1024, H=8, Hkv=2, D=128, dtype=torch.bfloat16,
        is_causal=False, window_size_left=64, window_size_right=64,
    ),
    "l1-d256-1k": dict(
        B=1, S=1024, H=4, Hkv=1, D=256, dtype=torch.float16,
        is_causal=True, window_size_left=128, window_size_right=0,
    ),
    "l1-window-2k-bf16-wide": dict(
        B=1, S=2048, H=8, Hkv=2, D=128, dtype=torch.bfloat16,
        is_causal=True, window_size_left=512, window_size_right=0,
    ),
    "l1-gqa-g8": dict(
        B=1, S=512, H=32, Hkv=4, D=128, dtype=torch.float16,
        is_causal=True, window_size_left=256, window_size_right=0,
    ),
}

# L2 (advisory): larger prefill tiles; a failure here is reported but does not block.
_L2_CASES = {
    "l2-prefill-2k-square": dict(
        B=1, S=2048, H=4, Hkv=1, D=128, dtype=torch.bfloat16,
        is_causal=True, window_size_left=256, window_size_right=0,
    ),
    "l2-d64-noncausal-window": dict(
        B=2, S=1024, H=16, Hkv=4, D=64, dtype=torch.bfloat16,
        is_causal=False, window_size_left=32, window_size_right=32,
    ),
}

# Boundary: tile edges and degenerate contracts.
_BOUNDARY_CASES = {
    "bnd-two-tokens": dict(
        B=1, S=2, H=2, Hkv=1, D=64, dtype=torch.bfloat16,
        is_causal=True, window_size_left=0, window_size_right=0,
    ),
    # S = BN + 1: one full chunk plus a one-key chunk, non-causal with both bounds
    "bnd-block-plus-one": dict(
        B=1, S=129, H=2, Hkv=1, D=128, dtype=torch.float16,
        is_causal=False, window_size_left=64, window_size_right=32,
    ),
    # q-tile larger than BN: rows whose diagonal chunk is fully masked
    "bnd-q-tile-over-bn": dict(
        B=1, S=65, H=4, Hkv=4, D=64, dtype=torch.bfloat16,
        is_causal=True, window_size_left=1, window_size_right=0,
    ),
    # D = 256, non-causal, window wider than the sequence
    "bnd-d256-wide": dict(
        B=3, S=100, H=2, Hkv=1, D=256, dtype=torch.float16,
        is_causal=False, window_size_left=200, window_size_right=200,
    ),
    # large logits (a small sm_scale keeps them in the tanh's linear range)
    "bnd-lse-scale": dict(
        B=1, S=96, H=4, Hkv=2, D=128, dtype=torch.float16,
        is_causal=True, window_size_left=8, window_size_right=0, sm_scale=0.3,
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
    print(f"[{level}] {len(results)} cases passed | worst max_abs={worst[1]:.3e} "
          f"({worst[0]})", flush=True)
    return results


def run_L0():
    return _run_level("L0", _L0_CASES)


def run_L1():
    return _run_level("L1", _L1_CASES)


def run_L2():
    return _run_level("L2", _L2_CASES)


def run_boundary():
    return _run_level("boundary", _BOUNDARY_CASES)


def run_write_coverage_check():
    """Output write coverage (DESIGN 8.3 last row) on the manifest window workload."""
    return {"l0-write-coverage": run_write_coverage(
        "l0-write-coverage", B=1, S=2048, H=8, Hkv=2, D=128, dtype=torch.float16,
        is_causal=True, window_size_left=64, window_size_right=0,
    )}


def coverage_table():
    """Resolved (BM, BN, tasks, blocks, steps) of every case: computed, not claimed."""
    print("case coverage (cache-mode tiling, UB bytes):", flush=True)
    for level, cases in (("L0", _L0_CASES), ("L1", _L1_CASES), ("L2", _L2_CASES),
                         ("bnd", _BOUNDARY_CASES)):
        for name, kw in cases.items():
            p = _plan(kw["B"], kw["S"], kw["H"], kw["Hkv"], kw["D"], kw.get("is_causal", True),
                      int(kw.get("window_size_left", -1)), int(kw.get("window_size_right", -1)))
            print(f"  {level} {name:32s} BM={p['BM']:3d} BN={p['BN']:3d} "
                  f"tasks={p['TASKS']:5d} blocks={p['BLOCKS']:3d} steps={p['STEPS']:3d} "
                  f"UB={p['UB']:6d}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="L0",
                        choices=["L0", "L1", "L2", "boundary", "coverage", "all"])
    parser.add_argument("--case", default=None, help="run only cases whose name contains this")
    args, _ = parser.parse_known_args()
    _CASE_FILTER[0] = args.case
    if args.level == "coverage":
        coverage_table()
        return
    checks = {
        "L0": run_L0,
        "L1": run_L1,
        "L2": run_L2,
        "boundary": run_boundary,
    }
    selected = list(checks.items()) if args.level == "all" else [(args.level, checks[args.level])]
    for key, run in selected:
        run()
        if key == "L0" and _CASE_FILTER[0] is None:
            run_write_coverage_check()
            print("[L0] write coverage PASS", flush=True)
        print(f"[{key}] PASS", flush=True)
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
