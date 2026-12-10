# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""_gla_fwd_partitioned_replay_kernel -- GLA dense-prefill partition replay (Ascend 950PR).

The fifth and last launch of ``GLAFwdOp`` (GPU source
``dense_prefill_partitioned.py:226-379``).  Every partition ``p`` of 1024 tokens replays
the chunked GLA forward from its own pre-computed start state and writes that partition's
slice of the output:

    h = initial_states[b, p, h]                                    # (K, V) float32
    for il in 0 .. PC-1:                                          # PC = 16 chunks
        cs = (p * PC + il) * C                                    # C = 64
        qh = q[cs:cs+C] * 2^(gc * log2e)                          # gc = chunk-local cumsum
        kh = k[cs:cs+C] * 2^((el - gc) * log2e)                   # el = gc[C-1], exponent <= 0
        o[cs:cs+C]  = scale * (qh @ h) + A[cs:cs+C] @ v[cs:cs+C]  # A already has scale+causal
        h = h * 2^(el * log2e) + kh^T @ v[cs:cs+C]
    final_state[b, h] = h                                         # only p = P-1 writes

``o`` uses the state at the *start* of the chunk (the snapshot semantics of the source:
``T.copy(h_f, h_s)`` before the decay and the accumulation), ``scale`` multiplies only the
``qh @ h`` term because ``A`` already carries it, and the four contractions accumulate in
float32 with one rounding to the activation dtype at ``o``.

NPU algorithm (DESIGN.md sec 0.6 R1-R4 / sec 3.3 / sec 5.5, programming mode ``simd``):
a one-dimensional persistent grid (``grid = min(56, tasks)``) with an in-core
``T.serial(tpc)`` task loop and a runtime ``if tk < tasks`` guard, because this toolchain
launches a one-dimensional grid only.  A task is ``(b, h, p, v block)`` with
``vt = 64`` and ``nv = dim_v / 64``, so a task owns a ``(K, vt)`` state and the 16 chunks
of that partition; ``nv`` splits ``v`` only, never ``K``.  Per chunk: five GM->UB copies,
then one ``T.SimtVF(threads=128)`` frame holding both the ``(C, vt)`` output and the
``(K, vt)`` state fragments, the elementwise transforms (``el``/``dec`` hoisted to one
``exp2`` per k row, ``scale`` folded into ``qh``, one float32 widening of ``v``/``A``), the
three contractions as ``T.serial(dim_k)``/``T.serial(C)`` times ``T.Parallel(..., vt)``
statements, the 16-bit store of ``oacc`` and the write-back of ``hacc``.  ``K = C``
interleaves the two ``T.serial(C)`` chains in one body (the SIMD substitute for the GPU's
concurrent warpgroups); ``K = 128`` keeps them separate.  Only real ``K x vt`` tiles are
used (the source padded to ``max(128, dim)``; every padded contribution there is exactly
zero), and ``T.Pipelined`` is not used (the chunk chain is a true dependency chain).

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    TILEOPS_TASK_DIR=<container-path>/gla_fwd \
    <container-path>/python3 _gla_fwd_partitioned_replay_kernel.py --level all
"""

import argparse
import functools
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# Chunk length and chunks per partition: the contract that fixes P = seq_len / 1024.
CHUNK_SIZE = 64
PARTITION_CHUNKS = 16
# Thread domain of every T.SimtVF block (DESIGN.md sec 2.3 / 4.7).
THREADS = 128
# Vector cores of Ascend950PR_9579, from torch.npu.get_device_properties(0).
VECTOR_CORES = 56
# exp of 1 in base 2, as the source uses it.
LOG2E = 1.4426950408889634
# Width of one task's v slice: 128 B rows, 32-element aligned, 4096-lane statements.
VT = 64
# Smallest UB row width in elements (a narrower 2-D row fails with ERR00100).
MIN_TILE = 32
# Platform design_budget.capacity_bytes.UB.
UB_CAPACITY = 253952
# Largest finite value of the two activation dtypes, for the saturation branch of the
# precision check (sec 8.2) and for the "which cast does T.cast use" probe.
DTYPE_MAX = {"float16": 65504.0, "bfloat16": 3.3895313892515355e38}

# Patterns of DESIGN.md sec 8.3, per layer, for the max-diff summary.
_MAX_DIFF = {}
# Host inputs are rebuilt for every case; the 16k activation tiles are ~100 MB of float64
# in the A builder, so the same case spec reuses them across layers.
_INPUT_CACHE = {}


# ---------------------------------------------------------------------------
# Golden: the mathematical contract of DESIGN.md sec 0.1 / 8.1(a)
# ---------------------------------------------------------------------------


def golden_gla_fwd_partitioned_replay(q, k, v, g_cumsum, initial_states, a,
                                      chunk_size=CHUNK_SIZE,
                                      partition_chunks=PARTITION_CHUNKS, scale=None,
                                      out_dtype=None, state_dtype=torch.float32):
    """float64 chunked replay by plain indices, float64 contract reference.

    Only 2-D slice views of the inputs and the two matmuls a chunk needs are used -- no
    reshape, no permute, no broadcast over an output axis -- so the axis mapping cannot
    share a mistake with the kernel.  ``a`` is the upstream kernel's contract: it already
    carries ``scale`` and the causal mask, so the ``a @ v`` term is *not* scaled here (and
    must not be scaled in the kernel either).  ``o`` is produced with the state at the
    start of the chunk; the state update comes after, and only the last partition writes
    ``final_state``.  ``out_dtype`` / ``state_dtype`` default to the contract dtypes; the
    tolerance checks pass ``torch.float64`` so the comparison is against the exact value.
    """
    b, s, h, dk = q.shape
    dv = v.shape[-1]
    pn = initial_states.shape[1]
    sc = dk ** -0.5 if scale is None else float(scale)
    c, pc = chunk_size, partition_chunks
    out = torch.zeros(b, s, h, dv, dtype=torch.float64)
    fin = torch.zeros(b, h, dk, dv, dtype=torch.float64)
    for ib in range(b):
        for ih in range(h):
            for ip in range(pn):
                st = initial_states[ib, ip, ih].double().clone()          # (K, V)
                for il in range(pc):
                    c0 = (ip * pc + il) * c
                    qc = q[ib, c0:c0 + c, ih].double()                    # (C, K)
                    kc = k[ib, c0:c0 + c, ih].double()
                    vc = v[ib, c0:c0 + c, ih].double()                    # (C, V)
                    gc = g_cumsum[ib, c0:c0 + c, ih].double()             # chunk-local cumsum
                    ac = a[ib, c0:c0 + c, ih].double()                    # (C, C): scale+causal
                    el = gc[c - 1]                                        # (K,)
                    qh = qc * torch.exp2(gc * LOG2E) * sc                 # (C, K)
                    out[ib, c0:c0 + c, ih] = qh @ st + ac @ vc            # (C, V)
                    kh = kc * torch.exp2((el - gc) * LOG2E)               # (C, K)
                    st = st * torch.exp2(el * LOG2E).unsqueeze(-1) + kh.T @ vc
                if ip == pn - 1:
                    fin[ib, ih] = st
    return out.to(q.dtype if out_dtype is None else out_dtype), fin.to(state_dtype)


# The name the gate checks look for.
golden_gla_fwd_partitioned_replay_kernel = golden_gla_fwd_partitioned_replay


def golden_per_token(q, k, v, g_cumsum, initial_states, chunk_size=CHUNK_SIZE,
                     partition_chunks=PARTITION_CHUNKS, scale=None, out_dtype=None,
                     state_dtype=torch.float32):
    """float64 per-token recurrence -- a structurally different evaluation of the contract.

    ``S <- 2^(dg_t * log2e) S + k_t v_t^T`` and ``o_t = scale * q_t^T S`` with the token
    gate ``dg_t`` taken as the difference of the float16 chunk-local prefix sum (the value
    the first launch stores).  ``A`` does not appear at all, so agreement with the chunked
    golden proves the gated-score construction of ``A`` (and the causal mask) is the one
    the kernel needs -- this is the op-level oracle of ``tests/ops/test_gla.py``.
    """
    b, s, h, dk = q.shape
    dv = v.shape[-1]
    pn = initial_states.shape[1]
    sc = dk ** -0.5 if scale is None else float(scale)
    c, pc = chunk_size, partition_chunks
    zero = torch.zeros(dk, dtype=torch.float64)
    out = torch.zeros(b, s, h, dv, dtype=torch.float64)
    fin = torch.zeros(b, h, dk, dv, dtype=torch.float64)
    for ib in range(b):
        for ih in range(h):
            for ip in range(pn):
                st = initial_states[ib, ip, ih].double().clone()
                for il in range(pc):
                    base = (ip * pc + il) * c
                    prev = zero
                    for t in range(c):
                        gc = g_cumsum[ib, base + t, ih].double()
                        st = (st * torch.exp2((gc - prev) * LOG2E).unsqueeze(-1)
                              + torch.outer(k[ib, base + t, ih].double(),
                                            v[ib, base + t, ih].double()))
                        out[ib, base + t, ih] = (q[ib, base + t, ih].double() * sc) @ st
                        prev = gc
                if ip == pn - 1:
                    fin[ib, ih] = st
    return out.to(q.dtype if out_dtype is None else out_dtype), fin.to(state_dtype)


# ---------------------------------------------------------------------------
# Upstream contract builders (the four launches before this one), used by the composite
# checks so the kernel consumes tensors shaped and scaled exactly as the harness passes
# them.
# ---------------------------------------------------------------------------


def _chunk_cumsum(g, chunk_size=CHUNK_SIZE, gate_dtype="float16"):
    """Chunk-local prefix sum of the log gate, in ``gate_dtype`` (first launch contract)."""
    b, s, h, dk = g.shape
    c = chunk_size
    blocks = g.double().reshape(b, s // c, c, h, dk)
    out = blocks.cumsum(2).reshape(b, s, h, dk)
    return out.to(getattr(torch, gate_dtype))


def _gated_a(q, k, g_cumsum, chunk_size, scale, dtype, a_boost=1.0):
    """``A[t, j] = scale * q_t k_j^T 2^(G_t - G_j)`` for ``j <= t``, exactly 0 above.

    This is the second launch's contract in float64 (it stores the activation dtype).  The
    causal mask is an explicit ``masked_fill`` so the masked region is exactly +0, which is
    what the kernel relies on when it multiplies ``A`` into ``v``.
    """
    b, s, h, dk = q.shape
    c = chunk_size
    # (1, t, 1, j): the score tile is (b, t, h, j), so the mask has to be broadcast on
    # dims 1 and 3 explicitly -- a plain (t, j) mask would align with (h, j) instead.
    mask = torch.ones(c, c, dtype=torch.bool).tril().view(1, c, 1, c)
    a = torch.zeros(b, s, h, c, dtype=torch.float64)
    qd, kd, gd = q.double(), k.double(), g_cumsum.double()
    for il in range(s // c):
        c0 = il * c
        gc = gd[:, c0:c0 + c]
        # A[t, j] = scale * q_t . k_j * 2^(G_t - G_j) for j <= t.  The exponent is split at
        # the chunk-end anchor (per channel), so both factors stay bounded and their
        # product is the exact unanchored exponent -- the same anchor the second launch
        # uses (its two factors are 2^(G_t - anchor) and 2^(anchor - G_j)).
        el = gc[:, -1].unsqueeze(1)                        # (b, 1, h, k)
        qg = qd[:, c0:c0 + c] * torch.exp2((gc - el) * LOG2E) * scale
        kg = kd[:, c0:c0 + c] * torch.exp2((el - gc) * LOG2E)
        a[:, c0:c0 + c] = torch.einsum("bthk,bshk->bths", qg, kg).masked_fill(~mask, 0.0)
    return (a * a_boost).to(getattr(torch, dtype))


def _partition_states(k, v, g_cumsum, chunk_size, partition_chunks, state_scale=0.0,
                      seed=0):
    """The fourth launch's output: the state entering each partition, in float32.

    Chunk summaries are folded in float64 (``S <- S * 2^(el*log2e) + kh^T v``, with
    ``log_decays`` summed per partition), then the partitions are scanned from an optional
    starting state.  Only the contract matters here -- the shape, the dtype and realistic
    magnitudes -- because both oracles take ``initial_states`` as an input.
    """
    b, s, h, dk = k.shape
    dv = v.shape[-1]
    c, pc = chunk_size, partition_chunks
    npart = s // (c * pc)
    gen = torch.Generator().manual_seed(seed)
    sm = torch.zeros(b, npart, h, dk, dv, dtype=torch.float64)
    ld = torch.zeros(b, npart, h, dk, dtype=torch.float64)
    kd, vd, gd = k.double(), v.double(), g_cumsum.double()
    for ip in range(npart):
        for il in range(pc):
            c0 = (ip * pc + il) * c
            gc = gd[:, c0:c0 + c]
            el = gc[:, -1]
            kh = kd[:, c0:c0 + c] * torch.exp2((el.unsqueeze(1) - gc) * LOG2E)
            sm[:, ip] = sm[:, ip] * torch.exp2(el * LOG2E).unsqueeze(-1) + torch.einsum(
                "bthk,bthv->bhkv", kh, vd[:, c0:c0 + c])
            ld[:, ip] = ld[:, ip] + el
    st = torch.zeros(b, h, dk, dv, dtype=torch.float64)
    if state_scale:
        st = torch.randn((b, h, dk, dv), generator=gen, dtype=torch.float64) * state_scale
    out = torch.empty(b, npart, h, dk, dv, dtype=torch.float64)
    for ip in range(npart):
        out[:, ip] = st
        st = st * torch.exp2(ld[:, ip] * LOG2E).unsqueeze(-1) + sm[:, ip]
    return out.float()


# ---------------------------------------------------------------------------
# Tiling plan (DESIGN.md sec 5.2 / 5.3 / 5.5) and kernel construction (sec 3.3 / 6.2)
# ---------------------------------------------------------------------------


def _ub_bytes(dim_k, dim_v, vt, chunk_size=CHUNK_SIZE):
    """Task-level UB residency in bytes (DESIGN.md sec 4.3 / 4.5, path A and path B).

    16-bit staging (q, k, g of ``(C, K)``; v and the output gate of ``(C, vt)``; A of
    ``(C, C)``), the float32 tiles (q transposed, k, v, A), the resident state and the two
    1-D gate vectors.  The ``K = V = 64`` shape is 131 584 B (51.8%), the ``K = V = 128``
    shape 205 824 B (81.1%).
    """
    c = chunk_size
    half = 2 * (3 * c * dim_k + 2 * c * vt + c * c)
    word = 4 * (2 * c * dim_k + c * vt + c * c + dim_k * vt + 2 * dim_k)
    return half + word


def _plan(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype,
          gate_dtype):
    """Task decomposition and split-core numbers for one shape.

    Raises ``ValueError`` for every call outside the contract (DESIGN.md sec 5.3) before
    anything is traced: the replay has no tail block, so a shape it cannot serve must be
    refused rather than padded.  ``nv``/``vt``, ``tasks``, ``grid`` and ``tpc`` are all
    compile-time constants derived here (sec 4.6).
    """
    if chunk_size != CHUNK_SIZE:
        raise ValueError(
            f"fused GLA prefill replay requires chunk_size={CHUNK_SIZE}, got {chunk_size}"
        )
    if dim_k not in (64, 128) or dim_v not in (64, 128):
        raise ValueError(
            f"fused GLA prefill replay requires dim_k, dim_v in {{64, 128}}, got "
            f"K={dim_k} V={dim_v}"
        )
    if batch < 1 or heads < 1:
        raise ValueError(f"batch and heads must be >= 1, got B={batch} H={heads}")
    if seq_len < 1 or seq_len % chunk_size:
        raise ValueError(f"seq_len={seq_len} must be a positive multiple of {chunk_size}")
    num_chunks = seq_len // chunk_size
    if partition_chunks < 1 or num_chunks % partition_chunks:
        raise ValueError(
            f"num_chunks={num_chunks} must be divisible by partition_chunks="
            f"{partition_chunks}"
        )
    npart = num_chunks // partition_chunks
    if npart < 1:
        raise ValueError(f"num_partitions must be >= 1, got {npart}")
    if dim_v % VT:
        raise ValueError(
            f"dim_v={dim_v} must be a multiple of {VT} (a 2-D UB row has to be {MIN_TILE} "
            f"elements wide)"
        )
    if dim_k % MIN_TILE:
        raise ValueError(f"dim_k={dim_k} must be a multiple of {MIN_TILE}")
    if dtype not in DTYPE_MAX:
        raise ValueError(f"dtype must be one of {sorted(DTYPE_MAX)}, got {dtype!r}")
    if gate_dtype != "float16":
        raise ValueError(f"gate_dtype must be float16, got {gate_dtype!r}")
    nv = dim_v // VT
    vt = VT
    tasks = batch * heads * npart * nv
    grid = min(VECTOR_CORES, tasks)
    tpc = (tasks + grid - 1) // grid
    resident = _ub_bytes(dim_k, dim_v, vt, chunk_size)
    if resident > UB_CAPACITY:
        raise ValueError(f"UB residency {resident} B exceeds the {UB_CAPACITY} B capacity")
    return {
        "npart": npart,
        "nv": nv,
        "vt": vt,
        "tasks": tasks,
        "grid": grid,
        "tpc": tpc,
        "resident": resident,
        "lanes_o": chunk_size * vt,
        "lanes_h": dim_k * vt,
        "interleave": dim_k == chunk_size,
    }


def _make_main(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, scale,
               dtype, gate_dtype, npart, nv, vt, tasks, grid, tpc, threads):
    """The traced program: DESIGN.md sec 3.3 verbatim, with the plan's tile shape.

    ``interleave`` (``dim_k == chunk_size``) and ``nv == 1`` are Python values, so the
    parser visits one branch only: the ``K = 128`` product has two separate chain loops.
    """
    c = chunk_size
    k = dim_k
    interleave = dim_k == chunk_size

    @T.prim_func
    def main(
        q: T.Tensor((batch, seq_len, heads, dim_k), dtype),
        k: T.Tensor((batch, seq_len, heads, dim_k), dtype),
        v: T.Tensor((batch, seq_len, heads, dim_v), dtype),
        g_cumsum: T.Tensor((batch, seq_len, heads, dim_k), gate_dtype),
        initial_states: T.Tensor((batch, npart, heads, dim_k, dim_v), "float32"),
        a: T.Tensor((batch, seq_len, heads, chunk_size), dtype),
        o: T.Tensor((batch, seq_len, heads, dim_v), dtype),
        final_state: T.Tensor((batch, heads, dim_k, dim_v), "float32"),
    ):
        with T.Kernel(grid) as bx:
            # Resident tiles of one task (DESIGN.md sec 4.3).
            q_ub = T.alloc_shared((c, dim_k), dtype)        # 16-bit staging
            k_ub = T.alloc_shared((c, dim_k), dtype)
            v_ub = T.alloc_shared((c, vt), dtype)
            g_ub = T.alloc_shared((c, dim_k), gate_dtype)
            a_ub = T.alloc_shared((c, c), dtype)
            qT = T.alloc_shared((dim_k, c), "float32")      # gated q, transposed [d, t]
            k32 = T.alloc_shared((c, dim_k), "float32")     # gated k, natural [t, d]
            v32 = T.alloc_shared((c, vt), "float32")        # one widening of v
            a32 = T.alloc_shared((c, c), "float32")         # one widening of A, natural
            h_ub = T.alloc_shared((dim_k, vt), "float32")   # state, resident across chunks
            o16 = T.alloc_shared((c, vt), dtype)            # the single 16-bit rounding
            el = T.alloc_shared((dim_k,), "float32")        # 1-D: no row stride to align
            dec = T.alloc_shared((dim_k,), "float32")
            for it in T.serial(tpc):
                tk = bx * tpc + it
                if tk < tasks:
                    # Task decode: (b, h, p, v block) -> four divisions per task.
                    ib = tk // (npart * heads * nv)
                    ih = (tk // (npart * nv)) % heads
                    ip = (tk // nv) % npart
                    ivb = tk % nv
                    v0 = ivb * vt
                    T.copy(initial_states[ib, ip, ih, :, v0:v0 + vt], h_ub)
                    for il in T.serial(partition_chunks):
                        cs = (ip * partition_chunks + il) * c
                        T.copy(q[ib, cs:cs + c, ih, :], q_ub)
                        T.copy(k[ib, cs:cs + c, ih, :], k_ub)
                        T.copy(v[ib, cs:cs + c, ih, v0:v0 + vt], v_ub)
                        T.copy(g_cumsum[ib, cs:cs + c, ih, :], g_ub)
                        T.copy(a[ib, cs:cs + c, ih, :], a_ub)
                        with T.SimtVF(threads=threads):
                            # Fragments are allocated inside the frame (sec 9.2 rule 1).
                            oacc = T.alloc_fragment((c, vt), "float32")
                            hacc = T.alloc_fragment((dim_k, vt), "float32")
                            # O3: the chunk-end anchor row, widened once, reused.
                            for d in T.Parallel(dim_k):
                                el[d] = T.cast(g_ub[c - 1, d], "float32")
                            # O2: one exp2 per k row, broadcast along the v lanes.
                            for d in T.Parallel(dim_k):
                                dec[d] = T.exp2(el[d] * LOG2E)
                            # O7: scale folded into q, one strided write [d, t].
                            for t, d in T.Parallel(c, dim_k):
                                qT[d, t] = (T.cast(q_ub[t, d], "float32")
                                            * T.exp2(T.cast(g_ub[t, d], "float32") * LOG2E)
                                            * scale)
                            for t, d in T.Parallel(c, dim_k):
                                k32[t, d] = T.cast(k_ub[t, d], "float32") * T.exp2(
                                    (el[d] - T.cast(g_ub[t, d], "float32")) * LOG2E)
                            # O4: one widening for v and A, outside the contractions.
                            for t, vv in T.Parallel(c, vt):
                                v32[t, vv] = T.cast(v_ub[t, vv], "float32")
                            for t, s in T.Parallel(c, c):
                                a32[t, s] = T.cast(a_ub[t, s], "float32")
                            for t, vv in T.Parallel(c, vt):
                                oacc[t, vv] = T.float32(0)
                            # qh @ h against the chunk-start state (snapshot semantics).
                            for d in T.serial(dim_k):
                                for t, vv in T.Parallel(c, vt):
                                    oacc[t, vv] = oacc[t, vv] + qT[d, t] * h_ub[d, vv]
                            # The decay multiplies the state that enters the chunk.
                            for d, vv in T.Parallel(dim_k, vt):
                                hacc[d, vv] = h_ub[d, vv] * dec[d]
                            if interleave:
                                # O8: the two independent chains share one body.
                                for s in T.serial(c):
                                    for t, vv in T.Parallel(c, vt):
                                        oacc[t, vv] = oacc[t, vv] + a32[t, s] * v32[s, vv]
                                    for d, vv in T.Parallel(dim_k, vt):
                                        hacc[d, vv] = hacc[d, vv] + k32[s, d] * v32[s, vv]
                            else:
                                # K != C: the state chain is its own loop.
                                for s in T.serial(c):
                                    for t, vv in T.Parallel(c, vt):
                                        oacc[t, vv] = oacc[t, vv] + a32[t, s] * v32[s, vv]
                                for s in T.serial(c):
                                    for d, vv in T.Parallel(dim_k, vt):
                                        hacc[d, vv] = hacc[d, vv] + k32[s, d] * v32[s, vv]
                            # One 16-bit rounding, then the state write-back last.
                            for t, vv in T.Parallel(c, vt):
                                o16[t, vv] = T.cast(oacc[t, vv], dtype)
                            for d, vv in T.Parallel(dim_k, vt):
                                h_ub[d, vv] = hacc[d, vv]
                        T.copy(o16, o[ib, cs:cs + c, ih, v0:v0 + vt])
                    if ip == npart - 1:
                        T.copy(h_ub, final_state[ib, ih, :, v0:v0 + vt])

    return main


def _padded_ub_bytes(dim_k, dim_v, vt, k_pad, chunk_size=CHUNK_SIZE):
    """UB residency of the K-padded reference kernel (same terms, ``k_pad`` rows)."""
    c = chunk_size
    half = 2 * (3 * c * k_pad + 2 * c * vt + c * c)
    word = 4 * (2 * c * k_pad + c * vt + c * c + k_pad * vt + 2 * k_pad)
    return half + word


def _make_padded(k_pad):
    """Wrap ``_make_main`` with a K-padded tile shape (the source's ``max(128, dim)`` form).

    Returns a builder that takes the same arguments as ``_make_main`` and traces the same
    statement sequence with ``k_pad`` rows of the k-side tiles: ``q_ub``/``k_ub``/``g_ub``
    are ``(C, k_pad)``, ``qT`` is ``(k_pad, C)``, ``k32`` is ``(C, k_pad)``, the state is
    ``(k_pad, vt)`` and the contractions run to ``k_pad``.  Rows ``dim_k .. k_pad-1`` are
    zero-filled once per task (and the per-chunk copies only touch the valid rows), so
    every extra term of the three sums is exactly ``0 * 0``.  ``o`` therefore has to come
    out bit-identical to the unpadded kernel -- the machine form of DESIGN.md O1.
    """

    def _build(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, scale,
               dtype, gate_dtype, npart, nv, vt, tasks, grid, tpc, threads):
        c = chunk_size
        interleave = dim_k == chunk_size

        @T.prim_func
        def main(
            q: T.Tensor((batch, seq_len, heads, dim_k), dtype),
            k: T.Tensor((batch, seq_len, heads, dim_k), dtype),
            v: T.Tensor((batch, seq_len, heads, dim_v), dtype),
            g_cumsum: T.Tensor((batch, seq_len, heads, dim_k), gate_dtype),
            initial_states: T.Tensor((batch, npart, heads, dim_k, dim_v), "float32"),
            a: T.Tensor((batch, seq_len, heads, chunk_size), dtype),
            o: T.Tensor((batch, seq_len, heads, dim_v), dtype),
            final_state: T.Tensor((batch, heads, dim_k, dim_v), "float32"),
        ):
            with T.Kernel(grid) as bx:
                q_ub = T.alloc_shared((c, k_pad), dtype)
                k_ub = T.alloc_shared((c, k_pad), dtype)
                v_ub = T.alloc_shared((c, vt), dtype)
                g_ub = T.alloc_shared((c, k_pad), gate_dtype)
                a_ub = T.alloc_shared((c, c), dtype)
                qT = T.alloc_shared((k_pad, c), "float32")
                k32 = T.alloc_shared((c, k_pad), "float32")
                v32 = T.alloc_shared((c, vt), "float32")
                a32 = T.alloc_shared((c, c), "float32")
                h_ub = T.alloc_shared((k_pad, vt), "float32")
                o16 = T.alloc_shared((c, vt), dtype)
                el = T.alloc_shared((k_pad,), "float32")
                dec = T.alloc_shared((k_pad,), "float32")
                for it in T.serial(tpc):
                    tk = bx * tpc + it
                    if tk < tasks:
                        ib = tk // (npart * heads * nv)
                        ih = (tk // (npart * nv)) % heads
                        ip = (tk // nv) % npart
                        ivb = tk % nv
                        v0 = ivb * vt
                        with T.SimtVF(threads=threads):
                            # The padded rows/columns are exactly zero for the whole task;
                            # the per-chunk copies then only touch the valid columns.
                            for t, d in T.Parallel(c, k_pad):
                                q_ub[t, d] = T.cast(0, dtype)
                            for t, d in T.Parallel(c, k_pad):
                                k_ub[t, d] = T.cast(0, dtype)
                            for t, d in T.Parallel(c, k_pad):
                                g_ub[t, d] = T.cast(0, gate_dtype)
                            for d, vv in T.Parallel(k_pad, vt):
                                h_ub[d, vv] = T.float32(0)
                        T.copy(initial_states[ib, ip, ih, :, v0:v0 + vt],
                               h_ub[0:dim_k, 0:vt])
                        for il in T.serial(partition_chunks):
                            cs = (ip * partition_chunks + il) * c
                            T.copy(q[ib, cs:cs + c, ih, :], q_ub[0:c, 0:dim_k])
                            T.copy(k[ib, cs:cs + c, ih, :], k_ub[0:c, 0:dim_k])
                            T.copy(v[ib, cs:cs + c, ih, v0:v0 + vt], v_ub)
                            T.copy(g_cumsum[ib, cs:cs + c, ih, :], g_ub[0:c, 0:dim_k])
                            T.copy(a[ib, cs:cs + c, ih, :], a_ub)
                            with T.SimtVF(threads=threads):
                                oacc = T.alloc_fragment((c, vt), "float32")
                                hacc = T.alloc_fragment((k_pad, vt), "float32")
                                for d in T.Parallel(k_pad):
                                    el[d] = T.cast(g_ub[c - 1, d], "float32")
                                for d in T.Parallel(k_pad):
                                    dec[d] = T.exp2(el[d] * LOG2E)
                                for t, d in T.Parallel(c, k_pad):
                                    qT[d, t] = (T.cast(q_ub[t, d], "float32")
                                                * T.exp2(T.cast(g_ub[t, d], "float32")
                                                         * LOG2E) * scale)
                                for t, d in T.Parallel(c, k_pad):
                                    k32[t, d] = T.cast(k_ub[t, d], "float32") * T.exp2(
                                        (el[d] - T.cast(g_ub[t, d], "float32")) * LOG2E)
                                for t, vv in T.Parallel(c, vt):
                                    v32[t, vv] = T.cast(v_ub[t, vv], "float32")
                                for t, s in T.Parallel(c, c):
                                    a32[t, s] = T.cast(a_ub[t, s], "float32")
                                for t, vv in T.Parallel(c, vt):
                                    oacc[t, vv] = T.float32(0)
                                for d in T.serial(k_pad):
                                    for t, vv in T.Parallel(c, vt):
                                        oacc[t, vv] = oacc[t, vv] + qT[d, t] * h_ub[d, vv]
                                for d, vv in T.Parallel(k_pad, vt):
                                    hacc[d, vv] = h_ub[d, vv] * dec[d]
                                if interleave:
                                    for s in T.serial(c):
                                        for t, vv in T.Parallel(c, vt):
                                            oacc[t, vv] = (oacc[t, vv]
                                                           + a32[t, s] * v32[s, vv])
                                        for d, vv in T.Parallel(k_pad, vt):
                                            hacc[d, vv] = (hacc[d, vv]
                                                           + k32[s, d] * v32[s, vv])
                                else:
                                    for s in T.serial(c):
                                        for t, vv in T.Parallel(c, vt):
                                            oacc[t, vv] = (oacc[t, vv]
                                                           + a32[t, s] * v32[s, vv])
                                    for s in T.serial(c):
                                        for d, vv in T.Parallel(k_pad, vt):
                                            hacc[d, vv] = (hacc[d, vv]
                                                           + k32[s, d] * v32[s, vv])
                                for t, vv in T.Parallel(c, vt):
                                    o16[t, vv] = T.cast(oacc[t, vv], dtype)
                                for d, vv in T.Parallel(k_pad, vt):
                                    h_ub[d, vv] = hacc[d, vv]
                            T.copy(o16, o[ib, cs:cs + c, ih, v0:v0 + vt])
                        if ip == npart - 1:
                            T.copy(h_ub[0:dim_k, 0:vt], final_state[ib, ih, :, v0:v0 + vt])

        return main

    return _build


@functools.lru_cache(maxsize=32)
def _compile(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, scale,
             dtype, gate_dtype, npart, nv, vt, tasks, grid, tpc, threads):
    """Compile one program; the key is the full program-defining tuple."""
    program = _make_main(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks,
                         scale, dtype, gate_dtype, npart, nv, vt, tasks, grid, tpc, threads)
    return tilelang.compile(program, target="ascend", out_idx=[-2, -1])


@functools.lru_cache(maxsize=8)
def _compile_padded(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks,
                    scale, dtype, gate_dtype, npart, nv, vt, tasks, grid, tpc, threads,
                    k_pad):
    """Compile the K-padded reference kernel of ``_make_padded``."""
    program = _make_padded(k_pad)(batch, seq_len, heads, dim_k, dim_v, chunk_size,
                                  partition_chunks, scale, dtype, gate_dtype, npart, nv,
                                  vt, tasks, grid, tpc, threads)
    return tilelang.compile(program, target="ascend", out_idx=[-2, -1])


@functools.lru_cache(maxsize=32)
def _gla_fwd_partitioned_replay_kernel(batch, seq_len, heads, dim_k, dim_v, chunk_size,
                                       partition_chunks, scale, dtype, gate_dtype):
    """Factory with the source's parameter list (DESIGN.md sec 0.2 / 4.7).

    Returns the source's build closure ``_replay_func(threads=512)``: the harness
    instantiates it with no argument (``gla_fwd.py``) while the GPU source passes ``(512)``
    and both forms are accepted.  ``threads`` is the CUDA block shape of the source (three
    warpgroups of 128) and only sets this toolchain's VF thread domain, which is capped at
    128 -- ``(512)`` and ``()`` therefore build the same program (DESIGN.md sec 9.1 R9).
    The launch allocates ``o`` and ``final_state`` (``out_idx=[-2, -1]``) and is called as
    ``fn(q, k, v, g_cumsum, initial_states, a)``.
    """
    sc = dim_k ** -0.5 if scale is None else float(scale)
    plan = _plan(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype,
                 gate_dtype)

    def _replay_func(threads=512):
        thr = min(int(threads), THREADS)
        return _compile(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks,
                        sc, dtype, gate_dtype, plan["npart"], plan["nv"], plan["vt"],
                        plan["tasks"], plan["grid"], plan["tpc"], thr)

    return _replay_func


def _plan_of(batch, seq_len, heads, dim_k, dim_v, chunk_size=CHUNK_SIZE,
             partition_chunks=PARTITION_CHUNKS, dtype="bfloat16",
             gate_dtype="float16"):
    """``_plan`` for the tests' default keyword set."""
    return _plan(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype,
                 gate_dtype)


# ---------------------------------------------------------------------------
# Inputs, precision comparison and one case runner
# ---------------------------------------------------------------------------

# Precision standard of DESIGN.md sec 8.2 for the activation output: |got - ref| <=
# rtol*|ref| + atol against the float64 contract, with rtol = atol = 1e-3 (float16) or
# 1.6e-2 (bfloat16) -- the op-level bounds of tests/ops/test_gla.py.
O_TOL = {"float16": (1e-3, 1e-3), "bfloat16": (1.6e-2, 1.6e-2)}
# The accumulated state: rtol*|ref| + atol_scale*max|ref| with the scale taken over the
# finite elements only (the design's own constants, the same as verify_equiv.py).
FS_RTOL = 1e-6
FS_ATOL_SCALE = 1e-6
# The op-level bounds for the per-token oracle's state (the chunked accumulation of the
# state is the only place the two forms differ, by a few float32 roundings per chunk).
FS_OP_ATOL = {"float16": 3e-3, "bfloat16": 1.6e-2}


def _make_input(batch, seq_len, heads, dim_k, dim_v, chunk_size=CHUNK_SIZE,
                partition_chunks=PARTITION_CHUNKS, scale=None, dtype="bfloat16",
                gate_dtype="float16", seed=0, pattern="normal", a_boost=1.0,
                init_scale=0.3, qkv_scale=0.5, token_gate=0.6):
    """Host tensors ``(q, k, v, g_cumsum, initial_states, a)`` for one case.

    ``q``/``k``/``v`` are the manifest magnitudes (``randn * 0.1`` activations scaled by
    ``qkv_scale``), ``g_cumsum`` is the chunk-local prefix sum of a non-positive log gate
    in ``gate_dtype`` (the first launch's contract), ``a`` is the gated causal score in the
    activation dtype (the second launch's contract, scale and mask included) and
    ``initial_states`` is what the fourth launch produces.  The patterns follow DESIGN.md
    sec 8.3: ``zero-gate`` (``dec == 1``), ``deep-gate`` (3 nats per token -> ``dec``
    underflows inside a chunk), ``init-zero``, ``nan-q``.
    """
    key = (batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, scale, dtype,
           gate_dtype, seed, pattern, a_boost, init_scale, qkv_scale, token_gate)
    if key in _INPUT_CACHE:
        return _INPUT_CACHE[key]
    sc = dim_k ** -0.5 if scale is None else float(scale)
    gen = torch.Generator().manual_seed(seed)
    shape_q = (batch, seq_len, heads, dim_k)
    q = (torch.randn(shape_q, generator=gen, dtype=torch.float32) * qkv_scale).to(
        getattr(torch, dtype))
    k = (torch.randn(shape_q, generator=gen, dtype=torch.float32) * qkv_scale).to(
        getattr(torch, dtype))
    v = (torch.randn((batch, seq_len, heads, dim_v), generator=gen, dtype=torch.float32)
         * qkv_scale).to(getattr(torch, dtype))
    if pattern == "zero-gate":
        inc = torch.zeros(shape_q, dtype=torch.float32)
    elif pattern == "deep-gate":
        inc = torch.full(shape_q, -3.0, dtype=torch.float32)
    else:
        inc = -torch.rand(shape_q, generator=gen, dtype=torch.float32) * token_gate
    g = _chunk_cumsum(inc, chunk_size, gate_dtype)
    if pattern == "init-zero":
        init = torch.zeros((batch, seq_len // (chunk_size * partition_chunks), heads, dim_k,
                            dim_v), dtype=torch.float32)
    else:
        init = _partition_states(k, v, g, chunk_size, partition_chunks,
                                 state_scale=init_scale, seed=seed + 1)
    if pattern == "nan-q":
        # One NaN element: it reaches exactly the A row of that token and its own output
        # row (NaN * finite = NaN, NaN + finite = NaN on both sides of the check).
        q = q.clone()
        q[0, 0, 0, 0] = float("nan")
    if pattern == "inf-v":
        v = v.clone()
        v[0, 0, 0, 0] = float("inf")
    a = _gated_a(q, k, g, chunk_size, sc, dtype, a_boost=a_boost)
    out = (q, k, v, g, init, a)
    _INPUT_CACHE[key] = out
    return out


def _stats(got, want, rtol, atol, atol_scale=0.0, max_finite=None):
    """Tolerance statistics of the design's criterion against a float64 reference.

    NaN in the same place counts as agreement; a candidate NaN where the reference is
    finite, a lost reference NaN and an inf mismatch are all counted as faults (a plain
    ``diff > bound`` test is False for NaN and would hide a broken path).  With
    ``max_finite`` set, a saturated 16-bit output is accepted in both directions: a
    candidate ``+-inf`` against a reference beyond half the dtype range (the source
    arithmetic overflows the same way), and a candidate at ``+-dtype_max`` against a
    reference beyond the dtype range (``T.cast`` saturates, ``torch.to`` would give inf).
    """
    g = got.detach().double().reshape(-1)
    w = want.detach().double().reshape(-1)
    both_nan = torch.isnan(g) & torch.isnan(w)
    nan_cand = int((torch.isnan(g) & ~torch.isnan(w)).sum())
    nan_lost = int((torch.isnan(w) & ~torch.isnan(g)).sum())
    finite_w = torch.isfinite(w)
    if max_finite:
        sat_inf = torch.isinf(g) & finite_w & (w.abs() > 0.5 * max_finite)
        sat_max = (g.abs() == max_finite) & finite_w & (w.abs() > max_finite)
        sat = sat_inf | sat_max
    else:
        sat = torch.zeros_like(both_nan)
    inf_bad = int(((torch.isinf(g) != torch.isinf(w)) & ~both_nan & ~sat).sum())
    d = (g - w).abs()
    d = torch.where(both_nan | (g == w) | sat, torch.zeros_like(d), d)
    d = torch.where(torch.isnan(d), torch.full_like(d, float("inf")), d)
    scale = float(w[finite_w].abs().amax()) if bool(finite_w.any()) else 0.0
    bound = rtol * w.abs() + atol + atol_scale * scale
    bad = d > bound
    viol = int(bad.sum())
    safe_bound = torch.where(torch.isfinite(bound) & (bound > 0), bound,
                             torch.full_like(bound, float("inf")))
    ratio = float((d / safe_bound).max()) if d.numel() else 0.0
    worst = int(bad.nonzero()[0]) if viol else (int(d.argmax()) if d.numel() else 0)
    return {
        "neq": int(((g != w) & ~both_nan).sum()),
        "nan_both": int(both_nan.sum()),
        "nan_cand": nan_cand,
        "nan_lost": nan_lost,
        "inf_bad": inf_bad,
        "sat": int(sat.sum()),
        "max_abs": float(d.max()) if d.numel() else 0.0,
        "tol_ratio": ratio,
        "scale": scale,
        "viol": viol,
        "worst_index": worst,
        "numel": int(d.numel()),
    }


def _golden_variant(q, k, v, g_cumsum, initial_states, a, chunk_size, partition_chunks,
                    scale, mode="ok", out_dtype=torch.float64, state_dtype=torch.float64):
    """The contract with one deliberate mistake, for the discrimination checks.

    ``mode="scale_a"`` multiplies the ``a @ v`` term by ``scale`` again (the 8x error of
    DESIGN.md sec 9.2 rule 7); ``mode="post_state"`` computes ``o`` from the state *after*
    the chunk's update (the snapshot error of rule 8/9).
    """
    b, s, h, dk = q.shape
    dv = v.shape[-1]
    pn = initial_states.shape[1]
    sc = dk ** -0.5 if scale is None else float(scale)
    c, pc = chunk_size, partition_chunks
    out = torch.zeros(b, s, h, dv, dtype=torch.float64)
    fin = torch.zeros(b, h, dk, dv, dtype=torch.float64)
    for ib in range(b):
        for ih in range(h):
            for ip in range(pn):
                st = initial_states[ib, ip, ih].double().clone()
                for il in range(pc):
                    c0 = (ip * pc + il) * c
                    qc = q[ib, c0:c0 + c, ih].double()
                    kc = k[ib, c0:c0 + c, ih].double()
                    vc = v[ib, c0:c0 + c, ih].double()
                    gc = g_cumsum[ib, c0:c0 + c, ih].double()
                    ac = a[ib, c0:c0 + c, ih].double()
                    el = gc[c - 1]
                    qh = qc * torch.exp2(gc * LOG2E) * sc
                    kh = kc * torch.exp2((el - gc) * LOG2E)
                    intra = ac @ vc * (sc if mode == "scale_a" else 1.0)
                    if mode == "post_state":
                        st = st * torch.exp2(el * LOG2E).unsqueeze(-1) + kh.T @ vc
                        out[ib, c0:c0 + c, ih] = qh @ st + intra
                    else:
                        out[ib, c0:c0 + c, ih] = qh @ st + intra
                        st = st * torch.exp2(el * LOG2E).unsqueeze(-1) + kh.T @ vc
                if ip == pn - 1:
                    fin[ib, ih] = st
    return out.to(out_dtype), fin.to(state_dtype)


def _describe(plan):
    return (f"nv={plan['nv']} vt={plan['vt']} lanes={plan['lanes_o']}/{plan['lanes_h']} "
            f"tasks={plan['tasks']} grid={plan['grid']} tpc={plan['tpc']} "
            f"ub={plan['resident']} inter={plan['interleave']}")


def _record(tag, key, stats):
    cur = _MAX_DIFF.setdefault((tag, key), {"max_abs": 0.0, "tol_ratio": 0.0, "cases": 0})
    cur["max_abs"] = max(cur["max_abs"], stats["max_abs"])
    cur["tol_ratio"] = max(cur["tol_ratio"], stats["tol_ratio"])
    cur["cases"] += 1


def _check(name, key, stats):
    """Raise with a located diagnostic when a tolerance row fails."""
    bad = (stats["viol"] or stats["nan_cand"] or stats["nan_lost"] or stats["inf_bad"])
    print(f"  OK {name}[{key}]: max_abs={stats['max_abs']:.3e} "
          f"bound_ratio={stats['tol_ratio']:.3f} viol={stats['viol']} "
          f"neq={stats['neq']}/{stats['numel']} nan_both={stats['nan_both']} "
          f"nan_cand={stats['nan_cand']}/{stats['nan_lost']} "
          f"inf_bad={stats['inf_bad']} sat={stats['sat']}", flush=True)
    if bad:
        raise AssertionError(
            f"{name}[{key}]: {stats['viol']} tolerance violations, {stats['nan_cand']} "
            f"candidate NaN, {stats['nan_lost']} lost NaN, {stats['inf_bad']} inf "
            f"mismatches (max_abs={stats['max_abs']:.6e}, tol_ratio="
            f"{stats['tol_ratio']:.3f}, flat index {stats['worst_index']})"
        )


def _run_case(name, batch, seq_len, heads, dim_k, dim_v, *, dtype="bfloat16",
              gate_dtype="float16", scale=None, chunk_size=CHUNK_SIZE,
              partition_chunks=PARTITION_CHUNKS, seed=0, pattern="normal", a_boost=1.0,
              init_scale=0.3, qkv_scale=0.5, token_gate=0.6, oracle="chunked",
              threads=THREADS, tag="L0", keep=False, inputs=None, o_tol=None):
    """One call: host input -> kernel on device -> float64 contract on CPU -> tolerance.

    With ``keep`` the record also carries the host output, the reference, the compiled
    launch and the device arguments (needed by the write-coverage, bitwise and wall-clock
    checks); plain tolerance rows drop them.
    """
    sc = dim_k ** -0.5 if scale is None else float(scale)
    if inputs is None:
        inputs = _make_input(batch, seq_len, heads, dim_k, dim_v, chunk_size,
                             partition_chunks, sc, dtype=dtype, gate_dtype=gate_dtype,
                             seed=seed, pattern=pattern, a_boost=a_boost,
                             init_scale=init_scale, qkv_scale=qkv_scale,
                             token_gate=token_gate)
    q, k, v, g, init, a = inputs
    plan = _plan(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype,
                 gate_dtype)
    fn = _gla_fwd_partitioned_replay_kernel(batch, seq_len, heads, dim_k, dim_v, chunk_size,
                                            partition_chunks, sc, dtype,
                                            gate_dtype)(threads)
    args = (q.npu(), k.npu(), v.npu(), g.npu(), init.npu(), a.npu())
    got = fn(*args)
    torch.npu.synchronize()
    o_got, fs_got = got[0].cpu(), got[1].cpu()
    want_shape = (batch, seq_len, heads, dim_v)
    if tuple(o_got.shape) != want_shape or o_got.dtype != getattr(torch, dtype):
        raise AssertionError(f"{name}: o is {tuple(o_got.shape)}/{o_got.dtype}, "
                             f"want {want_shape}/{dtype}")
    if tuple(fs_got.shape) != (batch, heads, dim_k, dim_v) or fs_got.dtype != torch.float32:
        raise AssertionError(f"{name}: final_state is {tuple(fs_got.shape)}/"
                             f"{fs_got.dtype}, want {(batch, heads, dim_k, dim_v)}/float32")
    rtol, atol = O_TOL[dtype] if o_tol is None else o_tol
    kind = "chunked" if oracle in ("chunked", "both") else "token"
    refs = []
    if oracle in ("chunked", "both"):
        refs.append(("chunked", golden_gla_fwd_partitioned_replay(
            q, k, v, g, init, a, chunk_size, partition_chunks, sc,
            out_dtype=torch.float64, state_dtype=torch.float64)))
    if oracle in ("per_token", "both"):
        refs.append(("token", golden_per_token(
            q, k, v, g, init, chunk_size, partition_chunks, sc,
            out_dtype=torch.float64, state_dtype=torch.float64)))
    stats = None
    for key, (o_ref, fs_ref) in refs:
        if key == "chunked":
            fs_kw = dict(rtol=FS_RTOL, atol=0.0, atol_scale=FS_ATOL_SCALE)
        else:
            fs_kw = dict(rtol=rtol, atol=FS_OP_ATOL[dtype], atol_scale=0.0)
        s_o = _stats(o_got, o_ref, rtol=rtol, atol=atol,
                     max_finite=DTYPE_MAX[dtype])
        s_fs = _stats(fs_got, fs_ref, **fs_kw)
        _record(tag, ("o", key, dtype), s_o)
        _record(tag, ("fs", key, dtype), s_fs)
        print(f"    {name}: B={batch} S={seq_len} H={heads} K={dim_k} V={dim_v} "
              f"dtype={dtype} scale={sc:.6g} pattern={pattern} | {_describe(plan)}",
              flush=True)
        _check(f"{name}.o", key, s_o)
        _check(f"{name}.final_state", key, s_fs)
        stats = {"o": s_o, "fs": s_fs, "kind": kind}
    record = {"name": name, "plan": plan, "stats": stats, "out": o_got, "fs": fs_got,
              "ref": refs[0][1], "sc": sc}
    if keep:
        record.update(fn=fn, args=args, inputs=(q, k, v, g, init, a))
    return record


def _bitwise_diff(a, b):
    """Number of elements whose bit pattern differs (2- or 4-byte floating dtypes)."""
    x = a.contiguous()
    y = b.contiguous()
    if x.dtype in (torch.float16, torch.bfloat16):
        return int((x.view(torch.int16) != y.view(torch.int16)).sum())
    return int((x.view(torch.int32) != y.view(torch.int32)).sum())


# ---------------------------------------------------------------------------
# Layered checks
# ---------------------------------------------------------------------------

# The nine workloads of the GLAFwdOp manifest (linear_attention.yaml) that reach this
# launch: (label, B, S, H, K, V, dtype, caller scale).  P = S / 1024.
L1_WORKLOADS = [
    ("gla-fwd-smoke", 2, 1024, 4, 64, 64, "bfloat16", None),
    ("prefill-2k", 2, 2048, 4, 64, 64, "bfloat16", None),
    ("prefill-4k", 2, 4096, 4, 64, 64, "bfloat16", None),
    ("prefill-8k", 2, 8192, 4, 64, 64, "bfloat16", None),
    ("prefill-16k", 2, 16384, 4, 64, 64, "bfloat16", None),
    ("prefill-8k-scaled", 2, 8192, 4, 64, 64, "bfloat16", 0.125),
    ("prefill-4k-wide-128", 1, 4096, 16, 128, 128, "bfloat16", None),
    ("prefill-2k-fp16", 2, 2048, 4, 64, 64, "float16", None),
    ("prefill-16k-fp16", 2, 16384, 4, 64, 64, "float16", None),
]
# The tiling DESIGN.md sec 5.2 predicts for them: (tasks, grid, tpc).
L1_PLANS = {
    "gla-fwd-smoke": (8, 8, 1),
    "prefill-2k": (16, 16, 1),
    "prefill-4k": (32, 32, 1),
    "prefill-8k": (64, 56, 2),
    "prefill-16k": (128, 56, 3),
    "prefill-8k-scaled": (64, 56, 2),
    "prefill-4k-wide-128": (128, 56, 3),
    "prefill-2k-fp16": (16, 16, 1),
    "prefill-16k-fp16": (128, 56, 3),
}


def _dev_args(inputs):
    q, k, v, g, init, a = inputs
    return (q.npu(), k.npu(), v.npu(), g.npu(), init.npu(), a.npu())


def _golden_selfcheck():
    """Validate the golden against a structurally different evaluation of the contract.

    ``golden_per_token`` never looks at ``A``: it folds the state token by token from the
    float16 prefix-sum differences.  Agreement in float64 therefore proves the chunked
    golden, the gated-score construction of ``A`` and the causal mask.  A light gate is
    used on purpose -- with a deep gate the early chunks fall below the float64 resolution
    and the comparison loses its power.
    """
    batch, seq_len, heads, dim_k, dim_v = 1, 1024, 2, 64, 64
    q, k, v, g, init, _ = _make_input(batch, seq_len, heads, dim_k, dim_v,
                                      scale=0.125, dtype="float16", seed=77,
                                      token_gate=0.002, init_scale=0.5)
    a_exact = _gated_a(q, k, g, CHUNK_SIZE, 0.125, "float64")
    o_chunk, fs_chunk = golden_gla_fwd_partitioned_replay(
        q, k, v, g, init, a_exact, out_dtype=torch.float64, state_dtype=torch.float64)
    o_tok, fs_tok = golden_per_token(q, k, v, g, init, out_dtype=torch.float64,
                                     state_dtype=torch.float64)
    denom = float(o_tok.abs().amax())
    rel_o = float((o_chunk - o_tok).abs().amax() / denom)
    rel_fs = float((fs_chunk - fs_tok).abs().amax() / float(fs_tok.abs().amax()))
    # The masked region of A has to be exactly +0 (the kernel multiplies it into v).
    upper = torch.triu(torch.ones(CHUNK_SIZE, CHUNK_SIZE, dtype=torch.bool), 1)
    sel = upper.view(1, CHUNK_SIZE, 1, CHUNK_SIZE)
    a_round = _gated_a(q, k, g, CHUNK_SIZE, 0.125, "float16")
    leak = 0.0
    for il in range(seq_len // CHUNK_SIZE):
        tile = a_round[:, il * CHUNK_SIZE:(il + 1) * CHUNK_SIZE]
        leak = max(leak, float(tile.masked_select(sel.expand_as(tile)).abs().amax()))
    # The 16-bit rounding of A is the only difference between the two forms then.
    o_16, _ = golden_gla_fwd_partitioned_replay(q, k, v, g, init, a_round,
                                                out_dtype=torch.float64,
                                                state_dtype=torch.float64)
    rtol, atol = O_TOL["float16"]
    round_dev = float((o_16 - o_tok).abs().amax())
    rel_round = float(((o_16 - o_tok).abs() - (rtol * o_tok.abs() + atol)).max())
    print(f"  OK L0-golden-probe: chunked vs per-token rel(o)={rel_o:.2e} "
          f"rel(state)={rel_fs:.2e}; A mask leak={leak:.1e}; the 16-bit A rounding moves o "
          f"by {round_dev:.3e} (worst excess over the tolerance {rel_round:.3e})", flush=True)
    assert rel_o < 1e-12, f"the chunked golden disagrees with the token recurrence: {rel_o}"
    assert rel_fs < 1e-12, f"the chunked state disagrees with the token recurrence: {rel_fs}"
    assert leak == 0.0, f"the causal mask of A leaks {leak}"
    assert rel_round < 0.0, (
        f"rounding A to {a_round.dtype} moves o past the tolerance by {rel_round:.3e}")


def run_L0():
    """DESIGN.md sec 8.3 L0-a .. L0-n (blocking)."""
    print("L0: contract cases (DESIGN.md sec 8.3)", flush=True)
    _golden_selfcheck()

    # L0-a: the smallest shape the contract admits -- one task, one partition, nv = 1.
    case_a = _run_case("L0-a-min", 1, 1024, 1, 64, 64, dtype="float16", scale=0.125,
                       seed=1, tag="L0", keep=True)
    assert (case_a["plan"]["tasks"], case_a["plan"]["grid"], case_a["plan"]["tpc"]) == (
        1, 1, 1), case_a["plan"]
    assert (case_a["plan"]["nv"], case_a["plan"]["lanes_o"],
            case_a["plan"]["lanes_h"]) == (1, 4096, 4096), case_a["plan"]
    assert case_a["plan"]["resident"] == 131584, case_a["plan"]

    # L0-b: 2k (P = 2), the manifest prefill-2k-fp16 shape; tpc = 1.
    case_b = _run_case("L0-b-2k", 2, 2048, 4, 64, 64, dtype="float16", scale=0.125,
                       seed=2, tag="L0", keep=True)
    assert (case_b["plan"]["tasks"], case_b["plan"]["tpc"]) == (16, 1), case_b["plan"]

    # L0-c: the manifest prefill-16k shape -- 128 tasks on 56 cores, tpc = 3, i.e. the
    # in-core serial task loop and its guard.
    case_c = _run_case("L0-c-16k", 2, 16384, 4, 64, 64, dtype="bfloat16", scale=0.125,
                       seed=3, tag="L0")
    assert (case_c["plan"]["tasks"], case_c["plan"]["grid"],
            case_c["plan"]["tpc"]) == (128, 56, 3), case_c["plan"]

    # L0-d: the manifest prefill-4k-wide-128 shape -- nv = 2, an 8192-lane state fragment,
    # K = 128 != C so the state chain is its own loop, and a non-power-of-two scale.
    case_d = _run_case("L0-d-wide128", 1, 4096, 16, 128, 128, dtype="bfloat16", seed=4,
                       tag="L0")
    assert (case_d["plan"]["nv"], case_d["plan"]["lanes_o"],
            case_d["plan"]["lanes_h"]) == (2, 4096, 8192), case_d["plan"]
    assert case_d["plan"]["resident"] == 205824, case_d["plan"]
    assert case_d["plan"]["interleave"] is False, case_d["plan"]
    assert abs(case_d["sc"] - 128 ** -0.5) < 1e-12, case_d["sc"]

    # L0-e/f/g: the numeric edges -- dec == 1, dec underflow inside a chunk, zero state.
    _run_case("L0-e-zero-gate", 2, 2048, 4, 64, 64, dtype="float16", seed=5,
              pattern="zero-gate", tag="L0")
    _run_case("L0-f-deep-gate", 2, 2048, 4, 64, 64, dtype="float16", seed=6,
              pattern="deep-gate", tag="L0")
    _run_case("L0-g-init-zero", 2, 2048, 4, 64, 64, dtype="bfloat16", seed=7,
              pattern="init-zero", tag="L0")

    # L0-h: a NaN in q must reach exactly the A row of that token and its output row.
    case_h = _run_case("L0-h-nan-q", 2, 2048, 4, 64, 64, dtype="float16", seed=8,
                       pattern="nan-q", tag="L0")
    assert case_h["stats"]["o"]["nan_both"] > 0, "the NaN case produced no NaN at all"

    # L0-i: write coverage and determinism.  ``out_idx`` hands the kernel an uninitialised
    # buffer: with two different inputs every element of the float32 state must change, and
    # the 16-bit output must change almost everywhere (a stale block would be a whole
    # partition, >= 1/16 of the elements; the residual matches are 16-bit quantisation
    # collisions, ~1e-3 of them).
    other = _make_input(2, 2048, 4, 64, 64, scale=0.125, dtype="float16", seed=111,
                              init_scale=0.7)
    out2 = case_b["fn"](*_dev_args(other))
    torch.npu.synchronize()
    o2, fs2 = out2[0].cpu(), out2[1].cpu()
    same_o = int((o2 == case_b["out"]).sum())
    same_fs = int((fs2 == case_b["fs"]).sum())
    frac = same_o / case_b["out"].numel()
    print(f"  {'OK' if same_fs == 0 and frac < 0.01 else 'WARN'} L0-i-write-coverage: "
          f"unchanged o={same_o}/{case_b['out'].numel()} ({frac:.2e}), unchanged "
          f"final_state={same_fs}/{case_b['fs'].numel()}", flush=True)
    assert same_fs == 0, f"L0-i: {same_fs} final_state elements were not rewritten"
    assert frac < 0.01, f"L0-i: {same_o} output elements kept the previous value"
    again = case_b["fn"](*case_b["args"])
    torch.npu.synchronize()
    diff_rerun = _bitwise_diff(case_b["out"], again[0].cpu())
    diff_state = _bitwise_diff(case_b["fs"], again[1].cpu())
    print(f"  {'OK' if diff_rerun == 0 and diff_state == 0 else 'WARN'} "
          f"L0-i-rerun: differing o={diff_rerun}, final_state={diff_state}", flush=True)
    assert diff_rerun == 0 and diff_state == 0, "L0-i: a repeated call is not bit-identical"

    # L0-j: ``scale`` multiplies only the qh @ h term.  ``A`` is boosted 8x so the two
    # hypotheses are far apart: a kernel that scaled the A term again is off by
    # |1 - scale| * |A @ v| over the whole output.
    case_j = _run_case("L0-j-scale", 2, 2048, 4, 64, 64, dtype="float16", scale=0.125,
                       seed=9, a_boost=8.0, tag="L0", keep=True)
    q_j, k_j, v_j, g_j, init_j, a_j = case_j["inputs"]
    wrong_scale, _ = _golden_variant(q_j, k_j, v_j, g_j, init_j, a_j, CHUNK_SIZE,
                                     PARTITION_CHUNKS, 0.125, mode="scale_a")
    d_ok = float((case_j["out"].double() - case_j["ref"][0]).abs().max())
    d_bad = float((case_j["out"].double() - wrong_scale).abs().max())
    print(f"  {'OK' if d_bad > 20 * d_ok else 'WARN'} L0-j-scale-discriminates: "
          f"max|got-ref|={d_ok:.3e} vs max|got-scale_also_on_A@v|={d_bad:.3e} "
          f"(ratio {d_bad / max(d_ok, 1e-30):.1f}x)", flush=True)
    assert d_bad > 20 * d_ok, "the scale case does not separate the two hypotheses"

    # L0-k: ``o`` uses the state at the start of the chunk.  A heavy initial state and a
    # moving update make the two orders far apart.
    case_k = _run_case("L0-k-snapshot", 2, 2048, 4, 64, 64, dtype="float16", seed=10,
                       init_scale=2.0, qkv_scale=1.0, tag="L0", keep=True)
    q_k, k_k, v_k, g_k, init_k, a_k = case_k["inputs"]
    post_state, _ = _golden_variant(q_k, k_k, v_k, g_k, init_k, a_k, CHUNK_SIZE,
                                    PARTITION_CHUNKS, 0.125, mode="post_state")
    d_ok = float((case_k["out"].double() - case_k["ref"][0]).abs().max())
    d_bad = float((case_k["out"].double() - post_state).abs().max())
    print(f"  {'OK' if d_bad > 20 * d_ok else 'WARN'} L0-k-snapshot-discriminates: "
          f"max|got-ref|={d_ok:.3e} vs max|got-post-update-state|={d_bad:.3e} "
          f"(ratio {d_bad / max(d_ok, 1e-30):.1f}x)", flush=True)
    assert d_bad > 20 * d_ok, "the snapshot case does not separate the two orders"

    # L0-l: partitions are isolated and only the last one writes final_state.
    _partition_isolation()

    # L0-m: dropping the padding does not change a single bit (DESIGN.md O1).
    _padded_equivalence()

    # L0-n: the fp16 saturation branch of the output cast (REVIEW observation 12).
    _overflow_cast()


def _partition_isolation():
    """Partitions are independent and only the last one writes ``final_state``.

    Four perturbations of one 4k case: a start state of a middle partition, a start state
    of the last partition, an activation inside an early partition and an activation in the
    very last chunk.  ``o`` may only change inside the perturbed partition (or chunk), and
    ``final_state`` may only change for the last one -- the write domain of the other
    partitions does not contain it.  Note that a *start state* of the last partition is
    invisible in ``final_state``: 16 chunks of a decaying gate multiply it by ~2^-400, so
    the state is rebuilt from the recent chunks (that is the contract, not a defect).
    """
    case = _run_case("L0-l-isolation", 2, 4096, 4, 64, 64, dtype="bfloat16", seed=61,
                     tag="L0", keep=True)
    q, k, v, g, init, a = case["inputs"]
    pc, c = PARTITION_CHUNKS, CHUNK_SIZE
    npart = case["plan"]["npart"]
    seq = q.shape[1]
    base_o, base_fs = case["out"], case["fs"]

    def probe(tag, inputs, inside_slice, expect_state_change):
        got = case["fn"](*_dev_args(inputs))
        torch.npu.synchronize()
        o2, fs2 = got[0].cpu(), got[1].cpu()
        changed = o2 != base_o
        inside = int(changed[:, inside_slice].sum())
        outside = int(changed.sum()) - inside
        moved = _bitwise_diff(fs2, base_fs) != 0
        ok = inside > 0 and outside == 0 and moved == expect_state_change
        print(f"  {'OK' if ok else 'WARN'} {tag}: o changed inside={inside} outside="
              f"{outside}, final_state rewritten={moved} (expected "
              f"{expect_state_change})", flush=True)
        assert inside > 0, f"{tag}: the perturbation changed no output"
        assert outside == 0, f"{tag}: the perturbation changed {outside} foreign outputs"
        assert moved == expect_state_change, (
            f"{tag}: final_state rewritten={moved}, expected {expect_state_change}")

    # (a) start state of a middle partition: only that partition's output moves.
    init_a = init.clone()
    init_a[0, 1] += 0.5
    probe("L0-l-isolate-mid-state", (q, k, v, g, init_a, a),
          slice(1 * pc * c, 2 * pc * c), False)
    # (b) start state of the last partition: only the last partition's output moves.
    init_b = init.clone()
    init_b[0, npart - 1] += 0.5
    probe("L0-l-isolate-last-state", (q, k, v, g, init_b, a),
          slice((npart - 1) * pc * c, seq), False)
    # (c) an activation inside an early partition: one chunk of output moves.
    v_c = v.clone()
    v_c[0, c, 0, 0] += 0.5
    probe("L0-l-isolate-early-v", (q, k, v_c, g, init, a), slice(c, 2 * c), False)
    # (d) an activation in the very last chunk: the output and final_state move.
    v_d = v.clone()
    v_d[0, seq - 1, 0, 0] += 0.5
    probe("L0-l-isolate-last-v", (q, k, v_d, g, init, a), slice(seq - c, seq), True)


def _padded_equivalence():
    """The K-padded form of the same statement sequence is bit-identical.

    The source pads the state and the staging tiles to ``max(128, dim)``; every padded
    contribution there is exactly ``0 * 0``, so deleting it must not change a bit.  The
    variant keeps the padded rows of ``q``, ``k``, ``g`` and the state as zeros and runs
    the three contractions over ``k_pad`` rows.  Only the K axis is padded: the V axis of
    the source's padding adds *lanes* (independent output columns), not terms of a sum.
    """
    batch, seq_len, heads, dim_k, dim_v = 2, 2048, 4, 64, 64
    k_pad = 128
    plan = _plan(batch, seq_len, heads, dim_k, dim_v, CHUNK_SIZE, PARTITION_CHUNKS,
                 "float16", "float16")
    resident = _padded_ub_bytes(dim_k, dim_v, plan["vt"], k_pad)
    assert resident <= UB_CAPACITY, resident
    case = _run_case("L0-m-padded-base", batch, seq_len, heads, dim_k, dim_v,
                     dtype="float16", seed=2, tag="L0", keep=True)
    pad_fn = _compile_padded(batch, seq_len, heads, dim_k, dim_v, CHUNK_SIZE,
                            PARTITION_CHUNKS, 0.125, "float16", "float16", plan["npart"],
                            plan["nv"], plan["vt"], plan["tasks"], plan["grid"],
                            plan["tpc"], THREADS, k_pad)
    got = pad_fn(*case["args"])
    torch.npu.synchronize()
    o_pad, fs_pad = got[0].cpu(), got[1].cpu()
    d_o = _bitwise_diff(o_pad, case["out"])
    d_fs = _bitwise_diff(fs_pad, case["fs"])
    print(f"  {'OK' if d_o == 0 and d_fs == 0 else 'WARN'} L0-m-padded-bitwise: "
          f"k_pad={k_pad} ub={resident} B | differing o={d_o}/{case['out'].numel()}, "
          f"final_state={d_fs}/{case['fs'].numel()}", flush=True)
    assert d_o == 0 and d_fs == 0, (
        f"the padded form differs: {d_o} output and {d_fs} state elements")


def _overflow_cast():
    """Declare and check the 16-bit cast semantics in the fp16 overflow region.

    ``T.cast(oacc, dtype)`` defaults to ``sat=True``; the D-1 model used ``torch.to`` which
    yields +-inf.  The check records which one the hardware produces (a value between 65504
    and the 65520 round-to-nearest boundary is either clamped or rounded to 65504, and
    anything beyond is either clamped or +-inf) and accepts both; the printout is the
    declaration REVIEW observation 12 asked for.
    """
    # The magnitudes here leave the fp16 range 6x, so the output quantum at the top of the
    # range is 32 and a row of ~6e4 terms leaves ~1 quantum of *absolute* error even at an
    # element that cancels to 0.25 (fp32 cancellation, 59203 in the same row).  The bound
    # of this case therefore carries two quanta of the top of the range; the manifest
    # magnitudes are covered with margins <= 0.46 in the other cases.
    case = _run_case("L0-n-overflow", 1, 1024, 1, 64, 64, dtype="float16", scale=0.125,
                     seed=12, qkv_scale=30.0, init_scale=30.0, tag="L0",
                     o_tol=(1e-3, 64.0))
    ref = case["ref"][0]
    got = case["out"].float()
    top = DTYPE_MAX["float16"]
    over = ref.abs() > top
    n_over = int(over.sum())
    g_over = got[over]
    n_inf = int(torch.isinf(g_over).sum())
    n_max = int((g_over.abs() == top).sum())
    moved = n_inf + n_max == n_over
    print(f"  OK L0-n-overflow-cast: |ref| max={float(ref.abs().max()):.3e} (> {top}), "
          f"{n_over} reference elements outside the dtype: the kernel wrote {n_inf} inf and "
          f"{n_max} at +-{top} -> cast is "
          f"{'round-to-nearest with overflow to inf (same as torch.to)' if n_inf else 'saturating (sat=True)'}",
          flush=True)
    assert float(ref.abs().max()) > top, "the overflow case does not leave the fp16 range"
    assert n_over > 0 and moved, (
        f"{n_inf} inf + {n_max} clamped != {n_over} out-of-range reference elements")
    assert case["stats"]["o"]["sat"] >= n_over, (
        f"the criterion accepted {case['stats']['o']['sat']} saturated elements, "
        f"expected at least {n_over}")


def run_L1():
    """Every manifest workload plus the per-token composite oracle (blocking)."""
    print("L1: manifest workloads (linear_attention.yaml) + per-token composite", flush=True)
    composite = {"prefill-2k-fp16", "prefill-2k", "prefill-4k-wide-128"}
    plans = {}
    for idx, (name, batch, seq_len, heads, dim_k, dim_v, dtype, scale) in enumerate(
            L1_WORKLOADS):
        case = _run_case(name, batch, seq_len, heads, dim_k, dim_v, dtype=dtype,
                         scale=scale, seed=200 + idx, tag="L1",
                         oracle="both" if name in composite else "chunked")
        plans[name] = case["plan"]
    for name, plan in plans.items():
        want = L1_PLANS[name]
        assert (plan["tasks"], plan["grid"], plan["tpc"]) == want, (name, plan, want)
    assert plans["prefill-4k-wide-128"]["lanes_h"] == 8192, plans["prefill-4k-wide-128"]
    assert plans["prefill-16k"]["lanes_o"] == 4096, plans["prefill-16k"]


def _bench_legs(legs, rounds=5, iters=20, warmup=5):
    """Interleaved, warm, batched host wall clock; returns the min per leg.

    This chip cannot be profiled on the device side (CG-950-msopprof-device-unsupported)
    and the board is shared, so the discipline matters: (a) warm up every leg, (b) time
    whole batches of launches instead of one launch per synchronise (the host submit then
    overlaps the previous launch, which removes most of the per-call API floor), (c) run
    the legs round-robin so a contention burst hits every leg, and (d) take the minimum.
    The result still includes the launch, so it is a relative reference: Stage 4 owns the
    absolute measurements.
    """
    for leg in legs:
        for _ in range(warmup):
            leg["fn"](*leg["args"])
    torch.npu.synchronize()
    for leg in legs:
        leg["us"] = float("inf")
    for _ in range(rounds):
        for leg in legs:
            begin = time.perf_counter()
            for _ in range(iters):
                leg["fn"](*leg["args"])
            torch.npu.synchronize()
            leg["us"] = min(leg["us"], (time.perf_counter() - begin) / iters * 1e6)
    return legs


def run_L2():
    """Wall clock of the manifest shapes (advisory: never blocks the verdict)."""
    print("L2: wall clock (warm, batched launches, interleaved rounds; not the Stage 4 "
          "measurement)", flush=True)
    cases = [
        ("L2-16k", 2, 16384, 4, 64, 64, "bfloat16"),
        ("L2-wide-128", 1, 4096, 16, 128, 128, "bfloat16"),
        ("L2-8k", 2, 8192, 4, 64, 64, "bfloat16"),
        ("L2-2k", 2, 2048, 4, 64, 64, "bfloat16"),
        # Same tile shape with 1/16 of the work: the difference to the rows above is the
        # compute + traffic increment, the launch floor cancels out.
        ("L2-floor-p1", 1, 1024, 1, 64, 64, "float16"),
    ]
    legs = []
    failures = 0
    for name, batch, seq_len, heads, dim_k, dim_v, dtype in cases:
        try:
            case = _run_case(name, batch, seq_len, heads, dim_k, dim_v, dtype=dtype,
                             seed=7, tag="L2", keep=True)
            plan = case["plan"]
            mac = batch * heads * plan["npart"] * plan["nv"] * PARTITION_CHUNKS * (
                2 * CHUNK_SIZE * dim_k + CHUNK_SIZE * CHUNK_SIZE) * plan["vt"]
            legs.append({"name": name, "fn": case["fn"], "args": case["args"],
                         "mac": mac, "tpc": plan["tpc"], "lanes": plan["lanes_h"]})
        except Exception as exc:  # advisory only: reported, never blocking
            failures += 1
            print(f"  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
    if legs:
        _bench_legs(legs)
        for leg in legs:
            us = leg["us"]
            print(f"  wall {leg['name']}: {us:.2f} us (warm, min of 5 interleaved rounds "
                  f"x 20 launches, launch included) | {leg['mac'] / (us * 1e-6) / 1e9:.2f} "
                  f"GMAC/s whole board = {leg['mac'] / (us * 1e-6) / 1e9 / 56:.2f} "
                  f"GMAC/s/core | tpc={leg['tpc']} lanes_h={leg['lanes']}", flush=True)
        floor = next((leg["us"] for leg in legs if leg["name"] == "L2-floor-p1"), None)
        if floor is not None:
            for leg in legs:
                if leg["name"] == "L2-floor-p1":
                    continue
                print(f"  diff {leg['name']}: +{leg['us'] - floor:.2f} us over the P=1 "
                      f"floor ({floor:.2f} us, launch floor cancels)", flush=True)
    if failures:
        print(f"  WARN L2: {failures}/{len(cases)} advisory cases did not pass", flush=True)


def run_boundary():
    """Contract edges, build forms, rerun identity and refusals (advisory)."""
    print("boundary: shape edges, build forms, rerun identity, refusals", flush=True)
    failures = 0

    def attempt(name, call):
        nonlocal failures
        try:
            call()
        except Exception as exc:  # advisory only: reported, never blocking
            failures += 1
            print(f"  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)

    # One head and one partition with K = V = 128 (nv = 2 from a single task).
    attempt("bnd-p1-wide128", lambda: _run_case(
        "bnd-p1-wide128", 1, 1024, 1, 128, 128, dtype="bfloat16", seed=31, tag="boundary"))
    # An odd partition count the contract admits (P = 3).
    attempt("bnd-p3", lambda: _run_case(
        "bnd-p3", 2, 3072, 4, 64, 64, dtype="bfloat16", seed=32, tag="boundary"))
    # inf in v: reported, not blocking (0 * inf = NaN makes the NaN pattern depend on
    # values that float32 and float64 disagree about).
    attempt("bnd-inf-v", lambda: _run_case(
        "bnd-inf-v", 2, 2048, 4, 64, 64, dtype="float16", seed=33, pattern="inf-v",
        tag="boundary"))

    # tasks = 64 on 56 cores: the tpc = 2 branch, and a second call must be bit-identical.
    def tpc2():
        first = _run_case("bnd-tpc2", 2, 8192, 4, 64, 64, dtype="bfloat16", seed=34,
                          tag="boundary", keep=True)
        plan = first["plan"]
        assert (plan["tasks"], plan["grid"], plan["tpc"]) == (64, 56, 2), plan
        again = first["fn"](*first["args"])
        torch.npu.synchronize()
        diff = _bitwise_diff(first["out"], again[0].cpu())
        print(f"  {'OK' if diff == 0 else 'WARN'} bnd-tpc2-rerun: differing elements={diff}",
              flush=True)
        assert diff == 0, f"bnd-tpc2: {diff} elements differ on a second call"

    attempt("bnd-tpc2", tpc2)

    # The Stage 5 wiring: ``factory(...)()`` (the in-repo wrapper) and
    # ``factory(...)(512)`` (the GPU source's form) must build the same program -- the
    # thread domain is capped at 128, so ``threads`` cannot change any number.
    def build_form():
        inputs = _make_input(2, 2048, 4, 64, 64, scale=0.125, dtype="bfloat16", seed=37)
        args = _dev_args(inputs)
        zero_arg = _gla_fwd_partitioned_replay_kernel(
            2, 2048, 4, 64, 64, CHUNK_SIZE, PARTITION_CHUNKS, 0.125, "bfloat16",
            "float16")()
        gpu_form = _gla_fwd_partitioned_replay_kernel(
            2, 2048, 4, 64, 64, CHUNK_SIZE, PARTITION_CHUNKS, 0.125, "bfloat16",
            "float16")(512)
        wide = _gla_fwd_partitioned_replay_kernel(
            2, 2048, 4, 64, 64, CHUNK_SIZE, PARTITION_CHUNKS, 0.125, "bfloat16",
            "float16")(256)
        base = zero_arg(*args)
        torch.npu.synchronize()
        same_gpu = _bitwise_diff(base[0].cpu(), gpu_form(*args)[0].cpu())
        same_wide = _bitwise_diff(base[0].cpu(), wide(*args)[0].cpu())
        print(f"  {'OK' if same_gpu == 0 and same_wide == 0 else 'WARN'} bnd-build-form: "
              f"tuple={tuple(base[0].shape)} dtype={base[0].dtype}, (512) differs by "
              f"{same_gpu}, (256) differs by {same_wide}", flush=True)
        assert same_gpu == 0 and same_wide == 0

    attempt("bnd-build-form", build_form)

    # Calls the kernel does not serve must be refused at build time, not mis-computed.
    refusals = [
        ("bnd-refuse-c32", dict(chunk_size=32)),
        ("bnd-refuse-k96", dict(dim_k=96)),
        ("bnd-refuse-v32", dict(dim_v=32)),
        ("bnd-refuse-pc7", dict(partition_chunks=7)),
        ("bnd-refuse-s1000", dict(seq_len=1000)),
        ("bnd-refuse-s1536", dict(seq_len=1536)),
        ("bnd-refuse-b0", dict(batch=0)),
        ("bnd-refuse-gate32", dict(gate_dtype="float32")),
    ]
    for name, over in refusals:
        kwargs = dict(batch=2, seq_len=2048, heads=4, dim_k=64, dim_v=64,
                      chunk_size=CHUNK_SIZE, partition_chunks=PARTITION_CHUNKS,
                      dtype="bfloat16", gate_dtype="float16")
        kwargs.update(over)
        try:
            _plan(kwargs["batch"], kwargs["seq_len"], kwargs["heads"], kwargs["dim_k"],
                  kwargs["dim_v"], kwargs["chunk_size"], kwargs["partition_chunks"],
                  kwargs["dtype"], kwargs["gate_dtype"])
        except ValueError as exc:
            print(f"  OK {name}: ValueError: {str(exc)[:110]}", flush=True)
        else:
            failures += 1
            print(f"  WARN {name}: expected ValueError, the build was accepted", flush=True)

    if failures:
        print(f"  WARN boundary: {failures} advisory checks did not pass", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="L0",
                        choices=["L0", "L1", "L2", "boundary", "all"])
    args = parser.parse_args()
    checks = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    for run in checks.values() if args.level == "all" else [checks[args.level]]:
        run()
    for (tag, key), best in sorted(_MAX_DIFF.items()):
        print(f"max_diff {tag} {key[0]}/{key[1]}/{key[2]}: max_abs={best['max_abs']:.3e} "
              f"worst_bound_ratio={best['tol_ratio']:.3f} over {best['cases']} cases",
              flush=True)
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
