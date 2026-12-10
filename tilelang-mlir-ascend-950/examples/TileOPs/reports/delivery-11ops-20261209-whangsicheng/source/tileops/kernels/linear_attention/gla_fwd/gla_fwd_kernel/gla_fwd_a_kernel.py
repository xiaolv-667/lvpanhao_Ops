# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""gla_fwd_a_kernel -- gated causal intra-chunk score matrix A (Ascend 950PR).

The migrated second of the five ``GLAFwdOp`` launches (GPU source
``dense_prefill_subchunk.py:28-165``).  For every ``(batch, head, 64-token chunk)``:

    A[b, c*C+i, h, j] = scale * sum_d q[b, c*C+i, h, d] * k[b, c*C+j, h, d]
                              * 2^((gc[b, c*C+i, h, d] - gc[b, c*C+j, h, d]) * log2e)
                                                                          for j <= i
    A[b, c*C+i, h, j] = 0                                                 for j >  i

``gc = g_cumsum`` is the float16 in-chunk prefix sum written by the previous launch
(``gla_precompute_g_kernel``) and the output keeps the ``q``/``k`` dtype.  The upper
triangle is written by *assignment* as exactly ``+0.0`` (not by a multiplication: the
downstream launch consumes A as ``A @ V`` and an ``inf * 0`` would become NaN), and the
whole tensor is written because ``out_idx=[-1]`` hands the kernel an uninitialised buffer.

NPU algorithm (DESIGN.md sec 0.6 R1-R4 / sec 5.5): one persistent block per vector core
(``grid = min(56, tasks)``), one task = (batch, head group, chunk).  The three input
tiles are one 3-D ``T.copy`` whose row width ``hg*dim_k*2`` is >= 512 B, then the ``hg``
heads of the task are handled by an in-core runtime serial frame.  Per head the anchor
factorisation ``2^(gc_i - gc_j) = 2^(gc_i - a) * 2^(a - gc_j)`` with ``a = gc[0]`` turns
the per-pair exponentials into one gated tile per side -- written directly in the
transposed ``[d, lane]`` layout so the contraction reads unit-stride rows -- and the
``64 x 64 x K`` contraction is one ``T.Parallel(64, 64)`` outer product per step of the
``T.serial(K)`` inner axis, accumulated in a fragment allocated *inside* the
``T.SimtVF`` frame (a fragment allocated outside it is rejected by this frontend).
A per-head guard ``span = max_d (gc[0,d] - gc[63,d]) * log2e`` selects the fast path
(``span < 120``, the source's ``BF16_SPLIT_EXP2_SPAN``); otherwise a 16-row band
fallback with an exact per-pair diagonal band runs, where both gated factors are <= 1.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH
(platform constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    <container-path>/python3 gla_fwd_a_kernel.py --level all
"""

import argparse
import functools
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# Chunk length: the semantic constant of the contract (A's last dim is the chunk).
CHUNK = 64
# Source sub-block height, kept as the fallback band (DESIGN.md sec 5.2).
BAND = 16
# Thread domain of every T.SimtVF block (DESIGN.md sec 2.3 / 5.2).
THREADS = 128
# Vector cores of Ascend950PR_9579, from torch.npu.get_device_properties(0).
VECTOR_CORES = 56
# exp of 1 in base 2, as the source uses it.
LOG2E = 1.4426950408889634
# The source's guard threshold (src/tileops/kernels/constants.py); bf16's 2^128 edge.
BF16_SPLIT_EXP2_SPAN = 120.0
# Task residency bound used when choosing the head group, and the UB capacity
# (platform design_budget.capacity_bytes.UB = 253952 B).
UB_RESIDENT_LIMIT = 200 * 1024
UB_CAPACITY = 253952
# Build identity only: the harness passes the source's build argument (gla_fwd.py).
A_BUILD_ARG = 64
# Prefill sentinel for the write-coverage cases (exactly representable in float16).
SENTINEL = 1234.0

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


# ---------------------------------------------------------------------------
# Golden: the mathematical contract of DESIGN.md sec 0.1 / 8.1
# ---------------------------------------------------------------------------


def _causal_mask(x, c):
    """Assignment-semantics causal mask: j <= i keeps ``x``, j > i is exactly +0.0.

    Not ``x * tril()``: a masked element whose intermediate value is inf/NaN would turn
    into ``0 * inf = NaN``, while the kernel assigns +0.0 there (DESIGN.md sec 8.1).
    """
    idx = torch.arange(c, dtype=x.dtype, device=x.device)
    return torch.where(idx[None, :] <= idx[:, None], x, torch.zeros_like(x))


def golden_gla_fwd_a(q, k, g_cumsum, scale, chunk_size=CHUNK):
    """Per-pair fp64 definition: (B,S,H,K) 16-bit -> (B,S,H,chunk_size) in q.dtype.

    ``a[i,j] = scale * sum_d q[i,d] k[j,d] 2^((gc[i,d]-gc[j,d])*log2e)`` for j <= i and
    exactly 0 otherwise, computed in fp64 and rounded to the output dtype once.  It is
    written from the contract only: no anchor, no transposed tile, no guard -- it does
    not reproduce the kernel's structure.
    """
    b, s, h, kd = q.shape
    c = chunk_size
    assert s % c == 0, "S must be a multiple of the chunk length"
    qq = q.detach().cpu().double().reshape(b, s // c, c, h, kd).permute(0, 1, 3, 2, 4)
    kk = k.detach().cpu().double().reshape(b, s // c, c, h, kd).permute(0, 1, 3, 2, 4)
    gg = g_cumsum.detach().cpu().double().reshape(b, s // c, c, h, kd).permute(0, 1, 3, 2, 4)
    out = torch.zeros(b, s // c, h, c, c, dtype=torch.float64)
    for i in range(c):
        diff = (gg[:, :, :, i, None, :] - gg) * LOG2E          # b,nc,h,j,d
        out[:, :, :, i] = ((qq[:, :, :, i, None, :] * kk) * torch.exp2(diff)).sum(-1)
    out = _causal_mask(out * scale, c)
    return out.permute(0, 1, 3, 2, 4).reshape(b, s, h, c).to(q.dtype)


def golden_gla_fwd_a_chunk(q, k, g_cumsum, scale, chunk_size=CHUNK):
    """Vectorised cross-check: one fp32 matrix product per chunk (allows ~1 ulp).

    The anchor is each ``(b, chunk, head)``'s own first row -- only to keep the
    intermediate magnitudes finite; the mathematical value is the same as the per-pair
    definition of ``golden_gla_fwd_a`` (DESIGN.md sec 8.1).
    """
    b, s, h, kd = q.shape
    c = chunk_size
    qq = q.detach().cpu().float().reshape(b, s // c, c, h, kd)
    kk = k.detach().cpu().float().reshape(b, s // c, c, h, kd)
    gg = g_cumsum.detach().cpu().float().reshape(b, s // c, c, h, kd)
    out = torch.empty(b, s // c, h, c, c, dtype=torch.float32)
    for bi in range(s // c):
        a = gg[:, bi, 0:1, :, :]                                # per chunk/head first row
        qg = (qq[:, bi] * torch.exp2((gg[:, bi] - a) * LOG2E) * scale).permute(0, 2, 1, 3)
        kg = (kk[:, bi] * torch.exp2((a - gg[:, bi]) * LOG2E)).permute(0, 2, 1, 3)
        out[:, bi] = _causal_mask(qg @ kg.transpose(-1, -2), c)
    # (b, nc, h, C, C) -> (b, nc, C, h, C): the chunk axis must be interleaved with the
    # token axis before the flat (B, S, H, C) reinterpretation (DESIGN.md sec 8.1 writes
    # this reshape without the permute, which scrambles every row after the first).
    return out.permute(0, 1, 3, 2, 4).reshape(b, s, h, c).to(q.dtype)


# The name the gate checks look for.
golden_gla_fwd_a_kernel = golden_gla_fwd_a


# ---------------------------------------------------------------------------
# Tiling plan (DESIGN.md sec 5.2 / 5.5) and kernel construction (sec 3.3 / 6.2)
# ---------------------------------------------------------------------------


def _ub_bytes(hg, dim_k, gate_dtype="float16"):
    """Task-level UB residency in bytes (the 8 buffers of DESIGN.md sec 4.5).

    ``gate_dtype`` takes part: ``g_ub`` follows the contract, so an fp32 gate would make
    the K=64 / hg=4 candidate 213252 B and must be refused (DESIGN.md sec 4.5).
    """
    gb = {"float16": 2, "bfloat16": 2, "float32": 4}[gate_dtype]
    return (
        2 * CHUNK * hg * dim_k * 2          # q_ub / k_ub (operator dtype, 16-bit)
        + CHUNK * hg * dim_k * gb           # g_ub (gate_dtype)
        + 2 * dim_k * CHUNK * 4             # qg / kg (fp32 transposed gated tiles)
        + CHUNK * CHUNK * 4                 # a32 (fallback UB accumulator)
        + CHUNK * hg * CHUNK * 2            # a_out (operator dtype staging)
        + dim_k * 4 + 4                     # anch + span_ub
    )


def _plan(batch, seq_len, heads, dim_k, chunk_size, gate_dtype="float16"):
    """Task decomposition and split-core numbers for one shape (DESIGN.md sec 5.5).

    Raises ``ValueError`` for every shape outside the contract: the chunk is fixed by A's
    last dim, ``seq_len`` must be a whole number of chunks, and a head group must reach
    the 512 B GM row width inside the UB residency bound.
    """
    if chunk_size != CHUNK:
        raise ValueError(f"chunk_size must be {CHUNK} (A's last dim is the chunk), got {chunk_size}")
    if seq_len % CHUNK:
        raise ValueError(f"seq_len={seq_len} must be a multiple of {CHUNK}")
    if batch < 1 or heads < 1 or dim_k < 1:
        raise ValueError(f"invalid shape B={batch} H={heads} K={dim_k}")
    nc = seq_len // CHUNK
    hg = 0
    for cand in (8, 4, 2, 1):
        if heads % cand:
            continue
        if cand * dim_k * 2 < 512:                      # GM row width of one strided row
            continue
        if _ub_bytes(cand, dim_k, gate_dtype) <= UB_RESIDENT_LIMIT:
            hg = cand
            break
    if hg == 0:
        raise ValueError(
            f"no head group fits the plan for K={dim_k}, H={heads}, "
            f"gate_dtype={gate_dtype}: hg=4 needs {_ub_bytes(4, dim_k, gate_dtype)} B "
            f"(> {UB_RESIDENT_LIMIT} B), and hg<=2 violates the 512 B GM row width"
        )
    resident = _ub_bytes(hg, dim_k, gate_dtype)
    if resident > UB_CAPACITY:
        raise ValueError(f"UB residency {resident} B exceeds {UB_CAPACITY} B")
    nhg = heads // hg
    tasks = batch * nhg * nc
    grid = min(VECTOR_CORES, tasks)
    tpc = (tasks + grid - 1) // grid
    return {
        "hg": hg,
        "nhg": nhg,
        "nc": nc,
        "tasks": tasks,
        "grid": grid,
        "tpc": tpc,
        "resident": resident,
    }


def _make_main(batch, seq_len, heads, dim_k, chunk_size, scale, dtype, gate_dtype,
               hg, nhg, nc, tasks, grid, tpc):
    """The traced program: DESIGN.md sec 3.3 / 6.2 with the plan's head group."""
    k_len = dim_k
    s_len = seq_len
    c_len = chunk_size
    nband = c_len // BAND

    @T.prim_func
    def main(
        q: T.Tensor((batch, s_len, heads, k_len), dtype),
        k: T.Tensor((batch, s_len, heads, k_len), dtype),
        g: T.Tensor((batch, s_len, heads, k_len), gate_dtype),
        a: T.Tensor((batch, s_len, heads, c_len), dtype),
    ):
        with T.Kernel(grid) as bx:
            # Resident tiles of one task: the three input tiles and the four working
            # buffers.  ``acc`` is not here: it is a fragment inside the VF frame.
            q_ub = T.alloc_shared((c_len, hg, k_len), dtype)
            k_ub = T.alloc_shared((c_len, hg, k_len), dtype)
            g_ub = T.alloc_shared((c_len, hg, k_len), gate_dtype)
            qg = T.alloc_shared((k_len, c_len), "float32")       # transposed, q side
            kg = T.alloc_shared((k_len, c_len), "float32")       # transposed, k side
            a_out = T.alloc_shared((c_len, hg, c_len), dtype)    # output staging (masked)
            a32 = T.alloc_shared((c_len, c_len), "float32")      # fallback accumulator
            anch = T.alloc_shared((k_len,), "float32")           # anchor row of the band
            span_ub = T.alloc_shared((1,), "float32")            # the guard scalar
            for it in T.serial(tpc):
                tk = bx * tpc + it
                if tk < tasks:
                    # Task decode (block scalars): batch, head group, chunk.
                    ib = tk // (nhg * nc)
                    ihg = (tk // nc) % nhg
                    ic = tk % nc
                    cs = ic * c_len
                    h0 = ihg * hg
                    T.copy(q[ib, cs : cs + c_len, h0 : h0 + hg, :], q_ub)
                    T.copy(k[ib, cs : cs + c_len, h0 : h0 + hg, :], k_ub)
                    T.copy(g[ib, cs : cs + c_len, h0 : h0 + hg, :], g_ub)
                    # Heads of the group: a runtime serial frame (hh is a PrimExpr; it is
                    # an IR index only, never a host-side constant).
                    for hh in range(hg):
                        # ---- guard: span = max_d (gc[0,d]-gc[C-1,d]) * log2e ----------
                        with T.SimtVF(threads=THREADS):
                            red = T.alloc_reducer((1,), "float32", op="max")
                            span_f = T.alloc_fragment((1,), "float32")
                            T.reducer_init(red)
                            for d in T.Parallel(k_len):
                                T.reducer_update(
                                    red[0],
                                    (T.cast(g_ub[0, hh, d], "float32")
                                     - T.cast(g_ub[c_len - 1, hh, d], "float32")) * LOG2E,
                                )
                            T.finalize_reducer(red, span_f)
                            for _ in T.Parallel(1):
                                span_ub[0] = span_f[0]
                            for d in T.Parallel(k_len):
                                anch[d] = T.cast(g_ub[0, hh, d], "float32")
                        # ---- fast path (span < 120): chunk anchor, full square ---------
                        if span_ub[0] < BF16_SPLIT_EXP2_SPAN:
                            with T.SimtVF(threads=THREADS):
                                # The accumulator must be allocated inside the VF frame:
                                # outside it the pointer is not __ubuf__ and the compile
                                # fails (TRAP-950-fragment-outside-vf).
                                acc = T.alloc_fragment((c_len, c_len), "float32")
                                for i, d in T.Parallel(c_len, k_len):
                                    qg[d, i] = (
                                        T.cast(q_ub[i, hh, d], "float32")
                                        * T.exp2((T.cast(g_ub[i, hh, d], "float32")
                                                  - anch[d]) * LOG2E)
                                        * T.float32(scale)
                                    )
                                for j, d in T.Parallel(c_len, k_len):
                                    kg[d, j] = (
                                        T.cast(k_ub[j, hh, d], "float32")
                                        * T.exp2((anch[d]
                                                  - T.cast(g_ub[j, hh, d], "float32"))
                                                 * LOG2E)
                                    )
                                for i, j in T.Parallel(c_len, c_len):
                                    acc[i, j] = T.float32(0)
                                for d in T.serial(k_len):                 # the inner-product axis
                                    for i, j in T.Parallel(c_len, c_len):  # 4096 lanes
                                        acc[i, j] = acc[i, j] + qg[d, i] * kg[d, j]
                                for i, j in T.Parallel(c_len, c_len):
                                    a_out[i, hh, j] = T.if_then_else(
                                        j <= i,
                                        T.cast(acc[i, j], dtype),
                                        T.cast(0, dtype),
                                    )
                        # ---- fallback (span >= 120): 16-row bands + exact diagonal -----
                        else:
                            for bi in range(nband):
                                nb = BAND * (bi + 1)
                                with T.SimtVF(threads=THREADS):
                                    for d in T.Parallel(k_len):
                                        anch[d] = T.cast(g_ub[bi * BAND, hh, d], "float32")
                                    for i, d in T.Parallel(c_len, k_len):
                                        if i < nb:
                                            qg[d, i] = (
                                                T.cast(q_ub[i, hh, d], "float32")
                                                * T.exp2((T.cast(g_ub[i, hh, d], "float32")
                                                          - anch[d]) * LOG2E)
                                                * T.float32(scale)
                                            )
                                    for j, d in T.Parallel(c_len, k_len):
                                        if j < nb:
                                            kg[d, j] = (
                                                T.cast(k_ub[j, hh, d], "float32")
                                                * T.exp2((anch[d]
                                                          - T.cast(g_ub[j, hh, d], "float32"))
                                                         * LOG2E)
                                            )
                                    for i, j in T.Parallel(c_len, c_len):
                                        a32[i, j] = T.float32(0)
                                    for d in T.serial(k_len):
                                        for i, j in T.Parallel(c_len, c_len):
                                            # Both sides are guarded: rows i >= nb were
                                            # never written into qg[d, i].
                                            if i < nb and j < nb:
                                                a32[i, j] = a32[i, j] + qg[d, i] * kg[d, j]
                                    # Diagonal band: exact per-pair exponent (always <= 0).
                                    # `* scale` is the same scalar factor as the fast path's
                                    # gated tile and is multiplied exactly once, inside the
                                    # accumulation; the masked cast below does not scale.
                                    for ii, jj in T.Parallel(BAND, BAND):
                                        a32[bi * BAND + ii, bi * BAND + jj] = T.float32(0)
                                    for d in T.serial(k_len):
                                        for ii, jj in T.Parallel(BAND, BAND):
                                            if jj <= ii:
                                                a32[bi * BAND + ii, bi * BAND + jj] = (
                                                    a32[bi * BAND + ii, bi * BAND + jj]
                                                    + T.cast(q_ub[bi * BAND + ii, hh, d],
                                                             "float32")
                                                    * T.cast(k_ub[bi * BAND + jj, hh, d],
                                                             "float32")
                                                    * T.exp2((T.cast(g_ub[bi * BAND + ii, hh, d],
                                                                     "float32")
                                                              - T.cast(g_ub[bi * BAND + jj, hh, d],
                                                                       "float32")) * LOG2E)
                                                    * T.float32(scale)
                                                )
                                with T.SimtVF(threads=THREADS):
                                    for i, j in T.Parallel(BAND, c_len):
                                        a_out[bi * BAND + i, hh, j] = T.if_then_else(
                                            j <= bi * BAND + i,
                                            T.cast(a32[bi * BAND + i, j], dtype),
                                            T.cast(0, dtype),
                                        )
                    T.copy(a_out, a[ib, cs : cs + c_len, h0 : h0 + hg, :])

    return main


@functools.lru_cache(maxsize=32)
def _compile(batch, seq_len, heads, dim_k, chunk_size, scale, dtype, gate_dtype,
             hg, nhg, nc, tasks, grid, tpc, build_args, build_kwargs):
    """Compile one (shape, scale, dtype) program; the build identity only widens the key."""
    del build_args, build_kwargs
    program = _make_main(batch, seq_len, heads, dim_k, chunk_size, scale, dtype,
                         gate_dtype, hg, nhg, nc, tasks, grid, tpc)
    return tilelang.compile(program, target="ascend", out_idx=[-1])


def gla_fwd_a_kernel(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    chunk_size: int,
    scale: float,
    dtype: str,
    gate_dtype: str = "float16",
):
    """Factory with the source's parameter list (DESIGN.md sec 10.3).

    Returns the source's build closure: the caller instantiates it with the harness's
    build argument (``factory(...)(64)``, or ``()``), and the compiled launch allocates
    ``a`` (``out_idx=[-1]``) and is called as ``fn(q, k, g_cumsum)``.  The build argument
    is an identity only -- the task loop is ``T.serial`` and two tile versions would need
    2 x 176 KiB > 248 KiB of UB (DESIGN.md sec 6.3).
    """
    plan = _plan(batch, seq_len, heads, dim_k, chunk_size, gate_dtype)  # refuse a bad shape
    hg, nhg, nc = plan["hg"], plan["nhg"], plan["nc"]
    tasks, grid, tpc = plan["tasks"], plan["grid"], plan["tpc"]
    scale = float(scale)

    def _fn(*build_args, **build_kwargs):
        return _compile(batch, seq_len, heads, dim_k, chunk_size, scale, dtype,
                        gate_dtype, hg, nhg, nc, tasks, grid, tpc,
                        len(build_args), tuple(sorted(build_kwargs.items())))

    return _fn


# ---------------------------------------------------------------------------
# Inputs and precision comparison
# ---------------------------------------------------------------------------


def _gate_increments(batch, nc, heads, dim_k, pattern, span_log2, gen):
    """Per-token gate decrements of every chunk, shape (b, nc, C, h, K)."""
    if pattern == "zero":
        return torch.zeros(batch, nc, CHUNK, heads, dim_k)
    if pattern == "flat":
        return torch.full((batch, nc, CHUNK, heads, dim_k), -0.1)
    if pattern in ("normal", "nan"):
        return -torch.rand(batch, nc, CHUNK, heads, dim_k, generator=gen) * 0.6
    if pattern == "wide":
        return -torch.rand(batch, nc, CHUNK, heads, dim_k, generator=gen) * 1.5
    if pattern in ("span", "span_noisy"):
        spans = span_log2 if isinstance(span_log2, (list, tuple)) else [span_log2]
        # `/ (C - 1)`: gc[0]-gc[C-1] spans C-1 increments, so this divisor makes the
        # nominal span reachable (verify_equiv.py revision v2, review item 3).
        base = torch.tensor(
            [-float(spans[ci % len(spans)]) / LOG2E / (CHUNK - 1) for ci in range(nc)]
        ).reshape(nc, 1, 1, 1)
        inc = base.expand(nc, CHUNK, heads, dim_k).clone()
        inc = inc.unsqueeze(0).expand(batch, nc, CHUNK, heads, dim_k).clone()
        if pattern == "span_noisy":
            inc = inc - torch.rand(batch, nc, CHUNK, heads, dim_k, generator=gen) * 0.05
        return inc
    raise ValueError(f"unknown gate pattern {pattern}")


def _make_input(batch, seq_len, heads, dim_k, dtype, seed=0, pattern="normal",
                span_log2=0.0, qk_scale=0.5):
    """Host input of the harness magnitudes plus the value-domain patterns of sec 8.3.

    ``g_cumsum`` is built the way the previous launch builds it: per-token decrements
    that are summed inside each chunk and rounded to float16 once.  ``pattern="span"``
    with a list of spans puts a different guard side in different chunks of one call.
    """
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    nc = seq_len // CHUNK
    shape = (batch, seq_len, heads, dim_k)
    if pattern == "saturate":
        # No cancellation anywhere: every product is the same large value, so the case
        # isolates "does the output saturate to inf consistently" (and the upper
        # triangle must stay +0.0 rather than becoming 0 * inf = NaN).
        q = torch.full(shape, float(qk_scale))
        k = torch.full(shape, float(qk_scale))
    else:
        q = torch.randn(shape, generator=gen) * qk_scale
        k = torch.randn(shape, generator=gen) * qk_scale
    inc = _gate_increments(batch, nc, heads, dim_k,
                           "zero" if pattern == "saturate" else pattern,
                           span_log2, gen)
    g_cumsum = inc.cumsum(2).reshape(batch, seq_len, heads, dim_k).to(torch.float16)
    if pattern == "nan":
        # A NaN in one q lane must reach exactly the outputs that contract over it.
        qf = q.reshape(batch, nc, CHUNK, heads, dim_k).clone()
        qf[:, :, 3, :, 5] = float("nan")
        q = qf.reshape(batch, seq_len, heads, dim_k)
    return q.to(dtype), k.to(dtype), g_cumsum


def _spans(g_cumsum):
    """The kernel's guard metric per (batch, chunk, head): max_d (gc[0,d]-gc[C-1,d])*log2e."""
    b, s, h, kd = g_cumsum.shape
    gc = g_cumsum.detach().float().reshape(b, s // CHUNK, CHUNK, h, kd)
    return ((gc[:, :, 0] - gc[:, :, CHUNK - 1]) * LOG2E).amax(-1)


def _stats(got, want, atol, rtol):
    """Exact-value and tolerance statistics; NaN positions count as equal.

    A candidate NaN where the reference is finite, and any inf/non-inf mismatch, count as
    violations (verify_equiv.py revision v2 -- a plain ``diff > bound`` test is False for
    NaN and would hide an overflowing path).
    """
    g = got.detach().float().reshape(-1)
    w = want.detach().float().reshape(-1)
    both_nan = torch.isnan(g) & torch.isnan(w)
    nan_cand = int((torch.isnan(g) & ~torch.isnan(w)).sum())
    inf_bad = int(((torch.isinf(g) != torch.isinf(w)) & ~both_nan).sum())
    d = (g - w).abs()
    # NaN==NaN and inf==inf (same sign) are agreement; -0.0 == +0.0 is left to the
    # separate upper-triangle bit check (the tolerance test only compares values).
    d = torch.where(both_nan | (g == w), torch.zeros_like(d), d)
    d = torch.where(torch.isnan(d), torch.full_like(d, float("inf")), d)
    neq = int(((g != w) & ~both_nan).sum())
    bound = atol + rtol * w.abs()
    tol_viol = int((d > bound).sum())
    return {
        "neq": neq,
        "max_abs": float(d.max()) if d.numel() else 0.0,
        "tol_viol": tol_viol,
        "nan_cand": nan_cand,
        "inf_bad": inf_bad,
        "numel": d.numel(),
    }


def _as_matrices(x):
    """(B, S, H, C) -> (B*nc*H, C, C): the chunk's A matrix with (i, j) as the last two axes.

    The (i, j) axes are *not* adjacent in the contract layout (the head axis sits between
    the token axis and j), so the token axis must be split into (chunk, i) and permuted
    before the flat reinterpretation.
    """
    b, s, h, c = x.shape
    return (x.detach().reshape(b, s // c, c, h, c)
            .permute(0, 1, 3, 2, 4).reshape(-1, c, c))


def _upper_tri_nonzero(out):
    """Count elements of the strict upper triangle whose bit pattern is not +0.0."""
    x = _as_matrices(out)
    c = x.shape[-1]
    idx = torch.arange(c)
    upper = idx[None, :] > idx[:, None]
    sel = x[:, upper]
    return int((sel.contiguous().view(torch.int16) != 0).sum())


def _diag_blocks(out, ref, atol, rtol):
    """Per 16x16 diagonal band: (max_abs, violations).  The `* scale` visible spot."""
    o = _as_matrices(out).float()
    r = _as_matrices(ref).float()
    c = o.shape[-1]
    rows = []
    for bi in range(c // BAND):
        sl = slice(bi * BAND, (bi + 1) * BAND)
        d = (o[:, sl, sl] - r[:, sl, sl]).abs()
        # Same normalisation as _stats: identical values (incl. +-inf) are agreement, and
        # a NaN residual must not be able to pass the `> bound` test.
        same = o[:, sl, sl] == r[:, sl, sl]
        d = torch.where(same, torch.zeros_like(d), d)
        d = torch.where(torch.isnan(d), torch.full_like(d, float("inf")), d)
        bound = atol + rtol * r[:, sl, sl].abs()
        rows.append((float(d.max()), int((d > bound).sum())))
    return rows


TOLERANCES = {
    torch.float16: (1e-3, 1e-3),
    torch.bfloat16: (1.6e-2, 1.6e-2),
}


def _describe(batch, seq_len, heads, dim_k, chunk_size=CHUNK):
    plan = _plan(batch, seq_len, heads, dim_k, chunk_size)
    return (
        f"hg={plan['hg']} nc={plan['nc']} tasks={plan['tasks']} grid={plan['grid']} "
        f"tpc={plan['tpc']} ub={plan['resident']}"
    )


def _run_case(name, batch, seq_len, heads, dim_k, dtype, *, seed=0, pattern="normal",
              span_log2=0.0, scale=0.125, expect_guard=None, qk_scale=0.5,
              pair_golden=None, tag="L0"):
    """One call: host input -> kernel on device -> golden on CPU -> tolerance check."""
    q, k, g = _make_input(batch, seq_len, heads, dim_k, dtype, seed=seed,
                          pattern=pattern, span_log2=span_log2, qk_scale=qk_scale)
    fn = gla_fwd_a_kernel(batch, seq_len, heads, dim_k, CHUNK, scale,
                          _TORCH_TO_TL[dtype], "float16")(A_BUILD_ARG)
    out = fn(q.to("npu"), k.to("npu"), g.to("npu")).cpu()
    torch.npu.synchronize()
    spans = _spans(g)
    span_min, span_max = float(spans.min()), float(spans.max())
    if pair_golden is None:
        # The per-pair fp64 golden is the contract; the chunk golden is the cheap
        # cross-check for the large shapes (DESIGN.md sec 8.1 cost note).  It cannot serve
        # a guard case: its own chunk anchor makes the k-side factor 2^span, which
        # overflows fp32 once span >= 128 (that is why the guard exists).
        pair_golden = (batch * (seq_len // CHUNK) * heads * CHUNK * CHUNK * dim_k <= 1e8
                       or span_max >= BF16_SPLIT_EXP2_SPAN)
    ref = (golden_gla_fwd_a if pair_golden else golden_gla_fwd_a_chunk)(q, k, g, scale)
    atol, rtol = TOLERANCES[dtype]
    stats = _stats(out, ref, atol, rtol)
    upper_bad = _upper_tri_nonzero(out)
    if expect_guard == "fast":
        assert span_max < BF16_SPLIT_EXP2_SPAN, f"{name}: span {span_max:.2f} is not on the fast side"
    elif expect_guard == "fallback":
        assert span_min >= BF16_SPLIT_EXP2_SPAN, f"{name}: span {span_min:.2f} did not fire the guard"
    elif expect_guard == "mixed":
        assert span_min < BF16_SPLIT_EXP2_SPAN <= span_max, f"{name}: spans {span_min:.2f}/{span_max:.2f}"
    diag = _diag_blocks(out, ref, atol, rtol) if span_max >= BF16_SPLIT_EXP2_SPAN else []
    print(
        f"  OK {name}: B={batch} S={seq_len} H={heads} K={dim_k} {str(dtype)[6:]} "
        f"scale={scale} pattern={pattern} | {_describe(batch, seq_len, heads, dim_k)} | "
        f"span=[{span_min:.1f},{span_max:.1f}] | max_abs={stats['max_abs']:.3e} "
        f"neq={stats['neq']}/{stats['numel']} tol_viol={stats['tol_viol']} "
        f"nan={stats['nan_cand']} inf_bad={stats['inf_bad']} upper_nonzero={upper_bad}"
        + (f" diag={['%.2e/%d' % d for d in diag]}" if diag else ""),
        flush=True,
    )
    if stats["tol_viol"] or stats["nan_cand"] or stats["inf_bad"]:
        index = int((out.float() - ref.float()).abs().reshape(-1).argmax())
        raise AssertionError(
            f"{tag} {name}: {stats['tol_viol']} elements exceed atol={atol}/rtol={rtol}, "
            f"{stats['nan_cand']} candidate NaN, {stats['inf_bad']} inf mismatch "
            f"(max_abs={stats['max_abs']:.6e}, flat index {index}, "
            f"got={out.float().reshape(-1)[index].item():.6e}, "
            f"ref={ref.float().reshape(-1)[index].item():.6e})"
        )
    if upper_bad:
        raise AssertionError(f"{tag} {name}: {upper_bad} upper-triangle elements are not +0.0")
    if any(v for _, v in diag):
        raise AssertionError(f"{tag} {name}: a diagonal 16x16 band exceeds the tolerance: {diag}")
    return stats["max_abs"]


def _run_case_into(name, batch, seq_len, heads, dim_k, dtype, *, seed=0, scale=0.125,
                   pattern="normal", span_log2=0.0, tag="L0"):
    """Write-coverage case (DESIGN.md sec 8.3 L0-g): caller-owned output, sentinel prefilled.

    The output is allocated by the caller (``out_idx=[]``) and prefilled with a value the
    operator never produces, so an unwritten element -- a skipped task, a wrong region
    endpoint or an uncovered upper triangle -- shows up as the sentinel.
    """
    q, k, g = _make_input(batch, seq_len, heads, dim_k, dtype, seed=seed,
                          pattern=pattern, span_log2=span_log2)
    split = _plan(batch, seq_len, heads, dim_k, CHUNK)
    program = _make_main(batch, seq_len, heads, dim_k, CHUNK, scale,
                         _TORCH_TO_TL[dtype], "float16",
                         split["hg"], split["nhg"], split["nc"], split["tasks"],
                         split["grid"], split["tpc"])
    fn = tilelang.compile(program, target="ascend", out_idx=[])
    sentinel = torch.full((batch, seq_len, heads, CHUNK), SENTINEL, dtype=dtype)
    out = sentinel.clone().to("npu")
    fn(q.to("npu"), k.to("npu"), g.to("npu"), out)
    torch.npu.synchronize()
    out = out.cpu()
    span_max = float(_spans(g).max())
    # Same golden rule as _run_case: the chunk form cannot serve a guard case.
    pair_golden = (batch * seq_len * heads <= 4096) or span_max >= BF16_SPLIT_EXP2_SPAN
    ref = (golden_gla_fwd_a if pair_golden else golden_gla_fwd_a_chunk)(q, k, g, scale)
    atol, rtol = TOLERANCES[dtype]
    stats = _stats(out, ref, atol, rtol)
    leftover = int((out == sentinel).sum())
    upper_bad = _upper_tri_nonzero(out)
    print(
        f"  OK {name}: B={batch} S={seq_len} H={heads} K={dim_k} {str(dtype)[6:]} | "
        f"{_describe(batch, seq_len, heads, dim_k)} | max_abs={stats['max_abs']:.3e} "
        f"neq={stats['neq']}/{stats['numel']} tol_viol={stats['tol_viol']} "
        f"sentinel_left={leftover} upper_nonzero={upper_bad}",
        flush=True,
    )
    if stats["tol_viol"] or leftover or upper_bad:
        raise AssertionError(
            f"{tag} {name}: {stats['tol_viol']} tolerance violations, {leftover} unwritten "
            f"sentinels, {upper_bad} non-zero upper-triangle elements"
        )
    return stats["max_abs"]


# ---------------------------------------------------------------------------
# Layered checks
# ---------------------------------------------------------------------------


def run_L0():
    """DESIGN.md sec 8.3 L0-a .. L0-g (blocking)."""
    print("L0: contract cases (DESIGN.md sec 8.3)", flush=True)
    # L0-a: tasks=32 < 56 (the "no adaptation" branch, tpc=1), hg=4, fast path.
    _run_case("L0-a", 2, 1024, 4, 64, torch.bfloat16, seed=1, expect_guard="fast")
    # L0-b: K=128 -> hg=2 (512 B row), NHG=8, the 192 KiB residency branch.
    _run_case("L0-b", 1, 4096, 16, 128, torch.bfloat16, seed=2, expect_guard="fast")
    # L0-c: both operator dtypes (the output dtype follows q/k).
    _run_case("L0-c1", 2, 2048, 4, 64, torch.float16, seed=3, expect_guard="fast")
    _run_case("L0-c2", 2, 2048, 4, 64, torch.bfloat16, seed=4, expect_guard="fast")
    # L0-d: tasks=256, tpc=5 -> 24 guarded task slots (the tail guard).
    _run_case("L0-d", 2, 8192, 4, 64, torch.bfloat16, seed=5, expect_guard="fast")
    # L0-e: the guard, both sides, with the threshold's upper band and scale variation.
    #   118 stays on the fast path; 121 / 128 / 140 fire it; 128 is the first span where
    #   the fast path overflows in fp32 (verify_equiv.py), so the fallback must carry it.
    _run_case("L0-e1-span118", 1, 256, 4, 64, torch.float16, seed=11, pattern="span",
              span_log2=118.0, expect_guard="fast")
    _run_case("L0-e2-span121", 1, 256, 4, 64, torch.float16, seed=12, pattern="span",
              span_log2=121.0, expect_guard="fallback")
    _run_case("L0-e3-span128", 1, 256, 4, 64, torch.float16, seed=13, pattern="span",
              span_log2=128.0, expect_guard="fallback")
    _run_case("L0-e4-span140", 1, 256, 4, 64, torch.float16, seed=14, pattern="span",
              span_log2=140.0, expect_guard="fallback")
    _run_case("L0-e5-noisy121", 1, 256, 4, 64, torch.float16, seed=15, pattern="span_noisy",
              span_log2=121.0, expect_guard="fallback")
    _run_case("L0-e6-scale1", 1, 256, 4, 64, torch.bfloat16, seed=16, pattern="span",
              span_log2=140.0, scale=1.0, expect_guard="fallback")
    _run_case("L0-e7-scalehalf", 1, 256, 4, 64, torch.float16, seed=17, pattern="span",
              span_log2=140.0, scale=0.5, expect_guard="fallback")
    # L0-e8: one call with both guard sides in different chunks (the branch is per head,
    # and the two arms write the same staging buffer).
    _run_case("L0-e8-mixed", 1, 512, 4, 64, torch.float16, seed=18, pattern="span",
              span_log2=[10.0, 140.0], expect_guard="mixed")
    # L0-f: value domains -- zero gate (a pure scale*QK^T), -0.0 gate, NaN in q, and a
    #       q.k large enough to saturate float16.
    _run_case("L0-f1-zerogate", 2, 256, 4, 64, torch.float16, seed=21, pattern="zero")
    _run_case("L0-f2-neggate", 2, 256, 4, 64, torch.float16, seed=22, pattern="wide")
    _run_case("L0-f3-nan", 2, 256, 4, 64, torch.float16, seed=23, pattern="nan")
    # A above the float16 maximum: every kept element saturates to inf on both sides, and
    # the masked half must stay exactly +0.0 (a masked *multiplication* would give NaN).
    _run_case("L0-f4-saturate-inf", 2, 256, 4, 64, torch.float16, seed=24,
              pattern="saturate", qk_scale=32.0, scale=1.0)
    # Just below the maximum: finite, no cancellation, exact agreement expected.
    _run_case("L0-f5-near-max", 2, 256, 4, 64, torch.float16, seed=24,
              pattern="saturate", qk_scale=31.0, scale=1.0)
    # L0-g: write coverage on a sentinel-prefilled caller-owned output.
    _run_case_into("L0-g-sentinel", 2, 512, 4, 64, torch.bfloat16, seed=25)


# Every workload of the GLAFwdOp manifest (linear_attention.yaml) that reaches this kernel.
L1_WORKLOADS = [
    ("gla-fwd-smoke", 2, 1024, 4, 64, torch.bfloat16, 0.125),
    ("prefill-2k", 2, 2048, 4, 64, torch.bfloat16, 0.125),
    ("prefill-4k", 2, 4096, 4, 64, torch.bfloat16, 0.125),
    ("prefill-8k", 2, 8192, 4, 64, torch.bfloat16, 0.125),
    ("prefill-16k", 2, 16384, 4, 64, torch.bfloat16, 0.125),
    ("prefill-8k-scaled", 2, 8192, 4, 64, torch.bfloat16, 0.125),
    ("prefill-4k-wide-128", 1, 4096, 16, 128, torch.bfloat16, 128 ** -0.5),
    ("prefill-2k-fp16", 2, 2048, 4, 64, torch.float16, 0.125),
    ("prefill-16k-fp16", 2, 16384, 4, 64, torch.float16, 0.125),
]


def run_L1():
    """Every manifest workload (blocking), against the rule-of-three golden."""
    print("L1: manifest workloads", flush=True)
    for name, batch, seq_len, heads, dim_k, dtype, scale in L1_WORKLOADS:
        _run_case(name, batch, seq_len, heads, dim_k, dtype, seed=100 + seq_len,
                  scale=scale, pair_golden=False, tag="L1")


def _bench(fn, args, iters=20, warmup=5):
    """Warm, repeated wall clock (the first run of an idle device is up to 2.8x off)."""
    for _ in range(warmup):
        fn(*args)
    torch.npu.synchronize()
    best = float("inf")
    for _ in range(3):
        begin = time.perf_counter()
        for _ in range(iters):
            fn(*args)
        torch.npu.synchronize()
        best = min(best, (time.perf_counter() - begin) / iters)
    return best


def run_L2():
    """Large shapes with the vectorised golden plus a wall-clock reference (advisory)."""
    print("L2: large shapes, wall clock only (not the Stage 4 measurement)", flush=True)
    cases = [
        ("L2-16k", 2, 16384, 4, 64, torch.bfloat16, 0.125),
        ("L2-wide-128", 1, 4096, 16, 128, torch.bfloat16, 128 ** -0.5),
        ("L2-8k-fp16", 2, 8192, 4, 64, torch.float16, 0.125),
    ]
    failures = 0
    for name, batch, seq_len, heads, dim_k, dtype, scale in cases:
        try:
            q, k, g = _make_input(batch, seq_len, heads, dim_k, dtype, seed=7)
            fn = gla_fwd_a_kernel(batch, seq_len, heads, dim_k, CHUNK, scale,
                                  _TORCH_TO_TL[dtype], "float16")(A_BUILD_ARG)
            args = (q.to("npu"), k.to("npu"), g.to("npu"))
            out = fn(*args).cpu()
            ref = golden_gla_fwd_a_chunk(q, k, g, scale)
            atol, rtol = TOLERANCES[dtype]
            stats = _stats(out, ref, atol, rtol)
            us = _bench(fn, args) * 1e6
            moved = (3 * batch * seq_len * heads * dim_k * 2
                     + batch * seq_len * heads * CHUNK * 2)
            print(
                f"  OK {name}: B={batch} S={seq_len} H={heads} K={dim_k} {str(dtype)[6:]} | "
                f"{_describe(batch, seq_len, heads, dim_k)} | chunk_golden "
                f"max_abs={stats['max_abs']:.3e} tol_viol={stats['tol_viol']} | "
                f"wall={us:.1f} us ({moved / (us * 1e-6) / 1e12:.2f} TB/s, launch included)",
                flush=True,
            )
        except Exception as exc:  # advisory only: reported, never blocking
            failures += 1
            print(f"  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
    if failures:
        print(f"  WARN L2: {failures}/{len(cases)} advisory cases did not pass", flush=True)


def run_boundary():
    """Contract edges: shape edges, guard reuse across tasks, refusals (advisory)."""
    print("boundary: shape edges, guard reuse, refusals", flush=True)
    failures = 0

    def attempt(name, call):
        nonlocal failures
        try:
            call()
        except Exception as exc:  # advisory only: reported, never blocking
            failures += 1
            print(f"  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)

    # One chunk (nc=1) and a head group reached through the UB bound (H=8 -> hg=4).
    attempt("bnd-single-chunk", lambda: _run_case(
        "bnd-single-chunk", 2, 64, 4, 64, torch.bfloat16, seed=31, tag="boundary"))
    attempt("bnd-h8", lambda: _run_case(
        "bnd-h8", 2, 512, 8, 64, torch.bfloat16, seed=32, tag="boundary"))
    # The fallback path reused across tasks of one core (tpc=2, both guard sides).
    attempt("bnd-guard-multitask", lambda: _run_case(
        "bnd-guard-multitask", 2, 2048, 4, 64, torch.float16, seed=33, pattern="span",
        span_log2=[140.0, 10.0], expect_guard="mixed", tag="boundary"))
    # K=128 with the guard firing (hg=2 path) and sentinel coverage on the same branch.
    attempt("bnd-guard-128", lambda: _run_case(
        "bnd-guard-128", 1, 1024, 16, 128, torch.bfloat16, seed=34, pattern="span",
        span_log2=140.0, expect_guard="fallback", tag="boundary"))
    attempt("bnd-sentinel-128", lambda: _run_case_into(
        "bnd-sentinel-128", 1, 512, 16, 128, torch.bfloat16, seed=35, tag="boundary"))

    # Determinism: a multi-task core must give bit-identical results on a rerun (the
    # loop-carried UB reuse and the two guard arms must be ordered per iteration).
    try:
        q, k, g = _make_input(2, 2048, 4, 64, torch.float16, seed=36, pattern="span",
                              span_log2=[140.0, 10.0])
        fn = gla_fwd_a_kernel(2, 2048, 4, 64, CHUNK, 0.125, "float16", "float16")(A_BUILD_ARG)
        args = (q.to("npu"), k.to("npu"), g.to("npu"))
        first = fn(*args).cpu()
        second = fn(*args).cpu()
        torch.npu.synchronize()
        diff = int((first.view(torch.int16) != second.view(torch.int16)).sum())
        print(f"  {'OK' if diff == 0 else 'WARN'} bnd-rerun-identical: differing "
              f"elements={diff}/{first.numel()}", flush=True)
        if diff:
            failures += 1
    except Exception as exc:  # advisory only
        failures += 1
        print(f"  WARN bnd-rerun-identical: {type(exc).__name__}: {str(exc)[:300]}", flush=True)

    # Calls the kernel does not serve must be refused at build time, not mis-computed.
    refusals = [
        ("bnd-refuse-s3000", dict(batch=2, seq_len=3000, heads=4, dim_k=64)),
        ("bnd-refuse-s257", dict(batch=1, seq_len=257, heads=16, dim_k=128)),
        ("bnd-refuse-chunk32", dict(batch=2, seq_len=1024, heads=4, dim_k=64, chunk_size=32)),
        ("bnd-refuse-heads0", dict(batch=2, seq_len=1024, heads=0, dim_k=64)),
        ("bnd-refuse-h2-row-width", dict(batch=2, seq_len=1024, heads=2, dim_k=64)),
    ]
    for name, kwargs in refusals:
        chunk = kwargs.pop("chunk_size", CHUNK)
        try:
            gla_fwd_a_kernel(
                kwargs["batch"], kwargs["seq_len"], kwargs["heads"], kwargs["dim_k"],
                chunk, 0.125, "bfloat16", "float16",
            )
        except ValueError as exc:
            print(f"  OK {name}: ValueError: {str(exc)[:120]}", flush=True)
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
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
