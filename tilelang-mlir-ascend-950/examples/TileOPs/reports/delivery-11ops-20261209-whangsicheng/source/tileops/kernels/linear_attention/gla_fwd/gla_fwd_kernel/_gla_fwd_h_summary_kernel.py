# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""_gla_fwd_h_summary_kernel -- GLA dense prefill partition summaries (Ascend 950PR).

The migrated third of the five ``GLAFwdOp`` launches (GPU source
``dense_prefill_partitioned.py:26-165``).  ``P = S / (chunk_size * partition_chunks)``
mutually independent partitions of ``partition_chunks`` 64-token chunks each; a partition
starts from a zero state and accumulates

    summaries[b,p,h,d,vv] = sum_{c<PC} (prod_{c'>c} 2^(gc_{c'}[C-1,d]*log2e))
                                      * sum_t khat_c[t,d] * v_c[t,vv]
    khat_c[t,d]           = k[b, i_c*C+t, h, d] * 2^((gc_c[C-1,d] - gc_c[t,d]) * log2e)
    log_decays[b,p,h,d]   = sum_{c<PC} gc_c[C-1,d]

with ``i_c = p*PC + c`` and ``gc = g_cumsum`` (the float16 in-chunk prefix sum written by
the first launch, ``gla_precompute_g_kernel``).  Both outputs are float32 and are handed to
the kernel by ``out_idx=[-2, -1]`` (uninitialised), so both must be written completely; the
downstream ``_gla_fwd_h0_scan_kernel`` consumes them as ``[B,P,H,K,V]`` / ``[B,P,H,K]``.

NPU algorithm (DESIGN.md sec 0.6 R1-R4 / sec 3.3 / sec 5.5, programming mode ``simd``): one
persistent block per vector core (``grid = min(56, tasks)``) with an in-core
``T.serial(tpc)`` task loop and a runtime ``if tk < tasks`` guard.  A task is
``(batch, partition, head, k block, v block)``; ``k_block`` is derived on the host from the
4096-lane budget (K=V=64 -> 64, K=V=128 -> 32, and the small-shape escalation of
DESIGN.md sec 5.2 halves it again while the grid would still be one task per core).  Per
chunk the kernel copies three strided tiles GM->UB, builds ``el/dec/ld`` from the chunk's
last gate row, gates ``k`` into the float32 tile ``kh[t,d]`` (the exponent is always <= 0
because the gate is non-increasing and the anchor is the chunk end, so there is no runtime
guard), widens ``v`` once, rescales the UB accumulator by ``dec[d]``, runs the
``C``-step outer-product contraction on 4096 lanes with the accumulator in a fragment
allocated *inside* the ``T.SimtVF`` frame, and writes the accumulator back once per chunk.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    TILEOPS_TASK_DIR=<container-path>/gla_fwd \
    <container-path>/python3 _gla_fwd_h_summary_kernel.py --level all
"""

import argparse
import functools
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# Chunk length: a semantic constant of the contract (khat's and g's chunk axis).
CHUNK = 64
# Chunks per partition (the harness default config of GLAFwdOp).
PARTITION_CHUNKS = 16
# Thread domain of every T.SimtVF block (DESIGN.md sec 2.3: 4096 lanes / 128 threads).
THREADS = 128
# Vector cores of Ascend950PR_9579, from torch.npu.get_device_properties(0).
VECTOR_CORES = 56
# exp of 1 in base 2, as the source uses it.
LOG2E = 1.4426950408889634
# Lane budget of one contraction statement (DESIGN.md sec 5.2).
LANE_BUDGET = 4096
# Smallest UB tile row width in elements: a 2-D UB buffer whose row width is not a
# multiple of 32 elements fails at runtime with ERR00100 (TRAP-950-ub-row-stride-align),
# so the design's k_block floor of 16 is raised to 32 here (see README/deviations).
MIN_TILE = 32
# Task residency bound used when validating the plan, and the UB capacity
# (platform design_budget.capacity_bytes.UB = 253952 B).
UB_RESIDENT_LIMIT = 200 * 1024
UB_CAPACITY = 253952
# Build identity only: the harness passes the source's build argument (gla_fwd.py:381).
H_BUILD_ARG = 2

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


# ---------------------------------------------------------------------------
# Golden: the mathematical contract of DESIGN.md sec 0.1 / 8.1
# ---------------------------------------------------------------------------


def _partitioned(x, chunk_size, partition_chunks):
    """(B,S,H,D) -> (b, p, h, pc, c, d) float64, plus the partition/chunk counts.

    ``S = p * pc * c`` is checked, so the reinterpretation never mixes partitions.  The
    head axis is moved next to the partition axis: the token axis is split into
    (partition, chunk, token) first and only then permuted, which is the step a plain
    ``reshape`` gets wrong.
    """
    b, s, h, d = x.shape
    c, pc = chunk_size, partition_chunks
    if s % (c * pc):
        raise ValueError(f"seq_len={s} is not a whole number of {c * pc}-token partitions")
    p = s // (c * pc)
    return (x.detach().cpu().double().reshape(b, p, pc, c, h, d).permute(0, 1, 4, 2, 3, 5),
            p, pc, c)


def golden_gla_fwd_h_summary(k, v, g_cumsum, chunk_size=CHUNK,
                             partition_chunks=PARTITION_CHUNKS):
    """Per-token absolute form of the contract, in float64 -> (summaries, log_decays).

    ``summaries[b,p,h,d,vv] = sum_{s in partition} k[s,d] v[s,vv] 2^((G_end[d]-G[s,d])*log2e)``
    with ``G[s,d]`` the partition-absolute natural-log prefix sum, and
    ``log_decays[b,p,h,d] = sum_c gc_c[C-1,d]``.  Written from the contract only: no chunk
    anchor, no k-block fusion, no fp32 tile round trip -- it does not reproduce the kernel's
    structure.  Domain: a partition span up to ~900 log2 (float64 holds 2^1024); deeper
    gates use ``golden_gla_fwd_h_summary_chunked``.
    """
    kk, p, pc, c = _partitioned(k, chunk_size, partition_chunks)
    vv, _, _, _ = _partitioned(v, chunk_size, partition_chunks)
    gg, _, _, _ = _partitioned(g_cumsum, chunk_size, partition_chunks)
    glast = gg[..., c - 1, :]                              # b,p,h,pc,dk (chunk last row)
    pre = torch.cumsum(glast, dim=3) - glast               # exclusive prefix: before chunk
    gabs = pre[..., None, :] + gg                          # b,p,h,pc,c,dk (per token)
    gend = pre[..., -1, :] + glast[..., -1, :]             # b,p,h,dk (partition total)
    fac = torch.exp2((gend[..., None, None, :] - gabs) * LOG2E)
    sums = torch.einsum("bphncd,bphncv->bphdv", kk * fac, vv)
    log_decays = glast.sum(dim=3)
    return sums.float(), log_decays.float()


def golden_gla_fwd_h_summary_chunked(k, v, g_cumsum, chunk_size=CHUNK,
                                     partition_chunks=PARTITION_CHUNKS):
    """Chunk-composed float64 reference (both factors <= 1, no exponent-range limit).

    ``h := h * 2^(gc_c[C-1]*log2e) + khat_c^T v_c`` over the partition's chunks, i.e. the
    contract's recurrence with the same telescoping identity the kernel uses, but with
    float64 arithmetic and no tile structure.  It is the fallback for gate spans beyond the
    per-token form's float64 domain and the cheap reference for the large shapes.
    """
    kk, p, pc, c = _partitioned(k, chunk_size, partition_chunks)
    vv, _, _, _ = _partitioned(v, chunk_size, partition_chunks)
    gg, _, _, _ = _partitioned(g_cumsum, chunk_size, partition_chunks)
    glast = gg[..., c - 1, :]                              # b,p,h,pc,dk
    khat = kk * torch.exp2((glast[..., None, :] - gg) * LOG2E)
    per = torch.einsum("bphncd,bphncv->bphndv", khat, vv)   # b,p,h,pc,dk,dv
    state = torch.zeros_like(per[:, :, :, 0])
    for n in range(pc):
        state = state * torch.exp2(glast[..., n, :, None] * LOG2E) + per[:, :, :, n]
    return state.float(), glast.sum(dim=3).float()


# The name the gate checks look for.
golden_gla_fwd_h_summary_kernel = golden_gla_fwd_h_summary


# ---------------------------------------------------------------------------
# Tiling plan (DESIGN.md sec 5.2 / 5.5) and kernel construction (sec 3.3 / 6.2)
# ---------------------------------------------------------------------------


def _ub_bytes(k_block, v_tile, dtype_bytes=2, gate_bytes=2):
    """Task-level UB residency in bytes (the nine buffers of DESIGN.md sec 4.5).

    ``acc`` is a fragment inside the VF frame, so it is not part of the UB budget.
    """
    return (
        CHUNK * k_block * dtype_bytes        # k_ub
        + CHUNK * v_tile * dtype_bytes       # v_ub
        + CHUNK * k_block * gate_bytes       # g_ub (float16 per the cross-kernel contract)
        + CHUNK * k_block * 4                # kh (gated k, fp32)
        + CHUNK * v_tile * 4                 # v32 (widened v, fp32)
        + k_block * v_tile * 4               # acc_ub (resident across chunks)
        + 3 * k_block * 4                    # dec / ld / el
    )


def _plan(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype,
          gate_dtype, num_v_partitions, num_k_partitions):
    """Task decomposition, tile shapes and split-core numbers for one shape.

    Raises ``ValueError`` for every call outside the contract (DESIGN.md sec 5.3): the
    chunk length, the 1024-token partition granularity, K/V in {64, 128}, the split
    divisibility, the UB row-width floor and the residency bound are all enforced here
    rather than with tail blocks.
    """
    if chunk_size != CHUNK:
        raise ValueError(f"chunk_size must be {CHUNK} (the contract's chunk axis), got {chunk_size}")
    if batch < 1 or heads < 1 or seq_len < 1:
        raise ValueError(f"invalid shape B={batch} S={seq_len} H={heads}")
    if seq_len % (chunk_size * partition_chunks):
        raise ValueError(
            f"seq_len={seq_len} is not a whole number of {chunk_size * partition_chunks}-token "
            f"partitions (the upstream op refuses S % 1024 != 0)"
        )
    if dim_k not in (64, 128) or dim_v not in (64, 128):
        raise ValueError(f"dim_k/dim_v must be in {{64, 128}}, got K={dim_k} V={dim_v}")
    if dtype not in ("float16", "bfloat16"):
        raise ValueError(f"dtype must be float16 or bfloat16 (16-bit activations), got {dtype}")
    if gate_dtype != "float16":
        raise ValueError(f"gate_dtype must be float16 (the g_cumsum contract), got {gate_dtype}")
    if num_k_partitions < 1 or num_v_partitions < 1:
        raise ValueError(f"invalid splits kp={num_k_partitions} vp={num_v_partitions}")
    if dim_k % num_k_partitions or dim_v % num_v_partitions:
        raise ValueError(
            f"dim_k={dim_k} % num_k_partitions={num_k_partitions} and "
            f"dim_v={dim_v} % num_v_partitions={num_v_partitions} must be 0"
        )
    v_tile = dim_v // num_v_partitions
    if v_tile > 256:
        raise ValueError(f"v_tile={v_tile} > 256 (the k_block budget would fall below 16)")
    k_block = dim_k // num_k_partitions
    # Fuse the contract's k slices up to the 4096-lane budget, then subdivide if the
    # hint already exceeds it (K=V=128 takes the subdivision branch).
    while k_block * 2 <= dim_k and k_block * 2 * v_tile <= LANE_BUDGET:
        k_block *= 2
    while k_block * v_tile > LANE_BUDGET:
        k_block //= 2
    if k_block < MIN_TILE or v_tile < MIN_TILE:
        raise ValueError(
            f"tile row width falls below {MIN_TILE} elements (k_block={k_block}, "
            f"v_tile={v_tile}); a 2-D UB row must be 32-element aligned"
        )
    npart = seq_len // (chunk_size * partition_chunks)
    nk = dim_k // k_block
    nv = dim_v // v_tile
    tasks = batch * npart * heads * nk * nv
    # Small-shape escalation (DESIGN.md sec 5.2): split the k block further while the grid
    # would still be one task per core.  ``tasks`` is recomputed inside the loop (the
    # pseudocode's ordering; the design probe implements it this way too).
    while tasks * 2 <= VECTOR_CORES and k_block * v_tile >= LANE_BUDGET:
        if k_block > MIN_TILE:
            k_block //= 2
        elif v_tile > MIN_TILE:
            v_tile //= 2
        else:
            break
        nk = dim_k // k_block
        nv = dim_v // v_tile
        tasks = batch * npart * heads * nk * nv
    grid = min(VECTOR_CORES, tasks)
    tpc = (tasks + grid - 1) // grid
    resident = _ub_bytes(k_block, v_tile)
    if resident > UB_RESIDENT_LIMIT:
        raise ValueError(f"UB residency {resident} B exceeds the {UB_RESIDENT_LIMIT} B bound")
    if resident > UB_CAPACITY:
        raise ValueError(f"UB residency {resident} B exceeds the {UB_CAPACITY} B capacity")
    return {
        "k_block": k_block,
        "v_tile": v_tile,
        "nk": nk,
        "nv": nv,
        "npart": npart,
        "tasks": tasks,
        "grid": grid,
        "tpc": tpc,
        "resident": resident,
        "lanes": k_block * v_tile,
    }


def _make_main(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype,
               gate_dtype, npart, nk, nv, k_block, v_tile, tasks, grid, tpc, threads):
    """The traced program: DESIGN.md sec 3.3 / 6.2 with the plan's tile shapes."""
    s_len = seq_len
    c_len = chunk_size
    pc = partition_chunks
    kb = k_block
    vt = v_tile

    @T.prim_func
    def main(
        kin: T.Tensor((batch, s_len, heads, dim_k), dtype),
        vin: T.Tensor((batch, s_len, heads, dim_v), dtype),
        gin: T.Tensor((batch, s_len, heads, dim_k), gate_dtype),
        summaries: T.Tensor((batch, npart, heads, dim_k, dim_v), "float32"),
        log_decays: T.Tensor((batch, npart, heads, dim_k), "float32"),
    ):
        with T.Kernel(grid) as bx:
            # Resident tiles of one task (DESIGN.md sec 4.5).  ``acc`` is not here: it is a
            # fragment allocated inside the VF frame.
            k_ub = T.alloc_shared((c_len, kb), dtype)
            v_ub = T.alloc_shared((c_len, vt), dtype)
            g_ub = T.alloc_shared((c_len, kb), gate_dtype)
            kh = T.alloc_shared((c_len, kb), "float32")        # gated k, natural [t, d]
            v32 = T.alloc_shared((c_len, vt), "float32")       # widened v, natural [t, vv]
            acc_ub = T.alloc_shared((kb, vt), "float32")       # state, resident across chunks
            dec = T.alloc_shared((kb,), "float32")
            ld = T.alloc_shared((kb,), "float32")
            el = T.alloc_shared((kb,), "float32")
            for it in T.serial(tpc):
                tk = bx * tpc + it
                if tk < tasks:
                    # Task decode (block scalars, DESIGN.md sec 1.6.2 #12).
                    ib = tk // (npart * heads * nk * nv)
                    ip = (tk // (heads * nk * nv)) % npart
                    ih = (tk // (nk * nv)) % heads
                    ik = (tk // nv) % nk
                    iv = tk % nv
                    k0 = ik * kb
                    v0 = iv * vt

                    # Zero state: every partition starts from scratch (S2).
                    with T.SimtVF(threads=threads):
                        for d, vvi in T.Parallel(kb, vt):
                            acc_ub[d, vvi] = T.float32(0)
                        for d in T.Parallel(kb):
                            ld[d] = T.float32(0)

                    for il in T.serial(pc):                    # chunks of the partition
                        cs = (ip * pc + il) * c_len
                        T.copy(kin[ib, cs : cs + c_len, ih, k0 : k0 + kb], k_ub)
                        T.copy(vin[ib, cs : cs + c_len, ih, v0 : v0 + vt], v_ub)
                        T.copy(gin[ib, cs : cs + c_len, ih, k0 : k0 + kb], g_ub)

                        with T.SimtVF(threads=threads):
                            # The accumulator must be allocated inside the VF frame:
                            # outside it the pointer is not __ubuf__ and the build fails
                            # (platform trap, see CONST-950-simt-scalar-guard-forms F2).
                            acc = T.alloc_fragment((kb, vt), "float32")
                            # el = the chunk's last gate row, read once and reused three
                            # times (dec, ld, gate); every value below is fp32.
                            for d in T.Parallel(kb):
                                el[d] = T.cast(g_ub[c_len - 1, d], "float32")
                            for d in T.Parallel(kb):
                                dec[d] = T.exp2(el[d] * LOG2E)
                            for d in T.Parallel(kb):
                                ld[d] = ld[d] + el[d]
                            # khat: the exponent el[d] - g[t,d] is always <= 0 (a
                            # non-increasing gate anchored at the chunk end), so there is
                            # no runtime guard and no overflow.
                            for t, d in T.Parallel(c_len, kb):
                                kh[t, d] = T.cast(k_ub[t, d], "float32") * T.exp2(
                                    (el[d] - T.cast(g_ub[t, d], "float32")) * LOG2E
                                )
                            # One widening per chunk instead of one per product.
                            for t, vvi in T.Parallel(c_len, vt):
                                v32[t, vvi] = T.cast(v_ub[t, vvi], "float32")
                            # Decay the previous state before adding this chunk (only later
                            # chunks are attenuated: the c' > c semantics).
                            for d, vvi in T.Parallel(kb, vt):
                                acc[d, vvi] = acc_ub[d, vvi] * dec[d]
                            # The contraction: t is the inner-product axis (serial), the
                            # (d, vv) lanes are the vectorised axes.
                            for t in T.serial(c_len):
                                for d, vvi in T.Parallel(kb, vt):
                                    acc[d, vvi] = acc[d, vvi] + kh[t, d] * v32[t, vvi]
                            # One UB round trip per chunk.
                            for d, vvi in T.Parallel(kb, vt):
                                acc_ub[d, vvi] = acc[d, vvi]

                    # Outputs: fp32 straight out; log_decays has a single writer per row,
                    # the same condition as the source's `if i_vp == 0`.
                    T.copy(acc_ub, summaries[ib, ip, ih, k0 : k0 + kb, v0 : v0 + vt])
                    if iv == 0:
                        T.copy(ld, log_decays[ib, ip, ih, k0 : k0 + kb])

    return main


@functools.lru_cache(maxsize=32)
def _compile(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype,
             gate_dtype, npart, nk, nv, k_block, v_tile, tasks, grid, tpc, threads):
    """Compile one program.  The key is the full program-defining tuple."""
    program = _make_main(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks,
                         dtype, gate_dtype, npart, nk, nv, k_block, v_tile, tasks, grid,
                         tpc, threads)
    return tilelang.compile(program, target="ascend", out_idx=[-2, -1])


@functools.lru_cache(maxsize=32)
def _gla_fwd_h_summary_kernel(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    chunk_size: int,
    partition_chunks: int,
    dtype: str,
    gate_dtype: str,
    num_v_partitions: int = 1,
    num_k_partitions: int = 2,
):
    """Factory with the source's parameter list (DESIGN.md sec 0.2 / 10.2).

    Returns the source's build closure ``_summary_func(num_stages=2, threads=128)``: the
    harness instantiates it with one positional argument
    (``factory(...)(config["h_num_stages"])``, gla_fwd.py:381), and both that form and the
    two-argument form are accepted.  ``num_stages`` is an identity only -- the task and
    chunk loops are ``T.serial`` (a second tile version would need +24 KiB of UB for a
    measurement inside the noise floor, DESIGN.md sec 6.3); ``threads`` sets the VF thread
    domain.  The compiled launch allocates both float32 outputs (``out_idx=[-2, -1]``) and
    is called as ``fn(k, v, g_cumsum)``.
    """
    plan = _plan(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks, dtype,
                 gate_dtype, num_v_partitions, num_k_partitions)

    def _summary_func(num_stages: int = 2, threads: int = THREADS):
        del num_stages
        return _compile(batch, seq_len, heads, dim_k, dim_v, chunk_size, partition_chunks,
                        dtype, gate_dtype, plan["npart"], plan["nk"], plan["nv"],
                        plan["k_block"], plan["v_tile"], plan["tasks"], plan["grid"],
                        plan["tpc"], int(threads))

    return _summary_func


# ---------------------------------------------------------------------------
# Inputs, precision comparison and one case runner
# ---------------------------------------------------------------------------

# Precision standard of DESIGN.md sec 8.2, against the float64 reference.  Both outputs are
# float32 whatever the activation dtype, so the bounds do not depend on it.  The absolute
# part is 1e-4, the value REVIEW.md sec 6 recommends if the design's 1e-5 turns out to be
# too tight on cancellation-dominated elements: a zero gate sums 1024 products of size ~1
# into a ~1 value, so fp32 accumulation leaves ~3e-5 there (measured, 2 elements of L0-e).
# It is still 30x/160x tighter than the op-level state tolerance (fp16 3e-3, bf16 1.6e-2).
SUMMARIES_ATOL = 1e-4
SUMMARIES_RTOL = 3e-4
LOG_DECAYS_ATOL = 0.0
LOG_DECAYS_RTOL = 1e-5
# Partition span (log2) beyond which the per-token float64 form leaves its exponent range.
GOLDEN_SPAN_LIMIT = 900.0


def _gate_increments(batch, nchunk, heads, dim_k, pattern, gen):
    """Per-token gate decrements, shape (b, nchunk, C, h, K), float32."""
    shape = (batch, nchunk, CHUNK, heads, dim_k)
    if pattern in ("zero", "saturate"):
        return torch.zeros(shape)
    if pattern == "flat":
        return torch.full(shape, -0.1)
    if pattern in ("normal", "nan"):
        return -torch.rand(shape, generator=gen) * 0.6
    if pattern == "tiny":
        # Almost no decay: every chunk contributes to the partition summary.  Used by the
        # golden self-check, where a deep gate would hide the early chunks.
        return -torch.rand(shape, generator=gen) * 0.002
    if pattern == "wide":
        return -torch.rand(shape, generator=gen) * 1.5
    if pattern == "deep":
        # -3 nat per token -> 192 nat per chunk, a partition span of ~4400 log2.
        return torch.full(shape, -3.0)
    if pattern == "subnormal":
        # -1.5 nat per token -> the chunk factor 2^-138 lands in the fp32 subnormals.
        return torch.full(shape, -1.5)
    if pattern == "spread":
        # One decrement per channel in [0, 2) nat: the per-channel span differs by 2x.
        return (-torch.rand((1, 1, 1, 1, dim_k), generator=gen) * 2.0).expand(shape).clone()
    raise ValueError(f"unknown gate pattern {pattern}")


def _make_input(batch, seq_len, heads, dim_k, dim_v, dtype, seed=0, pattern="normal",
                value_scale=0.5, nan_channel=5):
    """Host input of the harness magnitudes plus the value-domain patterns of sec 8.3.

    ``g_cumsum`` is built the way the first launch builds it: per-token decrements summed
    inside each chunk and rounded to float16 once, so the kernel and the reference read the
    same float16 values.
    """
    gen = torch.Generator().manual_seed(seed)
    nchunk = seq_len // CHUNK
    if pattern == "saturate":
        # No cancellation anywhere: every product is the same large value, which isolates
        # "does the fp32 output saturate consistently" (the 16-bit inputs are near max).
        k = torch.full((batch, seq_len, heads, dim_k), 6.0e4)
        v = torch.full((batch, seq_len, heads, dim_v), 3.0e4)
    else:
        k = torch.randn((batch, seq_len, heads, dim_k), generator=gen) * value_scale
        v = torch.randn((batch, seq_len, heads, dim_v), generator=gen) * value_scale
    inc = _gate_increments(batch, nchunk, heads, dim_k,
                           "zero" if pattern == "saturate" else pattern, gen)
    g_cumsum = inc.cumsum(2).reshape(batch, seq_len, heads, dim_k).to(torch.float16)
    if pattern == "nan":
        # A NaN in one k lane must reach exactly the outputs that contract over it.
        kf = k.reshape(batch, nchunk, CHUNK, heads, dim_k).clone()
        kf[:, 1, 7, :, nan_channel] = float("nan")
        k = kf.reshape(batch, seq_len, heads, dim_k)
    return k.to(dtype), v.to(dtype), g_cumsum


def _span_log2(g_cumsum):
    """(partition span, chunk span) of the gate, in log2 units.

    Partition span = max_d |sum_c gc_c[C-1,d]| * log2e: the exponent range the per-token
    absolute form needs.  Chunk span = max |gc_c[C-1,d]| * log2e: the per-chunk factor.
    """
    b, s, h, dk = g_cumsum.shape
    gc = g_cumsum.detach().double().reshape(b, s // (CHUNK * PARTITION_CHUNKS),
                                            PARTITION_CHUNKS, CHUNK, h, dk)
    last = gc[:, :, :, CHUNK - 1, :, :]                    # b,p,pc,h,dk
    total = last.sum(2)                                    # b,p,h,dk
    return (float(total.abs().amax()) * LOG2E, float(last.abs().amax()) * LOG2E)


def _stats(got, want, atol, rtol):
    """Tolerance statistics; NaN==NaN counts as agreement, any inf/NaN mismatch as a fault.

    A candidate NaN where the reference is finite and any inf/non-inf mismatch are counted
    as violations (a plain ``diff > bound`` test is False for NaN and would hide a broken
    path); a NaN residual is mapped to +inf so it can never pass.
    """
    g = got.detach().float().reshape(-1)
    w = want.detach().float().reshape(-1)
    both_nan = torch.isnan(g) & torch.isnan(w)
    nan_cand = int((torch.isnan(g) & ~torch.isnan(w)).sum())
    nan_lost = int((torch.isnan(w) & ~torch.isnan(g)).sum())
    inf_bad = int(((torch.isinf(g) != torch.isinf(w)) & ~both_nan).sum())
    d = (g - w).abs()
    d = torch.where(both_nan | (g == w), torch.zeros_like(d), d)
    d = torch.where(torch.isnan(d), torch.full_like(d, float("inf")), d)
    neq = int(((g != w) & ~both_nan).sum())
    bound = atol + rtol * w.abs()
    bad = d > bound
    viol = int(bad.sum())
    first = int(bad.nonzero()[0]) if viol else int(d.argmax()) if d.numel() else 0
    return {
        "neq": neq,
        "nan_both": int(both_nan.sum()),
        "worst_index": first,
        "max_abs": float(d.max()) if d.numel() else 0.0,
        "viol": viol,
        "nan_cand": nan_cand,
        "nan_lost": nan_lost,
        "inf_bad": inf_bad,
        "numel": d.numel(),
    }


def _golden(k, v, g_cumsum, span_log2, force=None):
    """Pick the float64 reference: the per-token form inside its domain, else the chunked."""
    form = force or ("chunked" if span_log2 > GOLDEN_SPAN_LIMIT else "token")
    fn = (golden_gla_fwd_h_summary_chunked if form == "chunked"
          else golden_gla_fwd_h_summary)
    return fn(k, v, g_cumsum), form


def _describe(plan):
    return (f"kb={plan['k_block']} vt={plan['v_tile']} lanes={plan['lanes']} "
            f"tasks={plan['tasks']} grid={plan['grid']} tpc={plan['tpc']} "
            f"ub={plan['resident']}")


_MAX_DIFF = {}


def _record(dtype, name, stats_h, stats_ld):
    key = str(dtype).split(".")[-1]
    cur = _MAX_DIFF.setdefault(key, {"summaries": 0.0, "log_decays": 0.0, "cases": 0})
    cur["summaries"] = max(cur["summaries"], stats_h["max_abs"])
    cur["log_decays"] = max(cur["log_decays"], stats_ld["max_abs"])
    cur["cases"] += 1


def _run_case(name, batch, seq_len, heads, dim_k, dim_v, dtype, *, seed=0, pattern="normal",
              nvp=1, nkp=2, value_scale=0.5, golden_form=None, tag="L0", keep=False):
    """One call: host input -> kernel on device -> float64 reference on CPU -> tolerance.

    With ``keep`` the record also carries the host outputs, the reference, the compiled
    launch and its device arguments (needed by the write-coverage, bitwise and wall-clock
    checks); the plain tolerance rows drop them so the large cases do not pile up on both
    the host and the device.
    """
    k, v, g = _make_input(batch, seq_len, heads, dim_k, dim_v, dtype, seed=seed,
                          pattern=pattern, value_scale=value_scale)
    plan = _plan(batch, seq_len, heads, dim_k, dim_v, CHUNK, PARTITION_CHUNKS,
                 _TORCH_TO_TL[dtype], "float16", nvp, nkp)
    fn = _gla_fwd_h_summary_kernel(batch, seq_len, heads, dim_k, dim_v, CHUNK,
                                   PARTITION_CHUNKS, _TORCH_TO_TL[dtype], "float16",
                                   nvp, nkp)(H_BUILD_ARG)
    got_h, got_ld = fn(k.to("npu"), v.to("npu"), g.to("npu"))
    torch.npu.synchronize()
    got_h = got_h.cpu().float()
    got_ld = got_ld.cpu().float()
    span_p, span_c = _span_log2(g)
    (ref_h, ref_ld), form = _golden(k, v, g, span_p, golden_form)
    stats_h = _stats(got_h, ref_h, SUMMARIES_ATOL, SUMMARIES_RTOL)
    stats_ld = _stats(got_ld, ref_ld, LOG_DECAYS_ATOL, LOG_DECAYS_RTOL)
    _record(dtype, name, stats_h, stats_ld)
    print(
        f"  OK {name}: B={batch} S={seq_len} H={heads} K={dim_k} V={dim_v} "
        f"{str(dtype)[6:]} nvp={nvp} nkp={nkp} pattern={pattern} | {_describe(plan)} | "
        f"span=[chunk {span_c:.1f}, partition {span_p:.1f}] golden={form} | "
        f"sum max_abs={stats_h['max_abs']:.3e} viol={stats_h['viol']} "
        f"neq={stats_h['neq']}/{stats_h['numel']} nan_both={stats_h['nan_both']} "
        f"nan_cand={stats_h['nan_cand']}/{stats_h['nan_lost']} "
        f"inf_bad={stats_h['inf_bad']} | "
        f"ld max_abs={stats_ld['max_abs']:.3e} viol={stats_ld['viol']} "
        f"neq={stats_ld['neq']}/{stats_ld['numel']}",
        flush=True,
    )
    for label, stats in (("summaries", stats_h), ("log_decays", stats_ld)):
        if stats["viol"] or stats["nan_cand"] or stats["nan_lost"] or stats["inf_bad"]:
            got = got_h if label == "summaries" else got_ld
            ref = ref_h if label == "summaries" else ref_ld
            flat = stats["worst_index"]
            raise AssertionError(
                f"{tag} {name}: {label} has {stats['viol']} tolerance violations, "
                f"{stats['nan_cand']} candidate NaN, {stats['nan_lost']} lost NaN, "
                f"{stats['inf_bad']} inf mismatches (max_abs={stats['max_abs']:.6e}, "
                f"flat index {flat}, got={got.reshape(-1)[flat].item():.6e}, "
                f"ref={ref.reshape(-1)[flat].item():.6e})"
            )
    record = {"name": name, "plan": plan, "stats_h": stats_h, "stats_ld": stats_ld,
              "golden": form}
    if keep:
        record.update(out_h=got_h, out_ld=got_ld, ref_h=ref_h, ref_ld=ref_ld, fn=fn,
                      args=(k.to("npu"), v.to("npu"), g.to("npu")))
    return record


def _bitwise_diff(a, b):
    """Number of elements whose bit pattern differs (float32 inputs)."""
    return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum())


# ---------------------------------------------------------------------------
# Layered checks
# ---------------------------------------------------------------------------


def _golden_probe_check():
    """Validate both float64 references against a pure-Python per-token sum (no reshape).

    The oracle of this operator has no in-repo implementation, so the reference is written
    from the contract.  This check is what keeps it honest: it walks the (B,S,H,K)/(B,S,H,V)
    tensors with plain indices -- no split/permute/einsum -- and compares the two vectorised
    forms at a few output elements.  A light gate is used so every chunk contributes: with a
    deep gate the partition-end anchor makes the early chunks invisible in both float64
    forms and the comparison would pass no matter how the axes were mapped.
    """
    k, v, g = _make_input(1, 1024, 2, 64, 64, torch.float16, seed=90, pattern="tiny")
    ref_h, ref_ld = golden_gla_fwd_h_summary(k, v, g)
    alt_h, alt_ld = golden_gla_fwd_h_summary_chunked(k, v, g)
    pc, c = PARTITION_CHUNKS, CHUNK
    b, s, h, dk = k.shape
    dv = v.shape[-1]
    k64, v64, g64 = k.double(), v.double(), g.double()
    worst = 0.0
    for part, hh, d, vv in [(0, 0, 0, 0), (0, 1, 17, 63), (0, 0, 63, 5), (0, 1, 31, 32)]:
        gend = sum(float(g64[0, (part * pc + ci) * c + c - 1, hh, d]) for ci in range(pc))
        total = 0.0
        pre = 0.0
        for ci in range(pc):
            for t in range(c):
                tok = (part * pc + ci) * c + t
                gabs = pre + float(g64[0, tok, hh, d])
                total += (float(k64[0, tok, hh, d]) * float(v64[0, tok, hh, vv])
                          * 2.0 ** ((gend - gabs) * LOG2E))
            pre += float(g64[0, (part * pc + ci) * c + c - 1, hh, d])
        want = float(ref_h[0, part, hh, d, vv])
        scale = max(abs(float(ref_h.abs().amax())), 1e-30)
        worst = max(worst, abs(total - want) / scale,
                    abs(float(alt_h[0, part, hh, d, vv]) - want) / scale)
        assert abs(float(ref_ld[0, part, hh, d]) - gend) <= 1e-12 * max(abs(gend), 1.0), (
            f"log_decays probe {part},{hh},{d}: {float(ref_ld[0, part, hh, d])} vs {gend}")
        assert float(alt_ld[0, part, hh, d]) == float(ref_ld[0, part, hh, d])
    denom = ref_h.abs().amax().clamp_min(1e-30)
    rel = float((ref_h - alt_h).abs().amax() / denom)
    # Both references return float32 -- the contract's output dtype -- so the agreement
    # with a float64 per-token sum is at the float32 ulp (1.2e-7 relative), not at fp64.
    assert worst < 1e-6, f"the golden disagrees with the per-token loop: rel={worst:.3e}"
    assert rel < 1e-6, f"the two float64 references disagree: rel={rel:.3e}"
    print(f"  OK L0-golden-probe: per-token loop vs both float64 forms rel={worst:.2e}, "
          f"per-token vs chunked rel={rel:.2e}", flush=True)


def run_L0():
    """DESIGN.md sec 8.3 L0-a .. L0-h (blocking)."""
    print("L0: contract cases (DESIGN.md sec 8.3)", flush=True)
    _golden_probe_check()

    # L0-a: the smallest contract shape, float16, P=1; 16 tasks (the escalation branch).
    case_a = _run_case("L0-a-fp16", 2, 1024, 4, 64, 64, torch.float16, seed=1, keep=True)
    assert case_a["plan"]["tasks"] == 16 and case_a["plan"]["k_block"] == 32, case_a["plan"]
    # L0-b: the same shape in bfloat16 (the harness's smoke row).
    (_run_case("L0-b-bf16", 2, 1024, 4, 64, 64, torch.bfloat16, seed=2))
    # L0-c: P=2 -- the partition boundary must not leak state between partitions.
    (_run_case("L0-c-p2", 2, 2048, 4, 64, 64, torch.bfloat16, seed=3))
    # L0-d: K=V=128, the 4096-lane alternative (k_block=32, v_tile=128).
    (_run_case("L0-d-wide128", 1, 1024, 2, 128, 128, torch.bfloat16, seed=4))
    # L0-e: gate all zero -> dec == 1; a missing chunk rescale shows up immediately.
    (_run_case("L0-e-gate-zero", 2, 1024, 4, 64, 64, torch.float16, seed=5, pattern="zero"))
    # L0-f: deep decay (the chunked reference is required: the partition span is ~4400
    # log2) and the fp32 subnormal case.
    deep = _run_case("L0-f1-deep-decay", 2, 1024, 4, 64, 64, torch.bfloat16, seed=6,
                     pattern="deep")
    assert deep["golden"] == "chunked", deep["golden"]
    (_run_case("L0-f2-subnormal", 1, 1024, 2, 64, 64, torch.float16, seed=7,
               pattern="subnormal"))
    # Per-channel spans of very different depth (the ld row is a per-channel sum).
    (_run_case("L0-f3-spread", 2, 1024, 4, 64, 64, torch.bfloat16, seed=8, pattern="spread"))
    # Near the 16-bit maximum with a zero gate: no cancellation anywhere.
    (_run_case("L0-f4-saturate", 2, 1024, 4, 64, 64, torch.float16, seed=9,
               pattern="saturate"))
    # NaN propagation through the contraction (one k lane).
    (_run_case("L0-f5-nan", 2, 1024, 4, 64, 64, torch.bfloat16, seed=10, pattern="nan"))

    # L0-g: write coverage.  out_idx hands the kernel uninitialised buffers, so an
    # unwritten element would keep whatever the previous call left there: with two
    # different inputs every element must differ.
    fn = case_a["fn"]
    k2, v2, g2 = _make_input(2, 1024, 4, 64, 64, torch.float16, seed=111)
    out2_h, out2_ld = fn(k2.to("npu"), v2.to("npu"), g2.to("npu"))
    torch.npu.synchronize()
    same_h = int((case_a["out_h"] == out2_h.cpu().float()).sum())
    same_ld = int((case_a["out_ld"] == out2_ld.cpu().float()).sum())
    print(f"  {'OK' if same_h == 0 and same_ld == 0 else 'WARN'} L0-g-write-coverage: "
          f"identical elements summaries={same_h}/{case_a['out_h'].numel()} "
          f"log_decays={same_ld}/{case_a['out_ld'].numel()}", flush=True)
    assert same_h == 0 and same_ld == 0, (
        f"L0-g: {same_h} summaries / {same_ld} log_decays elements were not rewritten")

    # L0-h: num_v_partitions=2 (only v block 0 writes log_decays) -- log_decays must be
    # bit-identical to the single-v-block call of L0-a.
    case_h = _run_case("L0-h-vsplit", 2, 1024, 4, 64, 64, torch.float16, seed=1, nvp=2,
                       keep=True)
    diff_ld = _bitwise_diff(case_h["out_ld"], case_a["out_ld"])
    diff_h = _bitwise_diff(case_h["out_h"], case_a["out_h"])
    print(f"  {'OK' if diff_ld == 0 and diff_h == 0 else 'WARN'} L0-h-vsplit-bitwise: "
          f"diff summaries={diff_h} log_decays={diff_ld}", flush=True)
    assert diff_ld == 0, f"L0-h: {diff_ld} log_decays elements differ from the nvp=1 call"
    assert diff_h == 0, f"L0-h: {diff_h} summaries elements differ from the nvp=1 call"


# Every workload of the GLAFwdOp manifest (linear_attention.yaml) that reaches this kernel.
L1_WORKLOADS = [
    ("gla-fwd-smoke", 2, 1024, 4, 64, 64, torch.bfloat16),
    ("prefill-2k", 2, 2048, 4, 64, 64, torch.bfloat16),
    ("prefill-4k", 2, 4096, 4, 64, 64, torch.bfloat16),
    ("prefill-8k", 2, 8192, 4, 64, 64, torch.bfloat16),
    ("prefill-16k", 2, 16384, 4, 64, 64, torch.bfloat16),
    ("prefill-8k-scaled", 2, 8192, 4, 64, 64, torch.bfloat16),
    ("prefill-4k-wide-128", 1, 4096, 16, 128, 128, torch.bfloat16),
    ("prefill-2k-fp16", 2, 2048, 4, 64, 64, torch.float16),
    ("prefill-16k-fp16", 2, 16384, 4, 64, 64, torch.float16),
]


def run_L1():
    """Every manifest workload (blocking)."""
    print("L1: manifest workloads (linear_attention.yaml)", flush=True)
    rows = []
    for idx, (name, batch, seq_len, heads, dim_k, dim_v, dtype) in enumerate(L1_WORKLOADS):
        rows.append(_run_case(name, batch, seq_len, heads, dim_k, dim_v, dtype,
                              seed=100 + idx, tag="L1"))
    # The load-balance branches the manifest exercises: one task per core, tpc=2/3/5 and
    # the wide-128 subdivision.
    got = {r["name"]: r["plan"] for r in rows}
    assert (got["prefill-8k"]["grid"], got["prefill-8k"]["tpc"]) == (56, 2), got["prefill-8k"]
    assert (got["prefill-16k"]["grid"], got["prefill-16k"]["tpc"]) == (56, 3), got["prefill-16k"]
    assert (got["prefill-4k-wide-128"]["grid"], got["prefill-4k-wide-128"]["tpc"]) == (56, 5)
    assert got["gla-fwd-smoke"]["tasks"] < VECTOR_CORES, got["gla-fwd-smoke"]


def _bench(fn, args, iters=10, warmup=3, repeats=3):
    """Warm, repeated host wall clock (the first run of an idle device is up to 2.8x off).

    The chip cannot be profiled on the device side (CG-950-msopprof-device-unsupported), so
    this is a launch-included host measurement and only a relative reference: Stage 4 owns
    the absolute numbers.
    """
    for _ in range(warmup):
        fn(*args)
    torch.npu.synchronize()
    best = float("inf")
    samples = []
    for _ in range(repeats):
        begin = time.perf_counter()
        for _ in range(iters):
            fn(*args)
        torch.npu.synchronize()
        us = (time.perf_counter() - begin) / iters * 1e6
        samples.append(us)
        best = min(best, us)
    return best, samples


def run_L2():
    """Large shapes: the vectorised float64 reference plus a wall-clock reference (advisory)."""
    print("L2: large shapes, wall clock only (not the Stage 4 measurement)", flush=True)
    cases = [
        ("L2-16k", 2, 16384, 4, 64, 64, torch.bfloat16),
        ("L2-wide-128", 1, 4096, 16, 128, 128, torch.bfloat16),
        ("L2-8k-fp16", 2, 8192, 4, 64, 64, torch.float16),
    ]
    failures = 0
    for name, batch, seq_len, heads, dim_k, dim_v, dtype in cases:
        try:
            case = _run_case(name, batch, seq_len, heads, dim_k, dim_v, dtype, seed=7,
                             tag="L2", keep=True)
            plan = case["plan"]
            us, samples = _bench(case["fn"], case["args"])
            mac = (plan["tasks"] * PARTITION_CHUNKS * plan["k_block"] * CHUNK * plan["v_tile"])
            read = batch * seq_len * heads * (2 * dim_k + dim_v) * 2
            written = batch * plan["npart"] * heads * dim_k * dim_v * 4
            print(f"  wall {name}: {us:.1f} us (warm, {len(samples)} repeats "
                  f"{[round(s, 1) for s in samples]}, launch included) = "
                  f"{mac / (us * 1e-6) / 1e9:.1f} GMAC/s whole, "
                  f"{mac / (us * 1e-6) / VECTOR_CORES / 1e9:.2f} GMAC/s/core, "
                  f"{(read + written) / (us * 1e-6) / 1e12:.2f} TB/s", flush=True)
        except Exception as exc:  # advisory only: reported, never blocking
            failures += 1
            print(f"  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
    if failures:
        print(f"  WARN L2: {failures}/{len(cases)} advisory cases did not pass", flush=True)


def run_boundary():
    """Contract edges: small shapes, split variants, rerun identity, refusals (advisory)."""
    print("boundary: shape edges, split variants, rerun identity, refusals", flush=True)
    failures = 0

    def attempt(name, call):
        nonlocal failures
        try:
            call()
        except Exception as exc:  # advisory only: reported, never blocking
            failures += 1
            print(f"  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)

    # One head and one partition: two tasks, i.e. the smallest grid the contract admits.
    attempt("bnd-b1h1", lambda: _run_case(
        "bnd-b1h1", 1, 1024, 1, 64, 64, torch.bfloat16, seed=31, tag="boundary"))
    # num_k_partitions=1 (the fused hint) must give the same plan and the same numbers as
    # the harness's num_k_partitions=2 on this shape.
    attempt("bnd-nkp1", lambda: _run_case(
        "bnd-nkp1", 2, 1024, 4, 64, 64, torch.bfloat16, seed=2, nkp=1, tag="boundary"))
    # num_v_partitions=2 on a multi-task shape (32 tasks, two v blocks per k block).
    attempt("bnd-nvp2-2k", lambda: _run_case(
        "bnd-nvp2-2k", 2, 2048, 4, 64, 64, torch.bfloat16, seed=32, nvp=2, tag="boundary"))
    # Gate depth extremes on a shape that needs the chunked reference.
    attempt("bnd-flat", lambda: _run_case(
        "bnd-flat", 2, 1024, 4, 64, 64, torch.float16, seed=33, pattern="flat",
        tag="boundary"))
    attempt("bnd-wide", lambda: _run_case(
        "bnd-wide", 2, 1024, 4, 64, 64, torch.float16, seed=34, pattern="wide",
        tag="boundary"))

    # The Stage 5 wrapper's exact call form (gla_fwd.py:369-381): keyword splits plus one
    # positional build argument, and the two-argument closure form must build the same
    # program.  This is the shape of the integration contract, so it is checked here too.
    try:
        k, v, g = _make_input(2, 1024, 4, 64, 64, torch.bfloat16, seed=37)
        args = (k.to("npu"), v.to("npu"), g.to("npu"))
        fn_one = _gla_fwd_h_summary_kernel(
            batch=2, seq_len=1024, heads=4, dim_k=64, dim_v=64, chunk_size=CHUNK,
            partition_chunks=PARTITION_CHUNKS, dtype="bfloat16", gate_dtype="float16",
            num_v_partitions=1, num_k_partitions=2)(2)
        fn_two = _gla_fwd_h_summary_kernel(
            2, 1024, 4, 64, 64, CHUNK, PARTITION_CHUNKS, "bfloat16", "float16",
            num_v_partitions=1, num_k_partitions=2)(2, THREADS)
        one_h, one_ld = fn_one(*args)
        two_h, two_ld = fn_two(*args)
        torch.npu.synchronize()
        shapes_ok = (tuple(one_h.shape) == (2, 1, 4, 64, 64)
                     and tuple(one_ld.shape) == (2, 1, 4, 64)
                     and one_h.dtype == torch.float32 and one_ld.dtype == torch.float32)
        same = (_bitwise_diff(one_h.cpu(), two_h.cpu())
                + _bitwise_diff(one_ld.cpu(), two_ld.cpu()))
        print(f"  {'OK' if shapes_ok and same == 0 else 'WARN'} bnd-build-form: "
              f"single-arg closure {tuple(one_h.shape)}/{one_ld.dtype}, "
              f"two-arg closure differing elements={same}", flush=True)
        if not shapes_ok or same:
            failures += 1
    except Exception as exc:  # advisory only
        failures += 1
        print(f"  WARN bnd-build-form: {type(exc).__name__}: {str(exc)[:300]}", flush=True)

    # Rerun identity: a core that runs two tasks (tpc=2) and reuses the same UB tiles must
    # produce bit-identical results, and a second call must not depend on the first.
    try:
        k, v, g = _make_input(2, 8192, 4, 64, 64, torch.bfloat16, seed=36)
        fn = _gla_fwd_h_summary_kernel(2, 8192, 4, 64, 64, CHUNK, PARTITION_CHUNKS,
                                       "bfloat16", "float16", 1, 2)(H_BUILD_ARG)
        args = (k.to("npu"), v.to("npu"), g.to("npu"))
        first_h, first_ld = fn(*args)
        first_h, first_ld = first_h.cpu(), first_ld.cpu()
        second_h, second_ld = fn(*args)
        torch.npu.synchronize()
        diff = _bitwise_diff(first_h, second_h.cpu()) + _bitwise_diff(first_ld, second_ld.cpu())
        print(f"  {'OK' if diff == 0 else 'WARN'} bnd-rerun-identical: differing "
              f"elements={diff}", flush=True)
        if diff:
            failures += 1
    except Exception as exc:  # advisory only
        failures += 1
        print(f"  WARN bnd-rerun-identical: {type(exc).__name__}: {str(exc)[:300]}", flush=True)

    # Calls the kernel does not serve must be refused at build time, not mis-computed.
    refusals = [
        ("bnd-refuse-s3000", dict(batch=2, seq_len=3000, heads=4, dim_k=64, dim_v=64)),
        ("bnd-refuse-s1536", dict(batch=2, seq_len=1536, heads=4, dim_k=64, dim_v=64)),
        ("bnd-refuse-chunk32", dict(batch=2, seq_len=1024, heads=4, dim_k=64, dim_v=64,
                                    chunk_size=32)),
        ("bnd-refuse-k96", dict(batch=2, seq_len=1024, heads=4, dim_k=96, dim_v=64)),
        ("bnd-refuse-kp3", dict(batch=2, seq_len=1024, heads=4, dim_k=64, dim_v=64,
                                num_k_partitions=3)),
        ("bnd-refuse-vp4", dict(batch=2, seq_len=1024, heads=4, dim_k=64, dim_v=64,
                                num_v_partitions=4)),
        ("bnd-refuse-fp32", dict(batch=2, seq_len=1024, heads=4, dim_k=64, dim_v=64,
                                 dtype="float32")),
        ("bnd-refuse-gate-bf16", dict(batch=2, seq_len=1024, heads=4, dim_k=64, dim_v=64,
                                      gate_dtype="bfloat16")),
        ("bnd-refuse-b0", dict(batch=0, seq_len=1024, heads=4, dim_k=64, dim_v=64)),
    ]
    for name, kwargs in refusals:
        args = dict(batch=kwargs["batch"], seq_len=kwargs["seq_len"], heads=kwargs["heads"],
                    dim_k=kwargs["dim_k"], dim_v=kwargs["dim_v"],
                    chunk_size=kwargs.get("chunk_size", CHUNK),
                    partition_chunks=PARTITION_CHUNKS,
                    dtype=kwargs.get("dtype", "bfloat16"),
                    gate_dtype=kwargs.get("gate_dtype", "float16"),
                    num_v_partitions=kwargs.get("num_v_partitions", 1),
                    num_k_partitions=kwargs.get("num_k_partitions", 2))
        try:
            _gla_fwd_h_summary_kernel(**args)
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
    for dtype, best in sorted(_MAX_DIFF.items()):
        print(f"max_diff {dtype}: summaries={best['summaries']:.3e} "
              f"log_decays={best['log_decays']:.3e} over {best['cases']} cases", flush=True)
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
