# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""MLA varlen prefill forward for Ascend950PR (TileLang ascend backend, SIMD mode).

Packed THD requests: for head ``h`` the key is ``k_nope[:, h] | k_pe`` with the
rope half ``k_pe`` shared by every head; queries and keys are the same tokens, so
one ``cu_seqlens`` describes both and the causal mask sits on the diagonal.

    s[t, j] = sum_d q[t, h, d] * k_nope[j, h, d] + sum_e q[t, h, DN+e] * k_pe[j, e]
    o[t]    = sum_{j in V(t)} softmax_j(sm_scale * s[t, j]) * v[j, h, :]
    lse[t]  = ln sum_{j in V(t)} exp(sm_scale * s[t, j])          (float32, natural log)
    V(t)    = {j : j < n_r and (j <= t if is_causal)}

Migration of the GPU kernel ``_mla_varlen_fwd_kernel`` (WGMMA/TMA, ``simd`` ->
NPU per DESIGN.md revision 1):

- R1 (no Cube/L0 access in ``simd``): the two GEMMs become vector MAC loops --
  ``lane = key`` for QK^T (serial contraction over ``d``) and ``lane = DV`` for
  PV (serial contraction over ``j``).  Same MAC count, different rounding groups.
- R2 (``T.Kernel`` is 1-D): a fixed vector-core grid with an in-core grid-stride
  task loop; one task = (request, query tile of ``BM`` rows, head).
- R3 (row statistics): ``alloc_reducer`` / ``reducer_init`` / ``reducer_update``
  / ``finalize_reducer``; the high-level 2-D shared->shared ``T.reduce_*`` path
  is avoided (TRAP-950-simd-shared-reduce).
- R4 (copy): block ``T.copy`` region copies -- static extent for a whole key
  chunk, runtime extent plus explicit zero fill for a tail chunk, and the
  "fixed last axis" column copy for the ``lse`` write-back.
- R5 (no score tile): one query row's scores live in a per-lane fragment, so no
  ``(BM, BN)`` buffer is materialised.

Masking is the score's *initial value* and precedes the QK contraction
(``-inf`` plus a finite product stays ``-inf``); clearing or overwriting the
score after the contraction is wrong.  ``is_causal`` is a compile-time Python
bool, so its two predicates are chosen at trace time and each shape/dtype builds
one kernel per branch (the wrapper's ``_build_program`` signature is kept).

Build/run needs the CANN 9.2.x compile SDK in ``BISHENG_HOME`` and
``ASCEND_HOME_PATH`` with the 9.1.0 runtime in ``ASCEND_RUNTIME_ROOT``
(repro/CONST-950-compile-sdk-env.py checks it).

Levels: ``--level L0`` (gate), ``--level all`` (L0 + L1 + L2 + boundary).
"""

import argparse
import functools

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# Vector cores observed on Ascend950PR_9579 via torch.npu.get_device_properties.
VECTOR_CORES = 56
# Query rows per task / key rows per chunk (BN = one vector width) / thread domain.
BM = 64
BN = 128
THREADS = 128
LOG2E = 1.4426950408889634
NEG_BIG = -1e38

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}

# Harness tolerance (examples/TileOPs/tests/ops/test_mla_varlen.py).
_O_ATOL = {torch.float16: 4e-3, torch.bfloat16: 2e-2}
_LSE_ATOL = 2e-3


def golden_mla_varlen_fwd(q, k_nope, k_pe, v, cu_seqlens, *, is_causal, sm_scale=None):
    """CPU reference: materialise each request's scores, compute in float64.

    Independent of the kernel: the whole key axis of one row is used at once
    (no online chunking, no lane mapping, no row-tile split), so the numbers are
    those of the un-split softmax.  ``o`` is returned in the input dtype and
    ``lse`` in float32 with the natural logarithm, as the harness reference does.
    """
    heads = q.shape[1]
    dim_v = v.shape[-1]
    scale = sm_scale if sm_scale is not None else q.shape[-1] ** -0.5
    bounds = [int(b) for b in cu_seqlens.tolist()]
    out = torch.zeros(q.shape[0], heads, dim_v, dtype=q.dtype)
    lse = torch.full((q.shape[0], heads), float("-inf"), dtype=torch.float32)
    rows_per_chunk = 256
    heads_per_chunk = 4
    for start, end in zip(bounds, bounds[1:]):
        span = end - start
        if span == 0:
            continue
        key = torch.cat(
            [
                k_nope[start:end].to(torch.float64),
                k_pe[start:end, None].to(torch.float64).expand(-1, heads, -1),
            ],
            dim=-1,
        )
        value = v[start:end].to(torch.float64)
        pos = torch.arange(span)
        for h0 in range(0, heads, heads_per_chunk):
            h1 = min(h0 + heads_per_chunk, heads)
            for r0 in range(0, span, rows_per_chunk):
                r1 = min(r0 + rows_per_chunk, span)
                score = (
                    torch.einsum(
                        "shd,nhd->hsn",
                        q[start + r0 : start + r1, h0:h1].to(torch.float64),
                        key[:, h0:h1],
                    )
                    * scale
                )
                if is_causal:
                    visible = pos[None, :] <= pos[r0:r1, None]
                    score = score.masked_fill(~visible[None], float("-inf"))
                row_max = score.amax(-1)
                prob = torch.exp(score - row_max[..., None])
                total = prob.sum(-1)
                out[start + r0 : start + r1, h0:h1] = torch.einsum(
                    "hsn,nhd->shd", prob, value[:, h0:h1]
                ).div(total.transpose(0, 1)[..., None]).to(q.dtype)
                lse[start + r0 : start + r1, h0:h1] = (
                    (row_max + torch.log(total)).to(torch.float32).T
                )
    return out, lse


def _compare(name, got, want, atol, rtol, tag):
    """Compare one output; returns (max_abs_diff, max_rel, bad_count)."""
    got64 = got.to(torch.float64)
    want64 = want.to(torch.float64)
    diff = (got64 - want64).abs()
    bound = want64.abs().clamp_min(1e-30)
    tol = atol + rtol * want64.abs()
    bad = diff > tol
    max_abs = diff.max().item() if diff.numel() else 0.0
    max_rel = (diff / bound).max().item() if diff.numel() else 0.0
    count = int(bad.sum().item())
    if count:
        raise AssertionError(
            f"{name} [{tag}]: {count}/{bad.numel()} elements exceed atol={atol} "
            f"rtol={rtol} (max_abs_diff={max_abs:.6e}, max_rel={max_rel:.6e})"
        )
    return max_abs, max_rel, count


def run_case(name, seqs, heads, dtype, is_causal, dims=(128, 64, 128), sm_scale=None, seed=0):
    """Build the packed inputs, run the kernel, compare against the CPU golden."""
    dim_nope, dim_pe, dim_v = dims
    total = sum(seqs)
    prefix = [0]
    for n in seqs:
        prefix.append(prefix[-1] + n)
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(total, heads, dim_nope + dim_pe, generator=gen, dtype=torch.float32).to(dtype)
    k_nope = torch.randn(total, heads, dim_nope, generator=gen, dtype=torch.float32).to(dtype)
    k_pe = torch.randn(total, dim_pe, generator=gen, dtype=torch.float32).to(dtype)
    v = torch.randn(total, heads, dim_v, generator=gen, dtype=torch.float32).to(dtype)
    cu = torch.tensor(prefix, dtype=torch.int32)

    want_o, want_lse = golden_mla_varlen_fwd(
        q, k_nope, k_pe, v, cu, is_causal=is_causal, sm_scale=sm_scale
    )

    prog = _mla_varlen_fwd_kernel(
        len(seqs), heads, dim_nope, dim_pe, dim_v, is_causal, sm_scale, _TORCH_TO_TL[dtype]
    )(BM, BN, 1)
    got_o, got_lse = prog(
        q.to("npu"), k_nope.to("npu"), k_pe.to("npu"), v.to("npu"), cu.to("npu")
    )
    got_o = got_o.cpu()
    got_lse = got_lse.cpu()
    if got_o.dtype != dtype or got_lse.dtype != torch.float32:
        raise AssertionError(
            f"{name}: output dtypes {got_o.dtype}/{got_lse.dtype} != {dtype}/float32"
        )

    o_atol = _O_ATOL[dtype]
    o_abs, o_rel, _ = _compare(name, got_o, want_o, o_atol, o_atol, "o")
    l_abs, l_rel, _ = _compare(name, got_lse, want_lse, _LSE_ATOL, _LSE_ATOL, "lse")
    print(
        f"  OK {name}: seqs={seqs} H={heads} dims={dims} {dtype} causal={is_causal} "
        f"scale={'default' if sm_scale is None else sm_scale} | "
        f"o max_abs={o_abs:.3e} max_rel={o_rel:.3e} (atol={o_atol:.1e}) | "
        f"lse max_abs={l_abs:.3e} max_rel={l_rel:.3e} (atol={_LSE_ATOL:.1e})",
        flush=True,
    )
    return o_abs, o_rel, l_abs, l_rel


@functools.lru_cache(maxsize=32)
def _build_mla_varlen(total_q, batch, heads, dim_nope, dim_pe, dim_v, is_causal, sm_scale, dtype):
    """Compile one program for one call shape (total_q is compile-time: see DESIGN 4.6)."""
    dim_qk = dim_nope + dim_pe
    score_scale = sm_scale if sm_scale is not None else dim_qk ** -0.5
    scale = score_scale * LOG2E
    # Upper bound of sum_r ceil(n_r / BM) * heads (DESIGN 5.5), and the in-core
    # grid-stride split over the physical vector cores.
    task_bound = ((total_q + BM - 1) // BM + batch - 1) * heads
    blocks = max(1, min(VECTOR_CORES, task_bound))
    steps = (task_bound + blocks - 1) // blocks
    # Any request is at most total_q keys long, so this bounds any causal/non-causal scan.
    max_chunks = (total_q + BN - 1) // BN

    @T.prim_func
    def main(
        q3: T.Tensor((total_q, heads, dim_qk), dtype),
        k_nope3: T.Tensor((total_q, heads, dim_nope), dtype),
        k_pe3: T.Tensor((total_q, dim_pe), dtype),
        v3: T.Tensor((total_q, heads, dim_v), dtype),
        cu: T.Tensor((batch + 1,), "int32"),
        o3: T.Tensor((total_q, heads, dim_v), dtype),
        lse: T.Tensor((total_q, heads), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            # UB buffers (DESIGN 4.3/4.5); row widths 64/128/192 are 32-element
            # multiples, so every row base stays vector aligned.
            q_ub = T.alloc_shared((BM, dim_qk), dtype)
            k_nope_ub = T.alloc_shared((BN, dim_nope), dtype)
            k_pe_ub = T.alloc_shared((BN, dim_pe), dtype)
            v_ub = T.alloc_shared((BN, dim_v), dtype)
            acc_o = T.alloc_shared((BM, dim_v), "float32")
            out_ub = T.alloc_shared((BM, dim_v), dtype)
            p_ub = T.alloc_shared((BN,), "float32")
            m_ub = T.alloc_shared((BM,), "float32")
            l_ub = T.alloc_shared((BM,), "float32")
            resc_ub = T.alloc_shared((BM,), "float32")
            inv_ub = T.alloc_shared((BM,), "float32")
            lse_ub = T.alloc_shared((BM,), "float32")
            ntask = T.alloc_local((1,), "int32")
            base = T.alloc_local((1,), "int32")
            req = T.alloc_local((1,), "int32")
            hsel = T.alloc_local((1,), "int32")
            qrow = T.alloc_local((1,), "int32")

            # ---- task table: O(batch) scalar scan, running on the scalar path ----
            ntask[0] = 0
            for r in T.serial(batch):
                ntask[0] = ntask[0] + T.ceildiv(cu[r + 1] - cu[r], BM) * heads

            for step in T.serial(steps):
                task = step * blocks + bx
                if task < ntask[0]:
                    # ---- decode (request, head, query tile) ----
                    base[0] = 0
                    req[0] = -1
                    for r in T.serial(batch):
                        cnt = T.ceildiv(cu[r + 1] - cu[r], BM) * heads
                        if (req[0] < 0) and (task < base[0] + cnt):
                            req[0] = r
                            hsel[0] = (task - base[0]) % heads
                            qrow[0] = ((task - base[0]) // heads) * BM
                        base[0] = base[0] + cnt
                    start = cu[req[0]]
                    n = cu[req[0] + 1] - start
                    h = hsel[0]
                    r0 = qrow[0]

                    rows = T.min(BM, n - r0)
                    T.copy(q3[start + r0 : start + r0 + rows, h, :], q_ub[:rows, :])
                    with T.SimtVF(threads=THREADS):
                        for i in T.Parallel(BM):
                            m_ub[i] = -T.infinity("float32")
                            lse_ub[i] = -T.infinity("float32")
                            l_ub[i] = T.float32(0)
                        for i in T.serial(BM):
                            for dd in T.Parallel(dim_v):
                                acc_o[i, dd] = T.float32(0)

                    # Causal scan stops at the tile's last row; non-causal scans the request.
                    if is_causal:
                        limit = T.ceildiv(T.min(n, r0 + BM), BN)
                    else:
                        limit = T.ceildiv(n, BN)

                    for c in T.serial(max_chunks):
                        if c < limit:
                            t0 = c * BN
                            valid = T.min(BN, n - t0)
                            T.copy(
                                k_nope3[start + t0 : start + t0 + valid, h, :],
                                k_nope_ub[:valid, :],
                            )
                            T.copy(k_pe3[start + t0 : start + t0 + valid, :], k_pe_ub[:valid, :])
                            T.copy(
                                v3[start + t0 : start + t0 + valid, h, :], v_ub[:valid, :]
                            )
                            # Tail chunk: the rows past `valid` are never loaded, so clear
                            # them (a masked key must contribute exactly p = 0, not 0 * junk).
                            if valid < BN:
                                with T.SimtVF(threads=THREADS):
                                    for j in T.serial(BN):
                                        if j >= valid:
                                            for d in T.Parallel(dim_nope):
                                                k_nope_ub[j, d] = T.cast(0, dtype)
                                            for e in T.Parallel(dim_pe):
                                                k_pe_ub[j, e] = T.cast(0, dtype)
                                            for dd in T.Parallel(dim_v):
                                                v_ub[j, dd] = T.cast(0, dtype)

                            # Whole chunk visible?  Same predicate as DESIGN 5.4 item 3.
                            if is_causal:
                                full_visible = t0 + BN <= T.min(r0 + 1, n)
                            else:
                                full_visible = valid == BN

                            for i in T.serial(BM):
                                if r0 + i < n:
                                    with T.SimtVF(threads=THREADS):
                                        s = T.alloc_fragment((BN,), "float32")
                                        mx = T.alloc_reducer((1,), "float32", op="max")
                                        smr = T.alloc_reducer((1,), "float32", op="sum")
                                        mrow = T.alloc_fragment((1,), "float32")
                                        srow = T.alloc_fragment((1,), "float32")
                                        T.reducer_init(mx)
                                        T.reducer_init(smr)
                                        # (1) mask is the score's initial value: it must precede
                                        #     the QK contraction (-inf + finite product = -inf).
                                        #     Order is a correctness constraint.
                                        if full_visible:
                                            for j in T.Parallel(BN):
                                                s[j] = T.float32(0)
                                        else:
                                            if is_causal:
                                                # causal: whole-block case skipped above.
                                                for j in T.Parallel(BN):
                                                    s[j] = T.if_then_else(
                                                        (j < valid) and (j <= r0 + i - t0),
                                                        T.float32(0),
                                                        -T.infinity("float32"),
                                                    )
                                            else:
                                                # non-causal: only the out-of-range keys are masked.
                                                for j in T.Parallel(BN):
                                                    s[j] = T.if_then_else(
                                                        j < valid,
                                                        T.float32(0),
                                                        -T.infinity("float32"),
                                                    )
                                        # (2) QK^T: lane = key, serial contraction over d.
                                        for d in T.serial(dim_nope):
                                            for j in T.Parallel(BN):
                                                s[j] = s[j] + T.cast(
                                                    q_ub[i, d], "float32"
                                                ) * T.cast(k_nope_ub[j, d], "float32")
                                        for e in T.serial(dim_pe):
                                            for j in T.Parallel(BN):
                                                s[j] = s[j] + T.cast(
                                                    q_ub[i, dim_nope + e], "float32"
                                                ) * T.cast(k_pe_ub[j, e], "float32")
                                        # (3) running max (monotonic, clamped so a fully masked
                                        #     row gives p = 0 instead of NaN).
                                        for j in T.Parallel(BN):
                                            T.reducer_update(mx[0], s[j])
                                        T.finalize_reducer(mx, mrow)
                                        for _ in T.Parallel(1):
                                            mprev = m_ub[i]
                                            mnew = T.max(
                                                T.max(mrow[0], mprev), T.float32(NEG_BIG)
                                            )
                                            resc_ub[i] = T.exp2(mprev * scale - mnew * scale)
                                            m_ub[i] = mnew
                                        # (4) probabilities and denominator.
                                        for j in T.Parallel(BN):
                                            p_ub[j] = T.exp2(s[j] * scale - m_ub[i] * scale)
                                            T.reducer_update(smr[0], p_ub[j])
                                        T.finalize_reducer(smr, srow)
                                        for _ in T.Parallel(1):
                                            l_ub[i] = l_ub[i] * resc_ub[i] + srow[0]
                                        # (5) rescale the running output, then PV: lane = DV.
                                        for dd in T.Parallel(dim_v):
                                            acc_o[i, dd] = acc_o[i, dd] * resc_ub[i]
                                        for j in T.serial(BN):
                                            for dd in T.Parallel(dim_v):
                                                acc_o[i, dd] = acc_o[i, dd] + p_ub[j] * T.cast(
                                                    v_ub[j, dd], "float32"
                                                )

                    # ---- epilogue: reciprocal, normalisation, lse, write-back ----
                    with T.SimtVF(threads=THREADS):
                        for i in T.Parallel(BM):
                            inv_ub[i] = T.if_then_else(
                                l_ub[i] > T.float32(0),
                                T.float32(1) / l_ub[i],
                                T.float32(0),
                            )
                            lse_ub[i] = T.if_then_else(
                                l_ub[i] > T.float32(0),
                                T.log(l_ub[i]) + m_ub[i] * score_scale,
                                -T.infinity("float32"),
                            )
                        for i in T.serial(BM):
                            for dd in T.Parallel(dim_v):
                                out_ub[i, dd] = T.cast(acc_o[i, dd] * inv_ub[i], dtype)
                    # Runtime extents cover a tail tile; invalid rows are never written.
                    T.copy(out_ub[:rows, :], o3[start + r0 : start + r0 + rows, h, :])
                    T.copy(lse_ub[:rows], lse[start + r0 : start + r0 + rows, h])

    return tilelang.compile(main, target="ascend", out_idx=[5, 6])


@functools.lru_cache(maxsize=32)
def _mla_varlen_fwd_kernel(
    batch: int,
    heads: int,
    dim_nope: int,
    dim_pe: int,
    dim_v: int,
    is_causal: bool,
    sm_scale=None,
    dtype: str = "bfloat16",
):
    """Program factory for one call shape, with the source kernel's signature.

    Returns ``program(block_m, block_n, num_stages)`` -> callable over the five
    packed tensors, which is the shape the TileOPs wrapper drives.  The tiling is
    fixed by DESIGN (BM/BN/threads) and the packed token count is only known when
    the tensors arrive, so the compiled program is built (and cached) there on
    the first call and shared by every later call with the same token count.
    """

    def program(block_m: int = BM, block_n: int = BN, num_stages: int = 1):
        if block_m != BM or block_n != BN:
            raise ValueError(
                f"this kernel fixes block_m={BM}, block_n={BN} (DESIGN 5.2); "
                f"got block_m={block_m}, block_n={block_n}"
            )

        def run(q, k_nope, k_pe, v, cu_seqlens):
            total_q = int(q.shape[0])
            return _build_mla_varlen(
                total_q,
                batch,
                heads,
                dim_nope,
                dim_pe,
                dim_v,
                is_causal,
                None if sm_scale is None else float(sm_scale),
                dtype,
            )(q, k_nope, k_pe, v, cu_seqlens)

        return run

    return program


class MLAVarlenKernel:
    """TileOPs-compatible kernel holder: one program per packed token count."""

    supported_archs = None

    def __init__(
        self,
        batch,
        heads,
        dim_nope,
        dim_pe,
        dim_v,
        is_causal,
        dtype,
        sm_scale=None,
        config=None,
        *,
        device_index=None,
    ):
        self.batch = batch
        self.heads = heads
        self.dim_nope = dim_nope
        self.dim_pe = dim_pe
        self.dim_v = dim_v
        self.is_causal = is_causal
        self.dtype = dtype
        self.sm_scale = sm_scale
        self.config = dict(config or {})
        self.device_index = device_index
        self._factory = _mla_varlen_fwd_kernel(
            batch,
            heads,
            dim_nope,
            dim_pe,
            dim_v,
            is_causal,
            sm_scale,
            _TORCH_TO_TL[dtype] if isinstance(dtype, torch.dtype) else dtype,
        )

    def forward(self, q, k_nope, k_pe, v, cu_seqlens):
        prog = self._factory(self.config.get("block_m", BM), self.config.get("block_n", BN), 1)
        return prog(q, k_nope, k_pe, v, cu_seqlens)

    __call__ = forward


# L0 gate: both `is_causal` branches, non-divisible tails, `n < BN` non-causal,
# bf16 and fp16, an explicit `sm_scale`.  Every compile-time branch has at least
# one case whose tail chunk must take it (DESIGN 8.3).
_L0_CASES = [
    ("l0-short-bf16", dict(seqs=[17], heads=2, dtype=torch.bfloat16, is_causal=True)),
    ("l0-ragged-bf16", dict(seqs=[256, 384], heads=4, dtype=torch.bfloat16, is_causal=True)),
    ("l0-uniform-fp16", dict(seqs=[512, 512], heads=8, dtype=torch.float16, is_causal=True)),
    (
        "l0-untiled-bf16",
        dict(seqs=[200, 333, 91], heads=4, dtype=torch.bfloat16, is_causal=True),
    ),
    ("l0-noncausal-block", dict(seqs=[256, 256], heads=4, dtype=torch.bfloat16, is_causal=False)),
    ("l0-noncausal-tail", dict(seqs=[200, 333], heads=4, dtype=torch.bfloat16, is_causal=False)),
    ("l0-noncausal-short", dict(seqs=[17], heads=2, dtype=torch.bfloat16, is_causal=False)),
    (
        "l0-explicit-scale",
        dict(seqs=[256, 256], heads=4, dtype=torch.bfloat16, is_causal=True, sm_scale=0.05),
    ),
]

# L1: wider packed batches, both dtypes and both mask branches, longer requests.
_L1_CASES = [
    ("l1-ragged-bf16", dict(seqs=[1024, 512, 256], heads=8, dtype=torch.bfloat16, is_causal=True)),
    (
        "l1-ragged-fp16-noncausal",
        dict(seqs=[1024, 512, 256], heads=8, dtype=torch.float16, is_causal=False),
    ),
    (
        "l1-mixed-bf16",
        dict(seqs=[333, 777, 91, 1200], heads=16, dtype=torch.bfloat16, is_causal=True),
    ),
    (
        "l1-odd-dims-bf16",
        dict(seqs=[256, 384], heads=4, dtype=torch.bfloat16, is_causal=True, dims=(96, 32, 96)),
    ),
    ("l1-long-bf16", dict(seqs=[2048, 2048], heads=16, dtype=torch.bfloat16, is_causal=True)),
]

# L2: manifest-scale shapes (ds-v3 style, truncated for a CPU reference).
_L2_CASES = [
    ("l2-long-fp16", dict(seqs=[1024, 2048], heads=8, dtype=torch.float16, is_causal=True)),
    (
        "l2-long-bf16-noncausal",
        dict(seqs=[1024, 2048], heads=8, dtype=torch.bfloat16, is_causal=False),
    ),
]

# Boundary: empty requests, single token, tile edges (BM, BN, BN+1), odd heads.
_BOUNDARY_CASES = [
    ("bnd-empty-requests", dict(seqs=[0, 7, 0], heads=1, dtype=torch.bfloat16, is_causal=True)),
    ("bnd-single-token", dict(seqs=[1], heads=1, dtype=torch.float16, is_causal=True)),
    ("bnd-one-chunk", dict(seqs=[128], heads=1, dtype=torch.bfloat16, is_causal=True)),
    ("bnd-chunk-plus-one", dict(seqs=[129], heads=1, dtype=torch.bfloat16, is_causal=True)),
    ("bnd-one-row-tile", dict(seqs=[64], heads=2, dtype=torch.bfloat16, is_causal=True)),
    (
        "bnd-noncausal-ragged-fp16",
        dict(seqs=[63, 65], heads=2, dtype=torch.float16, is_causal=False),
    ),
    (
        "bnd-odd-dims-short",
        dict(seqs=[17], heads=1, dtype=torch.bfloat16, is_causal=True, dims=(96, 32, 96)),
    ),
    (
        "bnd-odd-dims-noncausal",
        dict(seqs=[200, 333], heads=2, dtype=torch.bfloat16, is_causal=False, dims=(96, 32, 96)),
    ),
]


def _run_level(level, cases):
    only = _CASE_FILTER[0]
    results = {}
    for name, kwargs in cases:
        if only and only not in name:
            continue
        results[name] = run_case(name, seed=len(name), **kwargs)
    if not results:
        raise AssertionError(f"{level}: no case matched filter {only!r}")
    best = max(results.values(), key=lambda r: r[0] + r[2])
    print(
        f"[{level}] {len(results)} cases passed | worst o max_abs={best[0]:.3e} "
        f"lse max_abs={best[2]:.3e}",
        flush=True,
    )
    return results


_CASE_FILTER = [None]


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
    parser.add_argument("--case", default=None, help="only run cases whose name contains this")
    args, _ = parser.parse_known_args()
    _CASE_FILTER[0] = args.case
    checks = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    for key, run in checks.items() if args.level == "all" else [(args.level, checks[args.level])]:
        run()
        print(f"[{key}] PASS", flush=True)
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
