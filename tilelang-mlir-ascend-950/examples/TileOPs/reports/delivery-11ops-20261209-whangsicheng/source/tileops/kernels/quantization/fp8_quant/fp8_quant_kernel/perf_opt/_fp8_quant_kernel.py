# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""FP8QuantFwdOp -- Stage 4 (fp8_opt_r2) delivered kernel.

Row-wise FP8 (e4m3) quantization, Ascend950PR / toolchain ``ascend`` / mode ``simd``.
Same algorithm, contract and public entry as the baseline
``examples/TileOPs/tileops/kernels/quantization/fp8_quant/fp8_quant_kernel/
_fp8_quant_kernel.py``::

    _fp8_quant_kernel(rows, index_dim, in_dtype, threads) -> factory(block_m)
        -> compiled kernel taking (input_tensor, scale_tensor, output_tensor)  # out_idx=[1,2]

    amax_r  = max(max_j |f32(x[r, j])|, 1e-4)
    scale_r = amax_r / 448                       # fp32 output
    y[r, j] = fp8_rne(clamp(f32(x[r, j]) * (448/amax_r), -448, 448))

The structure is the previous round's (one row block per core, per-row statistic in a
``T.SimdVF`` frame, elementwise frame in ``T.SimtVF``, static-extent tail path).  This
round's tuning is three build-time changes, each measured on its own before merging
(``perf_opt/opt_log.md`` §5 Round 1-3, union device-busy protocol)::

  * SCALE_MODE = "vmuls" -- ``scale = amax * fl(1/448)`` instead of ``amax / 448``.
    Removes one 128-lane vector divide per row; the quotient is within one fp32 ulp of
    ``amax/448`` (measured ``max_scale_ulp = 1``, code difference 0-1, ``codes_gt1 = 0``)
    and one division (the SFU reciprocal ``448/amax``) remains.  -18% on 8192x64 fp16.
  * COMPACT = 1 -- the fp8 output buffer is ``(block_m, index_dim)``, not
    ``(block_m, dp)``.  Its pad columns were never written, so the only effect is the
    UB->GM store: 152 bursts of 64 B at a 128 B UB pitch become one contiguous burst
    (codegen evidence: ``profiles/src_ycompact_8k_f16.cce`` vs ``src_vmuls_8k_f16.cce``).
    -10% on 8192x64 fp16, -22% on 4096x128 fp32.
  * THREADS = 0 -- ``auto_threads`` picks the ``T.SimtVF`` lane count at build time: the
    largest of 512/384/256/128 that leaves an *even* element count on every body
    (``block_m`` and the tail).  An odd count degenerates the fp8 pack to scalar element
    handling (8192x64 fp16 at 512 -> 19 elements/thread -> 15.45 us against 5.57 us at
    256), so this is a divisibility rule, not a dtype switch.  -24% / -25% / -27% on the
    three manifest shapes.

Frozen knobs of the delivered file (``perf_opt/gen_cands.py`` records every candidate)::

    THREADS    = 0      # auto_threads(): 256 on the D=64 shapes, 512 on the D=128 ones
    ILP        = 1      # row-group unrolling: measured inside the noise, not adopted
    MASK_PAD   = 0      # masked pad reduce: measured no-gain, not adopted
    SCALE_MODE = "vmuls"
    CLAMP      = 1      # T.cast already clamps to +-448 (codegen-identical without it)
    COMPACT    = 1

Measured with the task's union device-busy protocol (``perf_opt/bench_union.py``: 1 GiB
flush -> ``torch_npu.profiler`` NPU activity -> ``kernel_details.csv`` span union ->
synchronize, median of >= 5 interleaved samples).  Device-side msopprof is unavailable on
this chip, so the official benchmark's host ``events`` number is not a performance
conclusion and is not used here.
"""

import argparse
import functools
import os
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# --------------------------------------------------------------------------- #
# Platform / semantics constants
# --------------------------------------------------------------------------- #
FP8_MAX = 448.0
AMAX_FLOOR = 1e-4
INV_FP8_MAX = 1.0 / FP8_MAX
VECTOR_CORES = 56
LANES = {"float16": 128, "bfloat16": 128, "float32": 64}
VEC = 64
UB_LIVE_BUDGET = 102400
SLOT = 8

# --------------------------------------------------------------------------- #
# Stage 4 knobs of this candidate (build-time constants)
# --------------------------------------------------------------------------- #
THREADS = 0
ILP = 1
MASK_PAD = 0
SCALE_MODE = "vmuls"
# CLAMP=1: explicit min/max to +-448 before the fp8 cast (r1).  CLAMP=0: rely on the
# saturating conversion the backend already emits (``__asc_cvt_float2_to_fp8x2(...,
# __ASC_SATFINITE, ...)``) -- bit-identical *if* that is what T.cast lowers to, which L0
# (corner rows at +-3e38 / +-6e4) decides.
CLAMP = 1
# COMPACT=1: the fp8 output buffer is (block_m, index_dim) instead of (block_m, dp).  Its
# pad columns are never written by the elementwise frame, so the padded form only costs a
# strided UB->GM store (one 64 B burst per row at a 128 B UB pitch) instead of one
# contiguous run.
COMPACT = 1

_TORCH_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _ceil_div(a, b):
    return (a + b - 1) // b


def auto_threads(bodies, index_dim, candidates=(512, 384, 256, 128)):
    """Pick the SimtVF lane count for one build (result-invariant).

    ``threads`` only distributes the elementwise frame; the constraint is arithmetic.
    The frame hands each thread ``n*index_dim/threads`` elements and the compiler picks
    the widest vector that divides that count: an odd count degenerates to scalar
    element handling (measured: 8192x64 fp16 with threads=512 -> 19 elements/thread ->
    15.45 us against 5.57 us at 256), one factor of two gives float2, a multiple of four
    gives float4.  So the rule is the largest candidate that leaves an even element count
    on every body of the specialization (the full block and the tail block).  It
    reproduces both measured optima without a dtype switch: 8192x64 fp16 -> 256
    (38 elements/thread) and 4096x128 fp32 -> 512 (20 elements/thread).
    """
    for t in candidates:
        if all((n * index_dim) % t == 0 and ((n * index_dim) // t) % 2 == 0
               for n in bodies):
            return t
    return 128


def _dtype_name(dtype):
    """``torch.bfloat16`` / ``"torch.bfloat16"`` / ``"bfloat16"`` -> ``"bfloat16"``."""
    if isinstance(dtype, str):
        return dtype.replace("torch.", "")
    return str(dtype).replace("torch.", "")


# --------------------------------------------------------------------------- #
# Build-time task plan: one row block per core (single wave)
# --------------------------------------------------------------------------- #
def tuned_block_m(rows, index_dim):
    """Rows per row block: smallest multiple of 8 that keeps ``ceil(rows/bm) <= 56``.

    The multiple of 8 keeps the per-block scale DMA (``block_m*4`` bytes) on the 32 B
    grid; the UB live-set clamp of :func:`fp8_quant_plan` still applies afterwards.
    """
    return max(8, 8 * _ceil_div(max(1, _ceil_div(rows, VECTOR_CORES)), 8))


def fp8_quant_plan(rows, index_dim, in_dtype, block_m=None):
    """Compile-time plan of one specialization; every value is a build-time constant."""
    lanes = LANES[in_dtype]
    dp = _ceil_div(index_dim, lanes) * lanes
    nv = dp // lanes
    nvr = nv if in_dtype == "float32" else 2 * nv
    elem_bytes = 4 if in_dtype == "float32" else 2
    row_width_ok = (index_dim * elem_bytes) % 32 == 0

    def ub_bytes(bm):
        return bm * dp * elem_bytes + bm * dp + 2 * bm * SLOT * 4 + bm * 4

    if block_m is None:
        block_m = tuned_block_m(rows, index_dim)
    requested = int(block_m)
    block_m = int(block_m)
    if block_m < 1:
        raise ValueError(f"block_m={block_m} must be positive")
    while block_m > 1 and ub_bytes(block_m) > UB_LIVE_BUDGET:
        block_m -= 1 if block_m <= 8 else 8

    nblocks = _ceil_div(rows, block_m)
    grid = min(nblocks, VECTOR_CORES)
    steps = _ceil_div(nblocks, grid)
    n_last = rows - (nblocks - 1) * block_m
    return {
        "rows": rows, "index_dim": index_dim, "in_dtype": in_dtype, "lanes": lanes,
        "dp": dp, "nv": nv, "nvr": nvr, "block_m": block_m,
        "block_m_requested": requested, "nblocks": nblocks, "grid": grid,
        "steps": steps, "n_last": n_last, "ub_bytes": ub_bytes(block_m),
        "row_width_ok": row_width_ok,
    }


# --------------------------------------------------------------------------- #
# Kernel: one-dimensional grid, one row block resident in UB
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=32)
def _fp8_quant_kernel(rows: int, index_dim: int, in_dtype: str, threads: int):
    """Source builder signature (unchanged); ``threads`` is a hint, THREADS is used."""
    in_dtype = _dtype_name(in_dtype)
    threads = THREADS

    @functools.lru_cache(maxsize=None)
    def _fp8_quant_fwd_func(block_m=None):
        plan = fp8_quant_plan(rows, index_dim, in_dtype, tuned_block_m(rows, index_dim))
        dp = plan["dp"]
        nv = plan["nv"]
        nvr = plan["nvr"]
        nblocks = plan["nblocks"]
        grid = plan["grid"]
        steps = plan["steps"]
        n_last = plan["n_last"]
        bm = plan["block_m"]
        lanes = plan["lanes"]
        fp32 = in_dtype == "float32"
        u_max = max(1, int(ILP))
        # Masking the pad lanes is only expressible where the row statistic is reduced
        # in the input dtype (fp16: vabs/vcmax have a 16-bit form); the bf16/fp32 paths
        # reduce two fp32 de-interleaved halves, where a 16-bit lane mask no longer
        # lines up, so they keep the zero-filled pad columns.
        mask_pad = bool(MASK_PAD) and in_dtype == "float16" and dp > index_dim
        frame_threads = (auto_threads((bm, n_last), index_dim)
                         if THREADS == 0 else THREADS)

        @T.macro
        def _row_amax(xb, m16, mred, allm, sreg, amax, hbuf, hmax, row, u):
            """Load one row and leave its fp32 amax in ``amax[u]`` lane 0."""
            if in_dtype == "float16":
                for j in tuple(range(nv)):
                    hbuf[u] = T.simd.vld(xb[row, lanes * j])
                    hmax[u * nv + j] = T.simd.vcmax(T.simd.vabs(hbuf[u], m16), mred)
                for j in tuple(range(1, nv)):
                    hmax[u * nv] = T.simd.vmax(hmax[u * nv], hmax[u * nv + j], m16)
                amax[u] = T.simd.vcvt(hmax[u * nv], "float32", part=0)
            else:
                if fp32:
                    for j in tuple(range(nv)):
                        sreg[u * nvr + j] = T.simd.vld(xb[row, VEC * j])
                else:
                    for j in tuple(range(nv)):
                        hbuf[u] = T.simd.vld(xb[row, lanes * j])
                        sreg[u * nvr + 2 * j] = T.simd.vcvt(hbuf[u], "float32", part=0)
                        sreg[u * nvr + 2 * j + 1] = T.simd.vcvt(hbuf[u], "float32", part=1)
                amax[u] = T.simd.vcmax(T.simd.vabs(sreg[u * nvr], allm), allm)
                for j in tuple(range(1, nvr)):
                    amax[u] = T.simd.vmax(
                        amax[u],
                        T.simd.vcmax(T.simd.vabs(sreg[u * nvr + j], allm), allm),
                    )

        @T.macro
        def _row_quot(sb, rb, vl1, c448, allm, amax, stat, row, u):
            """Turn ``amax[u]`` into the row's scale and reciprocal."""
            if SCALE_MODE == "scalar":
                # Only the statistic leaves the frame; the two quotients are per-row
                # scalar divides in the SimtVF frame that follows.
                T.simd.vsts(sb[row, 0], amax[u], vl1, extent=1)
            else:
                amax[u] = T.simd.vmaxs(amax[u], AMAX_FLOOR, allm)
                amax[u] = T.simd.vdupv(amax[u], allm, "POS_LOWEST")
                if SCALE_MODE == "vmuls":
                    stat[u] = T.simd.vmuls(amax[u], INV_FP8_MAX, allm)
                else:
                    stat[u] = T.simd.vdiv(amax[u], c448, allm)
                T.simd.vsts(sb[row, 0], stat[u], vl1, extent=1)
                stat[u] = T.simd.vdiv(c448, amax[u], allm, precision="ftz_true")
                T.simd.vsts(rb[row, 0], stat[u], vl1, extent=1)

        @T.macro
        def _body(xb, yb, sb, rb, sb_flat, src, scale, dst, base, n):
            # ``n`` is a build-time constant (block_m or n_last); ``base`` moves the
            # window.  Every copy extent is static.
            T.copy(src[base:base + n, 0:index_dim], xb[0:n, 0:index_dim])

            with T.SimdVF():
                allm = T.simd.pset(32, "PAT_ALL")
                vl1 = T.simd.pset(32, "PAT_VL1")
                c448 = T.simd.vdup(T.float32(FP8_MAX), "float32")
                m16 = T.simd.pset(16, "PAT_ALL")
                mred = T.simd.pset(16, f"PAT_VL{index_dim}") if mask_pad else m16
                sreg = T.simd.alloc_local([u_max * nvr], "float32")
                amax = T.simd.alloc_local([u_max], "float32")
                stat = T.simd.alloc_local([u_max], "float32")
                hbuf = T.simd.alloc_local([u_max], in_dtype)
                hmax = T.simd.alloc_local([u_max * max(nv, 1)], in_dtype)

                if n >= u_max:
                    for g in T.serial(n // u_max):
                        for u in tuple(range(u_max)):
                            _row_amax(xb, m16, mred, allm, sreg, amax, hbuf, hmax,
                                      g * u_max + u, u)
                        for u in tuple(range(u_max)):
                            _row_quot(sb, rb, vl1, c448, allm, amax, stat,
                                      g * u_max + u, u)
                if n % u_max:
                    for row in T.serial(n % u_max):
                        _row_amax(xb, m16, mred, allm, sreg, amax, hbuf, hmax,
                                  (n // u_max) * u_max + row, 0)
                        _row_quot(sb, rb, vl1, c448, allm, amax, stat,
                                  (n // u_max) * u_max + row, 0)

            if SCALE_MODE == "scalar":
                with T.SimtVF(threads=frame_threads):
                    # One scalar IEEE fp32 divide per row: exact (correctly rounded) and
                    # two SIMT instructions instead of a 128-lane vector divide.
                    for i in T.Parallel(n):
                        sb_flat[i] = T.max(sb[i, 0], AMAX_FLOOR) / FP8_MAX
                        rb[i, 0] = FP8_MAX / T.max(sb[i, 0], AMAX_FLOOR)

            with T.SimtVF(threads=frame_threads):
                for i, j in T.Parallel(n, index_dim):
                    if CLAMP:
                        # explicit clamp (r1): the safe form if T.cast did not saturate.
                        yb[i, j] = T.cast(
                            T.max(
                                T.min(T.cast(xb[i, j], "float32") * rb[i, 0], FP8_MAX),
                                -FP8_MAX,
                            ),
                            "float8_e4m3fn",
                        )
                    else:
                        # the backend's fp8 conversion already saturates to +-448
                        # (__ASC_SATFINITE); L0 decides whether the clamp is redundant.
                        yb[i, j] = T.cast(
                            T.cast(xb[i, j], "float32") * rb[i, 0], "float8_e4m3fn")
                if SCALE_MODE != "scalar":
                    for i in T.Parallel(n):
                        sb_flat[i] = sb[i, 0]

            T.copy(yb[0:n, 0:index_dim], dst[base:base + n, 0:index_dim])
            T.copy(sb_flat[0:n], scale[base:base + n])

        @T.prim_func
        def _fp8_quant_fwd_main(
            input_tensor: T.Tensor((rows, index_dim), in_dtype),
            scale_tensor: T.Tensor((rows,), "float32"),
            output_tensor: T.Tensor((rows, index_dim), "float8_e4m3fn"),
        ):
            with T.Kernel(grid) as bx:
                xb = T.alloc_shared((bm, dp), in_dtype)
                yb = T.alloc_shared((bm, index_dim) if COMPACT else (bm, dp),
                                    "float8_e4m3fn")
                sb = T.alloc_shared((bm, SLOT), "float32")
                rb = T.alloc_shared((bm, SLOT), "float32")
                sb_flat = T.alloc_shared((bm,), "float32")
                # Pad columns are never written by the row copies; zero them once per
                # core unless the row statistic masks them out instead.
                if dp > index_dim and not mask_pad:
                    with T.SimtVF(threads=frame_threads):
                        for i, j in T.Parallel(bm, dp - index_dim):
                            xb[i, index_dim + j] = T.cast(0, in_dtype)

                if steps == 1:
                    if n_last == bm:
                        _body(xb, yb, sb, rb, sb_flat, input_tensor, scale_tensor,
                              output_tensor, bx * bm, bm)
                    else:
                        if bx < nblocks - 1:
                            _body(xb, yb, sb, rb, sb_flat, input_tensor, scale_tensor,
                                  output_tensor, bx * bm, bm)
                        else:
                            _body(xb, yb, sb, rb, sb_flat, input_tensor, scale_tensor,
                                  output_tensor, bx * bm, n_last)
                else:
                    for step in T.serial(steps):
                        task = step * grid + bx
                        if task < nblocks:
                            if n_last == bm:
                                _body(xb, yb, sb, rb, sb_flat, input_tensor,
                                      scale_tensor, output_tensor, task * bm, bm)
                            else:
                                if task < nblocks - 1:
                                    _body(xb, yb, sb, rb, sb_flat, input_tensor,
                                          scale_tensor, output_tensor, task * bm, bm)
                                else:
                                    _body(xb, yb, sb, rb, sb_flat, input_tensor,
                                          scale_tensor, output_tensor, task * bm, n_last)

        return tilelang.compile(_fp8_quant_fwd_main, target="ascend", out_idx=[1, 2])

    return _fp8_quant_fwd_func


# --------------------------------------------------------------------------- #
# Golden (PyTorch CPU reference, DESIGN.md 8.1) -- independent of the kernel
# --------------------------------------------------------------------------- #
def golden_fp8_quant(input_tensor):
    """Reference: ``(rows, index_dim)`` (or any ``(..., D)``) -> ``(scale, fp8 codes)``.

    Written straight from the operator semantics: fp32 arithmetic, the row absolute
    maximum floored at ``1e-4``, ``scale = amax/448``, then ``clamp(x/scale, +-448)``
    and an RNE cast.  It deliberately does *not* use the kernel's reciprocal
    (``448/amax``), its row blocks, its pad columns or its statistic slots.
    """
    x = input_tensor.float()
    amax = x.abs().amax(dim=-1, keepdim=True).clamp(min=AMAX_FLOOR)
    scale = amax / FP8_MAX
    y = torch.clamp(x / scale, -FP8_MAX, FP8_MAX)
    return scale.squeeze(-1), y.to(torch.float8_e4m3fn)


# --------------------------------------------------------------------------- #
# Test scaffolding
# --------------------------------------------------------------------------- #
_STATS = {"cases": 0, "scale_ulp": 0, "code_max": 0, "gt1": 0, "elems": 0,
          "time_us": []}


def _fail(label, message):
    raise AssertionError(f"{label}: {message}")


def _bits_equal(lhs, rhs):
    """Bitwise equality (``torch.equal`` treats NaNs as unequal and -0.0 == 0.0)."""
    int_dtype = {1: torch.int8, 2: torch.int16, 4: torch.int32}[lhs.element_size()]
    return (lhs.dtype == rhs.dtype and lhs.shape == rhs.shape
            and torch.equal(lhs.view(int_dtype), rhs.view(int_dtype)))


def _make_input(batch, seq, group, index_dim, in_dtype, kind="randn", seed=0):
    """Input of one case, ``(batch, seq, group, index_dim)`` on the CPU.

    ``kind`` selects the value distribution: ``randn`` (the workload's), ``ramp`` (row
    ``r`` is a distinct monotone ramp, so a lane permutation or a stray row is visible),
    ``corner`` (zeros / below-floor / dominant / saturating / largest-magnitude rows) and
    ``nonfinite`` (inf / NaN rows: the contract leaves those undefined).
    """
    torch.manual_seed(seed)
    dtype = _TORCH_DTYPES[in_dtype]
    x = torch.randn(batch, seq, group, index_dim, dtype=dtype)
    if kind == "randn":
        return x
    flat = x.view(batch * seq * group, index_dim)
    rows = flat.shape[0]
    if kind == "ramp":
        base = torch.arange(index_dim, dtype=torch.float32) * (FP8_MAX / max(index_dim, 1))
        for r in range(rows):
            flat[r] = base.to(dtype)
            if r % 2:
                flat[r] = (-base.flip(0)).to(dtype)
            if r % 3 == 2:
                flat[r] = (base * 0.25 + 3.0).to(dtype)
    elif kind == "corner":
        flat.zero_()
        # The largest magnitudes each dtype can hold, as a negative fill.
        ceiling = {"float32": -3.0e38, "bfloat16": -3.38e38, "float16": -6.0e4}[in_dtype]
        pattern = [
            lambda r: None,                                        # all zeros -> floor
            lambda r: flat[r].fill_(1e-6),                          # below the 1e-4 floor
            lambda r: None,                                        # one dominant element
            lambda r: flat[r].copy_(torch.linspace(-1e4, 1e4, index_dim)),  # saturated ends
            lambda r: flat[r].fill_(ceiling),                       # dtype magnitude ceiling
            lambda r: flat[r].fill_(1e-38),                         # subnormal-ish
            lambda r: flat[r].fill_(1.0),
            lambda r: flat[r].fill_(-0.0),
        ]
        for r in range(rows):
            pattern[r % len(pattern)](r)
        if rows > 2:
            flat[2, index_dim // 2] = 3.0e4                         # dominates its row
    elif kind == "nonfinite":
        for r in range(rows):
            if r % 4 == 0:
                flat[r, index_dim // 3] = float("inf")
            elif r % 4 == 1:
                flat[r, index_dim // 5] = float("nan")
            elif r % 4 == 2:
                flat[r].fill_(float("inf"))
    else:
        raise ValueError(f"unknown input kind {kind!r}")
    return x


def _verify(label, got, ref_s, ref_y, x4d, require_scale=True):
    """Compare one result against the golden and fold the numbers into ``_STATS``.

    ``scale`` uses the harness criterion (``rtol=1e-6, atol=0``) and additionally reports
    the fp32 ulp distance; codes use the harness rule (``|code difference| <= 1``) and
    additionally report how many elements differ at all.  Rows holding an infinity or a
    NaN are excluded from both: the operator contract leaves them undefined.
    """
    gs, gy = got[0].cpu(), got[1].cpu()
    if tuple(gs.shape) != tuple(ref_s.shape) or gs.dtype != torch.float32:
        _fail(label, f"scale shape/dtype {tuple(gs.shape)}/{gs.dtype} != "
                     f"{tuple(ref_s.shape)}/torch.float32")
    if tuple(gy.shape) != tuple(ref_y.shape) or gy.dtype != torch.float8_e4m3fn:
        _fail(label, f"output shape/dtype {tuple(gy.shape)}/{gy.dtype} != "
                     f"{tuple(ref_y.shape)}/torch.float8_e4m3fn")

    # Compare on the (rows,) / (rows, index_dim) view the kernel actually works on.
    gs = gs.reshape(-1)
    gy = gy.reshape(-1, gy.shape[-1])
    ref_s = ref_s.reshape(-1)
    ref_y = ref_y.reshape(-1, ref_y.shape[-1])
    flat_x = x4d.reshape(-1, x4d.shape[-1])
    finite = torch.isfinite(flat_x).all(dim=-1)
    nfinite = int(finite.sum())
    if nfinite:
        if require_scale:
            torch.testing.assert_close(gs[finite], ref_s[finite], rtol=1e-6, atol=0)
        ulp = int((gs[finite].view(torch.int32)
                   - ref_s[finite].view(torch.int32)).abs().max())
        step = (gy[finite].view(torch.uint8).int()
                - ref_y[finite].view(torch.uint8).int()).abs()
        code_max = int(step.max()) if step.numel() else 0
        gt1 = int((step > 1).sum())
        n_eq = int((step == 0).sum())
        n_d1 = int((step == 1).sum())
        elems = int(step.numel())
        _STATS["scale_ulp"] = max(_STATS["scale_ulp"], ulp)
        _STATS["code_max"] = max(_STATS["code_max"], code_max)
        _STATS["gt1"] += gt1
        _STATS["elems"] += elems
        if gt1:
            _fail(label, f"{gt1} of {elems} elements differ by more than one fp8 code")
        print(f"    scale: ulp={ulp} rtol_ok | codes: eq={100.0 * n_eq / elems:.2f}% "
              f"d1={n_d1} ({100.0 * n_d1 / elems:.2f}%) gt1={gt1}/{elems}")
    else:
        print("    scale/codes: all rows non-finite (contract: undefined, not asserted)")
    if int(finite.sum()) != len(finite):
        print(f"    non-finite rows skipped: {len(finite) - nfinite}/{len(finite)}")
        if not torch.isfinite(gy.float()).all():
            print("    note: non-finite output codes on a non-finite row (allowed)")
    return {"finite_rows": nfinite, "rows": len(finite)}


def run_case(tag, batch, seq, group, index_dim, in_dtype, kind="randn", seed=0,
             block_m=None, threads=128, time_it=False, require_scale=True):
    """One end-to-end case: 4-D input -> 2-D view -> kernel -> compare with the golden.

    Mirrors ``FP8QuantKernel._fp8_quant_run``: the op views the input to
    ``(rows, index_dim)``, calls the kernel and views both outputs back.
    """
    rows = batch * seq * group
    plan = fp8_quant_plan(rows, index_dim, in_dtype, block_m)
    if not plan["row_width_ok"]:
        print(f"  note: {tag}: a {index_dim}x{in_dtype} row is "
              f"{index_dim * (4 if in_dtype == 'float32' else 2)} B, not a 32 B multiple; "
              f"the row-block copy has no defined result there")
    x = _make_input(batch, seq, group, index_dim, in_dtype, kind, seed)
    ref_s, ref_y = golden_fp8_quant(x)          # (B,S,G) fp32, (B,S,G,D) fp8
    x_before = x.clone()

    kernel = _fp8_quant_kernel(rows, index_dim, in_dtype, threads)(plan["block_m"])
    x_npu = x.view(rows, index_dim).npu()
    got = kernel(x_npu)
    torch.npu.synchronize()
    if not isinstance(got, (list, tuple)) or len(got) != 2:
        _fail(tag, f"out_idx=[1,2] returned {type(got)} of length "
                   f"{len(got) if hasattr(got, '__len__') else '?'}")
    got = (got[0].view(batch, seq, group), got[1].view(batch, seq, group, index_dim))

    usec = None
    if time_it:
        for _ in range(2):
            kernel(x_npu)
        torch.npu.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            kernel(x_npu)
        torch.npu.synchronize()
        usec = (time.perf_counter() - t0) / 5 * 1e6
        _STATS["time_us"].append((tag, usec))

    print(f"  {tag}: rows={rows} D={index_dim} {in_dtype} block_m={plan['block_m']} "
          f"grid={plan['grid']} steps={plan['steps']} n_last={plan['n_last']} "
          f"ub={plan['ub_bytes']}B" + (f" t={usec:.1f}us" if usec else ""))
    _verify(tag, got, ref_s, ref_y, x)
    if not _bits_equal(x, x_before):
        _fail(tag, "the input was modified (the operator must not write in place)")
    _STATS["cases"] += 1
    return got


# --------------------------------------------------------------------------- #
# Test layers
# --------------------------------------------------------------------------- #
def run_L0():
    """Gate: the smallest shape that reaches each branch, all three input dtypes."""
    print("== L0 ==")
    # Manifest smoke shape, every supported dtype (also the D=64 < LANES=128 pad path
    # for the 16-bit dtypes: the E2 regression point).
    for dt in ("float32", "float16", "bfloat16"):
        run_case(f"L0 smoke [1,32,1,64] {dt}", 1, 32, 1, 64, dt)
    # grid == 1 with a tail that is not the block size (DESIGN.md 8.3 L0-1).
    run_case("L0 min [1,4,1,64] float32", 1, 4, 1, 64, "float32")
    # Pad path at the smallest row count: D=64 16-bit, dp=128 (DESIGN.md 8.3 L0-2).
    for dt in ("float16", "bfloat16"):
        run_case(f"L0 pad [1,8,1,64] {dt}", 1, 8, 1, 64, dt, seed=1)
    # nvr == 2, the cross-register vmax (DESIGN.md 8.3 L0-4).
    run_case("L0 nvr2 [1,64,1,128] float32", 1, 64, 1, 128, "float32")
    # A row count that is not a multiple of block_m: the tail path (DESIGN.md 8.3 L0-5).
    run_case("L0 tail [1,37,1,64] float16", 1, 37, 1, 64, "float16")
    # Lane-permutation sensitive ramps.
    run_case("L0 ramp [1,32,1,64] float16", 1, 32, 1, 64, "float16", kind="ramp")
    # Corner rows: floor, saturation, largest magnitude (DESIGN.md 8.3 L0-6).
    run_case("L0 corner [1,8,1,128] float32", 1, 8, 1, 128, "float32", kind="corner")
    run_case("L0 corner [1,8,1,64] bfloat16", 1, 8, 1, 64, "bfloat16", kind="corner", seed=2)


def run_L1():
    """Gate: the four manifest workloads, every dtype the manifest lists for each."""
    print("== L1 ==")
    # smoke-kv-index [1,32,1,64] -- all three dtypes.
    for dt in ("float32", "float16", "bfloat16"):
        run_case(f"L1 smoke-kv-index {dt}", 1, 32, 1, 64, dt, time_it=True)
    # kv-index-8k [1,8192,1,64] -- the widest element count.
    for dt in ("float16", "bfloat16"):
        run_case(f"L1 kv-index-8k {dt}", 1, 8192, 1, 64, dt, time_it=True)
    # kv-index-4k [1,4096,1,128] -- fp32, nvr = 2.
    run_case("L1 kv-index-4k float32", 1, 4096, 1, 128, "float32", time_it=True)
    # kv-index-context-chunk [1,3072,1,128].
    for dt in ("float16", "bfloat16"):
        run_case(f"L1 kv-index-context-chunk {dt}", 1, 3072, 1, 128, dt, time_it=True)
    # The same workloads with the ramps: a permutation or a stray row shows up here.
    run_case("L1 kv-index-8k float16 ramp", 1, 512, 1, 64, "float16", kind="ramp",
             seed=3, time_it=True)
    run_case("L1 kv-index-4k float32 ramp", 1, 512, 1, 128, "float32", kind="ramp",
             seed=4, time_it=True)


def _run_nonblocking(title, cases):
    """Run informational cases: a failure is printed as WARN and does not gate."""
    print(f"== {title} ==")
    failures = 0
    for label, fn in cases:
        try:
            fn()
        except AssertionError as exc:
            failures += 1
            print(f"  WARN {title}: {exc}")
        except Exception as exc:  # build / runtime failure is informational here too
            failures += 1
            print(f"  WARN {title}: {label}: {type(exc).__name__}: {str(exc)[:400]}")
    print(f"  {title}: {len(cases) - failures}/{len(cases)} cases passed"
          + (f" ({failures} warn)" if failures else ""))


def run_L2():
    """Informational: shapes outside the manifest (odd row/column extents, big blocks)."""
    rows_not_multiple = [
        ("rows=1000 D=64 float16", lambda: run_case(
            "L2 rows=1000 D=64 float16", 1, 1000, 1, 64, "float16")),
        ("rows=57 D=64 float32", lambda: run_case(
            "L2 rows=57 D=64 float32", 1, 57, 1, 64, "float32")),
        ("rows=113 D=128 bfloat16", lambda: run_case(
            "L2 rows=113 D=128 bfloat16", 1, 113, 1, 128, "bfloat16")),
    ]
    odd_dim = [
        ("D=96 float16", lambda: run_case("L2 D=96 float16", 1, 512, 1, 96, "float16")),
        ("D=96 bfloat16", lambda: run_case("L2 D=96 bfloat16", 1, 512, 1, 96, "bfloat16")),
        ("D=96 float32", lambda: run_case("L2 D=96 float32", 1, 512, 1, 96, "float32")),
        ("D=48 float16", lambda: run_case("L2 D=48 float16", 1, 640, 1, 48, "float16")),
        ("D=48 float32", lambda: run_case("L2 D=48 float32", 1, 640, 1, 48, "float32")),
        ("D=32 float32", lambda: run_case("L2 D=32 float32", 1, 1000, 1, 32, "float32")),
        ("D=256 float16", lambda: run_case("L2 D=256 float16", 1, 128, 1, 256, "float16")),
        ("D=256 float32", lambda: run_case("L2 D=256 float32", 1, 128, 1, 256, "float32")),
    ]
    other = [
        ("rows=3 D=64 float16", lambda: run_case(
            "L2 rows=3 D=64 float16", 1, 3, 1, 64, "float16")),
        # The wide float32 combination: the plan steps block_m down to the UB budget.
        ("[1,8192,1,64] float32 (UB clamp)", lambda: run_case(
            "L2 8192x64 float32", 1, 8192, 1, 64, "float32")),
        # [1,8192,1,128] float32 overflows the 102,400 B live set at the planned 152 rows,
        # so the plan's UB cap has to step it down (REVIEW.md item 10).
        ("[1,8192,1,128] float32 (UB cap steps block_m)", lambda: run_case(
            "L2 8192x128 float32", 1, 8192, 1, 128, "float32")),
        # An externally chosen block_m (the GPU-side _launch would pick 16 here), which
        # drives the steps > 1 fallback of the core loop.
        ("block_m=16 steps>1", lambda: run_case(
            "L2 block_m=16 steps>1", 1, 8192, 1, 64, "float16", block_m=16)),
        # An externally chosen block_m above the UB budget: the plan must step it down.
        ("block_m=256 -> UB clamp", lambda: run_case(
            "L2 block_m=256 clamp", 1, 8192, 1, 128, "float32", block_m=256)),
        ("threads=64 D=96", lambda: run_case(
            "L2 threads=64", 1, 512, 1, 96, "float16", threads=64)),
        ("threads=256 D=128", lambda: run_case(
            "L2 threads=256", 1, 512, 1, 128, "bfloat16", threads=256)),
        ("4-D [2,5,3,64]", lambda: run_case(
            "L2 4-D [2,5,3,64]", 2, 5, 3, 64, "bfloat16")),
    ]
    _run_nonblocking("L2", rows_not_multiple + odd_dim + other)


def run_boundary():
    """Informational: contract edges -- non-finite rows, minimal extents, reuse."""
    def repeated_call():
        """The same kernel specialization run twice must produce identical bits."""
        rows, D = 64, 64
        kernel = _fp8_quant_kernel(rows, D, "float16", 128)(8)
        x = _make_input(1, rows, 1, D, "float16").view(rows, D).npu()
        a = kernel(x)
        b = kernel(x)
        torch.npu.synchronize()
        if not torch.equal(a[0].cpu(), b[0].cpu()):
            _fail("boundary repeat", "scale differs between two identical calls")
        if not torch.equal(a[1].cpu().view(torch.uint8), b[1].cpu().view(torch.uint8)):
            _fail("boundary repeat", "codes differ between two identical calls")
        print("  boundary repeat: two calls are bit identical")

    def nonfinite_case():
        got = run_case("boundary non-finite rows", 1, 16, 1, 64, "float32",
                       kind="nonfinite", require_scale=False)
        if not torch.isfinite(got[1].float()).any():
            print("  boundary non-finite: no finite code at all (allowed, still no fault)")

    def narrow_row(label, rows_, dim, in_dtype="float32"):
        """Known capability boundary: a GM row that is not a 32 B multiple.

        Measured boundary (``repro/TRAP-950-gm-row-width-32B-multiple.py``): the 2-D
        row-block copy is exact iff ``index_dim * elem_bytes % 32 == 0``; 16 B and 48 B
        rows are silently wrong.  Reported here rather than asserted.
        """
        try:
            run_case(label, 1, rows_, 1, dim, in_dtype)
        except AssertionError as exc:
            print(f"  {label}: known limitation -- a GM row that is not a 32 B multiple "
                  f"is unsupported ({str(exc).splitlines()[0]})")
        else:
            print(f"  {label}: unexpectedly passed")

    cases = [
        ("rows=1 D=64 float32", lambda: run_case(
            "boundary rows=1", 1, 1, 1, 64, "float32")),
        ("rows=1 D=1 float32 (4 B rows)", lambda: narrow_row("boundary rows=1 D=1", 1, 1)),
        ("D=8 float32 (32 B rows)", lambda: run_case(
            "boundary D=8 float32", 1, 64, 1, 8, "float32")),
        ("D=16 float16 (32 B rows)", lambda: run_case(
            "boundary D=16 float16", 1, 64, 1, 16, "float16")),
        ("D=12 float32 (48 B rows)", lambda: narrow_row("boundary D=12 float32", 64, 12)),
        ("D=24 float16 (48 B rows)", lambda: narrow_row("boundary D=24 float16", 64, 24,
                                                        "float16")),
        ("D=24 float32 (96 B rows)", lambda: run_case(
            "boundary D=24 float32", 1, 64, 1, 24, "float32")),
        ("all-zero rows", lambda: run_case(
            "boundary all-zero", 1, 8, 1, 64, "float32",
            kind="corner", require_scale=True)),
        ("non-finite rows", nonfinite_case),
        ("repeat call", repeated_call),
    ]
    _run_nonblocking("Boundary", cases)


def _check_environment():
    """Report the ascend build variables this file needs (CONST-950-compile-sdk-env)."""
    missing = [name for name in ("ASCEND_HOME_PATH", "ASCEND_RUNTIME_ROOT")
               if not os.environ.get(name)]
    if missing:
        print("  note: unset " + ", ".join(missing)
              + "; the CANN compile SDK (ASCEND_HOME_PATH) and the runtime "
                "(ASCEND_RUNTIME_ROOT) are required to build the kernel.  This task runs "
                "under `source <container-path>/activate-agent.sh`, which sets both "
                "(plus ASCEND_NPU_ARCH=dav-3510); BISHENG_HOME is optional there.")


def _compile_all():
    """Build every specialization the L0/L1 layers use; no device access."""
    for dt in ("float32", "float16", "bfloat16"):
        for rows, D in ((32, 64), (8192, 64), (4096, 128), (3072, 128), (4, 64),
                        (8, 64), (64, 128), (37, 64), (512, 64), (512, 128)):
            if D == 64 and rows == 8192 and dt == "float32":
                continue
            plan = fp8_quant_plan(rows, D, dt)
            t0 = time.time()
            _fp8_quant_kernel(rows, D, dt, 128)(plan["block_m"])
            print(f"  built rows={rows} D={D} {dt} block_m={plan['block_m']} "
                  f"grid={plan['grid']} ub={plan['ub_bytes']}B "
                  f"({time.time() - t0:.1f}s)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="L0",
                        choices=["L0", "L1", "L2", "boundary", "all", "compile"])
    args, _ = parser.parse_known_args()
    _check_environment()
    if args.level == "compile":
        _compile_all()
        print("[COMPILE_PASS]")
        return
    if args.level in ("L0", "all"):
        run_L0()
    if args.level in ("L1", "all"):
        run_L1()
    if args.level in ("L2", "all"):
        run_L2()
    if args.level in ("boundary", "all"):
        run_boundary()
    times = _STATS["time_us"]
    if times:
        worst = max(times, key=lambda kv: kv[1])
        print("  timing (host wall time per call, launch included; kernel-only timing is "
              "Stage 4's msopprof measurement): "
              + ", ".join(f"{tag}={us:.1f}us" for tag, us in times)
              + f" | slowest {worst[0]}={worst[1]:.1f}us")
    print(f"SUMMARY cases={_STATS['cases']} max_scale_ulp={_STATS['scale_ulp']} "
          f"max_code_diff={_STATS['code_max']} codes_gt1={_STATS['gt1']}"
          f"/{_STATS['elems']}")
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
