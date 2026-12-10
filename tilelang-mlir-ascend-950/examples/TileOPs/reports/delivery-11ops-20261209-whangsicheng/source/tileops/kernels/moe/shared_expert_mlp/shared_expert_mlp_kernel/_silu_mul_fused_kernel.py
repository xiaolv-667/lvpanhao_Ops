# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""_silu_mul_fused_kernel -- gated activation ``out = silu(gate) * up``.

Function 2/2 of the migration harness of ``SharedExpertMLPFwdOp``
(``examples/TileOPs_se/tileops/kernels/moe/shared_expert_mlp``).  The source GPU
kernel is ``src/tileops/kernels/moe/shared_expert_mlp.py::_silu_mul_fused_kernel``
(L22-L61), called at ``SharedExpertMLPKernel.forward`` L259-L262 between the two
dense GEMMs (DESIGN.md 0.1-0.3).

Contract (unchanged from the source, DESIGN.md 1.1 / 10.3)::

    ``_silu_mul_fused_kernel(M, N, dtype_str)`` returns a callable taking
    ``(block_m, block_n)`` and returning a compiled kernel; the kernel is called
    ``kernel(gate_up)`` with ``gate_up`` of shape ``(M, 2N)`` and returns a new
    ``(M, N)`` tensor (``out_idx=-1``, single output -> bare tensor).

    ``out[t, j] = cast_dtype( silu_fp32(gate_up[t, j]) * fp32(gate_up[t, j + N]) )``

    gate half = low columns ``[0, N)``, up half = high columns ``[N, 2N)``;
    activation in fp32, one rounding to the storage dtype.

NPU form (DESIGN.md 0.6 D1-D3, 3.3):

  * pure Vector (``simd``) operator: ``T.Kernel(grid)`` one-dimensional grid,
    ``grid = ceil(M/bm) * ceil(N/bn)``, tile decoded as ``bx // nbn`` / ``bx % nbn``
    (bijection re-checked in pure Python before every build by
    ``_assert_decode_bijection``);
  * two 2-D DMA windows ``GM -> UB`` (16-bit, row stride ``2N`` elements: gate
    window at column ``n0``, up window at ``N + n0``); **no dtype cast in DMA**;
  * one ``T.SimtVF(threads=min(128, bm*bn))`` frame around the single
    ``T.Parallel(bm, bn)``: fp32 promotion, activation, one ``T.cast`` back;
  * one 2-D DMA ``UB -> GM`` (narrowed region for the tail blocks);
  * the per-element formula is dispatched **per storage dtype at trace time**
    (DESIGN.md 1.6.1): fp16 leg ``(g*u)/(1+exp(-g))`` (reassociated, no fp32
    overflow because ``|g*u| <= 65504^2 << fp32 max``), bf16 leg the source
    spelling ``g*(1/(1+exp(-g)))*u`` (a legal bf16 input can have ``exp(-g)`` and
    ``g*u`` overflow at once, where the reassociated form would give NaN);
  * non-divisible shapes take two **compile-time static** paths: ``exact`` (no
    predicate, static extents) or the runtime uniform branch (full blocks on the
    static path, tail blocks with narrowed ``am``/``an`` extents and a
    per-element predicate only in the tail VF).

Environment (CONST-950-compile-sdk-env): the build needs the CANN 9.2.1 compile
SDK and the 9.1.0 runtime.  From this operator directory::

  TMPDIR=<container-path>/tmp_s3 \\
  BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \\
  ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \\
  ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \\
  ASCEND_RT_VISIBLE_DEVICES=5 TILELANG_NPU_DEVICE=0 \\
  TILEOPS_TASK_DIR=examples/shared_expert_mlp \\
  <container-path>/python3 _silu_mul_fused_kernel.py --level L0

Layers: ``--level L0`` (DESIGN.md 8.3, six cases: both dtypes, tail path, corner
values, M=1, cross extremes), ``--level L1`` (all six manifest workloads with
their declared dtypes, ``atol=rtol=1e-2``), ``--level L2`` (informational:
repeat-call determinism + timing), ``--level Boundary`` (DESIGN.md 8.4 shapes,
2-byte DMA, extreme/NaN values, cross extremes, dtype coverage) and ``all``.

Precision gate (DESIGN.md 8.2): finite elements within ``atol = rtol = 1e-2``;
``+-inf`` must stay the same-sign infinity (a saturation to the dtype max fails);
NaN must stay NaN; ``+-0`` keeps its sign; and the count of 1-ulp differences must
stay inside the storage format's tie-flip envelope (``_ulp1_envelope``).  The
literal per-case 1e-4 rate of DESIGN.md 8.2 is printed next to the envelope: it
sits below the fp16 tie probability itself (2^-12), so it fires or not depending
on the sample size -- ``repro/CONST-950-silu-ulp1-tieflip.py`` (device-free) shows
98 of 512 4,096-element blocks crossing it at a 5.0e-5 global rate.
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

# --------------------------------------------------------------------------- #
# Budgets and heuristics (DESIGN.md 3.3 / 5.2; Ascend950PR_9579 capacities)
# --------------------------------------------------------------------------- #
ITEMSIZE = {"float16": 2, "bfloat16": 2}
UB_BUDGET = 96 * 1024  # three tile buffers; usable UB is 221184 B
UB_USABLE = 221184  # CONST-950-ub-footprint-from-artifact (216 KiB, not 248 KiB)
DEFAULT_VECTOR_CORES = 56  # torch.npu.get_device_properties: vector_core_num
DMA_ROW_FLOOR = 512  # 1 KiB contiguous DMA row for 16-bit (DESIGN.md 5.2 R2)
BN_MIN = 64
THREADS = 128
_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}
# Default knobs == the frozen wrapper's ``_activation_config()`` (K9).
DEFAULT_ACTIVATION_CONFIG = {"block_m": 128, "block_n": 256}
# Optional device index (``torch.npu.set_device``); unset -> the default device.
_DEVICE_ENV = "TILELANG_NPU_DEVICE"
_DEVICE_INDEX = None
_VECTOR_CORES = DEFAULT_VECTOR_CORES


def configure_vector_cores(n=None):
    """Inject the physical Vector core count (DESIGN.md 5.5).

    ``n`` given -> use it; ``None`` -> read ``torch.npu.get_device_properties``
    and fall back to the probe value 56.  Call it **before** the first build:
    the compilation caches are cleared so the occupancy rule is re-evaluated.
    """
    global _VECTOR_CORES
    if n is not None:
        _VECTOR_CORES = int(n)
    else:
        try:
            _VECTOR_CORES = int(
                torch.npu.get_device_properties(
                    torch.npu.current_device()
                ).vector_core_num
            )
        except Exception:  # no device / no torch_npu: keep the probe default
            _VECTOR_CORES = DEFAULT_VECTOR_CORES
    _silu_mul_fused_kernel.cache_clear()
    _build_cached.cache_clear()
    _compile.cache_clear()
    return _VECTOR_CORES


def _dtype_name(dtype):
    """'torch.float16' / torch.bfloat16 -> 'float16' / 'bfloat16'."""
    if isinstance(dtype, str):
        return dtype.replace("torch.", "")
    return str(dtype).replace("torch.", "")


def _pow2_floor(x):
    """Largest power of two <= x (x >= 1)."""
    return 1 << (x.bit_length() - 1)


def _resolve_tile(M, N, hint_m, hint_n, dtype_str):
    """Return the ``(block_m, block_n)`` actually compiled for this shape.

    DESIGN.md 5.2 R0-R4 (function body identical to ``verify_config.py``):
    R0 dtype gate, R1 clamp to the real problem, R2 DMA row-width floor,
    R3 UB capacity (halve rows first, contiguity lives in ``bn``),
    R4 occupancy (every Vector core gets a tile).
    """
    if dtype_str not in ITEMSIZE:
        raise ValueError(f"dtype must be one of {tuple(ITEMSIZE)}, got {dtype_str!r}")
    itemsize = ITEMSIZE[dtype_str]
    if M <= 0 or N <= 0:
        raise ValueError(f"M and N must be > 0, got M={M}, N={N}")
    if hint_m <= 0 or hint_n <= 0:
        raise ValueError(f"block_m/block_n must be > 0, got {hint_m}/{hint_n}")

    bm = _pow2_floor(min(hint_m, M))
    bn = _pow2_floor(min(hint_n, N))
    if N >= DMA_ROW_FLOOR:
        bn = max(bn, DMA_ROW_FLOOR)

    def ub_bytes(a, b):
        return 3 * a * b * itemsize

    while ub_bytes(bm, bn) > UB_BUDGET and bm > 1:
        bm //= 2
    while ub_bytes(bm, bn) > UB_BUDGET and bn > BN_MIN:
        bn //= 2

    def grid(a, b):
        return math.ceil(M / a) * math.ceil(N / b)

    while grid(bm, bn) < _VECTOR_CORES and bm > 1:
        bm //= 2
    while grid(bm, bn) < _VECTOR_CORES and bn > BN_MIN:
        bn //= 2
    return bm, bn


def _threads_for(bm, bn):
    """VF thread domain: ``min(128, bm*bn)``, and it must divide the tile."""
    n = bm * bn
    t = min(THREADS, n)
    assert n % t == 0, f"tile {bm}x{bn} not divisible by {t} threads"
    return t


def _act(g32, u32, dtype_str, T):
    """Per-element activation; the spelling is fixed per storage dtype.

    float16 : (g*u) / (1 + exp(-g))     -- |g*u| <= 65504^2 = 4.29e9, no fp32 overflow.
    bfloat16: g * (1/(1+exp(-g))) * u   -- source spelling. A legal bf16 input can have
              exp(-g) = inf (|g| > 88.722839) and |g*u| > fp32 max at the same time; the
              reassociated form would then be inf/inf = NaN where the source gives +-0.
    """
    if dtype_str == "bfloat16":
        return g32 * (1.0 / (1.0 + T.exp(-g32))) * u32
    return (g32 * u32) / (1.0 + T.exp(-g32))


def _decode_py(bx, nbn):
    """Python mirror of the device tile decode ``bx -> (m_blk, n_blk)``."""
    return bx // nbn, bx % nbn


def _assert_decode_bijection(nbm, nbn):
    """Full enumeration of the tile map; run before every build (cheap).

    Criteria: every ``(m_blk, n_blk)`` of the ``nbm x nbn`` grid is reached
    exactly once.  A regression of the decode (e.g. a swizzle that is not a
    bijection) then fails at construction time instead of silently skipping a
    tile -- the failure mode has no runtime error.
    """
    total = nbm * nbn
    seen = set()
    for bx in range(total):
        m_blk, n_blk = _decode_py(bx, nbn)
        assert 0 <= m_blk < nbm, f"decode: m_blk={m_blk} outside [0,{nbm}) at bx={bx}"
        assert 0 <= n_blk < nbn, f"decode: n_blk={n_blk} outside [0,{nbn}) at bx={bx}"
        seen.add((m_blk, n_blk))
    assert len(seen) == total, (
        f"decode is not a bijection for (nbm={nbm}, nbn={nbn}): "
        f"{len(seen)} of {total} tiles reached"
    )


# --------------------------------------------------------------------------- #
# Kernel factory (DESIGN.md 3.3 pseudo code, one-to-one)
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=16)
def _silu_mul_fused_kernel(M, N, dtype_str):
    """NPU factory: source entry signature; the callable takes (block_m, block_n)."""
    dtype_str = _dtype_name(dtype_str)
    if dtype_str not in ITEMSIZE:
        raise ValueError(
            f"dtype must be one of {sorted(ITEMSIZE)} (source contract fp16/bf16), "
            f"got {dtype_str!r}"
        )
    if M <= 0 or N <= 0:
        raise ValueError(f"M and N must be > 0, got M={M}, N={N}")
    return _build_cached(int(M), int(N), dtype_str)


@functools.lru_cache(maxsize=64)
def _build_cached(M, N, dtype_str):
    """Builder cache: one entry per ``(M, N, dtype_str)`` (source O1)."""

    def _func(block_m, block_n):
        return _compile(M, N, dtype_str, int(block_m), int(block_n))

    return _func


@functools.lru_cache(maxsize=64)
def _compile(M, N, dtype_str, hint_m, hint_n):
    """Resolve the tile, then build and compile the prim_func."""
    bm, bn = _resolve_tile(M, N, hint_m, hint_n, dtype_str)
    threads = _threads_for(bm, bn)
    nbn = math.ceil(N / bn)
    nbm = math.ceil(M / bm)
    grid = nbm * nbn
    exact = (M % bm == 0) and (N % bn == 0)
    _assert_decode_bijection(nbm, nbn)

    @T.prim_func
    def main(X: T.Tensor((M, 2 * N), dtype_str), Y: T.Tensor((M, N), dtype_str)):
        with T.Kernel(grid) as bx:
            g = T.alloc_shared((bm, bn), dtype_str)
            u = T.alloc_shared((bm, bn), dtype_str)
            o = T.alloc_shared((bm, bn), dtype_str)
            m0 = (bx // nbn) * bm
            n0 = (bx % nbn) * bn
            if exact:
                # Full blocks only: every extent is static, no per-element predicate.
                T.copy(X[m0 : m0 + bm, n0 : n0 + bn], g)
                T.copy(X[m0 : m0 + bm, N + n0 : N + n0 + bn], u)
                with T.SimtVF(threads=threads):
                    for i, j in T.Parallel(bm, bn):
                        g32 = T.cast(g[i, j], "float32")
                        u32 = T.cast(u[i, j], "float32")
                        o[i, j] = T.cast(_act(g32, u32, dtype_str, T), dtype_str)
                T.copy(o, Y[m0 : m0 + bm, n0 : n0 + bn])
            else:
                if m0 + bm <= M and n0 + bn <= N:
                    # Compile-time static path for the full blocks of a tail shape.
                    T.copy(X[m0 : m0 + bm, n0 : n0 + bn], g)
                    T.copy(X[m0 : m0 + bm, N + n0 : N + n0 + bn], u)
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(bm, bn):
                            g32 = T.cast(g[i, j], "float32")
                            u32 = T.cast(u[i, j], "float32")
                            o[i, j] = T.cast(_act(g32, u32, dtype_str, T), dtype_str)
                    T.copy(o, Y[m0 : m0 + bm, n0 : n0 + bn])
                else:
                    # Tail block: narrowed DMA extents; the write domain is the same
                    # narrowed region (a narrowed copy crops, it is not a predicate).
                    am = T.min(bm, M - m0)
                    an = T.min(bn, N - n0)
                    T.copy(X[m0 : m0 + am, n0 : n0 + an], g[:am, :an])
                    T.copy(X[m0 : m0 + am, N + n0 : N + n0 + an], u[:am, :an])
                    with T.SimtVF(threads=threads):
                        for i, j in T.Parallel(bm, bn):
                            if i < am and j < an:
                                g32 = T.cast(g[i, j], "float32")
                                u32 = T.cast(u[i, j], "float32")
                                o[i, j] = T.cast(
                                    _act(g32, u32, dtype_str, T), dtype_str
                                )
                    T.copy(o[:am, :an], Y[m0 : m0 + am, n0 : n0 + an])

    return tilelang.compile(
        main,
        target="ascend",
        out_idx=-1,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True},
    )


def describe_config(M, N, dtype="float16", config=None):
    """Shape coverage row for one case (DESIGN.md 5.2 / 8.3 form coverage)."""
    cfg = dict(DEFAULT_ACTIVATION_CONFIG if config is None else config)
    dtype_str = _dtype_name(dtype)
    bm, bn = _resolve_tile(M, N, cfg["block_m"], cfg["block_n"], dtype_str)
    nbn, nbm = math.ceil(N / bn), math.ceil(M / bm)
    grid = nbm * nbn
    threads = _threads_for(bm, bn)
    return {
        "M": M,
        "N": N,
        "dtype": dtype_str,
        "bm": bm,
        "bn": bn,
        "nbm": nbm,
        "nbn": nbn,
        "grid": grid,
        "waves": round(grid / _VECTOR_CORES, 2),
        "occ": round(min(1.0, grid / _VECTOR_CORES), 3),
        "threads": threads,
        "elem_per_thread": bm * bn // threads,
        "ub_bytes": 3 * bm * bn * ITEMSIZE[dtype_str],
        "ub_frac": round(3 * bm * bn * ITEMSIZE[dtype_str] / UB_USABLE, 3),
        "exact": (M % bm == 0) and (N % bn == 0),
        "m_tail": M % bm != 0,
        "n_tail": N % bn != 0,
        "am_last": M - (nbm - 1) * bm,
        "an_last": N - (nbn - 1) * bn,
        "row_stride_bytes": 2 * N * ITEMSIZE[dtype_str],
    }


# --------------------------------------------------------------------------- #
# Golden (independent: source semantics only, DESIGN.md 8.1)
# --------------------------------------------------------------------------- #
def golden_silu_mul(gate_up, N, dtype):
    """``out[t, j] = silu_fp32(gate_up[t, j]) * fp32(gate_up[t, j + N])``, one cast.

    Source semantics (DESIGN.md 0.1): deliberate use of ``torch.sigmoid`` on the
    fp32 promotion, i.e. NOT the kernel's reassociated fp16 spelling and NOT any
    tile / thread / UB concept.  Layout: gate half = low columns ``[0, N)``.
    """
    gate = gate_up[:, :N].to(torch.float32)
    up = gate_up[:, N:].to(torch.float32)
    return (gate * torch.sigmoid(gate) * up).to(_DTYPES[_dtype_name(dtype)])


def golden_silu_mul_f64(gate_up, N, dtype):
    """Ideal reference in fp64, rounded once (reporting only, not a gate)."""
    gate = gate_up[:, :N].to(torch.float64)
    up = gate_up[:, N:].to(torch.float64)
    return (gate * torch.sigmoid(gate) * up).to(_DTYPES[_dtype_name(dtype)])


def _ordered_key(t16):
    """Monotone integer key of a 16-bit float (sign-magnitude -> ordered steps)."""
    bits = (t16.contiguous().view(torch.int16).to(torch.int64)) & 0xFFFF
    mag = bits & 0x7FFF
    sign = bits >> 15
    return torch.where(sign == 1, -mag, mag)


ATOL = 1e-2  # operator-level tolerance (examples/TileOPs_se/tests/ops/test_shared_expert_mlp.py)
RTOL = 1e-2
ULP1_RATE_MAX = (
    1e-4  # DESIGN.md 8.2's literal mechanism line (reported, see _ulp1_envelope)
)
# Significand bits of the storage formats (fp16 1+10, bf16 1+7); fp32 has 1+23.
_SIGNIFICAND_BITS = {"float16": 11, "bfloat16": 8}


def _ulp1_envelope(dtype_str, n):
    """How many 1-ulp differences the documented tie-flip mechanism can explain.

    A storage-dtype rounding is flipped only when the fp32 intermediate lands
    within ~1 fp32 ulp of a storage tie point: 2^-(24-11+1) = 2^-12 per element
    for fp16, 2^-15 for bf16.  DESIGN.md 8.2 asks for exactly this attribution
    ("it must be explainable by the device expf/division being <= 1 fp32 ulp
    away from torch"); its flat 1e-4 figure is below the fp16 tie probability
    itself, so the envelope below (3*lambda + 8) is used and the flat rate is
    printed next to it.  A mechanism error is orders of magnitude above it
    (e.g. the rejected tanh spelling: 179 ulp, 1.16e-3 violation rate).
    """
    lam = n * (2.0 ** (_SIGNIFICAND_BITS[dtype_str] - 23))
    return lam, int(math.ceil(3.0 * lam + 8.0))


def _compare(got, ref, dtype, ideal=None):
    """Compare against the golden; returns ``(ok, stats)``.

    Hard gate (DESIGN.md 8.2): finite elements within ``atol + rtol*|ref|``;
    non-finite elements only agree as same-sign infinity or NaN on both sides
    (a saturation to the dtype max is a failure); ``+-0`` must keep its sign.
    Mechanism line: the count of 1-ulp differences must stay inside the tie-flip
    envelope of ``_ulp1_envelope`` (DESIGN.md 8.2's intent: such differences are
    only acceptable when the device ``expf``/division being <= 1 fp32 ulp away
    from torch explains them); the literal 1e-4 flat rate is printed alongside.
    """
    got_f, ref_f = got.float(), ref.float()
    finite = torch.isfinite(ref_f) & torch.isfinite(got_f)
    diff = (got_f - ref_f).abs()
    absmax = float(ref_f[finite].abs().max()) if bool(finite.any()) else 0.0
    max_abs = float(diff[finite].max()) if bool(finite.any()) else 0.0
    nz = finite & (ref_f != 0)
    max_rel = float((diff[nz] / ref_f[nz].abs()).max()) if bool(nz.any()) else 0.0
    bound = ATOL + RTOL * ref_f.abs()
    over = finite & (diff > bound)
    same_inf = torch.isinf(ref_f) & torch.isinf(got_f) & (ref_f.sign() == got_f.sign())
    both_nan = torch.isnan(ref_f) & torch.isnan(got_f)
    nonfinite_mismatch = int((~finite & ~(same_inf | both_nan)).sum())
    zeros = (ref_f == 0) & (got_f == 0)
    zero_sign_mismatch = int(
        (torch.signbit(ref_f) != torch.signbit(got_f))[zeros].sum()
    )
    n_finite = int(finite.sum())
    ulp = (_ordered_key(got) - _ordered_key(ref)).abs().to(torch.float64)
    ulp = ulp[finite]
    max_ulp = float(ulp.max()) if n_finite else 0.0
    ulp1_count = int((ulp >= 1).sum())
    ulp1_rate = ulp1_count / n_finite if n_finite else 0.0
    viol_rate = float((ulp > 1).sum()) / n_finite if n_finite else 0.0
    lam, ulp1_limit = _ulp1_envelope(_dtype_name(dtype), n_finite)
    max_ulp_ideal = None
    if ideal is not None:
        iu = (_ordered_key(got) - _ordered_key(ideal)).abs().to(torch.float64)
        iu = iu[finite]
        max_ulp_ideal = float(iu.max()) if n_finite else 0.0
    ok = (
        not bool(over.any())
        and nonfinite_mismatch == 0
        and zero_sign_mismatch == 0
        and ulp1_count <= ulp1_limit
    )
    stats = {
        "max_abs": max_abs,
        "max_rel": max_rel,
        "absmax": absmax,
        "max_ulp": max_ulp,
        "max_ulp_ideal": max_ulp_ideal,
        "ulp1_count": ulp1_count,
        "ulp1_rate": ulp1_rate,
        "ulp1_limit": ulp1_limit,
        "ulp1_lambda": lam,
        "viol_rate": viol_rate,
        "violations": int(over.sum()),
        "nonfinite_mismatch": nonfinite_mismatch,
        "zero_sign_mismatch": zero_sign_mismatch,
        "nan": int(torch.isnan(got_f).sum()),
        "inf": int(torch.isinf(got_f).sum()),
        "n": int(got_f.numel()),
    }
    return ok, stats


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
def _make_random_input(M, N, dtype, seed=0, scale=0.5):
    """Workload-distribution input on the host (contiguous, gate low / up high)."""
    dt = _DTYPES[_dtype_name(dtype)]
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((M, 2 * N), generator=gen) * scale
    return x.to(dt)


def _make_pair_input(M, N, dtype, pairs):
    """Fill both halves from a cyclic table of ``(gate, up)`` pairs.

    Every tile of every shape variation sees every pair (``idx % len(pairs)``),
    so a corner/extreme case cannot be missed by a particular tile mapping.
    """
    dt = _DTYPES[_dtype_name(dtype)]
    idx = torch.arange(M * N, dtype=torch.int64).reshape(M, N) % len(pairs)
    g = torch.tensor([p[0] for p in pairs], dtype=torch.float32)[idx]
    u = torch.tensor([p[1] for p in pairs], dtype=torch.float32)[idx]
    x = torch.empty((M, 2 * N), dtype=torch.float32)
    x[:, :N] = g
    x[:, N:] = u
    return x.to(dt)


# Corner values (DESIGN.md 8.3 L0-4 / 8.4 numeric): both operand slots.
CORNER_PAIRS = (
    (0.0, 1.0),
    (-0.0, 1.0),
    (1.0, 1.0),
    (-1.0, 1.0),
    (0.5, -0.5),
    (float("inf"), 1.0),
    (float("-inf"), 1.0),
    (float("nan"), 1.0),
    (1.0, float("inf")),
    (1.0, float("-inf")),
    (1.0, float("nan")),
    (-1.0, float("inf")),
    (0.0, float("inf")),  # 0*inf -> NaN on both sides
    (-1000.0, 1.0),  # fp32 exp overflow -> sigma == 0 exactly
    (2.0**-24, 2.0**-24),  # subnormal
)

# fp16 corner additions: |g*u| and cast saturation (DESIGN.md 8.3 L0-4 / 8.4).
CORNER_PAIRS_F16 = CORNER_PAIRS + (
    (65504.0, 1.0),  # dtype max
    (-65504.0, -1.0),
    (65504.0, 65504.0),  # product 4.29e9 -> +inf, must not clamp to 65504
    (1.0, 65504.0),
    (-1000.0, 65504.0),  # sigma == 0 -> -0.0 (not -inf)
)

# bf16 corner additions: the storage max is ~ fp32 max (DESIGN.md 8.3 L0-4).
CORNER_PAIRS_BF16 = CORNER_PAIRS + (
    (3.3895313892515355e38, 1.0),  # bf16 max
    (1.7e38, 2.0),  # product past the bf16 max -> +inf, must not clamp
    (3.3895313892515355e38, 3.3895313892515355e38),  # fp32 product overflows
    (-1000.0, 1e38),  # sigma == 0 -> -0.0
)

# Cross extremes: one operand drives exp(-g) to inf, the other drives g*u out of
# the fp32 range (the region REVIEW.md problem 1 found; same pairs as
# verify_equiv.py::cross_extreme_cases).
CROSS_PAIRS_BF16 = (
    (-200.0, 1e38),
    (-1e30, 1e10),
    (-3.3895313892515355e38, 2.0),
    (-3.004e38, 1.203),
    (3.3895313892515355e38, 2.0),
    (-200.0, -1e38),
)
CROSS_PAIRS_F16 = (
    (-65504.0, 32752.0),
    (-65504.0, 65504.0),
    (65504.0, 32752.0),
    (-1000.0, 65504.0),
)


def _corner_pairs(dtype):
    return CORNER_PAIRS_BF16 if _dtype_name(dtype) == "bfloat16" else CORNER_PAIRS_F16


def _cross_pairs(dtype):
    return CROSS_PAIRS_BF16 if _dtype_name(dtype) == "bfloat16" else CROSS_PAIRS_F16


# --------------------------------------------------------------------------- #
# Case runner
# --------------------------------------------------------------------------- #
_RISK_LEDGER = {}


def _note_risk(risk, label, ok, note=""):
    if not risk:
        return
    _RISK_LEDGER.setdefault(risk, []).append((label, "pass" if ok else "FAIL", note))


def _prepare_device():
    global _DEVICE_INDEX
    raw = os.environ.get(_DEVICE_ENV)
    if raw is not None and raw.strip() != "":
        _DEVICE_INDEX = int(raw)
        torch.npu.set_device(_DEVICE_INDEX)
    return _DEVICE_INDEX


def _device():
    return f"npu:{_DEVICE_INDEX}" if _DEVICE_INDEX is not None else "npu"


def run_case(
    M,
    N,
    dtype="bfloat16",
    seed=0,
    tag="",
    config=None,
    pairs=None,
    check_determinism=False,
    time_it=False,
    risk=None,
):
    """Build, run and check one case on the device against the CPU golden."""
    cfg = dict(DEFAULT_ACTIVATION_CONFIG if config is None else config)
    dtype_str = _dtype_name(dtype)
    label = f"{tag} ({M},{N}) {dtype_str}" if tag else f"({M},{N}) {dtype_str}"
    row = describe_config(M, N, dtype_str, cfg)
    print(
        f"  cfg {label}: hint=({cfg['block_m']},{cfg['block_n']}) -> "
        f"bm={row['bm']} bn={row['bn']} nbm={row['nbm']} nbn={row['nbn']} "
        f"grid={row['grid']} waves={row['waves']} occ={row['occ']} "
        f"threads={row['threads']} e/t={row['elem_per_thread']} "
        f"ub={row['ub_bytes']}B ({row['ub_frac']:.1%}) exact={row['exact']} "
        f"tails=({int(row['m_tail'])},{int(row['n_tail'])}) "
        f"last=(am={row['am_last']},an={row['an_last']}) "
        f"row_stride={row['row_stride_bytes']}B",
        flush=True,
    )

    if pairs is None:
        x_cpu = _make_random_input(M, N, dtype, seed=seed)
        kind = "random"
    else:
        x_cpu = _make_pair_input(M, N, dtype, pairs)
        kind = f"pairs[{len(pairs)}]"
    x_dev = x_cpu.to(_device())
    kernel = _silu_mul_fused_kernel(M, N, dtype_str)(**cfg)

    started = time.perf_counter()
    out_dev = kernel(x_dev)
    torch.npu.synchronize()
    wall_us = (time.perf_counter() - started) * 1e6
    got = out_dev.cpu()
    assert tuple(got.shape) == (M, N), (
        f"{label}: out shape {tuple(got.shape)} != {(M, N)}"
    )
    assert got.dtype is _DTYPES[dtype_str], f"{label}: out dtype {got.dtype}"

    deterministic = None
    if check_determinism:
        again = kernel(x_dev).cpu()
        deterministic = bool(torch.equal(got, again))
        assert deterministic, f"{label}: two runs of the same input differ bitwise"

    perf = None
    if time_it:
        for _ in range(2):
            kernel(x_dev)
        torch.npu.synchronize()
        started = time.perf_counter()
        rounds = 5
        for _ in range(rounds):
            kernel(x_dev)
        torch.npu.synchronize()
        perf = (time.perf_counter() - started) / rounds * 1e6

    ref = golden_silu_mul(x_cpu, N, dtype_str)
    ideal = golden_silu_mul_f64(x_cpu, N, dtype_str)
    ok, stats = _compare(got, ref, dtype_str, ideal)

    result = {
        "label": label,
        "ok": ok,
        "kind": kind,
        "config": row,
        "deterministic": deterministic,
        "wall_us": wall_us,
        "timed_us": perf,
    }
    result.update(stats)
    print(
        f"  {'OK  ' if ok else 'FAIL'} {label} [{kind}]: "
        f"max_abs={stats['max_abs']:.6g} max_rel={stats['max_rel']:.6g} "
        f"absmax={stats['absmax']:.4g} ulp={stats['max_ulp']:.3f} "
        f"ulp_vs_f64={stats['max_ulp_ideal']:.3f} "
        f"ulp1={stats['ulp1_count']}/{stats['n']} "
        f"(rate={stats['ulp1_rate']:.2e}, literal_1e-4_line={ULP1_RATE_MAX:.0e}, "
        f"envelope={stats['ulp1_limit']}) "
        f"viol(>1ulp)_rate={stats['viol_rate']:.2e} "
        f"nonfinite_mismatch={stats['nonfinite_mismatch']} "
        f"zero_sign={stats['zero_sign_mismatch']} over={stats['violations']} "
        f"(nan={stats['nan']} inf={stats['inf']} n={stats['n']}) "
        f"wall={wall_us:.1f}us"
        + (f" timed={perf:.1f}us" if perf else "")
        + (f" deterministic={deterministic}" if deterministic is not None else ""),
        flush=True,
    )
    _note_risk(risk, label, ok)
    del x_cpu, x_dev, out_dev, got, ref, ideal, kernel
    torch.npu.empty_cache()
    return result


def _run_cases(cases, blocking, **common):
    """Run a case table; ``blocking`` raises on the first failure, else warns."""
    results, failures = [], []
    for case in cases:
        kwargs = dict(common)
        kwargs.update(case)
        try:
            result = run_case(**kwargs)
            results.append(result)
            if not result["ok"]:
                failures.append(result)
        except Exception as exc:  # noqa: BLE001 - classified by the caller
            label = kwargs.get("tag", str(kwargs))
            failures.append({"label": label, "error": repr(exc)})
            print(f"  WARN {label}: {exc}", flush=True)
            if blocking:
                raise
    return results, failures


# --------------------------------------------------------------------------- #
# L0: DESIGN.md 8.3 -- six cases (both dtypes, tail path, corner values, M=1,
#     cross extremes)
# --------------------------------------------------------------------------- #
L0_CASES = (
    dict(tag="L0-1 smoke full-block bf16", M=32, N=128, dtype="bfloat16"),
    dict(tag="L0-2 smoke full-block fp16", M=32, N=128, dtype="float16", risk="R-5"),
    dict(tag="L0-3 column tail an=88", M=200, N=600, dtype="bfloat16", risk="R-9"),
    dict(
        tag="L0-4 corner values bf16",
        M=64,
        N=512,
        dtype="bfloat16",
        pairs=CORNER_PAIRS_BF16,
        risk="C8-bf16-cast",
    ),
    dict(tag="L0-5 decode M=1", M=1, N=512, dtype="bfloat16"),
    dict(
        tag="L0-6a cross extremes bf16",
        M=32,
        N=128,
        dtype="bfloat16",
        pairs=CROSS_PAIRS_BF16,
        risk="B1-dtype-dispatch",
    ),
    dict(
        tag="L0-6b cross extremes fp16",
        M=32,
        N=128,
        dtype="float16",
        pairs=CROSS_PAIRS_F16,
        risk="B1-dtype-dispatch",
    ),
)


def run_L0():
    results, failures = _run_cases(L0_CASES, blocking=True)
    dtypes = {r["config"]["dtype"] for r in results}
    assert dtypes == {"float16", "bfloat16"}, f"L0 dtype coverage {dtypes}"
    assert any(r["config"]["m_tail"] or r["config"]["n_tail"] for r in results), (
        "L0 never exercises the tail path"
    )
    assert any(r["config"]["exact"] for r in results), (
        "L0 never exercises the exact path"
    )
    assert any(r["config"]["M"] == 1 for r in results), (
        "L0 never exercises the M=1 decode form"
    )
    assert any(r["kind"].startswith("pairs") for r in results), (
        "L0 has no corner-value case"
    )
    print(
        f"  L0: {len(results)} cases, failures={len(failures)}, "
        f"max ulp={max(r['max_ulp'] for r in results):.3f}, "
        f"max ulp1={max(r['ulp1_count'] for r in results)}"
        f"/{min(r['ulp1_limit'] for r in results)} (worst envelope), "
        f"max ulp1_rate={max(r['ulp1_rate'] for r in results):.2e}, "
        f"max nonfinite_mismatch={max(r['nonfinite_mismatch'] for r in results)}"
    )
    return results, failures


# --------------------------------------------------------------------------- #
# L1: every manifest workload with its declared dtype (DESIGN.md 8.4)
# --------------------------------------------------------------------------- #
L1_CASES = (
    dict(tag="smoke-t32-h256-s128 bf16", M=32, N=128, dtype="bfloat16"),
    dict(tag="smoke-t32-h256-s128 fp16", M=32, N=128, dtype="float16", risk="R-5"),
    dict(tag="kimi-k2-t1", M=1, N=18432, dtype="bfloat16"),
    dict(tag="kimi-k2-t512", M=512, N=18432, dtype="bfloat16", risk="R-4"),
    dict(tag="ds-v3-t32 bf16", M=32, N=2048, dtype="bfloat16"),
    dict(tag="ds-v3-t32 fp16", M=32, N=2048, dtype="float16", risk="R-5"),
    dict(tag="ds-v3-t4096", M=4096, N=2048, dtype="bfloat16"),
    dict(tag="glm45-t32", M=32, N=1536, dtype="bfloat16"),
)


def run_L1():
    results, failures = _run_cases(L1_CASES, blocking=True)
    # every manifest workload must take the predicate-free full-block path
    assert all(r["config"]["exact"] for r in results), (
        "a manifest workload needs the tail path"
    )
    print(
        f"  L1: {len(results)} cases, failures={len(failures)}, "
        f"max_abs={max(r['max_abs'] for r in results):.4g}, "
        f"max ulp={max(r['max_ulp'] for r in results):.3f}, "
        f"max ulp1={max(r['ulp1_count'] for r in results)}"
        f"/{max(r['ulp1_limit'] for r in results)} (per-case envelope), "
        f"max ulp1_rate={max(r['ulp1_rate'] for r in results):.2e}, "
        f"max nonfinite_mismatch={max(r['nonfinite_mismatch'] for r in results)}"
    )
    return results, failures


# --------------------------------------------------------------------------- #
# L2: informational -- repeat-call determinism (DESIGN.md 8.4) + timing
# --------------------------------------------------------------------------- #
L2_CASES = (
    dict(
        tag="L2 det ds-v3-t4096",
        M=4096,
        N=2048,
        dtype="bfloat16",
        check_determinism=True,
    ),
    dict(
        tag="L2 det kimi-k2-t512",
        M=512,
        N=18432,
        dtype="bfloat16",
        check_determinism=True,
    ),
    dict(tag="L2 perf smoke", M=32, N=128, dtype="bfloat16", time_it=True),
    dict(tag="L2 perf kimi-k2-t1", M=1, N=18432, dtype="bfloat16", time_it=True),
    dict(tag="L2 perf kimi-k2-t512", M=512, N=18432, dtype="bfloat16", time_it=True),
    dict(tag="L2 perf ds-v3-t32", M=32, N=2048, dtype="bfloat16", time_it=True),
    dict(tag="L2 perf ds-v3-t4096", M=4096, N=2048, dtype="bfloat16", time_it=True),
    dict(tag="L2 perf glm45-t32", M=32, N=1536, dtype="bfloat16", time_it=True),
)


def _check_dtype_dispatch_source():
    """Device-source fingerprint: the two dtype legs must not be one expression.

    ``--compile`` passing only proves both legs build; the dtype dispatch is real
    only when the generated code carries mutually exclusive casts (DESIGN.md 3.3 /
    9.1 R-5, REVIEW revision-1 acceptance criterion).
    """
    failures = []
    pairs = (
        ("bfloat16", "__float22bfloat162_rn", "__float22half2_rn"),
        ("float16", "__float22half2_rn", "__float22bfloat162_rn"),
    )
    for dtype_str, want, forbid in pairs:
        src = _silu_mul_fused_kernel(32, 2048, dtype_str)(
            **DEFAULT_ACTIVATION_CONFIG
        ).get_kernel_source()
        ok = (want in src) and (forbid not in src)
        print(
            f"  {'OK  ' if ok else 'WARN'} dispatch {dtype_str}: {want}={want in src} "
            f"{forbid}={forbid in src} expf_count={src.count('expf')} "
            f"vdiv_present={'/v__' in src or '/__' in src}"
        )
        if not ok:
            failures.append(f"dispatch fingerprint {dtype_str}")
    return failures


def _check_gate_discrimination():
    """Negative control for the precision gate itself: it must be able to fail.

    Accepts an exact copy and a single 1-ulp difference; rejects an infinity
    saturated to the dtype max (DESIGN.md 8.2's "no clamp" rule), a sign-flipped
    zero, and a 2-ulp error on 100 elements (above the tie envelope).
    """
    failures = []
    for dtype_str in ("bfloat16", "float16"):
        dt = _DTYPES[dtype_str]
        fmax = 65504.0 if dtype_str == "float16" else 3.3895313892515355e38
        ref = torch.tensor(
            [[float("inf"), float("-inf"), float("nan"), -0.0, 0.0]], dtype=dt
        )
        sat = torch.tensor([[fmax, -fmax, float("nan"), -0.0, 0.0]], dtype=dt)
        ok_sat, _ = _compare(sat, ref, dtype_str)
        ok_exact, _ = _compare(ref.clone(), ref, dtype_str)
        ok_zero, _ = _compare(
            torch.tensor([[0.0]], dtype=dt), torch.tensor([[-0.0]], dtype=dt), dtype_str
        )
        base = torch.ones(100, dtype=dt)
        two_ulp = (base.view(torch.int16) + 2).view(dt)
        ok_2ulp, st_2ulp = _compare(two_ulp, base, dtype_str)
        one_ulp = torch.cat([(base[:1].view(torch.int16) + 1).view(dt), base[1:]])
        ok_1ulp, _ = _compare(one_ulp, base, dtype_str)
        checks = (
            ("exact copy accepted", ok_exact),
            ("inf->fmax saturation rejected", not ok_sat),
            ("sign-flipped zero rejected", not ok_zero),
            (f"2-ulp x100 rejected (ulp1={st_2ulp['ulp1_count']})", not ok_2ulp),
            ("single 1-ulp accepted", ok_1ulp),
        )
        for label, good in checks:
            print(f"  {'OK  ' if good else 'WARN'} gate-control {dtype_str} {label}")
            if not good:
                failures.append(f"gate-control {dtype_str} {label}")
    return failures


def run_L2():
    warnings = []
    # host-only golden self-check: the shipped expression must equal the literal
    # DESIGN.md 8.1 form, and the fp64 ideal must stay within one storage ulp.
    gen = torch.Generator().manual_seed(17)
    raw = (torch.randn((9, 40), generator=gen) * 0.5).to(torch.float32)
    for dtype_str in ("bfloat16", "float16"):
        dt = _DTYPES[dtype_str]
        x = raw.to(dt)
        full = golden_silu_mul(x, 20, dtype_str)
        lit = (
            x[:, :20].float() * torch.sigmoid(x[:, :20].float()) * x[:, 20:].float()
        ).to(dt)
        ideal = golden_silu_mul_f64(x, 20, dtype_str)
        iu = (_ordered_key(full) - _ordered_key(ideal)).abs()
        same = bool(torch.equal(full, lit))
        print(
            f"  golden self-check {dtype_str}: literal={same} "
            f"ulp_vs_f64={int(iu.max())} nan_agree={bool((torch.isnan(full) == torch.isnan(ideal)).all())}"
        )
        if not same:
            warnings.append(f"golden self-check failed for {dtype_str}")
    for item in _check_dtype_dispatch_source():
        warnings.append(item)
    for item in _check_gate_discrimination():
        warnings.append(item)
    results, failures = _run_cases(L2_CASES, blocking=False)
    for w in failures:
        warnings.append(f"L2 {w.get('label')}: {w.get('error', 'precision failure')}")
    print(
        f"  L2: {len(results)} cases, {len(warnings)} warning(s); timing values are "
        f"indicative only (device contention, DESIGN.md 9.1 R-1)"
    )
    return warnings


# --------------------------------------------------------------------------- #
# Boundary: DESIGN.md 8.4 -- non-divisible shapes, T=1, 2-byte DMA, extreme
#           values, cross extremes, dtype coverage, R-12 wrapper hint
# --------------------------------------------------------------------------- #
BOUNDARY_CASES = (
    dict(tag="B-1 minimal (1,1) 2B DMA bf16", M=1, N=1, dtype="bfloat16", risk="R-8"),
    dict(tag="B-2 minimal (1,1) 2B DMA fp16", M=1, N=1, dtype="float16", risk="R-8"),
    dict(tag="B-3 M=1 column tail n=100", M=1, N=100, dtype="bfloat16"),
    dict(tag="B-4 column tail an=1", M=7, N=65, dtype="bfloat16"),
    dict(tag="B-5 row tail M=33", M=33, N=2048, dtype="bfloat16"),
    dict(tag="B-6 bn=32 an=5", M=512, N=37, dtype="bfloat16"),
    dict(tag="B-7 column tail an=88", M=200, N=600, dtype="bfloat16"),
    dict(tag="B-8 double tail (4097,2049) bf16", M=4097, N=2049, dtype="bfloat16"),
    dict(tag="B-9 double tail (4097,2049) fp16", M=4097, N=2049, dtype="float16"),
    dict(
        tag="B-10 numeric corners bf16",
        M=64,
        N=512,
        dtype="bfloat16",
        pairs=CORNER_PAIRS_BF16,
        risk="C8-bf16-cast",
    ),
    dict(
        tag="B-11 numeric corners fp16",
        M=64,
        N=512,
        dtype="float16",
        pairs=CORNER_PAIRS_F16,
        risk="C8-fp16-cast",
    ),
    dict(
        tag="B-12 cross extremes bf16",
        M=32,
        N=128,
        dtype="bfloat16",
        pairs=CROSS_PAIRS_BF16,
        risk="B1-dtype-dispatch",
    ),
    dict(
        tag="B-13 cross extremes fp16",
        M=32,
        N=128,
        dtype="float16",
        pairs=CROSS_PAIRS_F16,
        risk="B1-dtype-dispatch",
    ),
    dict(
        tag="B-14 wrapper hint block_n=256 (effective 512)",
        M=32,
        N=2048,
        dtype="bfloat16",
        config={"block_m": 128, "block_n": 256},
        risk="R-12",
    ),
    # DESIGN.md 8.4 dtype coverage: the tail shape of L0-3 with the other dtype.
    dict(tag="B-15 column tail an=88 fp16", M=200, N=600, dtype="float16"),
)


def _check_contract_rejections():
    """Raises, not silent wrong tiles (DESIGN.md 5.2 R0/R1)."""
    failures = []
    checks = (
        (dict(M=4, N=64, dtype_str="float32"), ValueError, "dtype whitelist"),
        (dict(M=0, N=64, dtype_str="bfloat16"), ValueError, "M > 0"),
        (dict(M=4, N=0, dtype_str="bfloat16"), ValueError, "N > 0"),
    )
    for kwargs, exc, what in checks:
        try:
            _silu_mul_fused_kernel(kwargs["M"], kwargs["N"], kwargs["dtype_str"])
        except exc as err:
            print(f"  OK   contract {what}: {type(err).__name__}: {err}")
        else:
            failures.append(f"contract {what} was accepted")
            print(f"  WARN contract {what} was accepted")
    # bad hint reaches the resolver at build time
    try:
        _silu_mul_fused_kernel(8, 64, "bfloat16")(block_m=0, block_n=64)
    except ValueError as err:
        print(f"  OK   contract block_m>0: {type(err).__name__}: {err}")
    except Exception as err:  # noqa: BLE001 - any rejection is the point
        print(f"  OK   contract block_m>0: {type(err).__name__}: {err}")
    else:
        failures.append("contract block_m=0 was accepted")
    return failures


def _check_decode_bijection():
    """Build-time decode check + a negative control that proves it can fail."""
    failures = []
    for nbm, nbn in ((1, 1), (32, 2), (2, 4), (129, 5), (1, 72)):
        _assert_decode_bijection(nbm, nbn)
    print("  OK   decode bijection holds for (1,1)/(32,2)/(2,4)/(129,5)/(1,72)")
    original = globals()["_decode_py"]
    globals()["_decode_py"] = lambda bx, nbn: (0, 0)  # deliberately broken map
    try:
        _assert_decode_bijection(4, 3)
    except AssertionError as err:
        print(f"  OK   decode negative control fired: {err}")
    else:
        failures.append("decode negative control did not fire")
        print("  WARN decode negative control did not fire")
    finally:
        globals()["_decode_py"] = original
    return failures


def _check_r12_hint():
    """R-12: ``block_n`` is a lower bound shared with the GEMM stages (DESIGN.md 9.1)."""
    failures = []
    checks = (
        ((32, 2048), {"block_m": 128, "block_n": 256}, 512),
        ((32, 2048), {"block_m": 128, "block_n": 512}, 512),
        ((1, 18432), {"block_m": 128, "block_n": 256}, 256),
        ((32, 128), {"block_m": 128, "block_n": 256}, 64),
        ((512, 37), {"block_m": 128, "block_n": 256}, 32),
    )
    for (M, N), cfg, want_bn in checks:
        row = describe_config(M, N, "bfloat16", cfg)
        ok = row["bn"] == want_bn
        print(
            f"  {'OK  ' if ok else 'WARN'} R-12 (M={M},N={N}) hint block_n={cfg['block_n']} "
            f"-> bn={row['bn']} (expected {want_bn})"
        )
        if not ok:
            failures.append(
                f"R-12 hint (M={M},N={N}) hint={cfg['block_n']} -> bn={row['bn']}"
            )
    return failures


# Named value assertions (DESIGN.md 8.3 L0-4 / 8.4): overflow must become +-inf
# (never a clamp to the dtype max), sigma == 0 must give a signed zero, and the
# cross-extreme pairs must agree with the source spelling rather than NaN.
_NAMED_VALUES = {
    "bfloat16": (
        ("g=1.7e38,u=2 product past bf16 max -> +inf", 1.7e38, 2.0, float("inf")),
        (
            "g=bf16 max,u=1 -> finite max (sigma==1)",
            3.3895313892515355e38,
            1.0,
            3.3895313892515355e38,
        ),
        ("g=-1000 -> sigma==0 -> -0.0", -1000.0, 1e38, -0.0),
        ("cross g=-200,u=1e38 -> -0.0 (not NaN)", -200.0, 1e38, -0.0),
        ("g=+inf,u=0 -> NaN (inf*0)", float("inf"), 0.0, float("nan")),
        ("g=-inf,u=1 -> NaN (sigma==0, -inf*0)", float("-inf"), 1.0, float("nan")),
    ),
    "float16": (
        ("g=u=65504 -> product 4.29e9 -> +inf", 65504.0, 65504.0, float("inf")),
        ("g=65504,u=1 -> finite max", 65504.0, 1.0, 65504.0),
        ("g=-1000 -> sigma==0 -> -0.0", -1000.0, 65504.0, -0.0),
        ("g=+inf,u=1 -> +inf", float("inf"), 1.0, float("inf")),
        ("g=+inf,u=0 -> NaN (inf*0)", float("inf"), 0.0, float("nan")),
        ("subnormal 2^-24 * 2^-24 -> 0", 2.0**-24, 2.0**-24, 0.0),
    ),
}


def _check_named_values():
    """One row per named value: assert the output value (and zero sign) directly."""
    failures = []
    N = 128
    for dtype_str, items in _NAMED_VALUES.items():
        M = len(items)
        x = torch.empty((M, 2 * N), dtype=torch.float32)
        for i, (_label, g, u, _want) in enumerate(items):
            x[i, :N] = g
            x[i, N:] = u
        x = x.to(_DTYPES[dtype_str])
        out = (
            _silu_mul_fused_kernel(M, N, dtype_str)(**DEFAULT_ACTIVATION_CONFIG)(
                x.to(_device())
            )
            .cpu()
            .float()
        )
        for i, (label, _g, _u, want) in enumerate(items):
            got = float(out[i, 0])
            if math.isnan(want):
                ok = math.isnan(got)
            else:
                ok = (got == want) and (
                    math.copysign(1.0, got) == math.copysign(1.0, want)
                )
            print(
                f"  {'OK  ' if ok else 'WARN'} named {dtype_str} {label}: got={got!r}"
            )
            if not ok:
                failures.append(f"named {dtype_str} {label}: got {got!r} want {want!r}")
    return failures


def _check_lane1_cast():
    """R-8 residual: a 1x1 tile has one lane, so the store cast is the C-style one.

    DESIGN.md 3.5 C8 left this branch unmeasured (the vector builtins are used for
    lanes in {2,4,8}).  Two assertions: the generated code really takes the scalar
    path (no ``__float22*_rn``), and overflow still becomes +inf (no saturation).
    """
    failures = []
    cases = (
        ("bfloat16", 1.7e38, 2.0, float("inf"), "__float22bfloat162_rn"),
        ("float16", 65504.0, 65504.0, float("inf"), "__float22half2_rn"),
    )
    for dtype_str, g, u, want, builtin in cases:
        kernel = _silu_mul_fused_kernel(1, 1, dtype_str)(**DEFAULT_ACTIVATION_CONFIG)
        src = kernel.get_kernel_source()
        scalar = builtin not in src
        x = torch.tensor([[g, u]], dtype=torch.float32).to(_DTYPES[dtype_str])
        got = float(kernel(x.to(_device())).cpu().float()[0, 0])
        ok = scalar and got == want
        print(
            f"  {'OK  ' if ok else 'WARN'} lane1 {dtype_str}: got={got!r} want={want!r} "
            f"scalar_cast_path={scalar} ({builtin} absent)"
        )
        if not ok:
            failures.append(
                f"lane1 {dtype_str}: got {got!r} (scalar path={scalar}), want {want!r}"
            )
    return failures


def run_boundary():
    results, failures = _run_cases(BOUNDARY_CASES, blocking=False)
    structural = (
        _check_contract_rejections()
        + _check_decode_bijection()
        + _check_r12_hint()
        + _check_named_values()
        + _check_lane1_cast()
    )
    for item in structural:
        failures.append({"label": item})
    dtypes = {r["config"]["dtype"] for r in results}
    if dtypes != {"float16", "bfloat16"}:
        failures.append({"label": f"boundary dtype coverage {dtypes}"})
    print(
        f"  boundary: {len(results)} cases run, {len(failures)} failure(s)"
        + (
            ""
            if not failures
            else ": " + ", ".join(str(f.get("label")) for f in failures[:8])
        )
    )
    return results, failures


def _print_risk_ledger():
    if not _RISK_LEDGER:
        return
    print("[RISK LEDGER]")
    for risk in sorted(_RISK_LEDGER):
        entries = _RISK_LEDGER[risk]
        failed = [e for e in entries if e[1] != "pass"]
        status = "RETIRED" if not failed else "TRIGGERED"
        labels = ", ".join(f"{e[0]}={e[1]}" for e in entries)
        print(f"  {risk}: {status} [{labels}]")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def _check_environment():
    """Note the compile-SDK variables the ascend build needs (CONST-950-compile-sdk-env)."""
    missing = [
        var
        for var in ("BISHENG_HOME", "ASCEND_HOME_PATH", "ASCEND_RUNTIME_ROOT")
        if not os.environ.get(var)
    ]
    if missing:
        print(
            "  note: unset environment variable(s) "
            + ", ".join(missing)
            + "; the CANN 9.2.1 compile SDK combination (BISHENG_HOME + "
            "ASCEND_HOME_PATH) plus the 9.1.0 runtime is required to build"
        )
    if os.environ.get("TMPDIR") in (None, "", "/var/tmp", "/tmp"):
        print(
            "  note: TMPDIR should point at an exec-capable directory "
            "(<container-path>/tmp_s3); /var/tmp is mounted noexec here and the "
            "tilelang shared object fails to map"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--level",
        default="L0",
        choices=["L0", "L1", "L2", "Boundary", "boundary", "all"],
        help="L0/L1 are the precision gate; L2 and Boundary are informative",
    )
    args, _ = parser.parse_known_args()
    _prepare_device()
    _check_environment()
    print(
        f"  device={_device()} vector_cores={configure_vector_cores()} "
        f"ub_budget={UB_BUDGET} usable={UB_USABLE}",
        flush=True,
    )

    plan = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "Boundary": run_boundary}
    level = args.level.capitalize() if args.level != "all" else "all"
    selected = list(plan.items()) if level == "all" else [(level, plan[level])]

    gate_failures = []
    warnings = []
    boundary_failures = []
    for name, run in selected:
        print(f"[{name}]", flush=True)
        if name in ("L0", "L1"):
            _results, failures = run()
            gate_failures.extend(failures)
        elif name == "Boundary":
            _results, failures = run()
            boundary_failures.extend(failures)
        else:
            warnings.extend(run())
        print(f"  {name}: done", flush=True)
    _print_risk_ledger()

    for item in boundary_failures:
        warnings.append(f"boundary {item.get('label')}")
    if warnings:
        print(
            f"[WARN] {len(warnings)} non-blocking item(s): "
            + "; ".join(str(w) for w in warnings[:6])
        )
    if gate_failures:
        print(
            f"[FAIL] {len(gate_failures)} gate failure(s): "
            + ", ".join(str(f.get("label")) for f in gate_failures[:8])
        )
        print("[PRECISION_FAIL]")
        return 1
    if level in ("all", "L0", "L1"):
        print("[PRECISION_PASS]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
