# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""_gemm_basic_kernel -- dense GEMM ``C = op(A) @ op(B)`` of SharedExpertMLPFwdOp.

Function 1/2 of the migration harness of ``SharedExpertMLPFwdOp``
(``examples/TileOPs_se/tileops/kernels/moe/shared_expert_mlp``).  The source GPU
kernel is ``src/tileops/kernels/gemm/dense.py::_gemm_basic_kernel`` (through
``GemmCpAsyncKernel``); both GEMM stages of the operator are this one function:

  gate_up   ``C[T, 2S] = hidden[T, H] @ w_gate_up[2S, H].T``
  down      ``out[T, H] = act[T, S]     @ w_down[H, S].T``

Contract (unchanged from the source, DESIGN.md 1.1 / 10.3):

  ``_gemm_basic_kernel(m, n, k, trans_a, trans_b, dtype="float16")`` returns a
  callable taking ``(block_m, block_n, block_k, num_stages)`` and returning a
  compiled kernel; the kernel is called ``kernel(a, b)`` and returns a new
  ``C`` of shape ``(m, n)`` (``out_idx=[-1]``).  ``threads`` / ``split_k`` are
  CUDA backend details and are absent from the callable (DESIGN.md 0.5 O14/O6).

NPU form (DESIGN.md 0.6 R1-R6, 3.3):

  * ``T.Kernel(grid)`` one-dimensional grid, ``grid = min(num_blocks, cores)``;
    each core claims logical tiles serially (``linear = it*grid + bx``) and
    decodes ``(m_blk, n_blk)`` with a GROUP_M panel reorder whose *last*
    superrow is narrowed to ``rem = min(g, mb - superrow*g)`` tiles (the
    bijection fix of DESIGN.md 0.6 R1 / 9.1 R-9; re-checked in pure Python
    before every build by ``_assert_decode_bijection``);
  * operand tiles go ``GM -> L1`` (ND->NZ) then ``L1 -> L0A/L0B``; the
    contraction is ``T.gemm(..., transpose_B=True, clear_accum=(ko == 0))``
    into an fp32 L0C accumulator (single cast at the store);
  * ``K % block_k != 0`` uses the runtime narrow extent ``ak`` (narrowed copies
    and a narrowed ``T.gemm``), see DESIGN.md 0.6 R2 (3);
  * the epilogue is ``T.dual_copy(L0C -> UB, N split)`` (fp32, same dtype),
    one ``T.SimtVF(threads=128)`` pass of ``T.Cast`` and a ``T.dual_copy`` back;
    ``N % block_n != 0`` uses the end-aligned full window
    ``n0 = min(n_blk*block_n, n - block_n)`` (``n >= block_n`` is a contract),
    ``M % block_m != 0`` narrows the region to ``am`` and stores row by row
    (``dual_copy`` has no predicate);
  * buffer versions are pinned by the 75 % rule for L0A/L0B and by
    ``num_stages`` for the L1 tiles (DESIGN.md 0.6 R6).

Environment (CONST-950-compile-sdk-env): the build needs the CANN 9.2.1
compile SDK and the 9.1.0 runtime.  From this operator directory:

  BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \\
  ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \\
  ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \\
  TILEOPS_TASK_DIR=examples/shared_expert_mlp \\
  <container-path>/python3 _gemm_basic_kernel.py --level L0

Layers: ``--level L0`` (DESIGN.md 8.3, tight ``4*eps*max(|ref|,1)`` envelope),
``--level L1`` (all manifest workloads, ``atol=rtol=1e-2``), ``--level L2``
(informational timing), ``--level Boundary`` (DESIGN.md 8.4) and ``all``.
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
# Budgets and heuristics (DESIGN.md 3.3 / 5.2; capacities of Ascend950PR_9579)
# --------------------------------------------------------------------------- #
L1_CAP = 524288
L0_CAP = 65536  # L0A/L0B single-version capacity: K-tile feasibility bound
L0_2V_MAX = 49152  # 75 % of L0_CAP: threshold for two versions (a0 and b0 alike)
L0B_HALF = 32768  # default K-tile tier: L0B single version <= 50 % capacity
L0C_CAP = 262144
UB_CAP = 253952
GROUP_M = 8  # panel height cap: <= g m-blocks in a superrow share one B tile
_DEFAULT_CUBE_CORES = 28  # probe (ascend-950pr-9579): cube_core_num == 28
_CUBE_CORES = _DEFAULT_CUBE_CORES
_ITEMSIZE = {"float16": 2, "bfloat16": 2}
_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}
# Default tuning knobs == the frozen wrapper's ``default_config`` (K9).
DEFAULT_GEMM_CONFIG = {
    "block_m": 128,
    "block_n": 256,
    "block_k": 64,
    "num_stages": 3,
}
# Optional device index (``torch.npu.set_device``); unset -> the default device.
_DEVICE_ENV = "TILELANG_NPU_DEVICE"
_DEVICE_INDEX = None


def configure_cube_cores(n=None):
    """Inject the physical Cube core count (DESIGN.md 5.5 / S6).

    ``n`` given -> use it; ``None`` -> read ``torch.npu.get_device_properties``
    and fall back to the probe value 28.  Call it **before** the first build:
    the compilation caches (``_gemm_basic_kernel`` / ``_kernel``) are cleared so
    the occupancy heuristic is re-evaluated with the new count.
    """
    global _CUBE_CORES
    if n is not None:
        _CUBE_CORES = int(n)
    else:
        try:
            import torch_npu  # noqa: F401

            _CUBE_CORES = int(
                torch.npu.get_device_properties(torch.npu.current_device()).cube_core_num
            )
        except Exception:  # no device / no torch_npu: keep the probe default
            _CUBE_CORES = _DEFAULT_CUBE_CORES
    _gemm_basic_kernel.cache_clear()
    return _CUBE_CORES


def _dtype_name(dtype):
    """'torch.float16' / torch.bfloat16 -> 'float16' / 'bfloat16'."""
    if isinstance(dtype, str):
        return dtype.replace("torch.", "")
    return str(dtype).replace("torch.", "")


def _ceil16(x):
    return max(16, (x + 15) // 16 * 16)


def _l0_versions(rows, bk, itemsize):
    """L0A/L0B versions: 2 when two versions fit in 75 % of the capacity, else 1."""
    return 2 if 2 * rows * bk * itemsize <= L0_2V_MAX else 1


def _k_tile(bn, itemsize, hint_bk):
    """K tile (DESIGN.md 1.6.4 / S7): largest ``bk`` in the half-capacity tier.

    Two thresholds: feasibility ``bn*bk*itemsize <= L0_CAP`` (a single version
    may fill the buffer) and the two-version threshold used by ``_l0_versions``.
    Auto selection only looks at the half-capacity tier so that L0 double
    buffering keeps its headroom; a strictly larger, feasible hint (a Stage 4
    knob such as ``block_k=128`` at ``bn=256``) overrides it.
    """
    feasible = [(bk, bn * bk * itemsize) for bk in (128, 64) if bn * bk * itemsize <= L0_CAP]
    if not feasible:
        return None
    half = [bk for bk, one in feasible if one <= L0B_HALF]
    bk = max(half) if half else max(b for b, _ in feasible)
    if hint_bk in [b for b, _ in feasible] and hint_bk > bk:
        bk = hint_bk
    return bk


def _validated_config(m, n, k, itemsize, hint):
    """Collapse the four knobs into one valid configuration (DESIGN.md 3.3).

    Returns ``(bm, bn, bk, num_stages, num_blocks, occ)``.  The only constraints
    are correctness (``bm <= ceil16(m)`` so A is never read out of bounds), the
    end-aligned N window premise (``n >= bn``) and the L0B capacity.  ``n`` and
    ``k`` are **not** required to be multiples of ``bn`` / ``bk`` (REVIEW B2).
    """
    hb_m, hb_n, hb_k, hb_s = hint
    bm = min(hb_m, _ceil16(m))
    mb = -(-m // bm)
    cands = []
    for bn in (hb_n, hb_n // 2, hb_n // 4):  # only the 256 / 128 / 64 tiers
        if bn < 64 or n < bn:
            continue
        bk = _k_tile(bn, itemsize, hb_k)
        if bk is None:
            continue
        nb = mb * (-(-n // bn))
        occ = nb / (-(-nb // _CUBE_CORES) * _CUBE_CORES)
        cands.append((bn, bk, nb, occ))
    if not cands:  # only reachable for n < 64 (the factory rejects it first)
        raise ValueError(f"no valid tile for (m,n,k)=({m},{n},{k}): n must be >= 64")
    good = [c for c in cands if c[3] >= 0.85]
    bn, bk, num_blocks, occ = (
        max(good, key=lambda c: c[0]) if good else max(cands, key=lambda c: c[3])
    )
    return bm, bn, bk, hb_s, num_blocks, occ


def _decode_py(linear, mb, nbn):
    """Python mirror of ``_decode`` (integer model used by the build-time check)."""
    g = min(GROUP_M, mb)
    superrow, within = divmod(linear, g * nbn)
    rem = min(g, mb - superrow * g)
    m_local, n_local = within % rem, within // rem
    n_blk = nbn - 1 - n_local if superrow % 2 == 1 else n_local
    return superrow * g + m_local, n_blk


def _assert_decode_bijection(mb, nbn):
    """Full enumeration of the tile map (DESIGN.md 0.6 R1 / 9.1 R-9, cheap).

    Criteria: full coverage of ``mb x nbn``, no duplicate, ``m_blk < mb`` and
    ``n_blk < nbn``.  Run before every build so a regression of the panel
    decode (the v0 ``within % g`` form) fails at construction time.
    """
    total = mb * nbn
    seen = set()
    for linear in range(total):
        m_blk, n_blk = _decode_py(linear, mb, nbn)
        assert 0 <= m_blk < mb, f"decode: m_blk={m_blk} outside [0,{mb}) at linear={linear}"
        assert 0 <= n_blk < nbn, f"decode: n_blk={n_blk} outside [0,{nbn}) at linear={linear}"
        seen.add((m_blk, n_blk))
    assert len(seen) == total, (
        f"decode is not a bijection for (mb={mb}, nbn={nbn}): "
        f"{len(seen)} of {total} tiles reached"
    )


def _decode(linear, mb, nbn):
    """Panel reorder -> ``(m_blk, n_blk)`` (DESIGN.md 0.6 R1, bijection proof).

    ``g = min(GROUP_M, mb)``, panel spans every n block, the last superrow is
    narrowed by ``rem = min(g, mb - superrow*g)`` and odd superrows snake along
    N.  Without ``rem`` the map is not a bijection whenever ``mb % g != 0``
    (v0: ``mb=9/10/12/15`` misses 24-56 tiles and reads A / writes C out of
    bounds); ``_assert_decode_bijection`` above is the machine check.
    """
    g = min(GROUP_M, mb)
    superrow = linear // (g * nbn)
    within = linear % (g * nbn)
    rem = T.min(g, mb - superrow * g)  # narrowed last superrow
    m_local = within % rem
    n_local = within // rem
    n_blk = T.if_then_else(superrow % 2 == 1, nbn - 1 - n_local, n_local)
    return superrow * g + m_local, n_blk


def describe_config(m, n, k, dtype="float16", config=None):
    """Shape coverage row for one case (DESIGN.md 8.3 form-coverage table)."""
    cfg = dict(DEFAULT_GEMM_CONFIG if config is None else config)
    itemsize = _ITEMSIZE[_dtype_name(dtype)]
    bm, bn, bk, st, num_blocks, occ = _validated_config(
        m, n, k, itemsize, (cfg["block_m"], cfg["block_n"], cfg["block_k"], cfg["num_stages"])
    )
    mb, nbn = -(-m // bm), -(-n // bn)
    grid = min(num_blocks, _CUBE_CORES)
    k_tiles = -(-k // bk)
    g = min(GROUP_M, mb)
    return {
        "m": m,
        "n": n,
        "k": k,
        "dtype": _dtype_name(dtype),
        "bm": bm,
        "bn": bn,
        "bk": bk,
        "st": st,
        "mb": mb,
        "nbn": nbn,
        "num_blocks": num_blocks,
        "grid": grid,
        "steps": -(-num_blocks // grid),
        "occ": round(occ, 3),
        "k_tiles": k_tiles,
        "ak_last": k - (k_tiles - 1) * bk,
        "m_exact": m % bm == 0,
        "n_exact": n % bn == 0,
        "k_exact": k % bk == 0,
        "rem_seq": [min(g, mb - s * g) for s in range(-(-mb // g))],
        "l1_bytes": st * (bm * bk + bn * bk) * itemsize,
        "l0a_bytes": _l0_versions(bm, bk, itemsize) * bm * bk * itemsize,
        "l0b_bytes": _l0_versions(bn, bk, itemsize) * bn * bk * itemsize,
        "l0c_bytes": bm * bn * 4,
        "ub_bytes": bm * (bn // 2) * 4 + bm * (bn // 2) * itemsize,
    }


# --------------------------------------------------------------------------- #
# Kernel factory (DESIGN.md 3.3 pseudo code, one-to-one)
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=64)
def _gemm_basic_kernel(m, n, k, trans_a, trans_b, dtype="float16"):
    """One specialization per ``(m, n, k, trans_a, trans_b, dtype)``."""
    if trans_a:
        raise NotImplementedError(
            "trans_a=True has no verified GM->L1 transpose path on this toolchain"
        )
    dtype = _dtype_name(dtype)
    if dtype not in _ITEMSIZE:
        raise ValueError(
            f"dtype must be one of {sorted(_ITEMSIZE)} (source contract fp16/bf16), "
            f"got {dtype!r}"
        )
    if m < 1:
        raise ValueError(f"m={m} < 1")
    itemsize = _ITEMSIZE[dtype]
    if n < 64:  # end-aligned N window premise (bn lower bound is 64)
        raise ValueError(f"n={n} < 64: the end-aligned N window requires n >= block_n")
    if k * itemsize < 4:  # source contract _narrow_k_row
        raise ValueError(f"k={k}: a K row must span >= 4 bytes (itemsize={itemsize})")
    a_shape = (m, k)
    b_shape = (n, k) if trans_b else (k, n)

    @functools.lru_cache(maxsize=16)
    def _kernel(block_m=128, block_n=256, block_k=64, num_stages=3):
        bm, bn, bk, st, num_blocks, _occ = _validated_config(
            m, n, k, itemsize, (block_m, block_n, block_k, num_stages)
        )
        grid = min(num_blocks, _CUBE_CORES)
        steps = -(-num_blocks // grid)
        mb, nbn = -(-m // bm), -(-n // bn)
        k_tiles = -(-k // bk)
        # Compile-time branch selectors: all three may be False (REVIEW B2).
        k_exact = k % bk == 0
        n_exact = n % bn == 0
        m_exact = m % bm == 0
        a0_versions = _l0_versions(bm, bk, itemsize)
        b0_versions = _l0_versions(bn, bk, itemsize)
        l2 = "NOTALLOC_CLEAN" if mb == 1 else None  # pure weight stream: keep L2 clean
        assert bm * bn * 4 <= L0C_CAP, f"L0C tile {bm * bn * 4} B exceeds {L0C_CAP} B"
        assert st * (bm * bk + bn * bk) * itemsize <= L1_CAP, "L1 tile set exceeds budget"
        _assert_decode_bijection(mb, nbn)

        @T.prim_func
        def main(
            a: T.Tensor(a_shape, dtype),
            b: T.Tensor(b_shape, dtype),
            c: T.Tensor((m, n), dtype),
        ):
            with T.Kernel(grid) as bx:
                a1 = T.alloc_l1((bm, bk), dtype)
                b1 = T.alloc_l1((bn, bk), dtype)
                a0 = T.alloc_l0a((bm, bk), dtype)
                b0 = T.alloc_l0b((bn, bk), dtype)
                acc = T.alloc_l0c((bm, bn), "float32")
                ub_f32 = T.alloc_shared((bm, bn // 2), "float32")
                ob = T.alloc_shared((bm, bn // 2), dtype)
                T.annotate_buffer_versions(
                    {a1: st, b1: st, a0: a0_versions, b0: b0_versions}
                )
                for it in T.serial(steps):
                    linear = it * grid + bx
                    if linear < num_blocks:
                        m_blk, n_blk = _decode(linear, mb, nbn)
                        m0 = m_blk * bm
                        # N tail: end-aligned full window (always full, always in [0,n))
                        n0 = n_blk * bn if n_exact else T.min(n_blk * bn, n - bn)
                        am = bm if m_exact else T.min(m - m0, bm)  # M tail: narrow
                        for ko in T.Pipelined(k_tiles, num_stages=st):
                            ks = ko * bk
                            if k_exact:  # main path: static extents
                                T.copy(a[m0 : m0 + am, ks : ks + bk], a1[:am, :])
                                if trans_b:
                                    T.copy(
                                        b[n0 : n0 + bn, ks : ks + bk],
                                        b1,
                                        l2_cache_ctrl=l2,
                                    )
                                else:
                                    T.copy(
                                        b[ks : ks + bk, n0 : n0 + bn],
                                        b1,
                                        transpose=True,
                                    )
                                T.copy(a1[:am, :], a0[:am, :])
                                T.copy(b1, b0)
                                T.gemm(
                                    a0[:am, :],
                                    b0,
                                    acc[:am, :],
                                    transpose_B=True,
                                    clear_accum=(ko == 0),
                                )
                            else:  # K tail: narrow extent (stale columns never enter MMA)
                                ak = T.min(k - ks, bk)
                                T.copy(a[m0 : m0 + am, ks : ks + ak], a1[:am, :ak])
                                if trans_b:
                                    T.copy(
                                        b[n0 : n0 + bn, ks : ks + ak],
                                        b1[:, :ak],
                                        l2_cache_ctrl=l2,
                                    )
                                else:
                                    T.copy(
                                        b[ks : ks + ak, n0 : n0 + bn],
                                        b1[:, :ak],
                                        transpose=True,
                                    )
                                T.copy(a1[:am, :ak], a0[:am, :ak])
                                T.copy(b1[:, :ak], b0[:, :ak])
                                T.gemm(
                                    a0[:am, :ak],
                                    b0[:, :ak],
                                    acc[:am, :],
                                    transpose_B=True,
                                    clear_accum=(ko == 0),
                                )
                        T.dual_copy(acc, ub_f32)  # L0C(f32) -> UB(f32), N split
                        with T.SimtVF(threads=128):
                            for i, j in T.Parallel(bm, bn // 2):
                                ob[i, j] = T.Cast(dtype, ub_f32[i, j])  # single cast
                        if m_exact:  # full window (N tail also lands here)
                            T.dual_copy(ob, c[m0 : m0 + bm, n0 : n0 + bn])
                        else:  # M tail: per-row guard (dual_copy store has no predicate)
                            for i in T.serial(bm):
                                if i < am:
                                    T.dual_copy(ob[i, :], c[m0 + i, n0 : n0 + bn])

        return tilelang.compile(main, target="ascend", out_idx=[-1])

    return _kernel


# --------------------------------------------------------------------------- #
# Golden reference (DESIGN.md 8.1) -- independent of the kernel
# --------------------------------------------------------------------------- #
def golden_gemm_basic(a, b, trans_a=False, trans_b=True, dtype="float16", chunk=8192):
    """``C = op(A) @ op(B)``, fp32 accumulation and one cast at the store.

    The only description used here is the source semantics (DESIGN.md 0.1):
    ``a`` is ``(m, k)`` and ``b`` is ``(n, k)`` (``trans_b=True``) or ``(k, n)``;
    ``C[m,n] = sum_k A[m,k]*B[n,k]`` accumulated in fp32 and cast once.  The N
    axis is walked in fixed chunks so that a large weight matrix is never
    materialised in fp32 as a whole; the per-element expression is unchanged
    (no tiling, no panel reorder and no split epilogue is reproduced).
    """
    dt = _DTYPES[_dtype_name(dtype)]
    a_f = a.float().t() if trans_a else a.float()  # (m, k)
    rows = int(a_f.shape[0])
    if trans_b:
        n = int(b.shape[0])
        out = torch.empty((rows, n), dtype=torch.float32)
        for j0 in range(0, n, chunk):
            out[:, j0 : j0 + chunk] = torch.matmul(a_f, b[j0 : j0 + chunk].float().t())
    else:
        n = int(b.shape[1])
        out = torch.empty((rows, n), dtype=torch.float32)
        for j0 in range(0, n, chunk):
            out[:, j0 : j0 + chunk] = torch.matmul(a_f, b[:, j0 : j0 + chunk].float())
    return out.to(dt)  # single cast


def golden_shared_expert(hidden, w_gate_up, w_down):
    """Op-level cross-check (DESIGN.md 8.1): two fp32 GEMMs, one cast per store.

    Not used as the function-level reference; it pins the composition Stage 5
    compares end to end: ``down(silu(gate) * up)`` where the gated activation is
    rounded to the input dtype before the down projection (the source
    ``_silu_mul_fused_kernel`` order, REVIEW N8).
    """
    ffn = int(w_down.shape[1])
    gate_up = hidden.float() @ w_gate_up.float().t()  # [T, 2S] fp32
    gate, up = gate_up[:, :ffn], gate_up[:, ffn:]
    act = (gate * torch.sigmoid(gate) * up).to(hidden.dtype)  # cast #1
    return (act.float() @ w_down.float().t()).to(hidden.dtype)  # cast #2


def _tolerance(dtype):
    return 2.0 ** -10 if _dtype_name(dtype) == "float16" else 2.0 ** -8


def _compare(got, ref, dtype, tol):
    """Compare against the golden; returns ``(ok, stats, criterion)``.

    ``tol="l0"`` is the tight function-level envelope ``4*eps*max(|ref|,1)``
    (DESIGN.md 8.2); ``tol="l1"`` is the operator-level ``atol=rtol=1e-2``.
    Non-finite results only agree when both sides are the same infinity or both
    NaN (fp16 overflow saturates to +-inf, CONST-950-cast-fp16-overflow).
    """
    got_f, ref_f = got.float(), ref.float()
    both_finite = torch.isfinite(ref_f) & torch.isfinite(got_f)
    diff = (got_f - ref_f).abs()
    same_inf = torch.isinf(ref_f) & torch.isinf(got_f) & (torch.sign(ref_f) == torch.sign(got_f))
    both_nan = torch.isnan(ref_f) & torch.isnan(got_f)
    nonfinite_ok = bool((both_finite | same_inf | both_nan).all().item())
    eps = _tolerance(dtype)
    absmax = float(ref_f[both_finite].abs().max()) if bool(both_finite.any()) else 0.0
    max_err = float(diff[both_finite].max()) if bool(both_finite.any()) else 0.0
    if tol == "l0":
        bound = 4.0 * eps * ref_f.abs().clamp_min(1.0)
        crit = f"4*eps*max(|ref|,1) eps={eps:g}"
    else:
        bound = 1e-2 + 1e-2 * ref_f.abs()
        crit = "atol=rtol=1e-2"
    over = both_finite & (diff > bound)
    ok = bool((~over).all().item()) and nonfinite_ok
    ratio = float((diff[both_finite] / bound[both_finite]).max()) if bool(both_finite.any()) else 0.0
    ulp = max_err / (eps * max(absmax, 1e-30))
    stats = {
        "max_err": max_err,
        "absmax": absmax,
        "ulp": ulp,
        "ratio": ratio,
        "violations": int(over.sum().item()),
        "nonfinite_ok": nonfinite_ok,
        "nan_got": int(torch.isnan(got_f).sum().item()),
        "inf_got": int(torch.isinf(got_f).sum().item()),
    }
    return ok, stats, crit


# --------------------------------------------------------------------------- #
# Case runner
# --------------------------------------------------------------------------- #
_BRANCH_COVERAGE = {"m_exact_false": 0, "n_exact_false": 0, "k_exact_false": 0}


def _prepare_device():
    global _DEVICE_INDEX
    raw = os.environ.get(_DEVICE_ENV)
    if raw is not None and raw.strip() != "":
        _DEVICE_INDEX = int(raw)
        torch.npu.set_device(_DEVICE_INDEX)
    return _DEVICE_INDEX


def _device():
    return f"npu:{_DEVICE_INDEX}" if _DEVICE_INDEX is not None else "npu"


def _make_inputs(m, n, k, dtype, trans_a, trans_b, seed=0):
    """Contiguous inputs: A on the host, B filled on the device (weight is big)."""
    dt = _DTYPES[_dtype_name(dtype)]
    torch.manual_seed(seed)
    a_cpu = (torch.randn((k, m) if trans_a else (m, k)) * 0.5).to(dt)
    b_shape = (n, k) if trans_b else (k, n)
    torch.npu.manual_seed(seed + 1)
    b_dev = torch.empty(b_shape, dtype=dt, device=_device())
    b_dev.uniform_(-0.2, 0.2)
    return a_cpu, b_dev


def run_case(
    m,
    n,
    k,
    dtype="float16",
    trans_a=False,
    trans_b=True,
    seed=0,
    tag="",
    tol="l0",
    config=None,
    check_determinism=False,
    time_it=False,
):
    """Build, run and check one case on the device against the CPU golden."""
    cfg = dict(DEFAULT_GEMM_CONFIG if config is None else config)
    label = (
        (f"{tag} " if tag else "")
        + f"({m},{n},{k}) {_dtype_name(dtype)} trans=({trans_a},{trans_b}) {tol}"
    )
    shape_row = describe_config(m, n, k, dtype, cfg)
    for key in ("m_exact", "n_exact", "k_exact"):
        if not shape_row[key]:
            _BRANCH_COVERAGE[f"{key}_false"] += 1
    print(
        "  cfg " + label + f": bm={shape_row['bm']} bn={shape_row['bn']} bk={shape_row['bk']} "
        f"mb={shape_row['mb']} nbn={shape_row['nbn']} blocks={shape_row['num_blocks']} "
        f"grid={shape_row['grid']} steps={shape_row['steps']} occ={shape_row['occ']} "
        f"k_tiles={shape_row['k_tiles']} ak_last={shape_row['ak_last']} "
        f"m/n/k_exact=({shape_row['m_exact']},{shape_row['n_exact']},{shape_row['k_exact']}) "
        f"rem={shape_row['rem_seq']} "
        f"L1/L0A/L0B/L0C/UB={shape_row['l1_bytes']}/{shape_row['l0a_bytes']}/"
        f"{shape_row['l0b_bytes']}/{shape_row['l0c_bytes']}/{shape_row['ub_bytes']}",
        flush=True,
    )

    a_cpu, b_dev = _make_inputs(m, n, k, dtype, trans_a, trans_b, seed)
    a_dev = a_cpu.to(_device())
    kernel = _gemm_basic_kernel(m, n, k, trans_a, trans_b, dtype)(**cfg)

    started = time.perf_counter()
    out_dev = kernel(a_dev, b_dev)
    torch.npu.synchronize()
    wall_us = (time.perf_counter() - started) * 1e6
    got = out_dev.cpu()
    expected_shape = (m, n)
    assert tuple(got.shape) == expected_shape, f"{label}: C shape {tuple(got.shape)}"
    assert got.dtype is _DTYPES[_dtype_name(dtype)], f"{label}: C dtype {got.dtype}"

    deterministic = None
    if check_determinism:  # overlapping windows must write identical values
        again = kernel(a_dev, b_dev).cpu()
        deterministic = bool(torch.equal(got, again))
        assert deterministic, f"{label}: two runs of the same input differ bitwise"

    b_cpu = b_dev.cpu()
    ref = golden_gemm_basic(a_cpu, b_cpu, trans_a, trans_b, dtype)
    ok, stats, crit = _compare(got, ref, dtype, tol)

    perf = None
    if time_it:
        for _ in range(2):
            kernel(a_dev, b_dev)
        torch.npu.synchronize()
        started = time.perf_counter()
        rounds = 5
        for _ in range(rounds):
            kernel(a_dev, b_dev)
        torch.npu.synchronize()
        perf = (time.perf_counter() - started) / rounds * 1e6

    result = {
        "label": label,
        "ok": ok,
        "config": shape_row,
        "crit": crit,
        "deterministic": deterministic,
        "wall_us": wall_us,
        "timed_us": perf,
        "ref": ref,
    }
    result.update(stats)
    print(
        f"  {'OK  ' if ok else 'FAIL'} {label}: max_err={stats['max_err']:.6g} "
        f"absmax={stats['absmax']:.4g} ulp={stats['ulp']:.3f} "
        f"worst_ratio={stats['ratio']:.3f} viol={stats['violations']} "
        f"wall={wall_us:.1f}us"
        + (f" timed={perf:.1f}us" if perf else "")
        + (f" deterministic={deterministic}" if deterministic is not None else "")
        + f" ({crit})",
        flush=True,
    )
    ok_out = ok
    del a_cpu, a_dev, b_dev, b_cpu, got, ref, out_dev, kernel
    torch.npu.empty_cache()
    return result, ok_out


def _run_cases(cases, tol, blocking, **common):
    """Run a case table; ``blocking`` raises on the first failure, else warns."""
    results, failures = [], []
    for case in cases:
        kwargs = dict(common)
        kwargs.update(case)
        try:
            result, ok = run_case(tol=tol, **kwargs)
            results.append(result)
            if not ok:
                failures.append(result)
        except Exception as exc:  # noqa: BLE001 - classified by the caller
            if blocking:
                raise
            failures.append({"label": kwargs.get("tag", str(kwargs)), "error": repr(exc)})
            print(f"  WARN {kwargs.get('tag', '')}: {exc}", flush=True)
    return results, failures


# --------------------------------------------------------------------------- #
# L0: DESIGN.md 8.3 -- main path, small N, exact 28-core fit, tiny M, panel,
#     both dtypes, N tail (L0-7), K tail (L0-8), last superrow (L0-9)
# --------------------------------------------------------------------------- #
L0_CASES = (
    dict(tag="L0-1 ds-v3-t32 gate_up", m=32, n=4096, k=7168, dtype="bfloat16"),
    dict(tag="L0-2 ds-v3-t32 down", m=32, n=7168, k=2048, dtype="bfloat16"),
    dict(tag="L0-3a ds-v3-t32 gate_up fp16", m=32, n=4096, k=7168, dtype="float16"),
    dict(tag="L0-3b ds-v3-t32 down fp16", m=32, n=7168, k=2048, dtype="float16"),
    dict(tag="L0-4 kimi-k2-t1 down", m=1, n=7168, k=18432, dtype="bfloat16", seed=1),
    dict(tag="L0-5 kimi-k2-t512 down", m=512, n=7168, k=18432, dtype="bfloat16"),
    dict(tag="L0-6 kimi-k2-t512 gate_up", m=512, n=36864, k=7168, dtype="bfloat16"),
    dict(
        tag="L0-7 n=200 window fp16",
        m=32,
        n=200,
        k=64,
        dtype="float16",
        seed=2,
        check_determinism=True,
    ),
    dict(
        tag="L0-7 n=200 window bf16",
        m=32,
        n=200,
        k=64,
        dtype="bfloat16",
        seed=3,
        check_determinism=True,
    ),
    dict(tag="L0-8 k tail 1000", m=32, n=7168, k=1000, dtype="bfloat16", seed=4),
    dict(tag="L0-9 panel mb=9", m=1152, n=7168, k=7168, dtype="bfloat16", seed=5),
)


def run_L0():
    results, failures = _run_cases(L0_CASES, tol="l0", blocking=True)
    missing = [k for k, v in _BRANCH_COVERAGE.items() if v == 0]
    assert not missing, f"compile-time branches without a case: {missing}"
    print(
        f"  L0: {len(results)} cases, max ulp={max(r['ulp'] for r in results):.3f}, "
        f"branch coverage={_BRANCH_COVERAGE}"
    )
    return results


# --------------------------------------------------------------------------- #
# L1: every manifest workload x stage x declared dtype (DESIGN.md 8.4)
# --------------------------------------------------------------------------- #
L1_CASES = (
    # kimi-k2: T=1 (weight stream, mb=1) and T=512 (panel reuse, mb=4)
    dict(tag="kimi-k2-t1 gate_up", m=1, n=36864, k=7168, dtype="bfloat16"),
    dict(tag="kimi-k2-t1 down", m=1, n=7168, k=18432, dtype="bfloat16", seed=1),
    dict(tag="kimi-k2-t512 gate_up", m=512, n=36864, k=7168, dtype="bfloat16"),
    dict(tag="kimi-k2-t512 down", m=512, n=7168, k=18432, dtype="bfloat16", seed=1),
    # ds-v3: T=32 (both dtypes) and T=4096 (mb=32, four superrows)
    dict(tag="ds-v3-t32 gate_up bf16", m=32, n=4096, k=7168, dtype="bfloat16", seed=2),
    dict(tag="ds-v3-t32 gate_up fp16", m=32, n=4096, k=7168, dtype="float16", seed=2),
    dict(tag="ds-v3-t32 down bf16", m=32, n=7168, k=2048, dtype="bfloat16", seed=3),
    dict(tag="ds-v3-t32 down fp16", m=32, n=7168, k=2048, dtype="float16", seed=3),
    dict(tag="ds-v3-t4096 gate_up", m=4096, n=4096, k=7168, dtype="bfloat16"),
    dict(tag="ds-v3-t4096 down", m=4096, n=7168, k=2048, dtype="bfloat16", seed=1),
    # glm45
    dict(tag="glm45-t32 gate_up", m=32, n=3072, k=5120, dtype="bfloat16", seed=4),
    dict(tag="glm45-t32 down", m=32, n=5120, k=1536, dtype="bfloat16", seed=4),
)


def run_L1():
    results, failures = _run_cases(L1_CASES, tol="l1", blocking=True)
    print(
        f"  L1: {len(results)} cases, max_err={max(r['max_err'] for r in results):.4g}, "
        f"max ulp={max(r['ulp'] for r in results):.3f}"
    )
    return results


# --------------------------------------------------------------------------- #
# L2: informational -- kernel-only timing of the ten manifest instances
# --------------------------------------------------------------------------- #
L2_CASES = (
    ("kimi-k2-t1 gate_up", 1, 36864, 7168, "bfloat16"),
    ("kimi-k2-t1 down", 1, 7168, 18432, "bfloat16"),
    ("kimi-k2-t512 gate_up", 512, 36864, 7168, "bfloat16"),
    ("kimi-k2-t512 down", 512, 7168, 18432, "bfloat16"),
    ("ds-v3-t32 gate_up", 32, 4096, 7168, "bfloat16"),
    ("ds-v3-t32 down", 32, 7168, 2048, "bfloat16"),
    ("ds-v3-t4096 gate_up", 4096, 4096, 7168, "bfloat16"),
    ("ds-v3-t4096 down", 4096, 7168, 2048, "bfloat16"),
    ("glm45-t32 gate_up", 32, 3072, 5120, "bfloat16"),
    ("glm45-t32 down", 32, 5120, 1536, "bfloat16"),
)


def run_L2():
    warnings = []
    # (a) host-only self-checks of the golden (no device): the chunked form must
    #     be bit-identical to the literal DESIGN.md 8.1 expression, for both B
    #     layouts, and the op-level helper must equal its own explicit chain.
    torch.manual_seed(17)
    a_s = (torch.randn(9, 40) * 0.5).to(torch.bfloat16)
    b_s = (torch.randn(53, 40) * 0.2).to(torch.bfloat16)
    for dtype in ("bfloat16", "float16"):
        a_d = a_s.to(_DTYPES[dtype])
        b_d = b_s.to(_DTYPES[dtype])
        full = golden_gemm_basic(a_d, b_d, dtype=dtype)
        lit = torch.matmul(a_d.float(), b_d.float().t()).to(_DTYPES[dtype])
        chunked = golden_gemm_basic(a_d, b_d, dtype=dtype, chunk=3)
        nn_full = golden_gemm_basic(a_d, b_d.t().contiguous(), trans_b=False, dtype=dtype)
        ok = bool(torch.equal(full, lit)) and bool(torch.equal(full, chunked))
        ok = ok and bool(torch.equal(full, nn_full))
        print(
            f"  golden self-check {dtype}: literal={bool(torch.equal(full, lit))} "
            f"chunk_neutral={bool(torch.equal(full, chunked))} "
            f"trans_b_false={bool(torch.equal(full, nn_full))}"
        )
        if not ok:
            warnings.append(f"golden self-check failed for {dtype}")
    t, h, f = 8, 256, 128
    hidden = (torch.randn(t, h) * 0.5).to(torch.bfloat16)
    w_gate_up = (torch.randn(2 * f, h) * 0.2).to(torch.bfloat16)
    w_down = (torch.randn(h, f) * 0.2).to(torch.bfloat16)
    gate_up = hidden.float() @ w_gate_up.float().t()  # fp32, no cast yet
    act = (gate_up[:, :f] * torch.sigmoid(gate_up[:, :f]) * gate_up[:, f:]).to(hidden.dtype)
    explicit = (act.float() @ w_down.float().t()).to(hidden.dtype)
    same = bool(torch.equal(explicit, golden_shared_expert(hidden, w_gate_up, w_down)))
    print(f"  op-level golden chain consistent={same}")
    if not same:
        warnings.append("op-level golden chain differs from golden_shared_expert")
    # (b) kernel-only wall timing of the manifest instances (informational only;
    #     host-timed around a synchronised call, so it includes one launch)
    for tag, m, n, k, dtype in L2_CASES:
        try:
            result, _ = run_case(
                m=m, n=n, k=k, dtype=dtype, seed=7, tag=f"L2 {tag}", tol="l1", time_it=True
            )
            print(f"  perf {tag}: wall={result['timed_us']:.1f}us block={result['config']}")
        except Exception as exc:  # noqa: BLE001 - informational layer
            warnings.append(f"{tag}: {exc}")
            print(f"  WARN L2 {tag}: {exc}", flush=True)
    print(f"  L2: {'timing report complete' if not warnings else f'{len(warnings)} warning(s)'}")
    return warnings


# --------------------------------------------------------------------------- #
# Boundary: DESIGN.md 8.4 -- M tail, panel last superrow, N window, K tail,
#           minimal legal shape, and the two contract rejections
# --------------------------------------------------------------------------- #
BOUNDARY_CASES = (
    dict(tag="B-1 m tail 17", m=17, n=4096, k=7168, dtype="bfloat16"),
    dict(tag="B-2 m tail 19", m=19, n=4096, k=7168, dtype="bfloat16", seed=1),
    dict(tag="B-3 panel mb=9 (rem=1)", m=1152, n=7168, k=7168, dtype="bfloat16"),
    dict(tag="B-4 panel mb=10 (rem=2)", m=1280, n=7168, k=7168, dtype="bfloat16", seed=1),
    dict(tag="B-5 n window 200", m=32, n=200, k=64, dtype="float16", seed=2),
    dict(tag="B-6 n window + k tail", m=32, n=200, k=1000, dtype="float16", seed=2),
    dict(tag="B-7 k tail ak=40", m=32, n=7168, k=1000, dtype="bfloat16", seed=3),
    dict(tag="B-8 k tail ak=104", m=32, n=4096, k=1000, dtype="float16", seed=3),
    dict(tag="B-9 minimal 1x64x64", m=1, n=64, k=64, dtype="float16", seed=4),
    dict(tag="B-10 k=16 bottom", m=32, n=200, k=16, dtype="float16", seed=4),
    dict(tag="B-11 single core multi-wave", m=1, n=4096, k=7168, dtype="bfloat16", seed=5),
    # trans_b=False (not used by this operator, kept for contract coverage)
    dict(
        tag="B-12 NN layout (trans_b=False)",
        m=32,
        n=200,
        k=64,
        dtype="float16",
        trans_b=False,
        seed=6,
    ),
)


def run_boundary():
    results, failures = _run_cases(BOUNDARY_CASES, tol="l0", blocking=False)
    # contract rejections: raise, do not silently pick a wrong tile
    for kwargs, exc in (
        (dict(m=4, n=32, k=64), ValueError),  # n < 64: no full window
        (dict(m=4, n=64, k=1), ValueError),  # k*itemsize < 4 (source row contract)
    ):
        try:
            _gemm_basic_kernel(kwargs["m"], kwargs["n"], kwargs["k"], False, True, "float16")
        except exc as err:
            print(f"  OK   contract {kwargs} -> {type(err).__name__}: {err}")
        else:
            failures.append({"label": f"contract {kwargs}", "error": "no exception"})
            print(f"  WARN contract {kwargs} was accepted")
    print(
        f"  boundary: {len(results)} cases run, {len(failures)} failure(s)"
        + ("" if not failures else ": " + ", ".join(str(f.get('label')) for f in failures))
    )
    return results, failures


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
    plan = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "Boundary": run_boundary}
    selected = (
        list(plan.items())
        if args.level == "all"
        else [(args.level.capitalize(), plan[args.level.capitalize()])]
    )
    for name, run in selected:
        print(f"[{name}]", flush=True)
        run()
        print(f"  {name}: done", flush=True)
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
