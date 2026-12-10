# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""_fp8_quant_kernel -- row-wise FP8 (e4m3) quantization for ``FP8QuantFwdOp``.

Ascend 950PR (``ascend-950pr-9579``) / toolchain ``ascend`` / programming mode ``simd``.
This file is the Ascend implementation of the single kernel builder of
``FP8QuantFwdOp`` (migration of the GPU source
``tileops/kernels/quantization/fp8_quant.py``).  The public entry keeps the source
signature and its ``lru_cache`` key::

    _fp8_quant_kernel(rows, index_dim, in_dtype, threads) -> factory(block_m)
        -> compiled kernel taking (input_tensor, scale_tensor, output_tensor)

with shapes ``(rows, index_dim)`` / ``(rows,)`` / ``(rows, index_dim)`` and
``out_idx=[1, 2]`` (the two outputs are allocated by the runtime, in that order).

Semantics (DESIGN.md 1.3 == ``workloads/quantization/fp8_quant.py::ref_program``)::

    amax_r  = max(max_j |f32(x[r, j])|, 1e-4)
    scale_r = amax_r / 448                       # fp32 output
    y[r, j] = fp8_rne(clamp(f32(x[r, j]) / scale_r, -448, 448))

Two bounded deviations are the ``FP8QuantFwdOp`` contract, not free choices: ``scale``
is within one fp32 ulp of ``amax/448`` and every output element is within one
``float8_e4m3fn`` code of the reference.  The GPU source multiplies by the reciprocal
instead of dividing; DESIGN.md 1.6.1 E1 keeps that idea but computes the reciprocal
from ``amax`` directly (``r = 448/amax``, fp32) so that ``scale = amax/448`` stays an
exact quotient (measured 0 ulp) while the elementwise stage is a single multiply.

NPU algorithm (DESIGN.md 0.6 / 3.3, every primitive probe-verified in
``history_version/design_probe_1.py`` / ``design_probe_2.py``):

  * one-dimensional grid ``grid = min(ceil(rows/block_m), 56)`` vector cores; a
    core owns ``block_m`` *whole* rows (``task = step*grid + bx``), so a row statistic
    never crosses cores -- no workspace, no atomics, no cross-core reduction;
  * ``dp = ceil(index_dim/LANES)*LANES`` is the UB row width; the pad columns are
    zeroed once per core (``|x| >= 0``, so zeros cannot change a row's abs-max -- the
    equality is what makes the whole-register reduction mask-free, DESIGN.md 1.6.1 E2;
    probe 2 measured the failure when the pad is *not* cleared);
  * row statistics in one ``T.SimdVF`` frame: ``vld`` -> ``vcvt(EVEN/ODD)`` for 16-bit
    inputs (fp32 loads directly) -> ``vabs`` -> ``vcmax`` (``vmax`` across registers) ->
    ``vmaxs(1e-4)`` -> ``vdupv`` -> ``vdiv`` twice; the two scalars land in UB 32 B
    apart (a 4 B stride faults with device error 3 / 507035), which is why the
    statistic slots are ``(block_m, 8)`` fp32;
  * the elementwise stage is a second frame (``T.SimtVF``) with ``T.Parallel``:
    ``fp8(clamp(f32(x)*recip, +-448))``.  ``T.cast`` does not saturate, so the clamp is
    kept explicitly.  Pure-SIMD fp8 output is unavailable on dav-3510: ``vcvt``
    (f32x64 -> fp8) writes byte ``4*i + part`` and ``MODE_MERGING`` is rejected by a
    bisheng static assert (DESIGN.md 1.6.3 L4/L5);
  * the tail block takes its own **static extent** path (``n_last`` is a build-time
    constant), so no copy extent is a runtime value and no row past the last one is
    ever addressed;
  * the per-row scales are compacted inside UB and leave in one DMA per block
    (DESIGN.md 1.6.1 E3).

Shape domain: every DMA on the input side is a 2-D row-block copy, and that copy is
correct only when a GM row is a whole number of 32 B
(``repro/TRAP-950-gm-row-width-32B-multiple.py`` measures it: 16 B and 48 B rows are
silently wrong while 32/64/96 B are exact).  This build therefore serves
``index_dim * elem_bytes % 32 == 0`` -- every manifest shape and 32/48/96/128/256; a
narrower or unaligned row (``index_dim=1``, fp32
``index_dim=12``) is outside the toolchain's support, not a tuning choice.

Build/run needs the CANN 9.2.x compile SDK plus the 9.1.0 runtime (this repo's
``source <container-path>/activate-agent.sh`` provides both), from this directory::

    source <container-path>/activate-agent.sh
    python3 _fp8_quant_kernel.py --level L0

Test levels: ``--level {L0,L1,L2,boundary,all,compile}``.  L0/L1 gate the run; L2 and
boundary are informational (a failure is printed as ``WARN`` and does not raise).  All
tensors are created on the NPU and compared against the independent CPU golden below.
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
# ``float8_e4m3fn`` maximum (workloads/quantization/fp8_quant.py: ``/ 448.0``).
FP8_MAX = 448.0
# The reference floors a row's absolute maximum before dividing (source ``amax_floor``).
AMAX_FLOOR = 1e-4
# Vector cores of Ascend950PR_9579 (torch.npu.get_device_properties: cube 28 / 56 here).
VECTOR_CORES = 56
# Vector register lanes per dtype: 2048 bit / element width.
LANES = {"float16": 128, "bfloat16": 128, "float32": 64}
# fp32 lanes of one vector register (the SIMD statistic registers are always fp32).
VEC = 64
# Auto-scheduler shared (UB) live-set budget of this toolchain, CANN 9.1.0 platform ini
# derived (CONST-950-ub-footprint-from-artifact: 102,400 B budget, 221,184 B usable).
UB_LIVE_BUDGET = 102400
# The statistic slot of one row is 8 fp32 = 32 B: ``vsts`` extent=1 at a 4 B stride
# faults (probe 1), so the slot stride is a correctness requirement.
SLOT = 8

_TORCH_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}


def _dtype_name(dtype):
    """``torch.bfloat16`` / ``"torch.bfloat16"`` / ``"bfloat16"`` -> ``"bfloat16"``."""
    if isinstance(dtype, str):
        return dtype.replace("torch.", "")
    return str(dtype).replace("torch.", "")


def _ceil_div(a, b):
    return (a + b - 1) // b


# --------------------------------------------------------------------------- #
# Build-time task plan (DESIGN.md 3.3 / 5.2 / 5.5)
# --------------------------------------------------------------------------- #
def fp8_quant_plan(rows, index_dim, in_dtype, block_m=None):
    """Compile-time plan of one specialization; every value is a build-time constant.

    ``block_m`` defaults to DESIGN.md 5.2: ``max(8, 8*ceil(ceil(rows/56)/8))``, i.e. the
    smallest multiple of 8 that keeps ``grid = ceil(rows/block_m) <= 56`` (a single wave).
    A cap by the UB live-set budget is applied afterwards (the design's row count is a
    function of ``rows`` only, so a wider dtype/row combination is stepped down here --
    REVIEW.md item 10).
    """
    lanes = LANES[in_dtype]
    dp = _ceil_div(index_dim, lanes) * lanes
    nv = dp // lanes                        # source registers per row
    nvr = nv if in_dtype == "float32" else 2 * nv   # fp32 registers per row
    elem_bytes = 4 if in_dtype == "float32" else 2
    # The row-block GM->UB DMA needs a 32 B multiple row pitch (repro/
    # TRAP-950-gm-row-width-32B-multiple.py); recorded, not enforced, so a caller can
    # report the limitation instead of failing at build time.
    row_width_ok = (index_dim * elem_bytes) % 32 == 0

    def ub_bytes(bm):
        return bm * dp * elem_bytes + bm * dp + 2 * bm * SLOT * 4 + bm * 4

    if block_m is None:
        block_m = max(8, 8 * _ceil_div(_ceil_div(rows, VECTOR_CORES), 8))
    requested = int(block_m)
    block_m = int(block_m)
    if block_m < 1:
        raise ValueError(f"block_m={block_m} must be positive")
    # An externally chosen block_m (the GPU-side _launch picks powers of two) can exceed
    # the UB live set; stepping it down only changes the row partition, never the result.
    while block_m > 1 and ub_bytes(block_m) > UB_LIVE_BUDGET:
        block_m -= 1 if block_m <= 8 else 8

    nblocks = _ceil_div(rows, block_m)
    grid = min(nblocks, VECTOR_CORES)
    steps = _ceil_div(nblocks, grid)
    n_last = rows - (nblocks - 1) * block_m
    return {
        "rows": rows,
        "index_dim": index_dim,
        "in_dtype": in_dtype,
        "lanes": lanes,
        "dp": dp,
        "nv": nv,
        "nvr": nvr,
        "block_m": block_m,
        "block_m_requested": requested,
        "nblocks": nblocks,
        "grid": grid,
        "steps": steps,
        "n_last": n_last,
        "ub_bytes": ub_bytes(block_m),
        "row_width_ok": row_width_ok,
    }


# --------------------------------------------------------------------------- #
# Kernel (DESIGN.md 3.3): one-dimensional grid, row block resident in UB
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=32)
def _fp8_quant_kernel(rows: int, index_dim: int, in_dtype: str, threads: int):
    """The source builder signature (``lru_cache(32)`` key unchanged).

    Returns ``factory(block_m) -> compiled kernel``; ``threads`` drives the
    ``T.SimtVF`` frames only (the platform has no block-level thread count, DESIGN.md
    0.5 O5) and never changes the result.
    """
    in_dtype = _dtype_name(in_dtype)

    @functools.lru_cache(maxsize=None)
    def _fp8_quant_fwd_func(block_m):
        plan = fp8_quant_plan(rows, index_dim, in_dtype, block_m)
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

        @T.macro
        def _body(xb, yb, sb, rb, sb_flat, src, scale, dst, base, n):
            # ``n`` is a build-time constant (block_m or n_last) and ``base`` a runtime
            # row offset: every copy extent below is static, only the window moves.
            T.copy(src[base:base + n, 0:index_dim], xb[0:n, 0:index_dim])

            with T.SimdVF():
                allm = T.simd.pset(32, "PAT_ALL")
                vl1 = T.simd.pset(32, "PAT_VL1")
                c448 = T.simd.vdup(T.float32(FP8_MAX), "float32")
                sreg = T.simd.alloc_local([nvr], "float32")
                amax = T.simd.alloc_local([1], "float32")
                stat = T.simd.alloc_local([1], "float32")
                if not fp32:
                    hbuf = T.simd.alloc_local([1], in_dtype)
                for row in T.serial(n):
                    if fp32:
                        for j in tuple(range(nv)):
                            sreg[j] = T.simd.vld(xb[row, VEC * j])
                    else:
                        for j in tuple(range(nv)):
                            hbuf[0] = T.simd.vld(xb[row, lanes * j])
                            # PART_EVEN / PART_ODD de-interleave: the two halves of one
                            # 16-bit register become two consecutive fp32 registers.
                            sreg[2 * j] = T.simd.vcvt(hbuf[0], "float32", part=0)
                            sreg[2 * j + 1] = T.simd.vcvt(hbuf[0], "float32", part=1)
                    amax[0] = T.simd.vcmax(T.simd.vabs(sreg[0], allm), allm)
                    for j in tuple(range(1, nvr)):
                        amax[0] = T.simd.vmax(
                            amax[0], T.simd.vcmax(T.simd.vabs(sreg[j], allm), allm)
                        )
                    amax[0] = T.simd.vmaxs(amax[0], AMAX_FLOOR, allm)
                    # One value per row, broadcast to every lane, so the two divisions
                    # below are whole-register exact fp32 quotients.
                    amax[0] = T.simd.vdupv(amax[0], allm, "POS_LOWEST")
                    stat[0] = T.simd.vdiv(amax[0], c448, allm)      # scale = amax/448
                    T.simd.vsts(sb[row, 0], stat[0], vl1, extent=1)
                    stat[0] = T.simd.vdiv(c448, amax[0], allm)      # recip = 448/amax
                    T.simd.vsts(rb[row, 0], stat[0], vl1, extent=1)

            with T.SimtVF(threads=threads):
                for i, j in T.Parallel(n, index_dim):
                    # clamps stay explicit: T.cast does not saturate on this backend.
                    yb[i, j] = T.cast(
                        T.max(
                            T.min(T.cast(xb[i, j], "float32") * rb[i, 0], FP8_MAX),
                            -FP8_MAX,
                        ),
                        "float8_e4m3fn",
                    )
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
                yb = T.alloc_shared((bm, dp), "float8_e4m3fn")
                sb = T.alloc_shared((bm, SLOT), "float32")
                rb = T.alloc_shared((bm, SLOT), "float32")
                sb_flat = T.alloc_shared((bm,), "float32")
                # Pad columns are never written by the row copies; zero them once per
                # core (DESIGN.md 1.6.1 E2).  InsertSync places the PIPE_V->PIPE_MTE2
                # WAR event against the first copy below.
                with T.SimtVF(threads=threads):
                    for i, j in T.Parallel(bm, dp):
                        xb[i, j] = T.cast(0, in_dtype)

                if steps == 1:
                    if n_last == bm:
                        _body(xb, yb, sb, rb, sb_flat, input_tensor, scale_tensor,
                              output_tensor, bx * bm, bm)
                    else:
                        # Runtime scalar picks one of two static-extent paths.
                        if bx < nblocks - 1:
                            _body(xb, yb, sb, rb, sb_flat, input_tensor, scale_tensor,
                                  output_tensor, bx * bm, bm)
                        else:
                            _body(xb, yb, sb, rb, sb_flat, input_tensor, scale_tensor,
                                  output_tensor, bx * bm, n_last)
                else:
                    # Fallback for an externally chosen block_m or a very large row count:
                    # grid is capped at the core count and each core takes several blocks.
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
