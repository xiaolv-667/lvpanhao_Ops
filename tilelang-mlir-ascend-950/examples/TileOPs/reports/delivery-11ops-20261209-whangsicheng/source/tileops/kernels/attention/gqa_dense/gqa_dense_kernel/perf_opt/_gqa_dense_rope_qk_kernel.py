# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""Dense BSHD fused Q/K rotary preprocess for Ascend950PR (TileLang ascend, SIMD).

Semantics (DESIGN.md 0.1), ``q`` is ``[B, S_q, H, D]`` and ``k`` is
``[B, S_kv, H_kv, D]`` with the head axis ``D`` contiguous.  With
``R = rotary_dim``, ``half = R // 2`` and ``Delta = S_kv - S_q``::

    p_q(i)  = i + Delta          (query row i sits at its KV position)
    p_k(j)  = j
    neox:         (y[r, f], y[r, f+half])      = (x0 c - x1 s, x1 c + x0 s)   f = d
    interleaved:  (y[r, 2f], y[r, 2f+1])       = (x0 c - x1 s, x1 c + x0 s)
    d >= R:       y[r, d] = x[r, d]                                          (pass-through)

``c = cast_fp32(rope_cos[p, f])``, ``s = cast_fp32(rope_sin[p, f])``, the
products are formed in float32 and the result is rounded to the storage dtype.
The inputs are never modified; the two outputs are fresh tensors with the same
shape and layout as ``q`` / ``k``.

Migration of the GPU jit factory ``_gqa_dense_rope_qk_kernel`` (``dense.py``,
the host class ``_DenseQKRoPEPreprocessor``) to ``simd`` per the frozen
DESIGN.md (0 blocking + 10 advisory findings in REVIEW.md):

- R1 (work assignment): the GPU form walks a flat ``pair`` index over four
  guards (q branch / k branch / q tail / k tail).  Here one task is
  ``(side, batch, position block)`` -- ``pb`` consecutive positions times *all*
  heads of that side -- which is one contiguous GM slab in the flat layout.
  ``TASKS = B*ceil(S_q/pb) + B*ceil(S_kv/pb)``, ``T.Kernel(min(56, TASKS))``
  1-D plus an in-core ``T.serial(STEPS)`` grid stride, and one runtime
  ``if task < TQ`` dispatch keeping both sides in a single kernel (the GPU
  contract's "one launch, two outputs").
- R2 (table access): the GPU reads the table once per pair and casts per pair.
  Here each task copies ``cos/sin[p0 : p0+nb, 0:half]`` into UB once and casts
  the block to float32 once; the ``nrow = nb*H_side`` rows of the task share it
  (table GM traffic / ``H_side``).
- R3 (tails): the tile is copied in and out at full row width ``D``, only the
  ``[0, R)`` columns are rotated, so channels ``[R, D)`` pass through with no
  statement and no branch.  The GPU's two extra tail guards disappear.
- R4 (launch): fixed vector-core grid plus grid stride instead of a
  ``walked/1024`` grid that grows with the shape.

Backend adaptations relative to the GPU source (DESIGN.md 0.2, 4.7):
``threads``/``num_per_thread`` collapse into ``pb`` (positions per task, the
only tiling freedom of this kernel); the GPU ``pass_configs`` and nvcc flags
have no ascend equivalent (DESIGN.md 7.3, and the GPU's
``TL_DISABLE_THREAD_STORAGE_SYNC`` would disable the automatic synchronisation
this design depends on); and the platform rule mandates
``tilelang.compile(..., target="ascend", out_idx=[4, 5])`` instead of the
``tilelang.jit`` decorator, with ``functools.lru_cache`` playing the role of the
GPU ``lru_cache(maxsize=32)``.

Implementation notes / deviations from DESIGN.md 3.3, all annotated at the
code site:

1. The design's UB *rule* (4.5/5.2) charges the table tiles
   ``4*pb*half_pad*(2+4)`` bytes, i.e. twice the real
   ``pb*half_pad*(2*rope_elem + 2*4)``; the exact figure is asserted too.  With
   the rule as written the bound at ``D=128, max(H,Hkv)=8`` is ``pb <= 33``
   (REVIEW finding 5: the design text says 37 and 39 elsewhere); with the exact
   bytes it is 36.  Either way the candidate set caps at 16, so no selected
   tile changes.
2. E5 (trace-level fast path) is applied to *both* VF loops: when
   ``S_side % pb == 0`` the ``p < nb`` / ``r < nrow`` predicates are dropped at
   trace time, otherwise the predicated form is generated.
3. Write coverage (DESIGN.md 8.2 L0-12, "prefill the outputs with a sentinel")
   cannot be expressed through the deliverable contract ``out_idx=[4, 5]``,
   where the platform allocates the outputs.  The check therefore uses a
   private, test-only variant of the *same* prim_func builder compiled with
   ``out_idx=[]`` and explicit prefilled outputs (``_rope_qk_explicit_out``).

Build/run needs the CANN 9.2.x compile SDK in ``BISHENG_HOME`` and
``ASCEND_HOME_PATH`` with the 9.1.0 runtime in ``ASCEND_RUNTIME_ROOT``
(CONST-950-compile-sdk-env; the platform's ``execution.precision_command``
interpreter has no ``tilelang`` installed, so the locked environment is used)::

    cd examples/gqa_dense/_gqa_dense_rope_qk_kernel
    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    <container-path>/python3 _gqa_dense_rope_qk_kernel.py --level all

Levels: ``--level L0`` (gate) / ``L1`` / ``L2`` / ``boundary`` / ``all``.
"""

import argparse
import functools

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# Programming mode: simd (T.SimtVF + T.Parallel + T.copy, no L1/L0/L0C).

# Vector cores observed on Ascend950PR_9579 via torch.npu.get_device_properties
# (probe P1: cube 28 / vector 56); this kernel uses vector cores only.
VECTOR_CORES = 56
# Thread domain of every T.SimtVF block (DESIGN.md 2.2, probe P2-P7 at 128).
THREADS = 128
# UB capacity of this platform (statectl platform -> design_budget UB).
UB_BYTES = 253952
# DESIGN.md 4.5 rule budget: 160 KiB rather than the full UB, leaving room for
# the automatic multi-buffering the default pipeline may introduce.
UB_RULE_BYTES = 160 * 1024

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}
_TL_ELEM = {"float16": 2, "bfloat16": 2, "float32": 4}

# Harness tolerance for the rotated tensors (examples/TileOPs/tests/ops/test_gqa_dense.py).
_TOL = {torch.float16: 4e-3, torch.bfloat16: 2e-2, torch.float32: 1e-6}


# --------------------------------------------------------------------------- #
# Reference implementation (CPU, independent of the kernel)
# --------------------------------------------------------------------------- #
def golden_gqa_dense_rope_qk(q, k, rope_cos, rope_sin, *, rotary_dim, layout):
    """PyTorch reference for the Q/K rotary preprocess (BSHD, fp32 math).

    Ported from the frozen harness workload
    (``examples/TileOPs/tileops/workloads/attention.py``, ``apply_dense_rope``):
    the whole table for the row's position is applied at once, the arithmetic is
    float32 and the result is rounded to the storage dtype.  No tile, task, lane
    or grid-stride notion appears here, and ``offset`` comes from the input
    shapes alone, so the reference is independent of the kernel by
    construction.  ``rotary_dim < D`` channels pass through.
    """
    half = rotary_dim // 2

    def rotate(x, positions):
        x_rot = x[..., :rotary_dim].float()
        c = rope_cos[positions].view(1, x.shape[1], 1, half).float()
        s = rope_sin[positions].view(1, x.shape[1], 1, half).float()
        if layout == "neox":
            x0, x1 = x_rot[..., :half], x_rot[..., half:]
        else:
            x0, x1 = x_rot[..., 0::2], x_rot[..., 1::2]
        y0 = x0 * c - x1 * s
        y1 = x1 * c + x0 * s
        rotated = (
            torch.cat((y0, y1), dim=-1)
            if layout == "neox"
            else torch.stack((y0, y1), dim=-1).flatten(-2)
        )
        return torch.cat((rotated.to(x.dtype), x[..., rotary_dim:]), dim=-1).contiguous()

    offset = k.shape[1] - q.shape[1]
    q_pos = torch.arange(offset, offset + q.shape[1], device=q.device)
    k_pos = torch.arange(k.shape[1], device=k.device)
    return rotate(q, q_pos), rotate(k, k_pos)


# Literal-name alias for the stage gate's `golden_{op}` convention.
golden__gqa_dense_rope_qk_kernel = golden_gqa_dense_rope_qk


# --------------------------------------------------------------------------- #
# Host cost model (DESIGN.md 5.2): integer/float arithmetic on shape metadata only
# --------------------------------------------------------------------------- #
def _align_up(value, align):
    return ((value + align - 1) // align) * align


def _ub_rule_bytes(pb, H, Hkv, D, half_pad):
    """DESIGN.md 4.5 rule: data tile (2 versions) + table tiles.

    The table term is ``4*pb*half_pad*(2+4)`` = 24 bytes per (position, freq),
    i.e. twice the exact 12 bytes (``c16``/``s16`` storage + ``c32``/``s32``
    fp32).  Kept as written in the design because it is the documented
    acceptance rule; ``_ub_exact_bytes`` asserts the real figure as well.
    """
    return pb * max(H, Hkv) * D * 2 * 2 + 4 * pb * half_pad * (2 + 4)


def _ub_exact_bytes(pb, H, Hkv, D, half_pad, elem, rope_elem):
    """Allocated UB bytes of one task, two versions of every buffer.

    DESIGN.md 4.5 takes the worst case of the automatic multi-buffering, i.e.
    ``2 * (data tile + table tiles)``; the exact single-version table figure is
    ``pb*half_pad*(2*rope_elem + 2*4)`` (``c16``/``s16`` + ``c32``/``s32``).
    """
    return 2 * (pb * max(H, Hkv) * D * elem + pb * half_pad * (2 * rope_elem + 2 * 4))


def _choose_pb(B, Sq, Skv, H, Hkv, D, half_pad, elem, rope_elem):
    """Largest ``pb`` in {16, 8, 4, 2, 1} that fits UB and fills the cores.

    Rule (DESIGN.md 5.2): maximise the tile subject to (a) the UB rule and
    (b) ``TASKS >= PHYS_CORES``; if no candidate satisfies both, fall back to
    ``pb = 1`` (most tasks -- the parallelism floor is set by the data size,
    not by the schedule).  The candidate set stops at 16 because the measured
    ``pb`` sweep (DESIGN.md 1.6.3) is flat from 16 to 32 while UB doubles.
    """
    chosen = None
    table = {}
    for pb in (16, 8, 4, 2, 1):
        tasks = B * ((Sq + pb - 1) // pb) + B * ((Skv + pb - 1) // pb)
        rule_ok = _ub_rule_bytes(pb, H, Hkv, D, half_pad) <= UB_RULE_BYTES
        exact_ok = (
            _ub_exact_bytes(pb, H, Hkv, D, half_pad, elem, rope_elem) <= UB_BYTES
        )
        table[pb] = (tasks, rule_ok, exact_ok)
        if chosen is None and rule_ok and exact_ok and tasks >= VECTOR_CORES:
            chosen = pb
    return (1 if chosen is None else chosen), table


def _plan(
    B, H, Hkv, Sq, Skv, D, max_position, rotary_dim, rope_layout,
    dtype_s, rope_dtype_s, pb=None,
):
    """Validate the call shape and fix every compile-time constant (DESIGN.md 3.3)."""
    if not 0 < rotary_dim <= D:
        raise ValueError(f"rotary_dim={rotary_dim} must satisfy 0 < R <= D={D}")
    if rotary_dim % 2:
        raise ValueError(f"rotary_dim={rotary_dim} must be even")
    # DESIGN.md 9.1 risk 11: the 1-D data tile is indexed as r*D + d, so D must
    # be a multiple of 32 for the vectorisation to stay aligned.
    if D % 32:
        raise ValueError(f"D={D} must be a multiple of 32")
    if Sq > Skv:
        raise ValueError(f"S_q={Sq} must not exceed S_kv={Skv}")
    if max_position < Skv:
        raise ValueError(f"max_position={max_position} must be >= S_kv={Skv}")
    if rope_layout not in ("neox", "interleaved"):
        raise ValueError(f"rope_layout={rope_layout!r} is neither neox nor interleaved")

    elem = _TL_ELEM[dtype_s]
    rope_elem = _TL_ELEM[rope_dtype_s]
    half = rotary_dim // 2
    half_pad = _align_up(half, 32)

    auto_pb, ub_table = _choose_pb(B, Sq, Skv, H, Hkv, D, half_pad, elem, rope_elem)
    pb = auto_pb if pb is None else int(pb)
    if pb < 1:
        raise ValueError(f"pb={pb} must be >= 1")

    nq = (Sq + pb - 1) // pb
    nk = (Skv + pb - 1) // pb
    tq, tk = B * nq, B * nk
    tasks = tq + tk
    blocks = min(VECTOR_CORES, tasks)
    steps = (tasks + blocks - 1) // blocks
    rule = _ub_rule_bytes(pb, H, Hkv, D, half_pad)
    exact = _ub_exact_bytes(pb, H, Hkv, D, half_pad, elem, rope_elem)
    if rule > UB_RULE_BYTES or exact > UB_BYTES:
        raise ValueError(
            f"pb={pb} exceeds the UB budget (rule {rule} B / exact {exact} B, "
            f"limit {UB_RULE_BYTES}/{UB_BYTES} B)"
        )
    return {
        "pb": pb,
        "auto_pb": auto_pb,
        "half": half,
        "half_pad": half_pad,
        "nq": nq,
        "nk": nk,
        "tq": tq,
        "tk": tk,
        "tasks": tasks,
        "blocks": blocks,
        "steps": steps,
        "rhq": pb * H,
        "rhk": pb * Hkv,
        "rhmax": pb * max(H, Hkv),
        "co": Skv - Sq,
        "q_elems": B * Sq * H * D,
        "k_elems": B * Skv * Hkv * D,
        "tail_q": Sq % pb != 0,
        "tail_k": Skv % pb != 0,
        "ub_rule": rule,
        "ub_exact": exact,
        "ub_table": ub_table,
        "elem": elem,
        "rope_elem": rope_elem,
    }


# --------------------------------------------------------------------------- #
# Kernel: one task = one (side, batch, position block) x all heads of that side
# --------------------------------------------------------------------------- #
def _build_program(B, H, Hkv, Sq, Skv, D, max_position, rotary_dim, rope_layout,
                   dtype, rope_dtype, cfg):
    """Trace the prim_func for one call shape; returns ``(main, cfg)``.

    Split out of the factory so the write-coverage check can compile the same
    source with explicit outputs (``out_idx=[]``) while the deliverable is
    compiled with ``out_idx=[4, 5]`` (DESIGN.md 4.7).
    """
    pb = cfg["pb"]
    half, half_pad = cfg["half"], cfg["half_pad"]
    nq, nk, tq, tasks = cfg["nq"], cfg["nk"], cfg["tq"], cfg["tasks"]
    blocks, steps = cfg["blocks"], cfg["steps"]
    rhq, rhk, rhmax = cfg["rhq"], cfg["rhk"], cfg["rhmax"]
    co = cfg["co"]
    q_elems, k_elems = cfg["q_elems"], cfg["k_elems"]
    tail_q, tail_k = cfg["tail_q"], cfg["tail_k"]
    neox = rope_layout == "neox"

    @T.prim_func
    def main(
        Q: T.Tensor((q_elems,), dtype),
        K: T.Tensor((k_elems,), dtype),
        Cos: T.Tensor((max_position, half), rope_dtype),
        Sin: T.Tensor((max_position, half), rope_dtype),
        QROT: T.Tensor((q_elems,), dtype),
        KROT: T.Tensor((k_elems,), dtype),
    ):
        with T.Kernel(blocks) as bx:
            # UB buffers (DESIGN.md 4.3).  The data tile is 1-D, so the only row
            # strides in play are D (multiple of 32, checked in _plan) and the
            # table row width, padded to half_pad for TRAP-950-ub-row-stride-align.
            xb = T.alloc_shared((rhmax * D,), dtype)
            c16 = T.alloc_shared((pb, half_pad), rope_dtype)
            s16 = T.alloc_shared((pb, half_pad), rope_dtype)
            c32 = T.alloc_shared((pb, half_pad), "float32")
            s32 = T.alloc_shared((pb, half_pad), "float32")

            for step in T.serial(steps):
                task = step * blocks + bx
                if task < tasks:
                    # Every copy of a task lives inside the task body, in the
                    # same iteration as the VF block that reads it: hoisting a
                    # block-level GM->UB copy out of the task loop lets
                    # InsertSync mis-pair the loop-carried WAR and a core
                    # running two tasks then overwrites a tile still in use
                    # (CONST-950-task-loop-copy-placement, DESIGN.md 7.2 item 5).
                    if task < tq:
                        # ---------------- q side: H query heads ----------------
                        b = task // nq
                        i0 = (task % nq) * pb
                        nb = T.min(pb, Sq - i0)
                        nrow = nb * H
                        base = (b * Sq + i0) * (H * D)
                        # q uses its KV position, bottom-right aligned (E6/X2).
                        T.copy(Cos[co + i0 : co + i0 + nb, 0:half], c16[:nb, 0:half])
                        T.copy(Sin[co + i0 : co + i0 + nb, 0:half], s16[:nb, 0:half])
                        if tail_q:
                            with T.SimtVF(threads=THREADS):
                                for p, f in T.Parallel(pb, half):
                                    if p < nb:
                                        c32[p, f] = T.cast(c16[p, f], "float32")
                                        s32[p, f] = T.cast(s16[p, f], "float32")
                        else:
                            # E5 fast path: S_q % pb == 0 => nb == pb for every
                            # task, so the row predicate is dropped at trace time.
                            with T.SimtVF(threads=THREADS):
                                for p, f in T.Parallel(pb, half):
                                    c32[p, f] = T.cast(c16[p, f], "float32")
                                    s32[p, f] = T.cast(s16[p, f], "float32")
                        T.copy(Q[base : base + nrow * D], xb[: nrow * D])
                        if tail_q:
                            with T.SimtVF(threads=THREADS):
                                for r, f in T.Parallel(rhq, half):
                                    if r < nrow:
                                        if neox:
                                            j0 = r * D + f
                                            j1 = r * D + f + half
                                        else:
                                            j0 = r * D + 2 * f
                                            j1 = r * D + 2 * f + 1
                                        c = c32[r // H, f]
                                        s = s32[r // H, f]
                                        x0 = T.cast(xb[j0], "float32")
                                        x1 = T.cast(xb[j1], "float32")
                                        xb[j0] = T.cast(x0 * c - x1 * s, dtype)
                                        xb[j1] = T.cast(x1 * c + x0 * s, dtype)
                        else:
                            with T.SimtVF(threads=THREADS):
                                for r, f in T.Parallel(rhq, half):
                                    if neox:
                                        j0 = r * D + f
                                        j1 = r * D + f + half
                                    else:
                                        j0 = r * D + 2 * f
                                        j1 = r * D + 2 * f + 1
                                    c = c32[r // H, f]
                                    s = s32[r // H, f]
                                    x0 = T.cast(xb[j0], "float32")
                                    x1 = T.cast(xb[j1], "float32")
                                    xb[j0] = T.cast(x0 * c - x1 * s, dtype)
                                    xb[j1] = T.cast(x1 * c + x0 * s, dtype)
                        # Channels [R, D) were never written: the whole slab goes
                        # back out, so the tail passes through (E4).
                        T.copy(xb[: nrow * D], QROT[base : base + nrow * D])
                    else:
                        # ---------------- k side: H_kv KV heads ----------------
                        t2 = task - tq
                        b = t2 // nk
                        i0 = (t2 % nk) * pb
                        nb = T.min(pb, Skv - i0)
                        nrow = nb * Hkv
                        base = (b * Skv + i0) * (Hkv * D)
                        # k uses its own position: no offset on the table row (X2).
                        T.copy(Cos[i0 : i0 + nb, 0:half], c16[:nb, 0:half])
                        T.copy(Sin[i0 : i0 + nb, 0:half], s16[:nb, 0:half])
                        if tail_k:
                            with T.SimtVF(threads=THREADS):
                                for p, f in T.Parallel(pb, half):
                                    if p < nb:
                                        c32[p, f] = T.cast(c16[p, f], "float32")
                                        s32[p, f] = T.cast(s16[p, f], "float32")
                        else:
                            with T.SimtVF(threads=THREADS):
                                for p, f in T.Parallel(pb, half):
                                    c32[p, f] = T.cast(c16[p, f], "float32")
                                    s32[p, f] = T.cast(s16[p, f], "float32")
                        T.copy(K[base : base + nrow * D], xb[: nrow * D])
                        if tail_k:
                            with T.SimtVF(threads=THREADS):
                                for r, f in T.Parallel(rhk, half):
                                    if r < nrow:
                                        if neox:
                                            j0 = r * D + f
                                            j1 = r * D + f + half
                                        else:
                                            j0 = r * D + 2 * f
                                            j1 = r * D + 2 * f + 1
                                        c = c32[r // Hkv, f]
                                        s = s32[r // Hkv, f]
                                        x0 = T.cast(xb[j0], "float32")
                                        x1 = T.cast(xb[j1], "float32")
                                        xb[j0] = T.cast(x0 * c - x1 * s, dtype)
                                        xb[j1] = T.cast(x1 * c + x0 * s, dtype)
                        else:
                            with T.SimtVF(threads=THREADS):
                                for r, f in T.Parallel(rhk, half):
                                    if neox:
                                        j0 = r * D + f
                                        j1 = r * D + f + half
                                    else:
                                        j0 = r * D + 2 * f
                                        j1 = r * D + 2 * f + 1
                                    c = c32[r // Hkv, f]
                                    s = s32[r // Hkv, f]
                                    x0 = T.cast(xb[j0], "float32")
                                    x1 = T.cast(xb[j1], "float32")
                                    xb[j0] = T.cast(x0 * c - x1 * s, dtype)
                                    xb[j1] = T.cast(x1 * c + x0 * s, dtype)
                        T.copy(xb[: nrow * D], KROT[base : base + nrow * D])

    return main


@functools.lru_cache(maxsize=32)
def _gqa_dense_rope_qk_kernel(
    B,
    H,
    Hkv,
    Sq,
    Skv,
    D,
    max_position,
    rotary_dim,
    rope_layout,
    dtype,
    rope_dtype=None,
    pb=None,
):
    """Program factory for one call shape; returns a callable over (q, k, cos, sin).

    Signature: the GPU source's ``(B, H, Hkv, Sq, Skv, D, max_position,
    rotary_dim, rope_layout, dtype, rope_dtype=None, ...)``.  ``threads`` and
    ``num_per_thread`` become ``pb`` (positions per task): this platform has no
    thread domain outside ``T.SimtVF``, and the tile is the only tiling freedom
    here (DESIGN.md 0.2, 5.2).  ``pb=None`` selects it with the host cost model;
    an explicit value overrides it (Stage 4 knob).
    """
    dtype_s = _TORCH_TO_TL[dtype] if isinstance(dtype, torch.dtype) else str(dtype)
    if rope_dtype is None:
        rope_dtype_s = dtype_s
    elif isinstance(rope_dtype, torch.dtype):
        rope_dtype_s = _TORCH_TO_TL[rope_dtype]
    else:
        rope_dtype_s = str(rope_dtype)
    cfg = _plan(
        B, H, Hkv, Sq, Skv, D, max_position, rotary_dim, rope_layout,
        dtype_s, rope_dtype_s, pb,
    )
    main = _build_program(
        B, H, Hkv, Sq, Skv, D, max_position, rotary_dim, rope_layout,
        dtype_s, rope_dtype_s, cfg,
    )
    # out_idx=[4, 5]: QRot / KRot are allocated by the platform, exactly as in
    # the GPU source (DESIGN.md 4.7).
    return tilelang.compile(main, target="ascend", out_idx=[4, 5])


@functools.lru_cache(maxsize=8)
def _rope_qk_explicit_out(
    B, H, Hkv, Sq, Skv, D, max_position, rotary_dim, rope_layout, dtype,
    rope_dtype=None, pb=None,
):
    """Test instrument: the same program with caller-provided outputs.

    The deliverable contract allocates ``QRot``/``KRot`` (``out_idx=[4, 5]``), so
    a sentinel prefill ("every output element was written", DESIGN.md 8.2
    L0-12) is impossible through it.  This variant compiles the identical
    prim_func with ``out_idx=[]`` and is used only by the coverage check.
    """
    dtype_s = _TORCH_TO_TL[dtype] if isinstance(dtype, torch.dtype) else str(dtype)
    if rope_dtype is None:
        rope_dtype_s = dtype_s
    elif isinstance(rope_dtype, torch.dtype):
        rope_dtype_s = _TORCH_TO_TL[rope_dtype]
    else:
        rope_dtype_s = str(rope_dtype)
    cfg = _plan(
        B, H, Hkv, Sq, Skv, D, max_position, rotary_dim, rope_layout,
        dtype_s, rope_dtype_s, pb,
    )
    main = _build_program(
        B, H, Hkv, Sq, Skv, D, max_position, rotary_dim, rope_layout,
        dtype_s, rope_dtype_s, cfg,
    )
    return tilelang.compile(main, target="ascend", out_idx=[])


# --------------------------------------------------------------------------- #
# Precision comparison
# --------------------------------------------------------------------------- #
SENTINEL = -777.0


def _make_inputs(name, B, Sq, Skv, H, Hkv, D, R, dtype, max_position, rope_dtype, seed, qk_scale):
    """Build one case's tensors (BSHD), mirroring the harness generator.

    ``q``/``k`` are normal in the storage dtype; the tables are ``cos``/``sin``
    of ``randn * 0.1`` angles, i.e. arbitrary data that cannot be recomputed
    from a position (DESIGN.md 1.6.0 candidate 7).  Rows past ``S_kv`` (the
    manifest's ``P_pad``) are filled with other angles: the kernel must never
    read them.
    """
    gen = torch.Generator().manual_seed(seed + len(name))
    mp = Skv if max_position is None else int(max_position)
    q = (torch.randn(B, Sq, H, D, generator=gen, dtype=torch.float32) * qk_scale).to(dtype)
    k = (torch.randn(B, Skv, Hkv, D, generator=gen, dtype=torch.float32) * qk_scale).to(dtype)
    angles = torch.randn(mp, R // 2, generator=gen, dtype=torch.float32) * 0.1
    rd = dtype if rope_dtype is None else rope_dtype
    return q, k, angles.cos().to(rd), angles.sin().to(rd), mp


def _check(name, got, want, dtype, tag):
    if got.dtype != dtype:
        raise AssertionError(f"{name}: {tag} dtype {got.dtype} != {dtype}")
    if tuple(got.shape) != tuple(want.shape):
        raise AssertionError(f"{name}: {tag} shape {tuple(got.shape)} != {tuple(want.shape)}")
    tol = _TOL[dtype]
    diff = (got.to(torch.float64) - want.to(torch.float64)).abs()
    ref = want.to(torch.float64).abs()
    max_abs = diff.max().item() if diff.numel() else 0.0
    n_bad = int((diff > (tol + tol * ref)).sum().item())
    if n_bad:
        raise AssertionError(
            f"{name}: {tag} {n_bad}/{diff.numel()} elements exceed atol=rtol={tol:.1e} "
            f"(max_abs_diff={max_abs:.6e})"
        )
    return max_abs


def run_case(
    name,
    B,
    Sq,
    Skv,
    H,
    Hkv,
    D,
    R,
    layout="neox",
    dtype=torch.float16,
    max_position=None,
    rope_dtype=None,
    pb=None,
    seed=0,
    qk_scale=1.0,
    repeat=1,
):
    """Build the inputs, run the kernel on the device, compare with the golden."""
    q, k, cos, sin, mp = _make_inputs(
        name, B, Sq, Skv, H, Hkv, D, R, dtype, max_position, rope_dtype, seed, qk_scale
    )
    want_q, want_k = golden_gqa_dense_rope_qk(q, k, cos, sin, rotary_dim=R, layout=layout)

    prog = _gqa_dense_rope_qk_kernel(
        B, H, Hkv, Sq, Skv, D, mp, R, layout, dtype, rope_dtype, pb
    )
    cfg = _plan(
        B, H, Hkv, Sq, Skv, D, mp, R, layout,
        _TORCH_TO_TL[dtype],
        _TORCH_TO_TL[dtype if rope_dtype is None else rope_dtype],
        pb,
    )
    q_npu, k_npu = q.to("npu"), k.to("npu")
    cos_npu, sin_npu = cos.to("npu"), sin.to("npu")
    q_in, k_in = q_npu.clone(), k_npu.clone()

    max_abs = 0.0
    first = None
    for _ in range(repeat):
        got_q, got_k = prog(q_npu.reshape(-1), k_npu.reshape(-1), cos_npu, sin_npu)
        got_q = got_q.reshape(B, Sq, H, D).cpu()
        got_k = got_k.reshape(B, Skv, Hkv, D).cpu()
        max_abs = max(
            max_abs,
            _check(name, got_q, want_q, dtype, "q_rot"),
            _check(name, got_k, want_k, dtype, "k_rot"),
        )
        if first is None:
            first = (got_q, got_k)
        elif not (torch.equal(first[0], got_q) and torch.equal(first[1], got_k)):
            # A mismatch between two identical calls is a scheduling/sync
            # defect, not a rounding issue (CONST-950-task-loop-copy-placement).
            raise AssertionError(
                f"{name}: identical calls are not bit-identical -- treat as a "
                f"loop-carried sync defect, not a precision issue"
            )
    # The contract keeps the inputs intact (two fresh output tensors).
    if not (torch.equal(q_in, q_npu) and torch.equal(k_in, k_npu)):
        raise AssertionError(f"{name}: the kernel modified its inputs")

    print(
        f"  OK {name}: B={B} S_q={Sq} S_kv={Skv} H={H} H_kv={Hkv} D={D} R={R} "
        f"{layout} {str(dtype).replace('torch.', '')} | pb={cfg['pb']} "
        f"tasks={cfg['tasks']} blocks={cfg['blocks']} steps={cfg['steps']} "
        f"ub={cfg['ub_exact']}B | max_abs={max_abs:.3e}",
        flush=True,
    )
    return max_abs


def run_write_coverage(name, **kw):
    """Every output element is written (DESIGN.md 8.2 L0-12).

    Uses the explicit-output variant of the same program so the outputs can be
    pre-filled with a sentinel far outside the data range (rotation preserves
    the input magnitude, so a legitimate result can never be ``SENTINEL``).
    """
    B, Sq, Skv, H, Hkv, D, R = (kw[k] for k in ("B", "Sq", "Skv", "H", "Hkv", "D", "R"))
    layout = kw.get("layout", "neox")
    dtype = kw.get("dtype", torch.float16)
    q, k, cos, sin, mp = _make_inputs(
        name, B, Sq, Skv, H, Hkv, D, R, dtype,
        kw.get("max_position"), kw.get("rope_dtype"), kw.get("seed", 0),
        kw.get("qk_scale", 1.0),
    )
    want_q, want_k = golden_gqa_dense_rope_qk(q, k, cos, sin, rotary_dim=R, layout=layout)
    prog = _rope_qk_explicit_out(
        B, H, Hkv, Sq, Skv, D, mp, R, layout, dtype, kw.get("rope_dtype"), kw.get("pb")
    )
    qo = torch.full((B * Sq * H * D,), SENTINEL, dtype=torch.float32).to(dtype).npu()
    ko = torch.full((B * Skv * Hkv * D,), SENTINEL, dtype=torch.float32).to(dtype).npu()
    prog(
        q.reshape(-1).npu(), k.reshape(-1).npu(), cos.npu(), sin.npu(), qo, ko
    )
    got_q, got_k = qo.reshape(B, Sq, H, D).cpu(), ko.reshape(B, Skv, Hkv, D).cpu()
    left = int((got_q == SENTINEL).sum().item() + (got_k == SENTINEL).sum().item())
    if left:
        raise AssertionError(f"{name}: {left} output elements were never written")
    max_abs = max(
        _check(name, got_q, want_q, dtype, "q_rot"), _check(name, got_k, want_k, dtype, "k_rot")
    )
    print(f"  OK {name}: write coverage (0 sentinel left) | max_abs={max_abs:.3e}", flush=True)
    return max_abs


# L0 gate (DESIGN.md 8.2): every compile-time key and both tails get a case --
# rope_layout (neox/interleaved), dtype (fp16/bf16), rotary_dim (R<D, R==D,
# non-power-of-two half, half=4), S_q != S_kv, S_q == S_kv, position tails on
# both sides, H == H_kv, H_kv == 1, and TASKS > BLOCKS (multi-task cores).
_L0_CASES = {
    "l0-neox-tail": dict(B=1, Sq=160, Skv=270, H=8, Hkv=2, D=128, R=64, dtype=torch.float16),
    "l0-interleaved-tail": dict(
        B=1, Sq=160, Skv=270, H=8, Hkv=2, D=128, R=64, layout="interleaved", dtype=torch.float16
    ),
    "l0-fullwidth-bf16": dict(
        B=1, Sq=160, Skv=270, H=8, Hkv=2, D=128, R=128, dtype=torch.bfloat16
    ),
    "l0-w1-fp16": dict(B=1, Sq=256, Skv=1792, H=8, Hkv=2, D=128, R=64, dtype=torch.float16),
    "l0-w1-bf16": dict(
        B=1, Sq=256, Skv=1792, H=8, Hkv=2, D=128, R=64, dtype=torch.bfloat16
    ),
    "l0-decode": dict(B=2, Sq=1, Skv=512, H=8, Hkv=2, D=128, R=64, dtype=torch.float16),
    "l0-half48": dict(B=1, Sq=16, Skv=24, H=4, Hkv=2, D=128, R=96, dtype=torch.float16),
    "l0-half48-interleaved": dict(
        B=1, Sq=16, Skv=24, H=4, Hkv=2, D=128, R=96, layout="interleaved", dtype=torch.float16
    ),
    "l0-odd-extents": dict(
        B=3, Sq=7, Skv=13, H=4, Hkv=4, D=128, R=32, dtype=torch.float16
    ),
    "l0-tiny-half": dict(B=1, Sq=5, Skv=9, H=3, Hkv=1, D=64, R=8, dtype=torch.float16),
    "l0-both-tails": dict(B=2, Sq=100, Skv=300, H=8, Hkv=2, D=128, R=64, dtype=torch.float16),
    # Determinism: TASKS > BLOCKS on both shapes, so a core runs >1 task and a
    # loop-carried WAR on the data tile would show up as a rerun mismatch.
    "l0-w1-determinism": dict(
        B=1, Sq=256, Skv=1792, H=8, Hkv=2, D=128, R=64, dtype=torch.float16, repeat=2
    ),
    "l0-both-tails-determinism": dict(
        B=2, Sq=100, Skv=300, H=8, Hkv=2, D=128, R=64,
        layout="interleaved", dtype=torch.bfloat16, repeat=2,
    ),
}

# Write coverage (L0-12) on the two structural shapes: a full-block task shape
# and the padded-table (half_pad > half) shape.
_WRITE_CASES = {
    "l0-write-w1": dict(B=1, Sq=256, Skv=1792, H=8, Hkv=2, D=128, R=64, dtype=torch.float16),
    "l0-write-half48": dict(B=1, Sq=16, Skv=24, H=4, Hkv=2, D=128, R=96, dtype=torch.float16),
}

# L1: the manifest workload plus the three op-level rope shapes of the harness.
_L1_CASES = {
    "l1-w1-prefill-rope-fp16": dict(
        B=1, Sq=256, Skv=1792, H=8, Hkv=2, D=128, R=64, dtype=torch.float16
    ),
    "l1-w1-prefill-rope-bf16": dict(
        B=1, Sq=256, Skv=1792, H=8, Hkv=2, D=128, R=64, dtype=torch.bfloat16
    ),
    "l1-rope-square-270": dict(
        B=1, Sq=270, Skv=270, H=8, Hkv=2, D=128, R=64, dtype=torch.float16
    ),
    "l1-rope-square-270-interleaved": dict(
        B=1, Sq=270, Skv=270, H=8, Hkv=2, D=128, R=64,
        layout="interleaved", dtype=torch.float16,
    ),
    # Kernel-level only: the op layer rejects table.dtype != q.dtype
    # (REVIEW.md advisory 2), so this key combination is exercised here.  It is
    # also the one case with a non-zero max_abs (4.883e-04 = 1 fp16 ulp on
    # 9 of 232 960 elements): with full-precision tables the VF's fused
    # multiply-add ``fma(x0, c, -(x1*s))`` no longer equals the reference's two
    # separate fp32 operations, and the exact-midpoint products then round to the
    # neighbouring fp16 value.  With fp16 tables the fp32 products are exact, so
    # fma == mul+sub and every case is bit-identical (measured, see
    # RETROSPECTIVE.md).  Both are inside DESIGN.md 8.2's 2-ulp criterion.
    "l1-rope-dtype-fp32": dict(
        B=1, Sq=160, Skv=270, H=8, Hkv=2, D=128, R=64,
        dtype=torch.float16, rope_dtype=torch.float32,
    ),
    # max_position = S_kv + P_pad (manifest form): the extra rows are never read.
    "l1-ppad": dict(
        B=1, Sq=256, Skv=1792, H=8, Hkv=2, D=128, R=64,
        dtype=torch.float16, max_position=1856,
    ),
    "l1-d256": dict(B=2, Sq=64, Skv=256, H=8, Hkv=4, D=256, R=128, dtype=torch.bfloat16),
    # Padded table tile (half_pad > half) *and* position tails *and* more tasks
    # than cores: the combination ThreadSync warns about (see the retrospective),
    # so it runs three times and must be bit-identical.
    "l1-half48-multitask": dict(
        B=2, Sq=100, Skv=300, H=4, Hkv=2, D=128, R=96, dtype=torch.float16, repeat=3
    ),
    # Non-32-multiple half with D=256 (half_pad = 96).
    "l1-d256-r160": dict(B=2, Sq=64, Skv=256, H=8, Hkv=4, D=256, R=160, dtype=torch.bfloat16),
}

# L2 / Boundary are advisory (a failure here does not block the stage).
_L2_CASES = {
    "l2-prefill-square": dict(
        B=1, Sq=512, Skv=512, H=8, Hkv=2, D=128, R=64, dtype=torch.bfloat16
    ),
    "l2-d64-interleaved": dict(
        B=2, Sq=256, Skv=1024, H=16, Hkv=4, D=64, R=32,
        layout="interleaved", dtype=torch.bfloat16,
    ),
}

_BOUNDARY_CASES = {
    "bnd-half1": dict(B=1, Sq=8, Skv=16, H=4, Hkv=2, D=64, R=2, dtype=torch.float16),
    "bnd-fullwide-d64": dict(
        B=1, Sq=32, Skv=48, H=4, Hkv=2, D=64, R=64,
        layout="interleaved", dtype=torch.float16,
    ),
    "bnd-single-token": dict(B=1, Sq=1, Skv=1, H=1, Hkv=1, D=64, R=64, dtype=torch.float16),
    "bnd-hkv1-d256": dict(B=1, Sq=4, Skv=64, H=4, Hkv=1, D=256, R=64, dtype=torch.bfloat16),
}


_CASE_FILTER = [None]


def _run_level(level, cases, fn=run_case):
    only = _CASE_FILTER[0]
    results = {}
    for name, kwargs in cases.items():
        if only and only not in name:
            continue
        results[name] = fn(name, **kwargs)
    if not results:
        raise AssertionError(f"{level}: no case matched filter {only!r}")
    worst = max(results.items(), key=lambda kv: kv[1])
    print(
        f"[{level}] {len(results)} cases passed | worst max_abs={worst[1]:.3e} ({worst[0]})",
        flush=True,
    )
    return results


def run_L0():
    out = _run_level("L0", _L0_CASES)
    out.update(_run_level("L0-write", _WRITE_CASES, fn=run_write_coverage))
    return out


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
