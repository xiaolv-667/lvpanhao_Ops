# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""_weighted_reduce -- weighted route reduction for IndexedExpertMLPFwdOp (Ascend 950PR).

Stage 3/3 of the indexed MoE expert MLP: the route-major ``down`` output
``expert_output[T, K, H]`` is reduced over the route axis into one row per token,
scaled once by ``routed_scaling_factor`` and cast once to the storage dtype::

    output[t, c] = cast_D(scaling * sum_k fp32(expert_output[t, k, c]) * topk_weights[t, k])

The sum runs in float32 in ascending ``k`` order (the source operator's
``acc = 0; for slot in serial(K): acc += cast_fp32(x) * w``), ``scaling`` is
applied to the finished sum, and the single cast happens on the store.  Both the
argument list and the in-place write contract follow the source operator:
``forward(expert_output, topk_weights, output) -> output`` with ``out_idx=[]``.

NPU algorithm (DESIGN.md 0.6 R1/R2/R3, all forms probe-verified on the device):

  * task grid = flat ``(token, H-tile)``: ``block_h = round_up(min(1024, H), 32)``;
    ``num_tasks = T * ceil(H / block_h)``, ``cores = min(num_tasks, 56)`` vector
    cores, ``steps = ceil(num_tasks / cores)`` serial tasks per core
    (``task = step * cores + bx``; element-level ``//`` / ``%`` disappear);
  * one region copy brings the ``K`` whole rows of the tile into UB
    (``x:(1, K, block_h)``; UB row stride ``block_h`` is a multiple of 32, so
    TRAP-950-ub-row-stride-align does not trigger; a tail tile only narrows the
    copy/VF extent, never the allocation);
  * the ``K`` weights are fetched once per task into UB (``w:(K,) float32``) and
    consumed in the vector domain -- VF reads of ``T.alloc_local`` are rejected by
    the compiler (CONST-950-simt-scalar-guard-forms), UB reads are not;
  * ONE fused pass: lane = column, the ``K`` products are written as one
    compile-time-unrolled expression in the source's ``k`` order (the Python
    ``tuple(range(...))`` form: a bare ``range`` becomes a TIR loop and fails);
  * no cross-lane / cross-core reduction, no ``T.reduce_*`` (the 2-D
    shared -> shared path has a confirmed output discrepancy,
    TRAP-950-simd-shared-reduce) -- the reduction axis lives inside the lane;
  * tile selection is a compile-time unrolled ``if tile == t`` chain and the last
    wave is trimmed by ``if task < num_tasks``.

UB budget (DESIGN.md 4.5, ``T=64, K=8``): ``x`` 16 384 B + ``y`` 2 048 B +
``w`` 32 B = 18 464 B of 253 952 B (7.3 %).

Build/run needs the CANN 9.2.x compile SDK in ``BISHENG_HOME`` and
``ASCEND_HOME_PATH`` (CONST-950-compile-sdk-env).  From this directory:

  BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
  ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
  ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
  <container-path>/python3 _weighted_reduce.py --level L0
"""

import argparse
import functools
import os
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# Vector cores of Ascend950PR_9579 (torch.npu.get_device_properties(0):
# cube_core_num=28, vector_core_num=56).  This operator has no matrix path.
VECTOR_CORES = 56
# Lanes of the in-core vector domain (DESIGN.md 3.3; narrowed to the tile width).
LANES = 128
# UB tile width of one task, rounded up to a multiple of 32 elements (DESIGN.md 5.2).
BLOCK_H = 1024
# UB capacity of Ascend950PR_9579 (DESIGN.md 4.5, CANN 9.1.0 platform ini).
UB_CAPACITY = 253952
_TORCH_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}
# (num_tokens, top_k, hidden_size, dtype, scaling) -> task plan of the
# specialization, so the test layers can print and assert the dispatch branch.
_DISPATCH = {}


def _dtype_name(dtype):
    """``torch.float16`` / ``"torch.float16"`` / ``"float16"`` -> ``"float16"``."""
    if isinstance(dtype, str):
        return dtype.replace("torch.", "")
    return str(dtype).replace("torch.", "")


# --------------------------------------------------------------------------- #
# Task plan (DESIGN.md 5.2/5.5): one expression, no shape dispatch
# --------------------------------------------------------------------------- #
def tile_plan(num_tokens, top_k, hidden_size):
    """Compile-time task table of one specialization (DESIGN.md 1.4 step 1).

    ``block_h`` is a single expression for every shape (REVIEW dimension 3 asks
    Stage 4 to re-check the ``block_h = min(H, 4096)`` alternative for ``H=4096``;
    it is intentionally not dispatched on here).
    """
    block_h = (min(BLOCK_H, hidden_size) + 31) // 32 * 32
    tiles = tuple(
        (start, min(block_h, hidden_size - start))
        for start in range(0, hidden_size, block_h)
    )
    num_tiles = len(tiles)
    num_tasks = num_tokens * num_tiles
    cores = min(num_tasks, VECTOR_CORES)
    steps = (num_tasks + cores - 1) // cores
    return {
        "block_h": block_h,
        "tiles": tiles,
        "num_tiles": num_tiles,
        "num_tasks": num_tasks,
        "cores": cores,
        "steps": steps,
        "ub_bytes": top_k * block_h * 2 + block_h * 2 + top_k * 4,
    }


# --------------------------------------------------------------------------- #
# Golden (PyTorch CPU reference, DESIGN.md 8.1) -- independent of the kernel
# --------------------------------------------------------------------------- #
def golden_weighted_reduce(expert_output, topk_weights, routed_scaling_factor, out_dtype):
    """fp64 CPU reference of the source semantics (DESIGN.md 0.1/8.1).

    Only the contract is encoded -- the weighted sum over ``k``, one scaling and
    the storage-dtype rounding.  It never looks at the task grid, the slab copy
    or the fused vector pass of this kernel (verification independence).

    Args:
        expert_output: ``(T, K, H)`` in the storage dtype (CPU).
        topk_weights: ``(T, K)`` float32 (CPU).
        routed_scaling_factor: Python float (``> 0``).
        out_dtype: storage dtype the operator writes.

    Returns:
        ``(reference in out_dtype, magnitude bound sum_k |w_k * x_k|)``; the bound
        makes rows whose terms cancel (signed / uneven / all-zero weights) a
        usable criterion instead of a relative-error trap.
    """
    num_tokens, top_k, hidden_size = expert_output.shape
    x64 = expert_output.reshape(num_tokens, top_k, hidden_size).to(torch.float64)
    w64 = topk_weights.to(torch.float64) * float(routed_scaling_factor)
    terms = x64 * w64[:, :, None]
    return terms.sum(dim=1).to(out_dtype), terms.abs().sum(dim=1)


def source_fp32_reference(expert_output, topk_weights, routed_scaling_factor, out_dtype):
    """fp32 re-run of the source's exact order (DESIGN.md 8.1, diagnostic only).

    ``acc = 0; for k: acc = acc + fp32(x_k) * w_k; out = cast(acc * scaling)`` --
    the same left-associated rounding sequence as the GPU operator.  Used to tell
    "structural error" from "cast margin" when the main criterion fails.
    """
    x = expert_output.to(torch.float32)
    w = topk_weights.to(torch.float32)
    num_tokens, top_k, hidden_size = x.shape
    acc = torch.zeros((num_tokens, hidden_size), dtype=torch.float32)
    for k in range(top_k):
        acc = acc + x[:, k, :] * w[:, k : k + 1]
    return (acc * float(routed_scaling_factor)).to(out_dtype)


# --------------------------------------------------------------------------- #
# Kernel (DESIGN.md 3.3): flat task grid + one slab copy + one fused VF pass
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=32)
def _weighted_reduce(num_tokens, top_k, hidden_size, dtype, scaling):
    """One specialization per (T, K, H, dtype, scaling); all of them are compile-time."""
    plan = tile_plan(num_tokens, top_k, hidden_size)
    block_h = plan["block_h"]
    tiles = plan["tiles"]
    num_tiles = plan["num_tiles"]
    num_tasks = plan["num_tasks"]
    cores = plan["cores"]
    steps = plan["steps"]
    scale = float(scaling)

    @T.prim_func
    def main(
        expert_output: T.Tensor((num_tokens, top_k, hidden_size), dtype),
        topk_weights: T.Tensor((num_tokens, top_k), "float32"),
        output: T.Tensor((num_tokens, hidden_size), dtype),
    ):
        with T.Kernel(cores) as bx:
            # 3-D UB buffer: row stride = block_h (32-element multiple) and the K
            # rows of one tile stay in the input layout -- no repack, no transpose.
            x = T.alloc_shared((1, top_k, block_h), dtype)
            y = T.alloc_shared((block_h,), dtype)
            w = T.alloc_shared((top_k,), "float32")
            for step in T.serial(steps):
                task = step * cores + bx
                if task < num_tasks:  # tail wave when num_tasks % cores != 0
                    tok = task // num_tiles
                    tile = task - tok * num_tiles
                    T.copy(topk_weights[tok, 0:top_k], w)  # A2: K weights per task
                    for t in tuple(range(num_tiles)):  # tuple -> compile-time unroll
                        start, width = tiles[t]
                        guard = tile == t
                        if guard:  # runtime scalar selecting the compile-time tile
                            T.copy(  # R3: one 1 x K x width slab copy
                                expert_output[
                                    tok : tok + 1, 0:top_k, start : start + width
                                ],
                                x[:, :, 0:width],
                            )
                            with T.SimtVF(threads=min(LANES, width)):
                                for i in T.Parallel(width):  # lane = column of the tile
                                    # A3: same k order as the source, one pass, fp32
                                    s = T.cast(x[0, 0, i], "float32") * w[0]
                                    for k in tuple(range(1, top_k)):
                                        s = s + T.cast(x[0, k, i], "float32") * w[k]
                                    if scale == 1.0:  # compile-time branch
                                        y[i] = T.cast(s, dtype)
                                    else:
                                        y[i] = T.cast(s * T.float32(scale), dtype)
                            T.copy(y[0:width], output[tok, start : start + width])

    kernel = tilelang.compile(main, target="ascend", out_idx=[])
    _DISPATCH[(num_tokens, top_k, hidden_size, dtype, scale)] = plan
    return kernel


def forward(expert_output, topk_weights, output, scaling=1.0):
    """Reduce ``expert_output[(T, K, H)]`` into ``output[(T, H)]`` in place.

    Same contract as the source ``IndexedWeightedReduceKernel.forward``: the three
    tensors are the operands, ``output`` is written in place (``out_idx=[]``), no
    buffer is allocated and the caller's buffer is returned.  ``scaling`` is the
    construction-time ``routed_scaling_factor`` of the source kernel (default 1.0)
    and is part of the JIT specialization key, exactly like the source factory.

    Args:
        expert_output: contiguous ``(T, K, H)`` in float16 / bfloat16.
        topk_weights: contiguous float32 ``(T, K)``.
        output: contiguous ``(T, H)`` in the dtype of ``expert_output``, written
            in place; must not overlap ``expert_output`` (source contract).
        scaling: ``routed_scaling_factor``, a positive Python float.

    Returns:
        ``output``.
    """
    if expert_output.dim() != 3:
        raise ValueError("expert_output must be a 3-D tensor of shape (T, K, H)")
    num_tokens, top_k, hidden_size = (int(d) for d in expert_output.shape)
    dtype = _dtype_name(expert_output.dtype)
    if dtype not in _TORCH_DTYPES:
        raise TypeError(
            f"expert_output must be float16 or bfloat16, got {expert_output.dtype}"
        )
    if tuple(topk_weights.shape) != (num_tokens, top_k):
        raise ValueError(
            f"topk_weights must have shape {(num_tokens, top_k)}, "
            f"got {tuple(topk_weights.shape)}"
        )
    if topk_weights.dtype is not torch.float32:
        raise TypeError(f"topk_weights must be float32, got {topk_weights.dtype}")
    if tuple(output.shape) != (num_tokens, hidden_size):
        raise ValueError(
            f"output must have shape {(num_tokens, hidden_size)}, "
            f"got {tuple(output.shape)}"
        )
    if _dtype_name(output.dtype) != dtype:
        raise TypeError("output must have the dtype of expert_output")
    for name, tensor in (
        ("expert_output", expert_output),
        ("topk_weights", topk_weights),
        ("output", output),
    ):
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if output.data_ptr() == expert_output.data_ptr():
        raise ValueError("output must not overlap expert_output")
    if float(scaling) <= 0.0:
        raise ValueError(f"scaling must be positive, got {scaling}")
    kernel = _weighted_reduce(num_tokens, top_k, hidden_size, dtype, float(scaling))
    kernel(expert_output, topk_weights, output)
    return output


# --------------------------------------------------------------------------- #
# Case runner and harness helpers
# --------------------------------------------------------------------------- #
def _make_inputs(num_tokens, top_k, hidden_size, dtype, weights_mode="rand", seed=0):
    """Host inputs; ``weights_mode`` selects the numeric situation of the case."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(
        (num_tokens, top_k, hidden_size), generator=gen, dtype=torch.float32
    ).to(dtype)
    w = torch.rand((num_tokens, top_k), generator=gen, dtype=torch.float32)
    if weights_mode == "rand":  # ordinary normalized routing weights
        w = w / w.sum(dim=1, keepdim=True)
    elif weights_mode == "signed":  # mixed signs + uneven magnitudes -> cancellation
        w = (w - 0.5) * 4.0
        w[:, 1::2] = w[:, 1::2] * 100.0
    elif weights_mode == "zero":  # all-zero weights: output must be signed zero
        w = torch.zeros_like(w)
    else:
        raise ValueError(f"unknown weights_mode {weights_mode!r}")
    return x, w


def _tolerance(dtype):
    """eps of the storage dtype (DESIGN.md 8.2: fp16 4*eps = 3.9e-3, bf16 = 3.1e-2)."""
    return torch.finfo(_TORCH_DTYPES[_dtype_name(dtype)]).eps


def run_case(
    num_tokens,
    top_k,
    hidden_size,
    dtype="float16",
    scaling=1.0,
    weights_mode="rand",
    seed=0,
    tag="",
):
    """Run one case on the device and check it against the CPU golden.

    Failing criteria (DESIGN.md 8.1/8.2):
      * every element of ``output`` must be written (the buffer is NaN-filled and
        the write window is checked for leftovers);
      * ``abs(got - ref) <= 4 * eps(D) * max(|ref|, sum_k |term_k|)`` elementwise.

    Args:
        weights_mode: ``"rand"`` (normalized), ``"signed"`` (mixed sign / uneven)
            or ``"zero"``.
    """
    dt = _TORCH_DTYPES[_dtype_name(dtype)]
    label = (f"{tag} " if tag else "") + (
        f"T={num_tokens} K={top_k} H={hidden_size} {_dtype_name(dtype)} "
        f"scale={scaling:g} w={weights_mode}"
    )
    x, w = _make_inputs(num_tokens, top_k, hidden_size, dt, weights_mode, seed)

    dev_x = x.npu()
    dev_w = w.npu()
    dev_out = torch.full(
        (num_tokens, hidden_size), float("nan"), dtype=dt, device="npu"
    )
    started = time.perf_counter()
    returned = forward(dev_x, dev_w, dev_out, scaling=scaling)
    torch.npu.synchronize()
    wall_ms = (time.perf_counter() - started) * 1e3
    if returned is not dev_out:
        raise AssertionError(f"{label}: forward must return the caller's buffer")

    got = dev_out.cpu()
    unwritten = int(torch.isnan(got).sum())
    if unwritten:
        raise AssertionError(
            f"{label}: {unwritten} output elements were never written "
            f"(of {num_tokens * hidden_size})"
        )

    ref, mag = golden_weighted_reduce(x, w, scaling, dt)
    eps = _tolerance(dt)
    got64 = got.to(torch.float64)
    ref64 = ref.to(torch.float64)
    bound = 4.0 * eps * torch.maximum(ref64.abs(), mag)
    diff = (got64 - ref64).abs()
    max_err = float(diff.max()) if diff.numel() else 0.0
    bad = diff > bound
    violations = int(bad.sum())
    rate = violations / bad.numel() if bad.numel() else 0.0
    # The envelope degenerates to 0 when every term is exactly zero (all-zero
    # weights); keep the reported ratio finite instead of 0/0 = nan.
    denom = torch.clamp(bound, min=torch.finfo(torch.float64).tiny)
    ratio = float((diff / denom).max()) if diff.numel() else 0.0
    plan = _DISPATCH[(num_tokens, top_k, hidden_size, _dtype_name(dtype), float(scaling))]

    print(
        f"  {'OK  ' if not violations else 'FAIL'} {label}: max_err={max_err:.6g} "
        f"absmax={float(ref64.abs().max()):.4g} worst_ratio={ratio:.3f} "
        f"cores={plan['cores']} steps={plan['steps']} tiles={plan['num_tiles']} "
        f"block_h={plan['block_h']} ub={plan['ub_bytes']}B wall={wall_ms:.1f}ms"
    )
    if violations:
        # Distinguish a structural error from a cast-margin / numeric difference:
        # the fp32 source-order reference is the same rounding sequence this
        # kernel implements (DESIGN.md 1.6.1 A1/A2/A3).
        fp32_ref = source_fp32_reference(x, w, scaling, dt)
        same_as_fp32 = bool(torch.equal(got, fp32_ref))
        raise AssertionError(
            f"{label}: {violations} elements exceed 4*eps*max(|ref|,sum|term|) "
            f"(max_err={max_err:.6g}, worst_ratio={ratio:.3f}, "
            f"bit-equal to the fp32 source-order reference: {same_as_fp32})"
        )

    plan_ub = plan["ub_bytes"]
    assert plan_ub <= UB_CAPACITY, f"{label}: UB budget {plan_ub} B over {UB_CAPACITY} B"
    return {
        "label": label,
        "max_err": max_err,
        "violations": violations,
        "ratio": ratio,
        "wall_ms": wall_ms,
        "plan": plan,
    }


def _bench(call, iters=50, warmup=20, rounds=5):
    """Informational kernel-only timing (us), the minimum over rounds."""
    for _ in range(warmup):
        call()
    torch.npu.synchronize()
    best = float("inf")
    for _ in range(rounds):
        start = time.perf_counter()
        for _ in range(iters):
            call()
        torch.npu.synchronize()
        best = min(best, (time.perf_counter() - start) / iters)
    return best * 1e6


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
            f"{', '.join(missing)}; the CANN 9.2.1 compile SDK combination "
            "(BISHENG_HOME + ASCEND_HOME_PATH) is required to build the kernel"
        )


# --------------------------------------------------------------------------- #
# L0: gate -- the manifest shapes x both storage dtypes
# --------------------------------------------------------------------------- #
# (num_tokens, top_k, hidden_size, tag); scaling 1.0, ordinary routing weights.
L0_SHAPES = (
    (1, 8, 7168, "ds-v3-t1"),
    (32, 8, 7168, "ds-v3-t32"),
    (64, 8, 7168, "ds-v3-t64"),
    (32, 8, 4096, "qwen3-235b-t32"),
)


def run_L0():
    for seed, (num_tokens, top_k, hidden_size, tag) in enumerate(L0_SHAPES):
        for dtype in ("float16", "bfloat16"):
            run_case(
                num_tokens, top_k, hidden_size, dtype=dtype, seed=seed, tag=tag
            )


# --------------------------------------------------------------------------- #
# L1: boundary semantics -- degenerate extents, the scaling branch, signed and
# all-zero weights (DESIGN.md 8.3 "L0 gate" corners, kept blocking here)
# --------------------------------------------------------------------------- #
L1_CASES = (
    # (T, K, H, scaling, weights_mode, both_dtypes, tag)
    (1, 8, 7168, 1.0, "rand", True, "T=1 single task wave"),
    (4, 1, 130, 2.5, "rand", True, "K=1, H=130 (tail width), scaling 2.5"),
    (2, 3, 1, 1.0, "rand", True, "H=1 (block_h=32 > H)"),
    (8, 2, 128, 2.5, "rand", True, "smoke H=128, scaling 2.5"),
    (65, 8, 7168, 1.0, "signed", False, "T not a multiple of cores, signed weights"),
    (3, 2, 4096, 1.0, "zero", False, "all-zero weights"),
)


def run_L1():
    for num_tokens, top_k, hidden_size, scaling, mode, both, tag in L1_CASES:
        dtypes = ("float16", "bfloat16") if both else ("bfloat16",)
        for dtype in dtypes:
            run_case(
                num_tokens,
                top_k,
                hidden_size,
                dtype=dtype,
                scaling=scaling,
                weights_mode=mode,
                seed=hash((tag, dtype)) % 1000,
                tag=tag,
            )


# --------------------------------------------------------------------------- #
# L2: non-blocking -- larger token domains plus an informational timing report
# --------------------------------------------------------------------------- #
def run_L2():
    warnings = []
    cases = (
        (128, 8, 7168, 1.0, "rand", 100),
        (256, 8, 4096, 2.5, "rand", 101),
    )
    for num_tokens, top_k, hidden_size, scaling, mode, seed in cases:
        try:
            run_case(
                num_tokens,
                top_k,
                hidden_size,
                dtype="bfloat16",
                scaling=scaling,
                weights_mode=mode,
                seed=seed,
                tag="large route domain",
            )
        except Exception as exc:  # informational layer: record, do not block
            warnings.append(str(exc))
            print(f"  WARN L2 case failed: {exc}")

    for num_tokens, top_k, hidden_size, tag in L0_SHAPES:
        try:
            x, w = _make_inputs(num_tokens, top_k, hidden_size, torch.bfloat16, seed=7)
            dev_x, dev_w = x.npu(), w.npu()
            dev_out = torch.empty(
                (num_tokens, hidden_size), dtype=torch.bfloat16, device="npu"
            )
            kernel = _weighted_reduce(
                num_tokens, top_k, hidden_size, "bfloat16", 1.0
            )
            us = _bench(functools.partial(kernel, dev_x, dev_w, dev_out))
            plan = _DISPATCH[(num_tokens, top_k, hidden_size, "bfloat16", 1.0)]
            print(
                f"  perf {tag}: kernel={us:.2f} us (cores={plan['cores']}, "
                f"steps={plan['steps']}, tiles={plan['num_tiles']})"
            )
        except Exception as exc:  # informational layer: record, do not block
            warnings.append(str(exc))
            print(f"  WARN L2 perf failed: {exc}")
    if warnings:
        print(f"  L2 finished with {len(warnings)} warning(s)")


# --------------------------------------------------------------------------- #
# Boundary: non-blocking -- tail waves, H = k*block_h + 1, H not 32-aligned,
# wide K, and the extreme scaling ends
# --------------------------------------------------------------------------- #
BOUNDARY_CASES = (
    (57, 8, 7168, 1.0, "rand", "num_tasks=399 not a multiple of 56"),
    (2, 8, 1025, 1.0, "rand", "H=1024+1 (width-1 tail tile)"),
    (2, 8, 2049, 1.0, "rand", "H=2*1024+1"),
    (2, 8, 1000, 1.0, "rand", "H < block_h and not 32-aligned"),
    (3, 16, 4096, 1.0, "signed", "K=16 beyond the manifest, signed weights"),
    (1, 8, 7168, 1e-3, "rand", "scaling 1e-3 (underflow end)"),
    (1, 8, 7168, 1e4, "rand", "scaling 1e4 (overflow end)"),
)


def run_boundary():
    warnings = []
    for num_tokens, top_k, hidden_size, scaling, mode, tag in BOUNDARY_CASES:
        try:
            run_case(
                num_tokens,
                top_k,
                hidden_size,
                dtype="bfloat16",
                scaling=scaling,
                weights_mode=mode,
                seed=hash(tag) % 1000,
                tag=tag,
            )
        except Exception as exc:  # non-blocking layer: record, do not block
            warnings.append(f"{tag}: {exc}")
            print(f"  WARN {tag}: {exc}")
    if warnings:
        print(f"  boundary finished with {len(warnings)} warning(s)")
    else:
        print("  boundary: all cases passed")


def main():
    parser = argparse.ArgumentParser()
    levels = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "Boundary": run_boundary}
    parser.add_argument("--level", default="L0", choices=[*levels, "all"])
    args, _ = parser.parse_known_args()
    _check_environment()
    selected = (
        list(levels.items())
        if args.level == "all"
        else [(args.level, levels[args.level])]
    )
    try:
        for name, run in selected:
            print(f"[{name}]")
            run()
            print(f"  {name}: done")
    except Exception as exc:
        print(f"[PRECISION_FAIL] {exc}")
        raise
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
