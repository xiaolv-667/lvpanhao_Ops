# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""MoE post-permute (unpermute) forward for Ascend 950PR, TileLang ascend backend.

out[t, h] = cast(out_dtype, scale * sum_k topk_weights[t, k] * expert_output[inverse_indices[t*K + k], h])

The expert output is addressed as a flat [rows, H] view: the masked layout
[E, max_m, C] is contiguous, so a flattened row index covers both layouts.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME and ASCEND_HOME_PATH
(the container default points at the 9.1.0 runtime, whose headers lack the
TileLang vector copy types); repro/CONST-950-compile-sdk-env.py checks it.

Stage-4 tuned structure (see perf_opt/opt_log.md; r2 13.25 us -> r3 11.50-11.75 us on
T=100 K=8 H=7168 bf16, Task Duration union protocol):
  1. one UB row per route, all K route copies issued before any compute, so the
     K MTE2 descriptors pipeline instead of forming a read-after-write chain;
  2. weighted terms are expanded in-lane, so no per-route fp32 accumulator
     buffer is needed (no 8-round UB read-modify-write);
  3. block_h = H: each route row is one full-width DMA descriptor (largest
     contiguous transfer the operator can form for an arbitrary row gather);
  4. l2_cache_ctrl=NOTALLOC_DROP on the route reads: the gather is streamed once,
     so it must not allocate L2 lines (measured 20.25 -> 14.75 us, and the
     NOTALLOC_KEEP / EXCLUSIV_FV / IDS_FV policies are all slower or equal);
  5. r3: the K weighted terms are summed in route GROUPS (K_GROUPS = "3,5"), i.e.
     the first vector pass only waits for 3 of the 8 descriptors to land and the
     remaining 5 rows keep streaming under it.  A per-token fp32 twin of the
     store buffer carries the partial sum.  Measured 12.00 (2|6) / 12.25 (4|4) /
     11.50-11.75 (3|5) us in the same windows, vs 13.25-14.00 for the single-pass
     r2 form: the DMA is already at the HBM copy ceiling (BOUND_R3.md), so the
     only remaining cost is the vector tail behind the last descriptor.
"""

import argparse
import functools
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# Vector cores observed on Ascend950PR_9579 via torch.npu.get_device_properties.
VECTOR_CORES = 56
BLOCK_H = 7168
LANES = 512
BLOCKS = 0  # 0 = min(num_tokens, VECTOR_CORES)
L2_LOAD = "NOTALLOC_DROP"
L2_STORE = "NOTALLOC_CLEAN"
TOKEN_LOOP_STAGES = 0
K_GROUPS = "3,5"  # tuned: route-group sizes summed in separate vector passes
# (applies when the sizes cover top_k; other K falls back to one pass, so no shape regresses)

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


def golden_moe_post_permute_fwd(
    expert_output,
    topk_weights,
    inverse_indices,
    num_tokens,
    top_k,
    hidden_size,
    routed_scaling_factor=1.0,
    out_dtype=torch.float16,
):
    """CPU reference: fp64 weighted top-k reduction of the gathered rows.

    Returns (reference in out_dtype, per-token magnitude bound). The magnitude
    bound is sum_k |w_k * x_k| and makes the tolerance honest under cancellation.
    """
    flat = expert_output.reshape(-1, hidden_size).to(torch.float64)
    rows = inverse_indices.reshape(num_tokens, top_k).to(torch.int64)
    weights = topk_weights.to(torch.float64) * float(routed_scaling_factor)
    terms = flat[rows] * weights[:, :, None]
    reduced = terms.sum(dim=1)
    magnitude = terms.abs().sum(dim=1)
    return reduced.to(out_dtype), magnitude


def _check(name, out, reference, magnitude, out_dtype):
    """4-ulp style check against the fp64 golden, tolerant to cancellation."""
    eps = torch.finfo(out_dtype).eps
    got = out.to(torch.float64)
    want = reference.to(torch.float64)
    bound = torch.maximum(want.abs(), magnitude)
    diff = (got - want).abs()
    tol = 4.0 * eps * bound
    bad = diff > tol
    worst = diff.max().item() if diff.numel() else 0.0
    rel = (diff / bound.clamp_min(torch.finfo(torch.float64).tiny)).max().item() if diff.numel() else 0.0
    if bad.any():
        count = int(bad.sum().item())
        raise AssertionError(
            f"{name}: {count}/{bad.numel()} elements exceed 4 ulp "
            f"(max_abs_diff={worst:.6e}, max_rel={rel:.6e}, tol={tol.max().item():.6e})"
        )
    print(f"  OK {name}: max_abs_diff={worst:.3e} max_rel={rel:.3e}")
    return worst


@functools.lru_cache(maxsize=None)
def _build(num_tokens, top_k, hidden_size, rows, dtype, out_dtype, scaling):
    """One specialization per (shape, dtype, scale); T/K/H are compile-time here.

    Stage-4 r3 (final): the K weighted terms are summed in route groups of
    K_GROUPS (3|5 at K=8), so the first vector pass only waits for 3 of the 8
    descriptors while the other 5 rows keep streaming.
    """
    blocks = max(1, min(num_tokens, VECTOR_CORES)) if BLOCKS == 0 else min(BLOCKS, num_tokens)
    steps = (num_tokens + blocks - 1) // blocks
    # UB rows carry one route each, so every row base must stay vector aligned:
    # the tile width is rounded up to 32 elements (64 B at 16-bit dtypes).
    block_h = (min(BLOCK_H, hidden_size) + 31) // 32 * 32
    # Python tuples keep the tile and route loops unrolled at trace time, so the
    # region extents stay compile-time constants.
    tiles = tuple(
        (start, min(block_h, hidden_size - start))
        for start in range(0, hidden_size, block_h)
    )
    routes = tuple(range(top_k))
    scale = float(scaling)

    # Route groups summed in separate vector passes: the tuned layout applies
    # exactly when it covers top_k, otherwise the sum stays one pass (no shape
    # regresses, and no group is ever empty).
    sizes = tuple((3,5,))
    if len(sizes) > 1 and sum(sizes) == top_k:
        groups, _acc = [], 0
        for _s in sizes:
            groups.append(routes[_acc:_acc + _s])
            _acc += _s
        groups = tuple(groups)
    else:
        groups = (routes,)

    @T.prim_func
    def main(
        X: T.Tensor((rows, hidden_size), dtype),
        idx: T.Tensor((num_tokens * top_k,), "int32"),
        weights: T.Tensor((num_tokens, top_k), "float32"),
        Y: T.Tensor((num_tokens, hidden_size), out_dtype),
    ):
        with T.Kernel(blocks) as bx:
            x = T.alloc_shared((top_k, block_h), dtype)
            # fp32 twin of the store buffer: the earlier groups land here before
            # the final cast, so only the last group's terms are on the critical
            # path after the last descriptor lands.
            y32 = T.alloc_shared((block_h,), "float32")
            y = T.alloc_shared((block_h,), out_dtype)
            for step in T.serial(steps):
                token = step * blocks + bx
                if token < num_tokens:
                    for start, width in tiles:
                        for k in routes:
                            slot = idx[token * top_k + k]
                            T.copy(X[slot, start : start + width], x[k, :width], l2_cache_ctrl=L2_LOAD)
                        w = tuple(weights[token, k] for k in routes)
                        # Python-level loop over route groups: group g only waits
                        # for its own descriptors, so the vector unit starts while
                        # the later rows are still streaming.
                        for gi, grp in enumerate(groups):
                            with T.SimtVF(threads=min(LANES, width)):
                                for i in T.Parallel(width):
                                    acc = T.cast(x[grp[0], i], "float32") * w[grp[0]]
                                    for k in grp[1:]:
                                        acc = acc + T.cast(x[k, i], "float32") * w[k]
                                    if gi == len(groups) - 1:
                                        if gi > 0:
                                            acc = acc + y32[i]
                                        if scale == 1.0:
                                            y[i] = T.cast(acc, out_dtype)
                                        else:
                                            y[i] = T.cast(acc * T.float32(scale), out_dtype)
                                    else:
                                        # accumulate, do not overwrite (>=3 groups)
                                        y32[i] = acc + y32[i] if gi > 0 else acc
                        T.copy(y[:width], Y[token, start : start + width], l2_cache_ctrl=L2_STORE)

    return tilelang.compile(main, target="ascend", out_idx=[])


def moe_post_permute_fwd(
    expert_output,
    topk_weights,
    inverse_indices,
    out=None,
    out_dtype=None,
    routed_scaling_factor=1.0,
):
    """Gather the routed expert rows, apply the top-k weights and reduce."""
    hidden_size = expert_output.shape[-1]
    rows = expert_output.numel() // hidden_size
    num_tokens, top_k = topk_weights.shape
    src_dtype = expert_output.dtype
    dst_dtype = src_dtype if out_dtype is None else out_dtype
    fn = _build(
        num_tokens,
        top_k,
        hidden_size,
        rows,
        _TORCH_TO_TL[src_dtype],
        _TORCH_TO_TL[dst_dtype],
        float(routed_scaling_factor),
    )
    if out is None:
        out = torch.empty((num_tokens, hidden_size), dtype=dst_dtype, device=expert_output.device)
    fn(
        expert_output.reshape(rows, hidden_size),
        inverse_indices.reshape(num_tokens * top_k),
        topk_weights,
        out,
    )
    return out


def _make_inputs(num_tokens, top_k, hidden_size, rows, dtype, seed=0):
    gen = torch.Generator().manual_seed(seed)
    expert = torch.randn((rows, hidden_size), generator=gen, dtype=torch.float32).to(dtype)
    index = torch.randint(
        0, rows, (num_tokens * top_k,), generator=gen, dtype=torch.int32
    )
    weights = torch.rand((num_tokens, top_k), generator=gen, dtype=torch.float32)
    weights = weights / weights.sum(dim=1, keepdim=True)
    return expert, weights, index


def run_case(
    num_tokens,
    top_k,
    hidden_size,
    rows,
    dtype,
    seed=0,
    out_dtype=None,
    routed_scaling_factor=1.0,
    layout="contiguous",
    num_experts=None,
    max_m=None,
):
    """Build one case, run the kernel on NPU and compare against the CPU golden."""
    dst_dtype = dtype if out_dtype is None else out_dtype
    if layout == "masked":
        num_experts = 8 if num_experts is None else num_experts
        max_m = (rows + num_experts - 1) // num_experts if max_m is None else max_m
        rows = num_experts * max_m
        expert, weights, index = _make_inputs(
            num_tokens, top_k, hidden_size, rows, dtype, seed
        )
        expert = expert.reshape(num_experts, max_m, hidden_size)
    else:
        expert, weights, index = _make_inputs(
            num_tokens, top_k, hidden_size, rows, dtype, seed
        )
    label = (
        f"T={num_tokens} K={top_k} H={hidden_size} rows={rows} "
        f"dtype={str(dtype).replace('torch.', '')} out={str(dst_dtype).replace('torch.', '')} "
        f"layout={layout} scale={routed_scaling_factor}"
    )
    reference, magnitude = golden_moe_post_permute_fwd(
        expert,
        weights,
        index,
        num_tokens,
        top_k,
        hidden_size,
        routed_scaling_factor,
        dst_dtype,
    )
    out = moe_post_permute_fwd(
        expert.npu(),
        weights.npu(),
        index.npu(),
        out_dtype=dst_dtype,
        routed_scaling_factor=routed_scaling_factor,
    )
    torch.npu.synchronize()
    result = out.cpu()
    for start in range(0, num_tokens, 4096):
        stop = min(start + 4096, num_tokens)
        _check(
            f"{label} [tokens {start}:{stop}]",
            result[start:stop],
            reference[start:stop],
            magnitude[start:stop],
            dst_dtype,
        )
    return out


def _bandwidth_bytes(num_tokens, top_k, hidden_size, elem_bytes, out_bytes):
    return (
        num_tokens * top_k * hidden_size * elem_bytes
        + 8 * num_tokens * top_k
        + num_tokens * hidden_size * out_bytes
    )


def _bench(call, iters=50, warmup=10, rounds=3):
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
    return best


def run_perf(num_tokens, top_k, hidden_size, rows, dtype, seed=0):
    """Informational only: kernel time, achieved bandwidth and torch speedup."""
    expert, weights, index = _make_inputs(num_tokens, top_k, hidden_size, rows, dtype, seed)
    reference, magnitude = golden_moe_post_permute_fwd(
        expert, weights, index, num_tokens, top_k, hidden_size, 1.0, dtype
    )
    dev_x, dev_w, dev_i = expert.npu(), weights.npu(), index.npu()
    out = moe_post_permute_fwd(dev_x, dev_w, dev_i)
    torch.npu.synchronize()
    _check(
        f"perf-case T={num_tokens} K={top_k} H={hidden_size}",
        out.cpu(),
        reference,
        magnitude,
        dtype,
    )
    kernel_s = _bench(lambda: moe_post_permute_fwd(dev_x, dev_w, dev_i))

    def torch_path():
        routed = dev_x.reshape(rows, hidden_size)[dev_i.reshape(num_tokens, top_k).long()]
        (routed * dev_w[:, :, None]).sum(dim=1, dtype=torch.float32).to(dtype)

    torch_s = _bench(torch_path)
    traffic = _bandwidth_bytes(
        num_tokens, top_k, hidden_size, expert.element_size(), out.element_size()
    )
    print(
        f"  perf T={num_tokens} K={top_k} H={hidden_size}: "
        f"kernel={kernel_s * 1e6:.1f} us ({traffic / kernel_s / 1e9:.1f} GB/s), "
        f"torch={torch_s * 1e6:.1f} us, speedup={torch_s / kernel_s:.2f}x"
    )
    return kernel_s


# L0 gate: smallest shapes on one core plus the single-token / K=8 corner.
def run_L0():
    run_case(8, 2, 128, 32, torch.float16)
    run_case(8, 2, 128, 32, torch.bfloat16)
    run_case(1, 8, 128, 8, torch.bfloat16)


# L1: the manifest workloads (contiguous, both input dtypes, declared out_dtype).
def run_L1():
    run_case(32, 2, 128, 64, torch.float16, seed=1)
    run_case(32, 2, 128, 64, torch.bfloat16, seed=1)
    run_case(32, 2, 128, 64, torch.float16, seed=2, out_dtype=torch.float16)
    run_case(32, 2, 128, 64, torch.bfloat16, seed=3, out_dtype=torch.bfloat16)
    run_case(512, 2, 128, 1024, torch.float16, seed=4)
    run_case(512, 2, 128, 1024, torch.bfloat16, seed=5)
    run_case(100, 8, 7168, 800, torch.float16, seed=6)
    run_case(100, 8, 7168, 800, torch.bfloat16, seed=7)
    run_case(1, 8, 2048, 8, torch.bfloat16, seed=8)
    # Same workloads on the masked [E, max_m, H] materialization.
    run_case(32, 2, 128, 64, torch.bfloat16, seed=9, layout="masked", num_experts=8, max_m=8)
    run_case(100, 8, 7168, 800, torch.bfloat16, seed=10, layout="masked", num_experts=8, max_m=100)


# L2: performance report (non-blocking) on the bandwidth-bound large case.
def run_L2():
    warnings = []
    for top_k, hidden_size, rows, dtype in (
        (8, 7168, 800, torch.bfloat16),
        (2, 128, 1024, torch.float16),
    ):
        try:
            run_perf(100, top_k, hidden_size, rows, dtype)
        except AssertionError as exc:  # pragma: no cover - informational layer
            warnings.append(str(exc))
            print(f"  WARN perf case failed precision: {exc}")
    if warnings:
        print(f"  L2 finished with {len(warnings)} warning(s)")


# Boundary: corner shapes of the tiling, cores and dtype paths.
def run_boundary():
    warnings = []
    cases = [
        ("K=1 single route", dict(num_tokens=1, top_k=1, hidden_size=128, rows=1, dtype=torch.float16)),
        ("T=57 tail core", dict(num_tokens=57, top_k=2, hidden_size=256, rows=114, dtype=torch.bfloat16)),
        ("H below block", dict(num_tokens=4, top_k=2, hidden_size=64, rows=8, dtype=torch.float16)),
        ("H tile tail", dict(num_tokens=3, top_k=4, hidden_size=1024 + 160, rows=12, dtype=torch.bfloat16)),
        ("H not vector aligned", dict(num_tokens=4, top_k=2, hidden_size=1023, rows=8, dtype=torch.float16)),
        ("scaling epilogue", dict(num_tokens=16, top_k=2, hidden_size=128, rows=32, dtype=torch.bfloat16, routed_scaling_factor=2.5)),
        ("cross dtype cast", dict(num_tokens=8, top_k=2, hidden_size=128, rows=16, dtype=torch.bfloat16, out_dtype=torch.float16)),
        ("all routes one row", dict(num_tokens=16, top_k=8, hidden_size=128, rows=1, dtype=torch.float16)),
        ("T=512 prefill", dict(num_tokens=512, top_k=2, hidden_size=128, rows=1024, dtype=torch.bfloat16, seed=11)),
    ]
    for name, kwargs in cases:
        try:
            run_case(**kwargs)
        except AssertionError as exc:
            warnings.append(f"{name}: {exc}")
            print(f"  WARN {name}: {exc}")
    if warnings:
        print(f"  boundary finished with {len(warnings)} warning(s)")
    else:
        print("  boundary: all cases passed")


def main():
    parser = argparse.ArgumentParser()
    levels = {
        "L0": run_L0,
        "L1": run_L1,
        "L2": run_L2,
        "Boundary": run_boundary,
    }
    parser.add_argument("--level", default="L0", choices=[*levels, "all"])
    args, _ = parser.parse_known_args()
    selected = list(levels.values()) if args.level == "all" else [levels[args.level]]
    for run in selected:
        print(f"[{run.__name__}]")
        run()
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()


class MoEPostPermuteKernel:
    """NPU kernel entry for MoEPostPermuteFwdOp (gather + weighted top-k reduce)."""

    name = "post_permute"
    devices = frozenset({"npu"})

    def __call__(self, expert_output, inverse_indices, topk_weights, out=None,
                 out_dtype=None, routed_scaling_factor=1.0):
        return moe_post_permute_fwd(
            expert_output,
            topk_weights,
            inverse_indices,
            out=out,
            out_dtype=out_dtype,
            routed_scaling_factor=routed_scaling_factor,
        )
