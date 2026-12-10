# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""gla_precompute_g_kernel -- in-chunk cumulative sum of the GLA log-space gate (Ascend 950PR).

The migrated first of the five ``GLAFwdOp`` launches (GPU source ``chunk_fwd.py:21-79``):

    g_cumsum[b, c*C + t, h, d] = sum_{s=0..t} g[b, c*C + s, h, d]      t = 0..C-1, C = 64

Contract (DESIGN.md sec 0.1): 16-bit read -> strict t-increasing fp32 left fold -> one
16-bit rounding; chunks do not carry across, and there is no tail chunk because the call
contract has ``S % 64 == 0``.  The output is ``float16`` because the next three launches
(``_gla_fwd_h_summary_kernel`` / ``gla_fwd_a_kernel`` / ``_gla_fwd_partitioned_replay_kernel``)
read it as their ``gate_dtype``.

NPU algorithm (DESIGN.md sec 0.6 R1-R6, sec 5.5): one persistent block per vector core
(``grid = min(56, tasks)``) with an in-core ``T.serial`` task loop and a runtime
``if tk < tasks`` guard.  A task carries ``cb`` chunk groups x ``hg`` heads, so a single
``T.Parallel(cb, hg, K)`` statement advances ``n = cb*hg`` mutually independent scan chains
(512 lanes = 4 lanes per thread) and hides the 64-step dependency chain behind that ILP.
The fp32 running sum lives in a fragment allocated inside the VF frame (a fragment outside
it is rejected by the compiler) and every row is rounded into a 16-bit staging tile first,
because ``T.copy`` on this toolchain does not convert dtypes.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH
(platform constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    <container-path>/python3 gla_precompute_g_kernel.py --level all
"""

import argparse
import functools
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# The chunk length the fold is taken in (semantic constant, DESIGN.md sec 0.1).
CHUNK = 64
# Vector cores of Ascend950PR_9579, from torch.npu.get_device_properties(0).
VECTOR_CORES = 56
THREADS = 128
# UB bytes per resident element: 2 (16-bit input tile) + 2 (16-bit staging tile) + 4 / C
# (the fp32 running accumulator, budgeted with the task though it lives in registers).
UB_BYTES_PER_ELEM = 4.0625
# Task residency bound and the hardware UB capacity (platform design_budget).
UB_RESIDENT_LIMIT = 200 * 1024
UB_CAPACITY = 253952
# Independent scan chains carried by one vector statement (DESIGN.md sec 1.6.3).
MAX_CHAINS = 8
# Build identity only: the harness passes the source's g_num_stages (gla_fwd.py).
G_NUM_STAGES = 2
# Prefill sentinel for the write-coverage case (exactly representable in float16).
SENTINEL = 1234.0

_TORCH_TO_TL = {
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}


# ---------------------------------------------------------------------------
# Golden: the mathematical contract of DESIGN.md sec 0.1 / 8.1
# ---------------------------------------------------------------------------


def golden_gla_precompute_g(g, chunk_size=CHUNK):
    """Chunk-local cumulative sum of ``g`` (B, S, H, K) 16-bit -> (B, S, H, K) float16.

    A strict t-increasing fp32 left fold per chunk, rounded to binary16 once at the end --
    the source's accumulation order, so the L0 comparison against it is exact.  It is
    written from the contract only: no chain interleaving, no task grouping and no reuse
    of the kernel's running-accumulator structure.
    """
    batch, seq_len, heads, dim_k = g.shape
    assert seq_len % chunk_size == 0, "S must be a multiple of the chunk length"
    x = g.detach().to("cpu").float()
    out = torch.empty_like(x, dtype=torch.float16)
    for c in range(seq_len // chunk_size):
        lo = c * chunk_size
        acc = torch.zeros(batch, heads, dim_k, dtype=torch.float32)
        for t in range(chunk_size):
            acc = acc + x[:, lo + t]
            out[:, lo + t] = acc.to(torch.float16)
    return out


def golden_gla_precompute_g_vec(g, chunk_size=CHUNK):
    """Vectorised cross-check (``torch.cumsum``): its accumulation order may differ by 1 ulp."""
    batch, seq_len, heads, dim_k = g.shape
    v = g.detach().to("cpu").float().reshape(
        batch, seq_len // chunk_size, chunk_size, heads, dim_k
    )
    return v.cumsum(2).reshape(batch, seq_len, heads, dim_k).to(torch.float16)


# The name the gate checks look for.
golden_gla_precompute_g_kernel = golden_gla_precompute_g


# ---------------------------------------------------------------------------
# Tiling plan (DESIGN.md sec 5.2) and kernel construction (sec 3.3 / 6.2)
# ---------------------------------------------------------------------------


def _pick_tile(heads, dim_k, num_chunks):
    """Greedy (hg, cb): maximise the head group (GM row width >= 512 B), then the chains.

    ``hg`` must divide ``heads`` and ``hg * dim_k >= 256`` elements, otherwise a strided
    row is narrower than one 512 B line; ``cb`` must divide ``num_chunks`` and the task
    must stay inside the UB residency bound.  A shape that admits neither falls back to
    (1, 1) -- correct, just bandwidth-wasteful (outside the manifest contract).
    """
    best = None
    for hg in range(1, min(MAX_CHAINS, heads) + 1):
        if heads % hg or hg * dim_k < 256:
            continue
        for cb in range(1, MAX_CHAINS // hg + 1):
            if num_chunks % cb:
                continue
            if (CHUNK * cb) * (hg * dim_k) * UB_BYTES_PER_ELEM > UB_RESIDENT_LIMIT:
                continue
            if best is None or (hg, cb) > best:
                best = (hg, cb)
    return best if best is not None else (1, 1)


def _plan(batch, seq_len, heads, dim_k, chunk_size):
    """Task decomposition and split-core numbers for one shape (DESIGN.md sec 5.5)."""
    if chunk_size != CHUNK:
        raise ValueError(f"chunk_size must be {CHUNK} (the gate contract), got {chunk_size}")
    if seq_len % chunk_size:
        raise ValueError(
            f"seq_len={seq_len} must be a multiple of chunk_size={chunk_size}"
        )
    if heads < 1 or dim_k < 1 or batch < 1:
        raise ValueError(f"invalid shape B={batch} H={heads} K={dim_k}")
    num_chunks = seq_len // chunk_size
    hg, cb = _pick_tile(heads, dim_k, num_chunks)
    rows = cb * chunk_size
    resident = 2 * rows * hg * dim_k * 2
    if resident > UB_CAPACITY:
        raise ValueError(
            f"UB residency {resident} B exceeds {UB_CAPACITY} B for "
            f"H={heads} K={dim_k} (hg={hg}, cb={cb})"
        )
    nhg = heads // hg
    ncg = num_chunks // cb
    tasks = batch * nhg * ncg
    grid = min(VECTOR_CORES, tasks)
    tpc = (tasks + grid - 1) // grid
    return {
        "hg": hg,
        "cb": cb,
        "rows": rows,
        "lanes": cb * hg * dim_k,
        "nhg": nhg,
        "ncg": ncg,
        "tasks": tasks,
        "grid": grid,
        "tpc": tpc,
        "resident": resident,
    }


def _make_main(batch, seq_len, heads, dim_k, chunk_size, dtype, output_dtype):
    """The traced program: DESIGN.md sec 6.2 verbatim, with the plan's (hg, cb)."""
    plan = _plan(batch, seq_len, heads, dim_k, chunk_size)
    hg, cb = plan["hg"], plan["cb"]
    rows, nhg, ncg = plan["rows"], plan["nhg"], plan["ncg"]
    tasks, grid, tpc = plan["tasks"], plan["grid"], plan["tpc"]

    @T.prim_func
    def main(
        g: T.Tensor((batch, seq_len, heads, dim_k), dtype),
        g_cumsum: T.Tensor((batch, seq_len, heads, dim_k), output_dtype),
    ):
        with T.Kernel(grid) as bx:
            # Resident tiles: the input rows and the 16-bit staging rows of one task.
            x = T.alloc_shared((rows, hg, dim_k), dtype)
            y = T.alloc_shared((rows, hg, dim_k), output_dtype)
            for it in T.serial(tpc):
                tk = bx * tpc + it
                if tk < tasks:
                    # Task decode (block scalars): batch, head group, chunk group.
                    ib = tk // (nhg * ncg)
                    ihg = (tk // ncg) % nhg
                    icg = tk % ncg
                    cs = icg * rows
                    h0 = ihg * hg
                    T.copy(g[ib, cs : cs + rows, h0 : h0 + hg, :], x)
                    # The accumulator must be allocated inside the VF frame: a fragment
                    # allocated outside it is rejected as a non-__ubuf__ pointer.
                    with T.SimtVF(threads=THREADS):
                        acc = T.alloc_fragment((cb, hg, dim_k), "float32")
                        for c, h, k in T.Parallel(cb, hg, dim_k):
                            acc[c, h, k] = T.float32(0)
                        for t in T.serial(CHUNK):
                            for c, h, k in T.Parallel(cb, hg, dim_k):
                                acc[c, h, k] = acc[c, h, k] + T.cast(
                                    x[c * CHUNK + t, h, k], "float32"
                                )
                            for c, h, k in T.Parallel(cb, hg, dim_k):
                                y[c * CHUNK + t, h, k] = T.cast(acc[c, h, k], output_dtype)
                    T.copy(y, g_cumsum[ib, cs : cs + rows, h0 : h0 + hg, :])

    return main


@functools.lru_cache(maxsize=32)
def _compile(batch, seq_len, heads, dim_k, chunk_size, dtype, output_dtype, num_stages, out_last):
    """Compile one (shape, dtype) program; ``num_stages`` only widens the cache key."""
    program = _make_main(batch, seq_len, heads, dim_k, chunk_size, dtype, output_dtype)
    return tilelang.compile(program, target="ascend", out_idx=([-1] if out_last else []))


def gla_precompute_g_kernel(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    chunk_size: int,
    dtype: str,
    output_dtype: str = "float16",
):
    """Factory with the source's parameter list (DESIGN.md sec 10.3).

    Returns the source's build closure: calling it with the harness's stage count yields
    the compiled launch, which allocates ``g_cumsum`` (``out_idx=[-1]``) and is called as
    ``fn(g)``.  ``num_stages`` is a build identity only -- the task loop is ``T.serial``
    because two tile versions would need 262144 B of UB (DESIGN.md sec 6.3).
    """
    _plan(batch, seq_len, heads, dim_k, chunk_size)  # refuse a bad shape at build time

    def _fn(num_stages=G_NUM_STAGES, threads=THREADS):
        # threads is likewise an identity: the lane count comes from T.SimtVF(threads).
        del threads
        return _compile(
            batch,
            seq_len,
            heads,
            dim_k,
            chunk_size,
            dtype,
            output_dtype,
            num_stages,
            True,
        )

    return _fn


# ---------------------------------------------------------------------------
# Inputs and precision comparison
# ---------------------------------------------------------------------------


def _make_input(batch, seq_len, heads, dim_k, dtype, seed=0, pattern="normal", scale=0.5):
    """Host input of the harness magnitudes, plus the value-domain patterns of sec 8.3."""
    torch.manual_seed(seed)
    shape = (batch, seq_len, heads, dim_k)
    if pattern == "normal":
        x = torch.randn(shape, dtype=torch.float32) * scale
    elif pattern == "neg_zero":
        x = torch.full(shape, -0.0, dtype=torch.float32)
    elif pattern == "overflow":
        # 64 rows of 6e4 exceed the float16 range: the fold saturates to inf, as in the source.
        x = torch.full(shape, 6e4, dtype=torch.float32)
    elif pattern == "inf_nan_tail":
        x = torch.randn(shape, dtype=torch.float32) * scale
        x[:, 5] = float("inf")           # chunk 0: inf from row 5 on
        x[:, 20] = float("nan")          # chunk 0: NaN from row 20 on
        x[:, CHUNK + 6] = float("-inf")  # chunk 1: -inf from row 6 on
    else:
        raise ValueError(f"unknown input pattern {pattern}")
    return x.to(dtype)


def _stats(got, want, atol=1e-3, rtol=1e-3):
    """Exact-value and tolerance statistics; NaN positions count as equal.

    ``max_abs`` is measured over the elements that differ (a differing NaN reports inf).
    ``tol_viol`` applies the gate's float16 bound ``atol + rtol*|ref|``.
    """
    g = got.detach().float().reshape(-1)
    w = want.detach().float().reshape(-1)
    both_nan = torch.isnan(g) & torch.isnan(w)
    equal = (g == w) | both_nan
    diff = (g - w).abs().masked_fill(both_nan, 0.0)
    diff = diff.masked_fill(torch.isnan(diff), float("inf"))
    neq = int((~equal).sum())
    max_abs = float(diff.max()) if diff.numel() else 0.0
    bound = atol + rtol * w.abs()
    tol_viol = int((diff > bound).sum())
    return {"neq": neq, "max_abs": max_abs, "tol_viol": tol_viol, "numel": diff.numel()}


def _describe(batch, seq_len, heads, dim_k, chunk_size=CHUNK):
    plan = _plan(batch, seq_len, heads, dim_k, chunk_size)
    return (
        f"hg={plan['hg']} cb={plan['cb']} lanes={plan['lanes']} "
        f"tasks={plan['tasks']} grid={plan['grid']} tpc={plan['tpc']} "
        f"ub={plan['resident']}"
    )


def _run_case(
    name,
    batch,
    seq_len,
    heads,
    dim_k,
    dtype,
    *,
    seed=0,
    pattern="normal",
    vec_golden=False,
    exact=True,
    tag="L0",
):
    """One call: host input -> kernel on device -> golden on CPU -> exact/tolerance check."""
    g = _make_input(batch, seq_len, heads, dim_k, dtype, seed=seed, pattern=pattern)
    fn = gla_precompute_g_kernel(
        batch, seq_len, heads, dim_k, CHUNK, _TORCH_TO_TL[dtype], "float16"
    )(G_NUM_STAGES)
    out = fn(g.to("npu")).cpu()
    torch.npu.synchronize()
    golden = golden_gla_precompute_g_vec if vec_golden else golden_gla_precompute_g
    ref = golden(g, CHUNK)
    stats = _stats(out, ref)
    line = (
        f"  OK {name}: B={batch} S={seq_len} H={heads} K={dim_k} "
        f"{str(dtype)[6:]} pattern={pattern} | {_describe(batch, seq_len, heads, dim_k)} | "
        f"max_abs={stats['max_abs']:.3e} neq={stats['neq']}/{stats['numel']} "
        f"tol_viol={stats['tol_viol']}"
    )
    if exact and stats["neq"]:
        index = int((out.float() - ref.float()).abs().reshape(-1).argmax())
        raise AssertionError(
            f"{tag} {name}: {stats['neq']}/{stats['numel']} elements differ from the "
            f"contract golden (max_abs={stats['max_abs']:.6e}, flat index {index}, "
            f"got={out.float().reshape(-1)[index].item():.6e}, "
            f"ref={ref.float().reshape(-1)[index].item():.6e})"
        )
    if stats["tol_viol"]:
        raise AssertionError(
            f"{tag} {name}: {stats['tol_viol']} elements exceed atol=1e-3/rtol=1e-3 "
            f"(max_abs={stats['max_abs']:.6e})"
        )
    print(line, flush=True)
    return stats["max_abs"]


def _run_case_into(name, batch, seq_len, heads, dim_k, dtype, *, seed=0):
    """Write-coverage case (DESIGN.md sec 8.3 L0-f): caller-owned output, sentinel prefilled.

    The output is allocated by the caller (``out_idx=[]``) and prefilled with a value the
    operator never produces, so an unwritten element -- a skipped task or a mis-computed
    region endpoint -- shows up as the sentinel instead of as a silent stale value.
    """
    g = _make_input(batch, seq_len, heads, dim_k, dtype, seed=seed)
    program = _make_main(
        batch, seq_len, heads, dim_k, CHUNK, _TORCH_TO_TL[dtype], "float16"
    )
    fn = tilelang.compile(program, target="ascend", out_idx=[])
    out = torch.full(
        (batch, seq_len, heads, dim_k), SENTINEL, dtype=torch.float16, device="npu"
    )
    fn(g.to("npu"), out)
    torch.npu.synchronize()
    out = out.cpu()
    ref = golden_gla_precompute_g(g, CHUNK)
    stats = _stats(out, ref)
    leftover = int((out == SENTINEL).sum())
    print(
        f"  OK {name}: B={batch} S={seq_len} H={heads} K={dim_k} {str(dtype)[6:]} | "
        f"{_describe(batch, seq_len, heads, dim_k)} | max_abs={stats['max_abs']:.3e} "
        f"neq={stats['neq']}/{stats['numel']} sentinel_left={leftover}",
        flush=True,
    )
    if stats["neq"] or leftover:
        raise AssertionError(
            f"{name}: {stats['neq']} differing elements, {leftover} unwritten sentinels"
        )


# ---------------------------------------------------------------------------
# Layered checks
# ---------------------------------------------------------------------------


def run_L0():
    """DESIGN.md sec 8.3: the main path, the K=128 branch, both dtypes, the tail guard."""
    print("L0: threshold cases (DESIGN.md sec 8.3)", flush=True)
    # L0-a: tasks=16 < 56 (no split-core adaptation), tpc=1, main (hg=4, cb=2) path.
    _run_case("L0-a", 2, 1024, 4, 64, torch.bfloat16, seed=1)
    # L0-b: K=128 -> hg=4/cb=1 (n=4 chains), 1024 B GM row width.
    _run_case("L0-b", 1, 4096, 16, 128, torch.float16, seed=2)
    # L0-c: both input dtypes on the 16-bit staging path.
    _run_case("L0-c1", 2, 2048, 4, 64, torch.float16, seed=3)
    _run_case("L0-c2", 2, 2048, 4, 64, torch.bfloat16, seed=4)
    # L0-d: tasks=128, tpc=3 -> 40 guarded task slots (the tail-guard branch).
    _run_case("L0-d", 2, 8192, 4, 64, torch.bfloat16, seed=5)
    # L0-e: value domains -- -0.0, float16 saturation, +inf/-inf/NaN propagation.
    _run_case("L0-e1", 2, 256, 4, 64, torch.float16, seed=6, pattern="neg_zero")
    _run_case("L0-e2", 2, 256, 4, 64, torch.float16, seed=7, pattern="overflow")
    _run_case("L0-e3", 2, 256, 4, 64, torch.float16, seed=8, pattern="inf_nan_tail")
    _run_case("L0-e4", 2, 256, 4, 64, torch.bfloat16, seed=9, pattern="inf_nan_tail")
    # L0-f: write-coverage with a sentinel-prefilled caller-owned output.
    _run_case_into("L0-f", 2, 512, 4, 64, torch.bfloat16, seed=10)


# Every workload of the GLAFwdOp manifest (linear_attention.yaml) that reaches this kernel;
# the two 8192 rows differ only in the caller's scale, which this kernel does not see.
L1_WORKLOADS = [
    ("gla-fwd-smoke", 2, 1024, 4, 64, torch.bfloat16),
    ("prefill-2k", 2, 2048, 4, 64, torch.bfloat16),
    ("prefill-4k", 2, 4096, 4, 64, torch.bfloat16),
    ("prefill-8k", 2, 8192, 4, 64, torch.bfloat16),
    ("prefill-16k", 2, 16384, 4, 64, torch.bfloat16),
    ("prefill-8k-scaled", 2, 8192, 4, 64, torch.bfloat16),
    ("prefill-4k-wide-128", 1, 4096, 16, 128, torch.bfloat16),
    ("prefill-2k-fp16", 2, 2048, 4, 64, torch.float16),
    ("prefill-16k-fp16", 2, 16384, 4, 64, torch.float16),
]


def run_L1():
    """Every manifest workload, exact against the contract golden."""
    print("L1: manifest workloads", flush=True)
    for name, batch, seq_len, heads, dim_k, dtype in L1_WORKLOADS:
        _run_case(
            name, batch, seq_len, heads, dim_k, dtype, seed=100 + seq_len, tag="L1"
        )


def _bench(fn, g, iters=20, warmup=5):
    for _ in range(warmup):
        fn(g)
    torch.npu.synchronize()
    best = float("inf")
    for _ in range(3):
        begin = time.perf_counter()
        for _ in range(iters):
            fn(g)
        torch.npu.synchronize()
        best = min(best, (time.perf_counter() - begin) / iters)
    return best


def run_L2():
    """Large shapes with the vectorised golden and a wall-clock reference (advisory)."""
    print("L2: large shapes, wall-clock only (not the Stage 4 measurement)", flush=True)
    cases = [
        ("L2-16k", 2, 16384, 4, 64, torch.bfloat16),
        ("L2-wide-128", 1, 4096, 16, 128, torch.bfloat16),
        ("L2-8k-fp16", 2, 8192, 4, 64, torch.float16),
    ]
    failures = 0
    for name, batch, seq_len, heads, dim_k, dtype in cases:
        try:
            us = None
            g = _make_input(batch, seq_len, heads, dim_k, dtype, seed=7)
            fn = gla_precompute_g_kernel(
                batch, seq_len, heads, dim_k, CHUNK, _TORCH_TO_TL[dtype], "float16"
            )(G_NUM_STAGES)
            out = fn(g.to("npu")).cpu()
            ref = golden_gla_precompute_g_vec(g, CHUNK)
            stats = _stats(out, ref)
            us = _bench(fn, g.to("npu")) * 1e6
            moved = 2 * batch * seq_len * heads * dim_k * 2
            print(
                f"  OK {name}: B={batch} S={seq_len} H={heads} K={dim_k} "
                f"{str(dtype)[6:]} | {_describe(batch, seq_len, heads, dim_k)} | "
                f"vec_golden max_abs={stats['max_abs']:.3e} neq={stats['neq']} "
                f"tol_viol={stats['tol_viol']} | wall={us:.1f} us "
                f"({moved / (us * 1e-6) / 1e12:.2f} TB/s, launch included)",
                flush=True,
            )
        except Exception as exc:  # advisory only: reported, never blocking
            failures += 1
            print(f"  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
    if failures:
        print(f"  WARN L2: {failures}/{len(cases)} advisory cases did not pass", flush=True)


def run_boundary():
    """Contract edges: outside-manifest shapes, tile fallbacks, refusals (advisory)."""
    print("boundary: shape edges, fallbacks, refusals", flush=True)
    failures = 0

    def attempt(name, call):
        nonlocal failures
        try:
            call()
        except Exception as exc:  # advisory only: reported, never blocking
            failures += 1
            print(f"  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)

    # Single chunk: NC=1 forces cb=1 (nothing to group), hg still 4.
    attempt("bnd-single-chunk", lambda: _run_case(
        "bnd-single-chunk", 2, 64, 4, 64, torch.bfloat16, seed=21, tag="boundary"))
    # Tasks not a multiple of the core count with an odd task number.
    attempt("bnd-odd-tasks", lambda: _run_case(
        "bnd-odd-tasks", 2, 1024, 4, 64, torch.bfloat16, seed=22, tag="boundary"))
    # Shape outside the manifest contract: H=2 cannot reach a 512 B row -> (hg, cb) = (1, 1).
    attempt("bnd-fallback-h2", lambda: _run_case(
        "bnd-fallback-h2", 2, 256, 2, 64, torch.bfloat16, seed=23, tag="boundary"))
    # A task count far above the core count (8 tasks x 7 cores of work).
    attempt("bnd-many-tasks", lambda: _run_case(
        "bnd-many-tasks", 2, 4096, 4, 64, torch.float16, seed=24, tag="boundary"))
    # Sentinel coverage on the K=128 branch (cb=1: each task is one chunk group).
    attempt("bnd-sentinel-128", lambda: _run_case_into(
        "bnd-sentinel-128", 1, 512, 16, 128, torch.float16, seed=25))

    # Calls the kernel does not serve must be refused at build time, not mis-computed.
    refusals = [
        ("bnd-refuse-s3000", dict(batch=2, seq_len=3000, heads=4, dim_k=64)),
        ("bnd-refuse-s257", dict(batch=1, seq_len=257, heads=16, dim_k=128)),
        ("bnd-refuse-chunk32", dict(batch=2, seq_len=1024, heads=4, dim_k=64, chunk_size=32)),
        ("bnd-refuse-heads0", dict(batch=2, seq_len=1024, heads=0, dim_k=64)),
    ]
    for name, kwargs in refusals:
        chunk = kwargs.pop("chunk_size", CHUNK)
        try:
            gla_precompute_g_kernel(
                kwargs["batch"],
                kwargs["seq_len"],
                kwargs["heads"],
                kwargs["dim_k"],
                chunk,
                "bfloat16",
                "float16",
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
    parser.add_argument(
        "--level", default="L0", choices=["L0", "L1", "L2", "boundary", "all"]
    )
    args = parser.parse_args()
    checks = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    for run in checks.values() if args.level == "all" else [checks[args.level]]:
        run()
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
