# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""_gla_fwd_h0_scan_kernel -- GLA dense prefill partition start-state scan (Ascend 950PR).

The fourth of the five ``GLAFwdOp`` launches (GPU source
``dense_prefill_partitioned.py:168-223``).  It folds the per-partition summaries that
``_gla_fwd_h_summary_kernel`` produces into the *true* start state of every partition:

    S_0 = initial_state[b,h,k,v]                  (has_initial_state=True)
    S_0 = 0                                       (has_initial_state=False, never read)
    S_p = S_{p-1} * 2^(log_decays[b,p-1,h,k]*log2e) + summaries[b,p-1,h,k,v]
    initial_states[b,p,h,k,v] = S_p               (written before the p-th fold)

Every ``(b,h,k,v)`` is an independent chain of length ``P-1``; ``P = S/1024`` comes from
``chunk_size=64`` and ``partition_chunks=16``.  Inputs and output are float32, so this
launch has no activation dtype.

NPU algorithm (DESIGN.md sec 0.6 R1-R4 / sec 3.3 / sec 5.5, programming mode ``simd``): one
persistent block per vector core (``grid = min(56, tasks)``) with an in-core
``T.serial(tpc)`` task loop and a runtime ``if tk < tasks`` guard.  A task is
``(batch, head, k block)``; ``k_block`` is derived on the host by DESIGN.md sec 5.2 from the
8192-lane budget and the "at least 32 tasks" rule (K=V=64 -> 16, K=V=128 -> 64), so every
task tile is contiguous in GM (``v`` is never split: a 128 B row with a 256 B stride would
halve the copy bandwidth).  Per partition the kernel stores the resident state UB->GM,
loads the partition's summary tile and its k-long log-decay row, converts the decay with
one ``exp2`` per k row, and folds on ``k_block*V`` lanes.  The fold of the *last* partition
is dead in the source (nothing reads the state afterwards), so only ``P-1`` folds are
executed and the last partition's summary is never loaded (DESIGN.md sec 1.6.1 O1).
``P = 1`` degrades to a copy; ``has_initial_state=False`` zero-fills the state inside the
VF frame and the traced program then has an ``initial_state`` parameter of shape ``(1,)``,
so reading the caller's placeholder is impossible by construction.

Build/run needs the CANN 9.2.x compile SDK in BISHENG_HOME / ASCEND_HOME_PATH (platform
constant CONST-950-compile-sdk-env).  Run from this directory:

    BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
    ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
    TILEOPS_TASK_DIR=<container-path>/gla_fwd \
    <container-path>/python3 _gla_fwd_h0_scan_kernel.py --level all
"""

import argparse
import functools
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# Chunk length and chunks per partition: the contract that fixes P = seq_len / 1024.
CHUNK_SIZE = 64
PARTITION_CHUNKS = 16
# Thread domain of every T.SimtVF block (DESIGN.md sec 2.3).
THREADS = 128
# Vector cores of Ascend950PR_9579, from torch.npu.get_device_properties(0).
VECTOR_CORES = 56
# exp of 1 in base 2, as the source uses it.
LOG2E = 1.4426950408889634
# Lane budget of one fold statement and the minimum task count (DESIGN.md sec 5.2).
LANE_CAP = 8192
TASKS_MIN = 32
KB_CANDIDATES = (128, 64, 32, 16)
# Smallest UB row/tile width in elements: a 2-D UB buffer whose row width is not a multiple
# of 32 elements fails at runtime with ERR00100 (TRAP-950-ub-row-stride-align).
MIN_TILE = 32
# Platform design_budget.capacity_bytes.UB.
UB_CAPACITY = 253952
# Largest float32, for the "both sides saturate" branch of the precision check (sec 8.2).
FP32_MAX = 3.4028234663852886e38


# ---------------------------------------------------------------------------
# Golden: the mathematical contract of DESIGN.md sec 0.1 / 8.1
# ---------------------------------------------------------------------------


def golden_gla_fwd_h0_scan(summaries, log_decays, initial_state=None,
                           as_dtype=torch.float32):
    """float64 left fold of the contract by plain indices ``(b,p,h,k,v)``.

    ``initial_states[b,p,h,k,v]`` is the state *entering* partition ``p``, i.e. the fold of
    the first ``p`` summaries -- the value is written before the p-th fold.  ``P = 1`` is
    therefore a copy of ``initial_state`` (zeros when absent); the last summary is never
    read.  Nothing of the kernel's structure appears here: no reshape, no permute, no
    broadcast, no k blocking, no hoisted decay, no task decomposition -- only the
    contract.  ``initial_state=None`` means "no state" (``S_0 = 0``, the caller's
    placeholder is not passed).
    """
    b, pn, h, k, v = summaries.shape
    sm = summaries.detach().double().tolist()
    ld = log_decays.detach().double().tolist()
    st = initial_state.detach().double().tolist() if initial_state is not None else None
    out = [[[[[0.0] * v for _ in range(k)] for _ in range(h)]
            for _ in range(pn)] for _ in range(b)]
    for ib in range(b):
        for ih in range(h):
            for ik in range(k):
                # exp(log_decays[p]) = 2^(ld*log2e), per partition; hoisted over v only,
                # which is the same scalar evaluated once instead of v times.
                dec = [2.0 ** (ld[ib][pj][ih][ik] * LOG2E) for pj in range(pn)]
                for iv in range(v):
                    s = st[ib][ih][ik][iv] if st is not None else 0.0
                    for pj in range(pn):
                        out[ib][pj][ih][ik][iv] = s
                        if pj + 1 < pn:
                            s = s * dec[pj] + sm[ib][pj][ih][ik][iv]
    return torch.tensor(out, dtype=torch.float64).to(as_dtype)


# The name the gate checks look for.
golden_gla_fwd_h0_scan_kernel = golden_gla_fwd_h0_scan


# ---------------------------------------------------------------------------
# Tiling plan (DESIGN.md sec 5.2 / 5.3 / 5.5) and kernel construction (sec 3.3 / 6.2)
# ---------------------------------------------------------------------------


def _ub_bytes(k_block, dim_v):
    """Task-level UB residency in bytes: h_ub, s_ub, ld_ub, dec (DESIGN.md sec 4.5)."""
    return 2 * k_block * dim_v * 4 + 2 * k_block * 4


def _plan(batch, heads, num_partitions, dim_k, dim_v, block_v):
    """Task decomposition and split-core numbers for one shape.

    Raises ``ValueError`` for every call outside the contract (DESIGN.md sec 5.3) before
    anything is traced: the scan has no tail block, so a shape it cannot serve must be
    refused rather than padded.
    """
    if batch < 1 or heads < 1:
        raise ValueError(f"batch and heads must be >= 1, got B={batch} H={heads}")
    if num_partitions < 1:
        raise ValueError(f"num_partitions must be >= 1, got {num_partitions}")
    if dim_k not in (64, 128) or dim_v not in (64, 128):
        raise ValueError(f"dim_k/dim_v must be in {{64, 128}}, got K={dim_k} V={dim_v}")
    if dim_k % MIN_TILE or dim_v < MIN_TILE or dim_v % MIN_TILE:
        raise ValueError(
            f"dim_k={dim_k} must be a multiple of {MIN_TILE} and dim_v={dim_v} a multiple "
            f"of {MIN_TILE} (a 2-D UB row has to be 32-element aligned)"
        )
    if block_v < 1 or dim_v % block_v:
        raise ValueError(
            f"block_v={block_v} must be a positive divisor of dim_v={dim_v} (hint argument)"
        )
    # (3) lane budget of one fold statement.
    kb_max = max((b for b in KB_CANDIDATES if dim_k % b == 0 and b * dim_v <= LANE_CAP),
                 default=0)
    if kb_max == 0:
        raise ValueError(
            f"no k block keeps a {dim_v}-wide task tile inside the {LANE_CAP}-lane budget "
            f"(dim_k={dim_k})"
        )
    # (4) the widest block that still gives at least TASKS_MIN tasks; 16 when none does.
    feasible = [b for b in KB_CANDIDATES
                if dim_k % b == 0 and b <= kb_max
                and batch * heads * (dim_k // b) >= TASKS_MIN]
    k_block = max(feasible) if feasible else KB_CANDIDATES[-1]
    nk = dim_k // k_block
    tasks = batch * heads * nk
    grid = min(VECTOR_CORES, tasks)
    tpc = (tasks + grid - 1) // grid
    resident = _ub_bytes(k_block, dim_v)
    if resident > UB_CAPACITY:
        raise ValueError(f"UB residency {resident} B exceeds the {UB_CAPACITY} B capacity")
    return {
        "k_block": k_block,
        "nk": nk,
        "tasks": tasks,
        "grid": grid,
        "tpc": tpc,
        "resident": resident,
        "lanes": k_block * dim_v,
    }


def _make_main(batch, heads, num_partitions, dim_k, dim_v, k_block, tasks, grid, tpc,
               threads, has_initial_state):
    """The traced program: DESIGN.md sec 3.3 with the plan's tile shape.

    Order of statements follows the source (store the state, then fold the partition's
    summary in) with the dead last fold removed.  ``has_initial_state`` and ``P > 1`` are
    Python booleans, so the parser visits only one branch (TIRParser.visit_if): the
    ``has_initial_state=False`` product has no access to ``initial_state`` at all.
    """
    pn = num_partitions
    nk = dim_k // k_block
    v = dim_v
    init_shape = (batch, heads, dim_k, dim_v) if has_initial_state else (1,)

    @T.prim_func
    def main(
        summaries: T.Tensor((batch, pn, heads, dim_k, dim_v), "float32"),
        log_decays: T.Tensor((batch, pn, heads, dim_k), "float32"),
        initial_state: T.Tensor(init_shape, "float32"),
        initial_states: T.Tensor((batch, pn, heads, dim_k, dim_v), "float32"),
    ):
        with T.Kernel(grid) as bx:
            # Resident tiles of one task (DESIGN.md sec 4.5); h_ub keeps the state across
            # the whole partition chain, so it is never reloaded from GM.
            h_ub = T.alloc_shared((k_block, v), "float32")
            s_ub = T.alloc_shared((k_block, v), "float32")
            ld_ub = T.alloc_shared((k_block,), "float32")   # 1-D: no row stride to align
            dec = T.alloc_shared((k_block,), "float32")
            for it in T.serial(tpc):
                tk = bx * tpc + it
                if tk < tasks:
                    # Task decode (three divides per task, DESIGN.md sec 1.6.2 #9).
                    ib = tk // (heads * nk)
                    ih = (tk // nk) % heads
                    ik = tk % nk
                    k0 = ik * k_block
                    # S_0 (DESIGN.md sec 0.6 R4): read the state, or zero-fill without
                    # touching the caller's placeholder.
                    if has_initial_state:
                        T.copy(initial_state[ib, ih, k0 : k0 + k_block, 0:v], h_ub)
                    else:
                        with T.SimtVF(threads=threads):
                            for d, vv in T.Parallel(k_block, v):
                                h_ub[d, vv] = T.float32(0)
                    if pn > 1:
                        # O1: fold only the P-1 partitions whose result is still read.
                        for pj in T.serial(pn - 1):
                            T.copy(h_ub, initial_states[ib, pj, ih, k0 : k0 + k_block, 0:v])
                            T.copy(summaries[ib, pj, ih, k0 : k0 + k_block, 0:v], s_ub)
                            T.copy(log_decays[ib, pj, ih, k0 : k0 + k_block], ld_ub)
                            with T.SimtVF(threads=threads):
                                # O2: one exp2 per k row, broadcast along v.
                                for d in T.Parallel(k_block):
                                    dec[d] = T.exp2(ld_ub[d] * LOG2E)
                                for d, vv in T.Parallel(k_block, v):
                                    h_ub[d, vv] = h_ub[d, vv] * dec[d] + s_ub[d, vv]
                    # The last state is stored directly (no fold after it).
                    T.copy(h_ub, initial_states[ib, pn - 1, ih, k0 : k0 + k_block, 0:v])

    return main


@functools.lru_cache(maxsize=32)
def _compile(batch, heads, num_partitions, dim_k, dim_v, k_block, tasks, grid, tpc,
             threads, has_initial_state):
    """Compile one program; the key is the full program-defining tuple."""
    program = _make_main(batch, heads, num_partitions, dim_k, dim_v, k_block, tasks, grid,
                         tpc, threads, has_initial_state)
    return tilelang.compile(program, target="ascend", out_idx=[-1])


@functools.lru_cache(maxsize=32)
def _gla_fwd_h0_scan_kernel(batch, heads, num_partitions, dim_k, dim_v, block_v=32,
                            has_initial_state=True):
    """Factory with the source's parameter list (DESIGN.md sec 0.2 / 4.7).

    Returns the source's build closure ``_scan_func(threads=128)``: the harness
    instantiates it with no argument (``factory(...)()``, gla_fwd.py:382-389) while the GPU
    source passes ``config["scan_threads"]``, and both forms are accepted.  ``block_v`` is
    kept for signature compatibility and is only a hint -- the real k block comes from
    ``_plan`` (splitting v would break the tile's GM contiguity, DESIGN.md sec 5.2).
    ``threads`` only sets the VF thread domain.  The launch allocates ``initial_states``
    (``out_idx=[-1]``) and is called as ``fn(summaries, log_decays, initial_state)``.
    """
    plan = _plan(batch, heads, num_partitions, dim_k, dim_v, block_v)

    def _scan_func(threads=THREADS):
        return _compile(batch, heads, num_partitions, dim_k, dim_v, plan["k_block"],
                        plan["tasks"], plan["grid"], plan["tpc"], int(threads),
                        bool(has_initial_state))

    return _scan_func


# ---------------------------------------------------------------------------
# Inputs, precision comparison and one case runner
# ---------------------------------------------------------------------------

# Precision standard of DESIGN.md sec 8.2: |got - ref| <= rtol*|ref| + atol*max|ref| with
# the tensor scale taken over the finite elements of the reference only, rtol = atol = 1e-6
# against the float64 contract (the same constants as the design's verify_equiv.py).  The
# measured worst point of the design (P=16, zero decay) is 0.096 of this bound.
RTOL = 1e-6
ATOL_SCALE = 1e-6
# Patterns of sec 8.3, as a key for the max-diff summary.
_MAX_DIFF = {}


def _make_input(batch, heads, npart, dim_k, dim_v, seed=0, pattern="normal", scale=0.5,
                init_scale=0.5):
    """Host tensors ``(summaries, log_decays, initial_state)`` for one case.

    ``summaries`` / ``initial_state`` are the fp32 magnitudes the op produces (a partition
    summary is a contraction of 1024 gated outer products), ``log_decays`` is a natural-log
    sum, i.e. non-positive in practice.  The extreme patterns follow DESIGN.md sec 8.3.
    """
    gen = torch.Generator().manual_seed(seed)
    shape = (batch, npart, heads, dim_k, dim_v)
    if pattern == "saturate":
        # Deliberately beyond the float32 range after two folds: both sides saturate, the
        # check must not report an inf mismatch (sec 8.2's saturation branch).
        summaries = torch.full(shape, 2.0e38)
    elif pattern == "subnormal":
        summaries = torch.randn(shape, generator=gen) * 1.0e-40
    else:
        summaries = torch.randn(shape, generator=gen) * scale
    if pattern == "zero":
        log_decays = torch.zeros((batch, npart, heads, dim_k))       # dec == 1
    elif pattern == "deep":
        log_decays = torch.full((batch, npart, heads, dim_k), -3.0)
    elif pattern == "underflow":
        log_decays = torch.full((batch, npart, heads, dim_k), -149.0)  # dec underflows to 0
    elif pattern == "span":
        # One decay per (b,h,k) shared by all partitions: per-channel spans differ by 60x.
        per_channel = -torch.rand((batch, 1, heads, dim_k), generator=gen) * 60.0
        log_decays = per_channel.expand(batch, npart, heads, dim_k).clone()
    elif pattern in ("nan", "dead"):
        log_decays = -torch.rand((batch, npart, heads, dim_k), generator=gen) * 1.5
    elif pattern == "saturate":
        log_decays = torch.zeros((batch, npart, heads, dim_k))
    else:
        log_decays = -torch.rand((batch, npart, heads, dim_k), generator=gen) * 1.5
    if pattern == "nan" and npart > 1:
        # A NaN in one k row of partition 1 must travel to exactly the later partitions of
        # that row (the reference propagates it the same way and NaN == NaN counts as
        # agreement, so a lost NaN is still caught).
        summaries = summaries.clone()
        summaries[0, 1, 0, 3, :] = float("nan")
    if pattern == "inf" and npart > 1:
        summaries = summaries.clone()
        summaries[0, 1, 0, 3, 0] = float("inf")
    if pattern == "dead" and npart > 1:
        # The last partition's summary (and its decay row) is never read by the contract:
        # filling it with NaN is the sentinel for DESIGN.md sec 1.6.1 O1.
        summaries = summaries.clone()
        summaries[:, npart - 1] = float("nan")
        log_decays = log_decays.clone()
        log_decays[:, npart - 1] = float("nan")
    initial_state = torch.randn((batch, heads, dim_k, dim_v), generator=gen) * init_scale
    return summaries, log_decays, initial_state


def _stats(got, want, rtol=RTOL, atol_scale=ATOL_SCALE):
    """Tolerance statistics of the design's criterion (float64 reference).

    NaN in the same place counts as agreement; a candidate NaN where the reference is
    finite, a lost reference NaN and an inf mismatch are all counted as faults (a plain
    ``diff > bound`` test is False for NaN and would hide a broken path).  A candidate
    +-inf where the reference is a finite float32 overflow is not a fault (the source
    arithmetic overflows the same way).
    """
    g = got.detach().double().reshape(-1)
    w = want.detach().double().reshape(-1)
    both_nan = torch.isnan(g) & torch.isnan(w)
    nan_cand = int((torch.isnan(g) & ~torch.isnan(w)).sum())
    nan_lost = int((torch.isnan(w) & ~torch.isnan(g)).sum())
    sat = torch.isinf(g) & torch.isfinite(w) & (w.abs() > 0.5 * FP32_MAX)
    inf_bad = int(((torch.isinf(g) != torch.isinf(w)) & ~both_nan & ~sat).sum())
    d = (g - w).abs()
    d = torch.where(both_nan | (g == w) | sat, torch.zeros_like(d), d)
    d = torch.where(torch.isnan(d), torch.full_like(d, float("inf")), d)
    finite_w = torch.isfinite(w)
    scale = float(w[finite_w].abs().amax()) if bool(finite_w.any()) else 0.0
    bound = rtol * w.abs() + atol_scale * scale
    bad = d > bound
    viol = int(bad.sum())
    safe_bound = torch.where(torch.isfinite(bound) & (bound > 0), bound,
                             torch.full_like(bound, float("inf")))
    ratio = float((d / safe_bound).max()) if d.numel() else 0.0
    worst = int(bad.nonzero()[0]) if viol else int(d.argmax()) if d.numel() else 0
    return {
        "neq": int(((g != w) & ~both_nan).sum()),
        "nan_both": int(both_nan.sum()),
        "nan_cand": nan_cand,
        "nan_lost": nan_lost,
        "inf_bad": inf_bad,
        "max_abs": float(d.max()) if d.numel() else 0.0,
        "tol_ratio": ratio,
        "scale": scale,
        "viol": viol,
        "worst_index": worst,
        "numel": int(d.numel()),
    }


def _describe(plan):
    return (f"kb={plan['k_block']} lanes={plan['lanes']} tasks={plan['tasks']} "
            f"grid={plan['grid']} tpc={plan['tpc']} ub={plan['resident']}")


def _record(tag, stats):
    cur = _MAX_DIFF.setdefault(tag, {"max_abs": 0.0, "tol_ratio": 0.0, "cases": 0})
    cur["max_abs"] = max(cur["max_abs"], stats["max_abs"])
    cur["tol_ratio"] = max(cur["tol_ratio"], stats["tol_ratio"])
    cur["cases"] += 1


def _run_case(name, batch, heads, npart, dim_k, dim_v, *, seed=0, pattern="normal",
              has_initial_state=True, block_v=32, threads=THREADS, tag="L0", keep=False):
    """One call: host input -> kernel on device -> float64 contract on CPU -> tolerance.

    With ``keep`` the record also carries the host output, the reference, the compiled
    launch and the device arguments (needed by the write-coverage, bitwise and wall-clock
    checks); plain tolerance rows drop them.
    """
    summaries, log_decays, initial = _make_input(batch, heads, npart, dim_k, dim_v,
                                                 seed=seed, pattern=pattern)
    plan = _plan(batch, heads, npart, dim_k, dim_v, block_v)
    fn = _gla_fwd_h0_scan_kernel(batch, heads, npart, dim_k, dim_v, block_v=block_v,
                                 has_initial_state=has_initial_state)(threads)
    if has_initial_state:
        dev_state = initial.npu()
        ref_state = initial
    else:
        # NaN placeholder, the caller's `torch.empty(1)`: any read of it shows up as NaN.
        dev_state = torch.full((1,), float("nan")).npu()
        ref_state = None
    args = (summaries.npu(), log_decays.npu(), dev_state)
    got = fn(*args)
    torch.npu.synchronize()
    got = got.cpu()
    ref = golden_gla_fwd_h0_scan(summaries, log_decays, ref_state, as_dtype=torch.float64)
    if tuple(got.shape) != tuple(ref.shape):
        raise AssertionError(f"{tag} {name}: output shape {tuple(got.shape)} != "
                             f"{tuple(ref.shape)}")
    stats = _stats(got, ref)
    _record(tag, stats)
    print(
        f"  OK {name}: B={batch} H={heads} P={npart} K={dim_k} V={dim_v} "
        f"init={has_initial_state} pattern={pattern} | {_describe(plan)} | "
        f"max_abs={stats['max_abs']:.3e} bound_ratio={stats['tol_ratio']:.3f} "
        f"viol={stats['viol']} neq={stats['neq']}/{stats['numel']} "
        f"nan_both={stats['nan_both']} nan_cand={stats['nan_cand']}/"
        f"{stats['nan_lost']} inf_bad={stats['inf_bad']}",
        flush=True,
    )
    if stats["viol"] or stats["nan_cand"] or stats["nan_lost"] or stats["inf_bad"]:
        flat = stats["worst_index"]
        raise AssertionError(
            f"{tag} {name}: {stats['viol']} tolerance violations, {stats['nan_cand']} "
            f"candidate NaN, {stats['nan_lost']} lost NaN, {stats['inf_bad']} inf "
            f"mismatches (max_abs={stats['max_abs']:.6e}, flat index {flat}, "
            f"got={got.reshape(-1)[flat].item():.6e}, "
            f"ref={ref.reshape(-1)[flat].item():.6e})"
        )
    record = {"name": name, "plan": plan, "stats": stats, "out": got, "ref": ref}
    if keep:
        record.update(fn=fn, args=args)
    return record


def _bitwise_diff(a, b):
    """Number of elements whose float32 bit pattern differs."""
    return int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum())


# ---------------------------------------------------------------------------
# Layered checks
# ---------------------------------------------------------------------------


def _fold_fp64(summaries, log_decays, initial_state):
    """Vectorised float64 fold: a value check for the plain-index golden, not the oracle.

    Only ``[b, p]`` slices are used -- no reshape / permute / broadcast over the output
    axes -- so it cannot share an axis-mapping mistake with the kernel, and it is
    mathematically the same recurrence as ``golden_gla_fwd_h0_scan``.
    """
    sm = summaries.detach().double()
    ld = log_decays.detach().double()
    if initial_state is None:
        s = torch.zeros(tuple(sm.shape[0:1]) + tuple(sm.shape[2:]), dtype=torch.float64)
    else:
        s = initial_state.detach().double().clone()
    out = torch.empty_like(sm)
    for pj in range(sm.shape[1]):
        out[:, pj] = s
        if pj + 1 < sm.shape[1]:
            s = s * torch.exp2(ld[:, pj] * LOG2E)[..., None] + sm[:, pj]
    return out


def _golden_selfcheck():
    """Validate the golden against two structurally different evaluations of the contract.

    The operator has no in-repo reference for this sub-kernel, so the oracle is written
    from the contract; this check is what keeps it honest.  It uses a case with distinct
    per-(b,h,k,v) values and a light decay, so every partition contributes visibly (a deep
    decay would make the early partitions invisible in every form).
    """
    gen = torch.Generator().manual_seed(90)
    shape = (2, 3, 2, 64, 64)
    summaries = torch.randn(shape, generator=gen) * 0.5
    log_decays = -torch.rand((2, 3, 2, 64), generator=gen) * 0.5
    initial = torch.randn((2, 2, 64, 64), generator=gen) * 0.5
    ref = golden_gla_fwd_h0_scan(summaries, log_decays, initial, as_dtype=torch.float64)
    alt = _fold_fp64(summaries, log_decays, initial)
    denom = float(ref.abs().amax())
    rel_fold = float((ref - alt).abs().amax() / denom)
    # Closed form at four (b,p-boundary,k,v) probes including both chain ends.
    worst = 0.0
    sm, ld = summaries.double(), log_decays.double()
    for ib, ih, ik, iv in [(0, 0, 0, 0), (0, 1, 17, 63), (1, 1, 63, 5), (1, 0, 31, 32)]:
        s0 = float(initial[ib, ih, ik, iv])
        dec = [2.0 ** (float(ld[ib, pj, ih, ik]) * LOG2E) for pj in range(3)]
        prod = 1.0
        for pj in range(3):
            acc = s0 * prod                       # S_0 term
            suffix = 1.0
            for j in range(pj - 1, -1, -1):       # sum_j (prod_{j<i<p} d_i) * s_j
                acc += suffix * float(sm[ib, j, ih, ik, iv])
                suffix *= dec[j]
            got = float(ref[ib, pj, ih, ik, iv])
            worst = max(worst, abs(acc - got) / denom)
            prod *= dec[pj]
    # P = 1 is exactly a copy of the initial state (no fold at all).
    one = golden_gla_fwd_h0_scan(summaries[:, 0:1], log_decays[:, 0:1], initial,
                                 as_dtype=torch.float64)
    copy_diff = float((one[:, 0] - initial.double()).abs().amax())
    # No initial state means S_0 = 0, i.e. the first output is exactly zero.
    zero = golden_gla_fwd_h0_scan(summaries, log_decays, None, as_dtype=torch.float64)
    assert float(zero[:, 0].abs().amax()) == 0.0, "P=0 state of the no-init path is not zero"
    print(f"  OK L0-golden-probe: closed form rel={worst:.2e}, vectorised fold "
          f"rel={rel_fold:.2e}, P=1 copy diff={copy_diff:.2e}", flush=True)
    assert worst < 1e-12, f"the plain-index golden disagrees with the closed form: {worst:.3e}"
    assert rel_fold < 1e-12, f"golden vs vectorised fold: {rel_fold:.3e}"
    assert copy_diff == 0.0, f"P=1 is not a bit-exact copy: {copy_diff:.3e}"


def run_L0():
    """DESIGN.md sec 8.3 L0-a .. L0-i (blocking)."""
    print("L0: contract cases (DESIGN.md sec 8.3)", flush=True)
    _golden_selfcheck()

    # L0-a: the smallest manifest shape, P=1: a pure copy of the initial state.
    case_a = _run_case("L0-a-p1-copy", 2, 4, 1, 64, 64, seed=1, keep=True)
    assert (case_a["plan"]["k_block"], case_a["plan"]["lanes"]) == (16, 1024), case_a["plan"]
    assert (case_a["plan"]["tasks"], case_a["plan"]["grid"],
            case_a["plan"]["tpc"]) == (32, 32, 1), case_a["plan"]
    # P=1 has no fold at all, so the output has to be the initial state bit for bit.
    assert case_a["stats"]["neq"] == 0, (
        f"L0-a: P=1 is not a bit-exact copy ({case_a['stats']['neq']} elements differ)")

    # L0-b: P=2 with NaN in the last partition's summary and decay row: the dead fold of
    # partition P-1 must not run and its summary must not be read (DESIGN.md O1).
    case_b = _run_case("L0-b-p2-dead-summary", 2, 4, 2, 64, 64, seed=2, pattern="dead")
    assert case_b["stats"]["nan_both"] == 0, (
        f"L0-b: the dead summary was read ({case_b['stats']['nan_both']} NaN outputs)")

    # L0-c: P=4 and P=8, i.e. 3 and 7 live folds.
    _run_case("L0-c1-p4", 2, 4, 4, 64, 64, seed=3)
    _run_case("L0-c2-p8", 2, 4, 8, 64, 64, seed=4)

    # L0-d: K=V=128, the 8192-lane tile (k_block=64).
    case_d = _run_case("L0-d-wide128", 1, 16, 4, 128, 128, seed=5)
    assert (case_d["plan"]["k_block"], case_d["plan"]["lanes"]) == (64, 8192), case_d["plan"]

    # L0-e: has_initial_state=False with a NaN placeholder: the state must start at zero
    # and the placeholder must not be read (DESIGN.md R4 / O3).
    _run_case("L0-e-no-init", 2, 4, 2, 64, 64, seed=6, has_initial_state=False)

    # L0-f: the decay/state edges of sec 8.3.
    _run_case("L0-f1-zero-decay", 2, 4, 4, 64, 64, seed=7, pattern="zero")
    _run_case("L0-f2-deep-decay", 2, 4, 4, 64, 64, seed=8, pattern="deep")
    _run_case("L0-f3-underflow", 2, 4, 4, 64, 64, seed=9, pattern="underflow")
    _run_case("L0-f4-span", 2, 4, 4, 64, 64, seed=10, pattern="span")
    _run_case("L0-f5-subnormal", 2, 4, 4, 64, 64, seed=11, pattern="subnormal")
    _run_case("L0-f6-nan", 2, 4, 4, 64, 64, seed=12, pattern="nan")
    _run_case("L0-f7-inf", 2, 4, 4, 64, 64, seed=13, pattern="inf")
    _run_case("L0-f8-saturate", 2, 4, 4, 64, 64, seed=14, pattern="saturate")

    # L0-g: write coverage.  ``out_idx`` hands the kernel an uninitialised buffer, so an
    # unwritten element keeps whatever the previous call left there: with two different
    # inputs every element must change.
    case_g = _run_case("L0-g-write-coverage", 2, 4, 4, 64, 64, seed=1, keep=True)
    other = _make_input(2, 4, 4, 64, 64, seed=111)
    out2 = case_g["fn"](other[0].npu(), other[1].npu(), other[2].npu())
    torch.npu.synchronize()
    same = int((case_g["out"] == out2.cpu().float()).sum())
    print(f"  {'OK' if same == 0 else 'WARN'} L0-g-write-coverage: identical elements="
          f"{same}/{case_g['out'].numel()}", flush=True)
    assert same == 0, f"L0-g: {same} elements were not rewritten"

    # L0-h: determinism -- the same call twice is bit-identical.
    again = case_g["fn"](*case_g["args"])
    torch.npu.synchronize()
    diff = _bitwise_diff(case_g["out"], again.cpu())
    print(f"  {'OK' if diff == 0 else 'WARN'} L0-h-rerun-identical: differing "
          f"elements={diff}", flush=True)
    assert diff == 0, f"L0-h: {diff} elements differ between two identical calls"

    # L0-i: P=1 with no initial state -> exactly zero.
    case_i = _run_case("L0-i-p1-no-init", 2, 4, 1, 64, 64, seed=15,
                       has_initial_state=False)
    assert float(case_i["out"].abs().max()) == 0.0, (
        f"L0-i: P=1 without an initial state is not zero "
        f"({float(case_i['out'].abs().max()):.3e})")


# The nine workloads of the GLAFwdOp manifest (linear_attention.yaml) that reach this
# kernel: P = seq_len / 1024, so P in {1, 2, 4, 8, 16}; the "some: [initial_state]" rows
# are the ones whose call passes a real state, the others pass the caller's placeholder.
L1_WORKLOADS = [
    ("gla-fwd-smoke", 2, 4, 1, 64, 64, False),
    ("prefill-2k", 2, 4, 2, 64, 64, False),
    ("prefill-4k", 2, 4, 4, 64, 64, True),
    ("prefill-8k", 2, 4, 8, 64, 64, False),
    ("prefill-16k", 2, 4, 16, 64, 64, True),
    ("prefill-8k-scaled", 2, 4, 8, 64, 64, False),
    ("prefill-4k-wide-128", 1, 16, 4, 128, 128, True),
    ("prefill-2k-fp16", 2, 4, 2, 64, 64, False),
    ("prefill-16k-fp16", 2, 4, 16, 64, 64, True),
]


def _l1g_composite():
    """Scan composed with the summary contract equals the op's per-token recurrence.

    Independent of both kernels: the state entering each 1024-token partition is
    accumulated token by token (``S <- e^{g_t} S + k_t v_t^T``), while
    ``summaries``/``log_decays`` are built from the h_summary contract in float64 and fed
    to this sub-kernel's golden.  Both sides are float64, so the agreement is at the
    rounding level (1e-12 relative), which is the strongest evidence that the scan's
    contract is the one the op needs (DESIGN.md sec 8.3 L1-g).
    """
    batch, heads, dim_k, dim_v, npart = 1, 1, 64, 64, 2
    pc, c = PARTITION_CHUNKS, CHUNK_SIZE
    seq = npart * pc * c
    gen = torch.Generator().manual_seed(2024)
    k = torch.randn((batch, seq, heads, dim_k), generator=gen) * 0.5
    v = torch.randn((batch, seq, heads, dim_v), generator=gen) * 0.5
    # Almost no decay: with a deep gate the early partitions would be invisible in both
    # forms and the comparison would lose its resolution.
    g = -torch.rand((batch, seq, heads, dim_k), generator=gen) * 0.002
    initial = torch.randn((batch, heads, dim_k, dim_v), generator=gen) * 0.5
    k64, v64, g64 = k.double(), v.double(), g.double()

    # (1) token-level recurrence, snapshotting the state that enters each partition.
    state = initial.double().clone()
    entered = []
    for t in range(seq):
        if t % (pc * c) == 0:
            entered.append(state.clone())
        # heads = 1 here, so the outer product is written out explicitly.
        state = state * torch.exp(g64[0, t].unsqueeze(-1)) + torch.outer(
            k64[0, t, 0], v64[0, t, 0])[None]

    # (2) the h_summary contract in float64: per chunk, khat = k * 2^(gc_last - gc), the
    # partition state is the chunk fold state, log_decays the sum of the chunk-end gates.
    summaries = torch.zeros((batch, npart, heads, dim_k, dim_v), dtype=torch.float64)
    log_decays = torch.zeros((batch, npart, heads, dim_k), dtype=torch.float64)
    for ip in range(npart):
        acc = torch.zeros((batch, heads, dim_k, dim_v), dtype=torch.float64)
        ld = torch.zeros((batch, heads, dim_k), dtype=torch.float64)
        for ci in range(pc):
            base = (ip * pc + ci) * c
            gc = torch.cumsum(g64[:, base : base + c], dim=1)          # (b,c,h,K)
            glast = gc[:, -1]                                          # (b,h,K)
            khat = k64[:, base : base + c] * torch.exp2(
                (glast[:, None] - gc) * LOG2E)
            acc = acc * torch.exp2(glast * LOG2E)[..., None] + torch.einsum(
                "bchk,bchv->bhkv", khat, v64[:, base : base + c])
            ld = ld + glast
        summaries[:, ip] = acc
        log_decays[:, ip] = ld

    # (3) the scan's golden over that (summaries, log_decays) pair.
    scan = golden_gla_fwd_h0_scan(summaries, log_decays, initial.double(),
                                  as_dtype=torch.float64)
    want = torch.stack(entered, dim=1)
    denom = float(want.abs().amax())
    rel = float((scan - want).abs().amax() / denom)
    print(f"  {'OK' if rel < 1e-12 else 'WARN'} L1-g-composite: scan vs per-token "
          f"recurrence rel={rel:.2e} (B={batch} P={npart} S={seq} K={dim_k} V={dim_v})",
          flush=True)
    assert rel < 1e-12, f"L1-g: the scan disagrees with the token recurrence: rel={rel:.3e}"


def run_L1():
    """Every manifest workload plus the op-level composite check (blocking)."""
    print("L1: manifest workloads (linear_attention.yaml) + op-level composite", flush=True)
    plans = {}
    for idx, (name, batch, heads, npart, dim_k, dim_v, seeded) in enumerate(L1_WORKLOADS):
        case = _run_case(name, batch, heads, npart, dim_k, dim_v, seed=100 + idx,
                         has_initial_state=seeded, tag="L1")
        plans[name] = case["plan"]
    # The rule of DESIGN.md sec 5.2 puts every manifest shape at one task per core.
    for name, plan in plans.items():
        assert (plan["tasks"], plan["grid"], plan["tpc"]) == (32, 32, 1), (name, plan)
    assert plans["prefill-4k-wide-128"]["lanes"] == 8192, plans["prefill-4k-wide-128"]
    assert plans["prefill-16k"]["lanes"] == 1024, plans["prefill-16k"]
    _l1g_composite()


def _bench_legs(legs, rounds=5, iters=20, warmup=5):
    """Interleaved, warm, batched host wall clock; returns the min per leg.

    This chip cannot be profiled on the device side (CG-950-msopprof-device-unsupported) and
    the board is shared, so the discipline matters: (a) warm up every leg, (b) time whole
    batches of launches instead of one launch per synchronise (the host submit then overlaps
    the previous launch, which removes most of the per-call API floor), (c) run the legs
    round-robin so a contention burst hits every leg, and (d) take the minimum.  The result
    still includes the launch, so it is a relative reference: Stage 4 owns the absolute
    measurements.
    """
    for _leg in legs:
        for _ in range(warmup):
            _leg["fn"](*_leg["args"])
    torch.npu.synchronize()
    for leg in legs:
        leg["us"] = float("inf")
    for _ in range(rounds):
        for leg in legs:
            begin = time.perf_counter()
            for _ in range(iters):
                leg["fn"](*leg["args"])
            torch.npu.synchronize()
            leg["us"] = min(leg["us"], (time.perf_counter() - begin) / iters * 1e6)
    return legs


def run_L2():
    """Wall clock of the manifest shapes (advisory: never blocks the verdict)."""
    print("L2: wall clock (warm, batched launches, interleaved rounds; not the Stage 4 "
          "measurement)", flush=True)
    cases = [
        ("L2-16k", 2, 4, 16, 64, 64, True),
        ("L2-wide-128", 1, 16, 4, 128, 128, True),
        ("L2-8k", 2, 4, 8, 64, 64, False),
        ("L2-2k", 2, 4, 2, 64, 64, False),
        # Same tiling and grid with 1/16 of the state traffic: the difference to the rows
        # above is the (traffic + chain) increment, the launch floor cancels out.
        ("L2-floor-p1", 2, 4, 1, 64, 64, True),
    ]
    legs = []
    failures = 0
    for name, batch, heads, npart, dim_k, dim_v, seeded in cases:
        try:
            case = _run_case(name, batch, heads, npart, dim_k, dim_v, seed=7,
                             has_initial_state=seeded, tag="L2", keep=True)
            legs.append({"name": name, "fn": case["fn"], "args": case["args"],
                         "moved": 2 * batch * npart * heads * dim_k * dim_v * 4})
        except Exception as exc:  # advisory only: reported, never blocking
            failures += 1
            print(f"  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)
    if legs:
        _bench_legs(legs)
        for leg in legs:
            us = leg["us"]
            print(f"  wall {leg['name']}: {us:.2f} us (warm, min of 5 interleaved rounds "
                  f"x 20 launches, launch included) | {leg['moved'] / 1e6:.2f} MB moved = "
                  f"{leg['moved'] / (us * 1e-6) / 1e12:.2f} TB/s", flush=True)
        floor = next((leg["us"] for leg in legs if leg["name"] == "L2-floor-p1"), None)
        if floor is not None:
            for leg in legs:
                if leg["name"] == "L2-floor-p1":
                    continue
                print(f"  diff {leg['name']}: +{leg['us'] - floor:.2f} us over the P=1 "
                      f"floor ({leg['moved'] / 1e6:.2f} MB, launch floor cancels)",
                      flush=True)
    if failures:
        print(f"  WARN L2: {failures}/{len(cases)} advisory cases did not pass", flush=True)


def run_boundary():
    """Contract edges, build forms, rerun identity and refusals (advisory)."""
    print("boundary: shape edges, build forms, rerun identity, refusals", flush=True)
    failures = 0

    def attempt(name, call):
        nonlocal failures
        try:
            call()
        except Exception as exc:  # advisory only: reported, never blocking
            failures += 1
            print(f"  WARN {name}: {type(exc).__name__}: {str(exc)[:300]}", flush=True)

    # The smallest grid the contract admits (B=1, H=1, P=1 -> 4 tasks) and an odd P.
    attempt("bnd-b1h1", lambda: _run_case("bnd-b1h1", 1, 1, 1, 64, 64, seed=31,
                                          tag="boundary"))
    attempt("bnd-p3", lambda: _run_case("bnd-p3", 2, 4, 3, 64, 64, seed=32,
                                        tag="boundary"))

    # tasks > 56: the in-core serial task loop and its guard (tpc = 2).
    def tpc2():
        first = _run_case("bnd-tpc2", 4, 16, 2, 64, 64, seed=33, tag="boundary", keep=True)
        plan = first["plan"]
        assert (plan["tasks"], plan["grid"], plan["tpc"]) == (64, 56, 2), plan
        again = first["fn"](*first["args"])
        torch.npu.synchronize()
        diff = _bitwise_diff(first["out"], again.cpu())
        print(f"  {'OK' if diff == 0 else 'WARN'} bnd-tpc2-rerun: differing elements={diff}",
              flush=True)
        assert diff == 0, f"bnd-tpc2: {diff} elements differ on a second call"

    attempt("bnd-tpc2", tpc2)

    # ``block_v`` is only a hint: two hint values must give the same plan and the same bits.
    def block_v_hint():
        base = _run_case("bnd-blockv-base", 2, 4, 4, 64, 64, seed=34, block_v=32,
                         tag="boundary", keep=True)
        for hint in (16, 64):
            other = _run_case("bnd-blockv-%d" % hint, 2, 4, 4, 64, 64, seed=34,
                              block_v=hint, tag="boundary", keep=True)
            diff = _bitwise_diff(base["out"], other["out"])
            assert other["plan"] == base["plan"], (hint, other["plan"])
            print(f"  {'OK' if diff == 0 else 'WARN'} bnd-blockv-{hint}: differing "
                  f"elements={diff}", flush=True)
            assert diff == 0, f"bnd-blockv-{hint}: {diff} elements differ"

    attempt("bnd-blockv", block_v_hint)

    # The Stage 5 wiring: ``factory(...)()`` (the in-repo wrapper) and
    # ``factory(...)(config["scan_threads"])`` (the GPU source's form) must build the same
    # program, and the thread domain must not change the numbers.
    def build_form():
        summaries, log_decays, initial = _make_input(2, 4, 4, 64, 64, seed=37)
        args = (summaries.npu(), log_decays.npu(), initial.npu())
        zero_arg = _gla_fwd_h0_scan_kernel(2, 4, 4, 64, 64)()
        one_arg = _gla_fwd_h0_scan_kernel(2, 4, 4, 64, 64)(128)
        wide = _gla_fwd_h0_scan_kernel(2, 4, 4, 64, 64)(256)
        base = zero_arg(*args).cpu()
        same_one = _bitwise_diff(base, one_arg(*args).cpu())
        same_wide = _bitwise_diff(base, wide(*args).cpu())
        print(f"  {'OK' if same_one == 0 and same_wide == 0 else 'WARN'} bnd-build-form: "
              f"tuple={tuple(base.shape)} dtype={base.dtype}, (128) differs by "
              f"{same_one}, (256) differs by {same_wide}", flush=True)
        assert same_one == 0 and same_wide == 0

    attempt("bnd-build-form", build_form)

    # Calls the kernel does not serve must be refused at build time, not mis-computed.
    refusals = [
        ("bnd-refuse-k96", dict(dim_k=96)),
        ("bnd-refuse-v32", dict(dim_v=32)),
        ("bnd-refuse-p0", dict(npart=0)),
        ("bnd-refuse-p-neg", dict(npart=-1)),
        ("bnd-refuse-blockv0", dict(block_v=0)),
        ("bnd-refuse-blockv3", dict(block_v=3)),
        ("bnd-refuse-b0", dict(batch=0)),
        ("bnd-refuse-h0", dict(heads=0)),
    ]
    for name, over in refusals:
        kwargs = dict(batch=2, heads=4, npart=2, dim_k=64, dim_v=64, block_v=32)
        kwargs.update(over)
        try:
            _gla_fwd_h0_scan_kernel(kwargs["batch"], kwargs["heads"], kwargs["npart"],
                                    kwargs["dim_k"], kwargs["dim_v"],
                                    block_v=kwargs["block_v"])
        except ValueError as exc:
            print(f"  OK {name}: ValueError: {str(exc)[:110]}", flush=True)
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
    for tag, best in sorted(_MAX_DIFF.items()):
        print(f"max_diff {tag}: max_abs={best['max_abs']:.3e} "
              f"worst_bound_ratio={best['tol_ratio']:.3f} over {best['cases']} cases",
              flush=True)
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
