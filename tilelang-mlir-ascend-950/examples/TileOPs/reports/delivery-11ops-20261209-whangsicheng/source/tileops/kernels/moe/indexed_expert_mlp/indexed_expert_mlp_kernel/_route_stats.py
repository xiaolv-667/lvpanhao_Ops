# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""_route_stats -- grouped-dispatch route metadata for IndexedExpertMLPFwdOp (Ascend 950PR).

The operator writes three int32 sections in place into ``metadata`` (length
``E + T*K + E*T``), where ``r = t*K + k`` is the route index of the row-major
``expert_ids`` view:

  counts[0:E]                    number of routes whose expert is e
  ranks[E:E+T*K]                 rank of route r inside its expert
  lists[E+T*K + e*T + k]         route index r of the k-th route of expert e (k < T)

Only the slots the contract defines are written; the list tail and the unused
parts of the caller's buffer stay undefined (the source operator leaves them
undefined too, so the harness compares defined slots only).

The source (GPU) operator hands out ranks with a concurrent
``T.atomic_add(metadata[expert], 1, return_prev=True)``.  The ascend backend has
no previous-value atomic (only an ``atomic=add`` store reduction), so this
kernel keeps one running counter per expert in UB, scans the routes in ascending
order and takes the counter value as the rank.  The rank order therefore becomes
the route order: one admissible instance of the source contract (per expert the
ranks are exactly ``0..counts-1`` and the list matches them), which is what the
downstream grouped GEMMs rely on -- they never depend on a particular rank
permutation.  See DESIGN.md 0.1 / 0.6 for the equivalence argument.

The grid is expert-partitioned (core ``c`` owns the experts ``[c*step, c*step+step)``,
``step = ceil(E/cores)``), so every metadata slot has exactly one writer and no
cross-core synchronisation is needed.

Build/run needs the CANN 9.2.x compile SDK in ``BISHENG_HOME`` and
``ASCEND_HOME_PATH`` (the container default points at the 9.1.0 runtime, whose
headers lack the TileLang vector copy types); see
``.agents/platforms/toolchains/ascend/knowledge/build-and-layout-constraints.md``
(CONST-950-compile-sdk-env) and ``repro/CONST-950-compile-sdk-env.py``.

Run from this directory with the task execution context:

  BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
  ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
  ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
  <container-path>/python3 _route_stats.py --level L0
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
# cube_core_num=28, vector_core_num=56).  This operator has no matrix path, so
# only the vector cores are used.
VECTOR_CORES = 56
# Marks the slots the operator's contract leaves undefined (harness only; the
# caller allocates the buffer with torch.empty).
UNDEFINED_SENTINEL = -7
# (num_tokens, top_k, num_experts) -> (cores, step) of the specialization, so the
# test layers can print and assert the dispatch branch the factory chose.
_DISPATCH = {}


def _route_metadata_size(num_experts, num_routes, num_tokens):
    """Source helper arithmetic: E counts + N ranks + E lists of up to T routes."""
    return num_experts + num_routes + num_experts * num_tokens


# --------------------------------------------------------------------------- #
# Golden (PyTorch CPU reference, DESIGN.md 8.1) -- independent of the kernel
# --------------------------------------------------------------------------- #
def golden_route_stats(expert_ids, num_experts, num_tokens=None):
    """Contract reference of the source operator, in the route-ordered instance.

    Returns ``(meta, defined)``: ``meta`` holds counts / ranks / lists on a
    sentinel-filled buffer and ``defined`` marks the slots the contract defines.
    The remaining slots are undefined in the source operator as well, so the
    harness must not compare them.

    This reference never looks at the kernel: the counts are ``bincount``, the
    route-ordered ranks come from a stable sort (``argsort(stable=True)``) and
    ``searchsorted`` (segment start), and the lists are the first ``min(count, T)``
    routes of each expert in ascending route order.
    """
    ids = expert_ids.reshape(-1).to(torch.int64).cpu()
    tokens = expert_ids.shape[0] if num_tokens is None else num_tokens
    num_routes = ids.numel()
    counts = torch.bincount(ids, minlength=num_experts)
    order = torch.argsort(ids, stable=True)
    sorted_ids = ids[order]
    starts = torch.searchsorted(sorted_ids, torch.arange(num_experts))
    ranks = torch.empty(num_routes, dtype=torch.int64)
    ranks[order] = torch.arange(num_routes) - starts[sorted_ids]

    size = _route_metadata_size(num_experts, num_routes, tokens)
    meta = torch.full((size,), UNDEFINED_SENTINEL, dtype=torch.int32)
    defined = torch.zeros(size, dtype=torch.bool)
    meta[:num_experts] = counts.to(torch.int32)
    defined[:num_experts] = True
    meta[num_experts : num_experts + num_routes] = ranks.to(torch.int32)
    defined[num_experts : num_experts + num_routes] = True
    list_base = num_experts + num_routes
    for expert in range(num_experts):
        count = int(counts[expert])
        start = int(starts[expert])
        for k in range(min(count, tokens)):
            meta[list_base + expert * tokens + k] = int(order[start + k])
            defined[list_base + expert * tokens + k] = True
    return meta, defined


def assert_route_stats_admissible(meta, expert_ids, num_experts, num_tokens=None):
    """Check the source contract without assuming any rank order (DESIGN 8.1).

    1. ``counts[e]`` equals the number of routes whose expert is ``e``.
    2. Per expert, the ranks of its routes are exactly ``{0, ..., counts[e]-1}``.
    3. A route with ``rank < T`` is found in its expert's list, exactly
       ``min(counts[e], T)`` routes of an expert are listed, and no route is
       listed twice.
    """
    ids = [int(v) for v in expert_ids.reshape(-1).tolist()]
    tokens = expert_ids.shape[0] if num_tokens is None else num_tokens
    num_routes = len(ids)
    rank_base = num_experts
    list_base = num_experts + num_routes
    values = [int(v) for v in meta.reshape(-1).tolist()]
    assert len(values) == _route_metadata_size(num_experts, num_routes, tokens), (
        f"metadata has {len(values)} slots, the contract wants "
        f"{_route_metadata_size(num_experts, num_routes, tokens)}"
    )

    routes_of = [[] for _ in range(num_experts)]
    for r, expert in enumerate(ids):
        assert 0 <= expert < num_experts, (
            f"route {r}: expert id {expert} outside [0, {num_experts})"
        )
        routes_of[expert].append(r)

    for expert in range(num_experts):
        assert values[expert] == len(routes_of[expert]), (
            f"counts[{expert}]={values[expert]} != {len(routes_of[expert])} routes"
        )

    for expert in range(num_experts):
        ranks = [values[rank_base + r] for r in routes_of[expert]]
        assert sorted(ranks) == list(range(len(ranks))), (
            f"expert {expert}: ranks {sorted(ranks)} are not a bijection onto "
            f"0..{len(ranks) - 1}"
        )

    for expert in range(num_experts):
        own = routes_of[expert]
        listed = []
        for r in own:
            rank = values[rank_base + r]
            if rank < tokens:
                slot = list_base + expert * tokens + rank
                assert values[slot] == r, (
                    f"list[{expert}][{rank}]={values[slot]} != route {r}"
                )
                listed.append(r)
        assert len(listed) == min(len(own), tokens), (
            f"expert {expert}: {len(listed)} routes listed, the contract wants "
            f"{min(len(own), tokens)}"
        )
        assert len(set(listed)) == len(listed), (
            f"expert {expert}: a route is listed twice"
        )


def _route_ordered_prefix_ok(meta, expert_ids, num_experts, num_tokens=None):
    """Stronger property this design implements: lists are route-ordered prefixes."""
    ids = [int(v) for v in expert_ids.reshape(-1).tolist()]
    tokens = expert_ids.shape[0] if num_tokens is None else num_tokens
    num_routes = len(ids)
    list_base = num_experts + num_routes
    values = [int(v) for v in meta.reshape(-1).tolist()]
    routes_of = [[] for _ in range(num_experts)]
    for r, expert in enumerate(ids):
        routes_of[expert].append(r)
    for expert in range(num_experts):
        own = routes_of[expert]
        listed = [
            values[list_base + expert * tokens + k]
            for k in range(min(len(own), tokens))
        ]
        if listed != own[: len(listed)]:
            return (
                False,
                f"expert {expert}: list {listed} is not the route-ordered prefix of {own}",
            )
    return True, ""


# --------------------------------------------------------------------------- #
# Kernel (DESIGN.md 3.3): expert-partitioned cores + per-expert running counter
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=32)
def _route_stats(num_tokens, top_k, num_experts):
    """One specialization per (num_tokens, top_k, num_experts); T/K/E are compile-time."""
    num_routes = num_tokens * top_k
    rank_base = num_experts
    list_base = num_experts + num_routes
    size = _route_metadata_size(num_experts, num_routes, num_tokens)
    # Shape dispatch of DESIGN 1.6.3, kept as one expression for Stage 4 to re-tune.
    cores = min(num_experts, VECTOR_CORES) if num_routes > 264 else 1
    step = (num_experts + cores - 1) // cores  # experts per core, ceil

    @T.prim_func
    def main(
        ids: T.Tensor((num_routes,), "int32"), metadata: T.Tensor((size,), "int32")
    ):
        with T.Kernel(cores) as bx:
            # 1-D int32 buffers only: no 2-D UB row stride (TRAP-950-ub-row-stride-align).
            x = T.alloc_shared((num_routes,), "int32")
            cnt = T.alloc_shared((step,), "int32")
            rank = T.alloc_local((1,), "int32")
            ex = T.alloc_local((1,), "int32")
            e0 = bx * step
            if e0 < num_experts:
                T.copy(ids, x)  # whole flattened expert_ids -> UB (vector/MTE copy)
                with T.SimtVF(threads=128):
                    for i in T.Parallel(step):
                        cnt[i] = 0
                for r in T.serial(num_routes):  # ascending route order == rank order
                    ex[0] = x[r]
                    # Deliberate nested scalar guards (the probe-verified TIR form;
                    # keep them separate rather than combining with `and`).
                    if ex[0] >= e0:  # noqa: SIM102
                        if ex[0] < e0 + step:  # noqa: SIM102
                            # Out-of-contract ids (>= E) fall in the last core's
                            # overhang; skip them instead of writing outside the
                            # expert table (REVIEW 7.4).
                            if ex[0] < num_experts:  # noqa: SIM102
                                rank[0] = cnt[ex[0] - e0]
                                cnt[ex[0] - e0] = rank[0] + 1
                                metadata[rank_base + r] = rank[0]
                                if rank[0] < num_tokens:  # noqa: SIM102
                                    metadata[
                                        list_base + ex[0] * num_tokens + rank[0]
                                    ] = r
                with T.SimtVF(threads=128):
                    for i in T.Parallel(step):
                        if e0 + i < num_experts:
                            metadata[e0 + i] = cnt[i]  # counts = terminal counter value

    kernel = tilelang.compile(main, target="ascend", out_idx=[])
    _DISPATCH[(num_tokens, top_k, num_experts)] = (cores, step)
    return kernel


def forward(expert_ids, metadata):
    """Write the route metadata of ``expert_ids`` into ``metadata`` in place.

    Same contract as the source ``IndexedRouteStatsKernel.forward``: the 2-D int32
    ``expert_ids`` and the 1-D int32 ``metadata`` buffer of
    ``E + T*K + E*T`` elements are the only arguments and ``metadata`` is
    returned (no extra allocation).  The expert count is recovered from the
    buffer length, so the caller passes the same two tensors it always did.

    Args:
        expert_ids: contiguous int32 ``(num_tokens, top_k)``, values in ``[0, E)``.
        metadata: int32 ``(E + T*K + E*T,)``, written in place.

    Returns:
        ``metadata``.
    """
    if expert_ids.dim() != 2 or expert_ids.dtype is not torch.int32:
        raise ValueError(
            "expert_ids must be a 2-D int32 tensor of shape (num_tokens, top_k)"
        )
    if not expert_ids.is_contiguous():
        raise ValueError("expert_ids must be contiguous")
    if metadata.dim() != 1 or metadata.dtype is not torch.int32:
        raise ValueError("metadata must be a 1-D int32 buffer")
    num_tokens, top_k = int(expert_ids.shape[0]), int(expert_ids.shape[1])
    num_routes = num_tokens * top_k
    span = int(metadata.numel()) - num_routes
    if span <= 0 or span % (num_tokens + 1) != 0:
        raise ValueError(
            f"metadata must have E + T*K + E*T = E*{num_tokens + 1} + {num_routes} elements, "
            f"got {int(metadata.numel())}"
        )
    num_experts = span // (num_tokens + 1)
    kernel = _route_stats(num_tokens, top_k, num_experts)
    # reshape(-1) is a shape/stride view of the contiguous input (DESIGN 1.6.1 A1).
    kernel(expert_ids.reshape(-1), metadata)
    return metadata


# --------------------------------------------------------------------------- #
# Case runner and harness helpers
# --------------------------------------------------------------------------- #
def _ids_random(num_tokens, top_k, num_experts, seed):
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(
        0, num_experts, (num_tokens, top_k), generator=gen, dtype=torch.int32
    )


def _ids_one_expert(num_tokens, top_k, num_experts, expert=0):
    return torch.full((num_tokens, top_k), expert, dtype=torch.int32)


def _ids_duplicate_pairs(num_tokens, top_k, num_experts, seed):
    """Each token repeats one expert across its K slots (K-way duplicate ids)."""
    gen = torch.Generator().manual_seed(seed)
    base = torch.randint(
        0, num_experts, (num_tokens, 1), generator=gen, dtype=torch.int32
    )
    return base.expand(num_tokens, top_k).contiguous()


def run_case(num_tokens, top_k, num_experts, ids=None, seed=0, tag=""):
    """Run one case on the device and check it against the CPU golden.

    Failing criteria (DESIGN.md 8.1/8.2, all integers, atol = rtol = 0):
      * the contract check ``assert_route_stats_admissible`` must pass
        (order-agnostic: any admissible rank assignment);
      * the defined slots must equal the route-ordered golden bit for bit.  This
        implementation is that instance, so a mismatch is reported as a warning
        only when the contract check passed (a different admissible instance),
        and as a failure otherwise (DESIGN 8.1 instance-level rule).
    """
    label = f"T={num_tokens} K={top_k} E={num_experts}"
    if tag:
        label = f"{tag} ({label})"
    if ids is None:
        ids = _ids_random(num_tokens, top_k, num_experts, seed)
    else:
        ids = ids.to(torch.int32).reshape(num_tokens, top_k).contiguous()

    size = _route_metadata_size(num_experts, num_tokens * top_k, num_tokens)
    dev_ids = ids.npu()
    dev_meta = torch.full((size,), UNDEFINED_SENTINEL, dtype=torch.int32, device="npu")
    out = forward(dev_ids, dev_meta)
    torch.npu.synchronize()
    cores, step = _DISPATCH[(num_tokens, top_k, num_experts)]
    if out is not dev_meta:
        raise AssertionError(
            f"{label}: forward must return the caller's buffer (in-place contract)"
        )
    got = dev_meta.cpu()

    want, defined = golden_route_stats(dev_ids.cpu(), num_experts, num_tokens)
    assert_route_stats_admissible(got, ids, num_experts, num_tokens)

    diff = (got[defined].to(torch.int64) - want[defined].to(torch.int64)).abs()
    max_diff = int(diff.max()) if diff.numel() else 0
    strict = bool(torch.equal(got[defined], want[defined]))
    warn = ""
    if not strict:
        prefix_ok, prefix_note = _route_ordered_prefix_ok(
            got, ids, num_experts, num_tokens
        )
        bad = (got[defined] != want[defined]).nonzero().flatten()[:8].tolist()
        message = (
            f"{label}: {int((got[defined] != want[defined]).sum())} defined slots differ from the "
            f"route-ordered golden (max_diff={max_diff}, first={bad}); "
            f"contract check PASSED, route-ordered prefix: {prefix_ok} {prefix_note}"
        )
        if prefix_ok:
            warn = message
            print(f"  WARN {message}")
        else:
            raise AssertionError(message)

    # The kernel writes exactly the contract-defined slots; anything else would be
    # an out-of-range store (not compared, but reported).
    unexpected = int((~defined & (got.reshape(-1) != UNDEFINED_SENTINEL)).sum())
    if unexpected:
        print(
            f"  WARN {label}: {unexpected} undefined slots were written (outside the defined set)"
        )

    print(
        f"  OK {label}: cores={cores} step={step} defined_slots={int(defined.sum())} "
        f"max_diff={max_diff}"
    )
    return {
        "label": label,
        "cores": cores,
        "step": step,
        "max_diff": max_diff,
        "warn": warn,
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
    """Note the compile-SDK environment the ascend build needs (CONST-950-compile-sdk-env)."""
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
# L0: gate -- smoke shape, the manifest route extents, and the tiny corners
# --------------------------------------------------------------------------- #
def run_L0():
    run_case(8, 2, 8, tag="smoke-t8-e8")
    run_case(1, 8, 256, tag="ds-v3-t1")
    run_case(32, 8, 256, seed=1, tag="ds-v3-t32")
    run_case(64, 8, 256, seed=2, tag="ds-v3-t64")
    run_case(32, 8, 128, seed=3, tag="qwen3-235b-t32")
    run_case(1, 1, 1, tag="single slot")
    run_case(1, 2, 3, seed=4, tag="T=1 list slot")
    run_case(4, 8, 2, seed=5, tag="rank >= T path")


# --------------------------------------------------------------------------- #
# L1: boundary semantics -- expert count not divisible by the core split,
# saturated lists, duplicate ids, E = 1, and both sides of the dispatch threshold
# --------------------------------------------------------------------------- #
def run_L1():
    run_case(7, 3, 130, seed=6, tag="E=130 not divisible by 56")
    # Same expert count on the 56-core branch: step = ceil(130/56) = 3, 44 non-empty
    # cores, last core truncated by the e0 + i < E guard.
    run_case(64, 8, 130, seed=20, tag="E=130 step=3 tail core")
    run_case(
        64, 8, 256, ids=_ids_one_expert(64, 8, 256), tag="all routes to one expert"
    )
    run_case(4, 2, 4, ids=_ids_duplicate_pairs(4, 2, 4, 7), tag="duplicate pairs")
    run_case(5, 2, 1, seed=8, tag="E=1")
    run_case(40, 8, 256, seed=9, tag="N=320 above the 264 threshold")
    run_case(33, 8, 128, seed=10, tag="N=264 at the threshold")
    run_case(3, 8, 256, seed=11, tag="N=24 single core, step=E")
    run_case(128, 8, 256, seed=12, tag="N=1024 large route domain")


# --------------------------------------------------------------------------- #
# L2: non-blocking -- largest route domain plus an informational timing report
# --------------------------------------------------------------------------- #
def run_L2():
    warnings = []
    for num_tokens, top_k, num_experts, seed in ((256, 8, 256, 13), (512, 8, 256, 14)):
        try:
            result = run_case(
                num_tokens, top_k, num_experts, seed=seed, tag="large route domain"
            )
            ids = _ids_random(num_tokens, top_k, num_experts, seed)
            size = _route_metadata_size(num_experts, num_tokens * top_k, num_tokens)
            dev_ids = ids.npu()
            dev_meta = torch.empty(size, dtype=torch.int32, device="npu")
            kernel = _route_stats(num_tokens, top_k, num_experts)
            us = _bench(functools.partial(kernel, dev_ids.reshape(-1), dev_meta))
            print(
                f"  perf {result['label']}: kernel={us:.2f} us "
                f"(cores={result['cores']}, routes={num_tokens * top_k})"
            )
        except Exception as exc:  # informational layer: record, do not block
            warnings.append(str(exc))
            print(f"  WARN L2 case failed: {exc}")
    if warnings:
        print(f"  L2 finished with {len(warnings)} warning(s)")


# --------------------------------------------------------------------------- #
# Boundary: non-blocking -- window edge, extreme aspect ratios, empty-list corners
# --------------------------------------------------------------------------- #
def run_boundary():
    warnings = []
    cases = [
        (
            "N=8192 single window",
            dict(num_tokens=1024, top_k=8, num_experts=256, seed=15),
        ),
        # E=57 with 56 cores -> step=2 and only 29 non-empty cores.
        ("E=57 step=2", dict(num_tokens=64, top_k=8, num_experts=57, seed=16)),
        ("K=1", dict(num_tokens=3, top_k=1, num_experts=56, seed=17)),
        ("N=2", dict(num_tokens=2, top_k=1, num_experts=128, seed=18)),
        (
            "all routes to one expert, E=130",
            dict(
                num_tokens=7, top_k=3, num_experts=130, ids=_ids_one_expert(7, 3, 130)
            ),
        ),
    ]
    for name, kwargs in cases:
        try:
            run_case(tag=name, **kwargs)
        except Exception as exc:  # non-blocking layer: record, do not block
            warnings.append(f"{name}: {exc}")
            print(f"  WARN {name}: {exc}")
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
    for name, run in selected:
        print(f"[{name}]")
        run()
        print(f"  {name}: done")
    print("[PRECISION_PASS]")


if __name__ == "__main__":
    main()
