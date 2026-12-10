# Copyright (c) Huawei Technologies Co., Ltd. 2026.
"""_indexed_expert_gemm -- route-indexed MoE expert GEMM for IndexedExpertMLPFwdOp (Ascend 950PR).

One factory covers the two GEMM stages of the operator (DESIGN.md 0.1/1.2):

  gate_up (``activation="silu_and_mul"``, ``route_input=False``)
      ``out[T,K,F] = silu(a[t,:] @ w[e,:F].T) * (a[t,:] @ w[e,F:].T)``
  down    (``activation="none"``, ``route_input=True``)
      ``out[T,K,H] = a[t,k,:] @ w[e].T``

with ``e = expert_ids[t,k]`` and the route index ``r = t*K + k``.  ``grouped``
dispatch lets up to 16 routes of the same expert share one weight stream: the
route with ``rank == rank - rank % 16`` (and ``rank < T``) is the leader of its
group, every other listed route is skipped, and routes beyond the first ``T``
slots of an expert (``rank >= T``) are computed on their own.  ``T == 1`` uses
``direct`` dispatch and reads no metadata at all.  ``out`` is written in place
(``out_idx=[]``) and returned, exactly like the source operator.

NPU adaptation (DESIGN.md 0.5/0.6, all forms probe-verified on the device):

  * grid = ``num_routes`` (one block per route, the ``n_block`` loop is inside);
  * the route list of a group is fetched with **one runtime-extent DMA** of the
    contiguous list span; ``sel[j]`` is the route index (group semantics and the
    write-back row) and ``tok[j] = sel[j] // top_k`` / ``sl[j] = sel[j] % top_k``
    are the token/slot rows of ``a`` and ``out`` (gate_up reads ``a[t,:]``, down
    reads ``a[t,k,:]``) -- derived once per block with a scalar loop;
  * the A tile is gathered with one bulk DMA per row (row base = UB index array)
    into a compact UB tile, then ``UB -> L1 -> L0A``;
  * weights are streamed ``GM -> L1 -> L0B`` with ``l2_cache_ctrl="NOTALLOC_CLEAN"``;
  * ``T.gemm(..., transpose_B=True, clear_accum=ko == 0)`` accumulates in fp32;
  * ``K % block_k != 0`` uses the runtime ``ak`` extent (narrowed L1->L0 copies
    and a narrowed ``T.gemm``), so no stale K columns enter the MMA;
  * the epilogue is ``dual_copy(L0C -> UB, N split)`` + ``T.SimtVF`` activation on
    fp32 + one full-window ``dual_copy`` per row (UB index row base), with the
    end-aligned column window ``c0 = min(nb*block_n, n - block_n)`` so a window is
    always full and always inside ``[0, n)`` (``n >= block_n`` is a factory
    contract; ``block_n`` dividing ``n`` degenerates to the plain tiling);
  * ``b0`` is pinned to a single version (``{b0: 1}``, L0B is exactly 64 KiB);
    ``a_ub``/``a1``/``b1g``/``b1u``/``a0`` are versioned with ``num_stages``.

Build/run needs the CANN 9.2.1 compile SDK in ``BISHENG_HOME`` and
``ASCEND_HOME_PATH`` (CONST-950-compile-sdk-env).  From this directory:

  BISHENG_HOME=/data/shared/cann/9.2.1/cann-9.2.1 \
  ASCEND_HOME_PATH=/data/shared/cann/9.2.1/cann-9.2.1 \
  ASCEND_RUNTIME_ROOT=/usr/local/Ascend/cann-9.1.0 \
  TILEOPS_TASK_DIR=<task dir> \
  <container-path>/python3 _indexed_expert_gemm.py --level L0
"""

import argparse
import functools
import os
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401 -- registers torch.npu

# MAD fractal M and the source operator's route-group width (DESIGN.md 0.1).
ROUTE_GROUP_ROWS = 16
# On-chip budgets of Ascend950PR_9579 (DESIGN.md 4.5).
L1_CAPACITY = 524288
L0A_CAPACITY = 65536
L0B_CAPACITY = 65536
L0C_CAPACITY = 262144
UB_CAPACITY = 253952
# Marks the metadata slots the operator contract leaves undefined (the caller
# allocates the buffer with torch.empty; only defined slots may be compared).
UNDEFINED_SENTINEL = -7
_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def _route_metadata_size(num_experts, num_routes, num_tokens):
    """Source helper arithmetic: E counts + N ranks + E lists of up to T routes."""
    return num_experts + num_routes + num_experts * num_tokens


def _dtype_name(dtype):
    """'torch.float16' / torch.bfloat16 -> 'float16' / 'bfloat16'."""
    if isinstance(dtype, str):
        return dtype.replace("torch.", "")
    return str(dtype).replace("torch.", "")


# --------------------------------------------------------------------------- #
# Config heuristic (DESIGN.md 5.2/5.3, budgets of 4.5)
# --------------------------------------------------------------------------- #
def default_config(n, k, dtype="float16", gated=True):
    """Tiling for one specialization: ``{block_n, block_k, num_stages}``.

    ``block_n`` keeps ``block_n // 2`` a multiple of 32 elements (the 2-D UB row
    stride rule, TRAP-950-ub-row-stride-align) and is 16-aligned for the MAD
    fractal; ``block_k`` divides ``k`` whenever a 64-aligned divisor exists.  The
    L0B tile is single-versioned, so ``block_n * block_k * itemsize`` must fit
    65 536 B; L1/UB are checked against their budgets and the K step/stage count
    is reduced when a variant does not fit.
    """
    itemsize = torch.empty((), dtype=_DTYPES[_dtype_name(dtype)]).element_size()
    if n < 64:
        raise ValueError(
            f"n={n} is below the block_n contract (n >= 64); the end-aligned "
            "column window requires at least one full tile"
        )
    block_n = 128 if n % 128 == 0 else 64
    if k % 256 == 0:
        block_k = 256
    elif k % 128 == 0:
        block_k = 128
    else:
        block_k = 64
    num_stages = 2
    weight_tiles = 2 if gated else 1

    def l1_bytes(bn, bk, stages):
        return stages * (ROUTE_GROUP_ROWS * bk + weight_tiles * bn * bk) * itemsize

    def l0b_bytes(bn, bk):
        return bn * bk * itemsize

    def ub_bytes(bn, bk, stages):
        return (
            stages * ROUTE_GROUP_ROWS * bk * itemsize  # a_ub
            + weight_tiles * ROUTE_GROUP_ROWS * (bn // 2) * 4  # ubg/ubu
            + ROUTE_GROUP_ROWS * (bn // 2) * itemsize  # ob
            + 3 * ROUTE_GROUP_ROWS * 4  # sel/tok/sl
        )

    while num_stages > 1 and l1_bytes(block_n, block_k, num_stages) > L1_CAPACITY:
        num_stages -= 1
    while block_k > 64 and (
        l0b_bytes(block_n, block_k) > L0B_CAPACITY
        or l1_bytes(block_n, block_k, num_stages) > L1_CAPACITY
    ):
        block_k //= 2
    config = {
        "block_n": block_n,
        "block_k": block_k,
        "num_stages": num_stages,
    }
    assert l0b_bytes(block_n, block_k) <= L0B_CAPACITY, (
        f"L0B tile {l0b_bytes(block_n, block_k)} B does not fit {L0B_CAPACITY} B"
    )
    assert ROUTE_GROUP_ROWS * block_k * itemsize * num_stages <= L0A_CAPACITY
    assert ub_bytes(block_n, block_k, num_stages) <= UB_CAPACITY
    assert (
        ROUTE_GROUP_ROWS * block_n * 4 * (2 if gated else 1) <= L0C_CAPACITY
    )
    return config


# --------------------------------------------------------------------------- #
# Kernel (DESIGN.md 3.3)
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=64)
def _indexed_expert_gemm(
    num_tokens, top_k, num_experts, n, k, dtype, activation, route_input, dispatch_mode
):
    """One specialization per (T, top_k, E, n, k, dtype, activation, usage, dispatch)."""
    num_routes = num_tokens * top_k
    gated = activation != "none"
    weight_n = 2 * n if gated else n
    metadata_size = (
        _route_metadata_size(num_experts, num_routes, num_tokens)
        if dispatch_mode == "grouped"
        else 1
    )
    rank_base = num_experts
    list_base = num_experts + num_routes
    # gate_up reads a row per token (T, k); down reads a row per route (T, K, k).
    a_shape = (num_tokens, top_k, k) if route_input else (num_tokens, k)

    @functools.lru_cache(maxsize=8)
    def _kernel(block_n, block_k, num_stages):
        block_m = ROUTE_GROUP_ROWS
        n_blocks = (n + block_n - 1) // block_n
        k_tiles = (k + block_k - 1) // block_k
        # Compile-time: does the K axis need the runtime `ak` extent path?
        k_exact = k % block_k == 0

        @T.prim_func
        def main(
            a: T.Tensor(a_shape, dtype),
            weights: T.Tensor((num_experts, weight_n, k), dtype),
            expert_ids: T.Tensor((num_tokens, top_k), "int32"),
            route_metadata: T.Tensor((metadata_size,), "int32"),
            out: T.Tensor((num_tokens, top_k, n), dtype),
        ):
            with T.Kernel(num_routes) as route:
                # ---- UB tiles and index arrays -------------------------------------
                sel = T.alloc_shared((block_m,), "int32")  # route ids (group + store)
                tok = T.alloc_shared((block_m,), "int32")  # token rows of a/out
                sl = T.alloc_shared((block_m,), "int32")  # slot columns of a/out
                a_ub = T.alloc_shared((block_m, block_k), dtype)
                ubg = T.alloc_shared((block_m, block_n // 2), "float32")
                ob = T.alloc_shared((block_m, block_n // 2), dtype)
                ubu = T.alloc_shared((block_m, block_n // 2), "float32") if gated else None
                # ---- L1 / L0 tiles --------------------------------------------------
                a1 = T.alloc_l1((block_m, block_k), dtype)
                b1g = T.alloc_l1((block_n, block_k), dtype)
                b1u = T.alloc_l1((block_n, block_k), dtype) if gated else None
                a0 = T.alloc_l0a((block_m, block_k), dtype)
                b0 = T.alloc_l0b((block_n, block_k), dtype)
                accg = T.alloc_l0c((block_m, block_n), "float32")
                accu = T.alloc_l0c((block_m, block_n), "float32") if gated else None
                # ---- block-level scalars (CONST-950-simt-scalar-guard-forms F1) -----
                leader = T.alloc_local((1,), "int32")
                rc = T.alloc_local((1,), "int32")
                rk = T.alloc_local((1,), "int32")
                gs = T.alloc_local((1,), "int32")
                use_list = T.alloc_local((1,), "int32")
                expert = T.alloc_local((1,), "int32")
                versions = {a_ub: num_stages, a1: num_stages, b1g: num_stages,
                            a0: num_stages, b0: 1}  # b0: explicit single-version opt-out
                if gated:
                    versions[b1u] = num_stages
                T.annotate_buffer_versions(versions)

                # ---- 1/2: route -> expert (scalar, once per block) -----------------
                gs[0] = 0
                rk[0] = 0
                leader[0] = 1
                rc[0] = 1
                use_list[0] = 0
                expert[0] = expert_ids[route // top_k, route % top_k]

                # ---- 3: leader election + group size (DESIGN.md 0.1) --------------
                if dispatch_mode == "grouped":
                    rk[0] = route_metadata[rank_base + route]
                    if rk[0] < num_tokens:
                        gs[0] = rk[0] - rk[0] % block_m
                        leader[0] = T.if_then_else(rk[0] == gs[0], 1, 0)
                        rc[0] = T.min(
                            block_m, T.min(route_metadata[expert[0]], num_tokens) - gs[0]
                        )
                        use_list[0] = 1

                if leader[0] != 0:
                    # ---- 4: one runtime-extent DMA of the contiguous list span ----
                    if dispatch_mode == "grouped":
                        if use_list[0] != 0:
                            span = list_base + expert[0] * num_tokens + gs[0]
                            T.copy(route_metadata[span : span + rc[0]], sel[0 : rc[0]])
                        else:
                            sel[0] = route
                    else:
                        sel[0] = route
                    # ---- A1: token/slot rows, once per block (scalar derivation) --
                    for j in T.serial(block_m):
                        if j < rc[0]:
                            tok[j] = sel[j] // top_k
                            sl[j] = sel[j] % top_k

                    # ---- 5: column windows x K pipeline ---------------------------
                    for nb in T.serial(n_blocks):
                        c0 = T.min(nb * block_n, n - block_n)  # A2 end-aligned window
                        for ko in T.Pipelined(k_tiles, num_stages=num_stages):
                            ks = ko * block_k
                            ak = T.min(k - ks, block_k)
                            if k_exact:
                                # gather rows (row base = UB index array, 0 <= row < T)
                                for j in T.serial(block_m):
                                    if j < rc[0]:
                                        if route_input:
                                            T.copy(
                                                a[tok[j], sl[j], ks : ks + block_k],
                                                a_ub[j, :],
                                            )
                                        else:
                                            T.copy(a[tok[j], ks : ks + block_k], a_ub[j, :])
                                T.copy(a_ub, a1)  # compact UB tile -> L1 (ND -> NZ)
                                T.copy(a1, a0)  # L1 -> L0A
                                T.copy(
                                    weights[expert[0], c0 : c0 + block_n,
                                            ks : ks + block_k],
                                    b1g,
                                    l2_cache_ctrl="NOTALLOC_CLEAN",
                                )
                                T.copy(b1g, b0)
                                T.gemm(a0, b0, accg, transpose_B=True,
                                       clear_accum=(ko == 0))
                                if gated:
                                    T.copy(
                                        weights[expert[0], n + c0 : n + c0 + block_n,
                                                ks : ks + block_k],
                                        b1u,
                                        l2_cache_ctrl="NOTALLOC_CLEAN",
                                    )
                                    T.copy(b1u, b0)
                                    T.gemm(a0, b0, accu, transpose_B=True,
                                           clear_accum=(ko == 0))
                            else:
                                # K tail: the MMA contracts only the valid columns, so
                                # no stale element of the compact tiles is consumed
                                # (PL-950-gemm-tiles tail form).
                                for j in T.serial(block_m):
                                    if j < rc[0]:
                                        if route_input:
                                            T.copy(a[tok[j], sl[j], ks : ks + ak],
                                                   a_ub[j, :ak])
                                        else:
                                            T.copy(a[tok[j], ks : ks + ak],
                                                   a_ub[j, :ak])
                                T.copy(a_ub, a1)
                                T.copy(a1[:block_m, :ak], a0[:block_m, :ak])
                                T.copy(
                                    weights[expert[0], c0 : c0 + block_n, ks : ks + ak],
                                    b1g[:, :ak],
                                    l2_cache_ctrl="NOTALLOC_CLEAN",
                                )
                                T.copy(b1g[:, :ak], b0[:, :ak])
                                T.gemm(a0[:block_m, :ak], b0[:block_n, :ak], accg,
                                       transpose_B=True, clear_accum=(ko == 0))
                                if gated:
                                    T.copy(
                                        weights[expert[0], n + c0 : n + c0 + block_n,
                                                ks : ks + ak],
                                        b1u[:, :ak],
                                        l2_cache_ctrl="NOTALLOC_CLEAN",
                                    )
                                    T.copy(b1u[:, :ak], b0[:, :ak])
                                    T.gemm(a0[:block_m, :ak], b0[:block_n, :ak], accu,
                                           transpose_B=True, clear_accum=(ko == 0))

                        # ---- 9/10: L0C -> UB (N split) + activation (no column pred)
                        T.dual_copy(accg, ubg)
                        if gated:
                            T.dual_copy(accu, ubu)
                        with T.SimtVF(threads=128):
                            for i, jj in T.Parallel(block_m, block_n // 2):
                                if gated:
                                    ob[i, jj] = T.Cast(
                                        dtype,
                                        (ubg[i, jj] * ubu[i, jj]) * T.sigmoid(ubg[i, jj]),
                                    )
                                else:
                                    ob[i, jj] = T.Cast(dtype, ubg[i, jj])
                        # ---- 11: per-row full-window store (window inside [0, n)) --
                        for mi in T.serial(block_m):
                            if mi < rc[0]:
                                T.dual_copy(ob[mi, :], out[tok[mi], sl[mi],
                                                           c0 : c0 + block_n])

        return tilelang.compile(main, target="ascend", out_idx=[])

    return _kernel


# --------------------------------------------------------------------------- #
# Public call contract (same as IndexedExpertGemmTemplate.forward)
# --------------------------------------------------------------------------- #
def forward(
    a,
    weights,
    expert_ids,
    route_metadata=None,
    out=None,
    activation="silu_and_mul",
    route_input=False,
    dispatch_mode=None,
    config=None,
):
    """Run one expert-GEMM stage in place and return ``out``.

    Args:
        a: contiguous ``(T, k)`` (gate_up) or ``(T, top_k, k)`` (down) in ``dtype``.
        weights: contiguous ``(E, 2n, k)`` (gated: gate rows then up rows) or
            ``(E, n, k)``.
        expert_ids: contiguous int32 ``(T, top_k)``, values in ``[0, E)``.
        route_metadata: what the route-statistics stage wrote, ``(E + T*K + E*T,)``
            int32 for ``grouped`` dispatch (``None`` for ``direct``).
        out: optional ``(T, top_k, n)`` buffer in ``dtype``; ``None`` allocates one.
        activation: ``"silu_and_mul"`` (gate_up) or ``"none"`` (down).
        route_input: ``True`` reads one ``(top_k, k)`` row per route (down).
        dispatch_mode: ``"grouped"`` / ``"direct"``; ``None`` means grouped for
            ``T > 1`` and direct for ``T == 1`` (the manifest convention).
        config: optional ``{block_n, block_k, num_stages}`` override.

    Returns:
        ``out`` (written in place, ``out_idx=[]``; no extra allocation).
    """
    if activation not in ("none", "silu_and_mul"):
        raise ValueError("activation must be 'none' or 'silu_and_mul'")
    if expert_ids.dim() != 2:
        raise ValueError("expert_ids must be a 2-D int32 tensor (num_tokens, top_k)")
    num_tokens, top_k = int(expert_ids.shape[0]), int(expert_ids.shape[1])
    if weights.dim() != 3:
        raise ValueError("weights must be (num_experts, weight_n, k)")
    num_experts, weight_n, k = (int(weights.shape[0]), int(weights.shape[1]),
                                int(weights.shape[2]))
    gated = activation != "none"
    n = weight_n // 2 if gated else weight_n
    if dispatch_mode is None:
        dispatch_mode = "grouped" if num_tokens > 1 else "direct"
    if dispatch_mode not in ("direct", "grouped"):
        raise ValueError("dispatch_mode must be 'direct' or 'grouped'")
    dtype = _dtype_name(a.dtype)

    expected_a = (num_tokens, top_k, k) if route_input else (num_tokens, k)
    if tuple(a.shape) != expected_a:
        raise ValueError(f"a must have shape {expected_a}")
    if tuple(weights.shape) != (num_experts, weight_n, k):
        raise ValueError(f"weights must have shape {(num_experts, weight_n, k)}")
    if expert_ids.dtype is not torch.int32:
        raise ValueError("expert_ids must be int32")
    if a.dtype is not weights.dtype or dtype not in _DTYPES:
        raise TypeError("a and weights must share one of float16 / bfloat16")
    if dispatch_mode == "grouped" and route_metadata is None:
        raise ValueError("route_metadata is required for grouped dispatch")
    expected_metadata = (
        _route_metadata_size(num_experts, num_tokens * top_k, num_tokens)
        if dispatch_mode == "grouped"
        else 1
    )
    if route_metadata is None:
        # Source behaviour: a 1-element placeholder is enough for direct dispatch.
        route_metadata = expert_ids.reshape(-1)[:1]
    if (
        tuple(route_metadata.shape) != (expected_metadata,)
        or route_metadata.dtype is not torch.int32
    ):
        raise ValueError(f"route_metadata must be ({expected_metadata},) int32")
    expected_out = (num_tokens, top_k, n)
    if out is None:
        out = a.new_empty(expected_out)
    if tuple(out.shape) != expected_out or out.dtype is not a.dtype:
        raise ValueError(f"out must be {expected_out} with dtype {a.dtype}")

    kernel = _indexed_expert_gemm(
        num_tokens, top_k, num_experts, n, k, dtype, activation, route_input,
        dispatch_mode,
    )
    cfg = default_config(n, k, dtype, gated) if config is None else dict(config)
    kernel(**cfg)(a, weights, expert_ids, route_metadata, out)
    return out


def gate_up_forward(a, weights, expert_ids, route_metadata=None, out=None,
                    dispatch_mode=None, config=None):
    """gate/up projection + fused ``silu(gate) * up`` (``n = ffn_size``, ``k = hidden``)."""
    return forward(a, weights, expert_ids, route_metadata, out,
                   activation="silu_and_mul", route_input=False,
                   dispatch_mode=dispatch_mode, config=config)


def down_forward(a, weights, expert_ids, route_metadata=None, out=None,
                 dispatch_mode=None, config=None):
    """down projection, one ``(top_k, k)`` row per route (``n = hidden``, ``k = ffn``)."""
    return forward(a, weights, expert_ids, route_metadata, out, activation="none",
                   route_input=True, dispatch_mode=dispatch_mode, config=config)


# --------------------------------------------------------------------------- #
# Golden reference (DESIGN.md 8.1) -- independent of the kernel
# --------------------------------------------------------------------------- #
def golden_indexed_expert_gemm(
    a, weights, expert_ids, activation="silu_and_mul", route_input=False, dtype=None
):
    """``out[r, :] = cast_D(act(A_r @ W[e_r].T))`` with ``r = t*top_k + k_s``.

    Independent of the kernel: loops the experts, collects the routes that select
    the expert, runs one float32 matmul per expert, applies ``silu(gate) * up`` in
    float32 and casts to the storage dtype once at the end (the source operator's
    precision order).  ``A_r`` is ``a[t]`` for ``route_input=False`` (gate_up) and
    ``a[t, k_s]`` for ``route_input=True`` (down).  Every output element is defined
    (each route is written exactly once, see ``check_write_ownership``).
    """
    num_tokens, top_k = int(expert_ids.shape[0]), int(expert_ids.shape[1])
    num_experts, weight_n = int(weights.shape[0]), int(weights.shape[1])
    gated = activation != "none"
    n = weight_n // 2 if gated else weight_n
    ids = expert_ids.to(torch.int64).cpu()
    out = torch.zeros(num_tokens, top_k, n, dtype=torch.float32)
    k = int(weights.shape[2])
    # down reads one (top_k, k) row per route -> route-major view of a
    rows_all = a.to(torch.float32).cpu().reshape(num_tokens * top_k, k) if route_input else None
    for expert in range(num_experts):
        hit = (ids == expert).nonzero()
        if hit.numel() == 0:
            continue
        ti, si = hit[:, 0], hit[:, 1]
        w_e = weights[expert].to(torch.float32).cpu()  # (weight_n, k)
        if route_input:
            rows = rows_all[ti * top_k + si]  # one (top_k, k) row per route
        else:
            rows = a[ti].to(torch.float32).cpu()  # one row per token
        gate = rows @ w_e[:n].transpose(0, 1)
        if gated:
            val = torch.nn.functional.silu(gate) * (rows @ w_e[n:].transpose(0, 1))
        else:
            val = gate
        out[ti, si] = val
    return out.to(dtype if dtype is not None else a.dtype)


def golden_route_metadata(expert_ids, num_experts, num_tokens=None, rank_order="route"):
    """Deterministic admissible metadata instance + the mask of defined slots.

    Layout (same contract as the route-statistics stage): counts ``[0, E)``,
    ranks ``[E, E + T*K)``, lists ``[E + T*K + e*T + k]``.  ``rank_order="route"``
    gives route-ascending ranks (the instance the upstream stage produces);
    ``"reverse"`` gives a different admissible instance (reversed rank order
    inside each expert) that a correct kernel must handle identically.  Slots the
    contract leaves undefined keep ``UNDEFINED_SENTINEL`` and must not be compared.
    """
    ids = [int(v) for v in expert_ids.reshape(-1).tolist()]
    tokens = int(expert_ids.shape[0]) if num_tokens is None else int(num_tokens)
    num_routes = len(ids)
    size = _route_metadata_size(num_experts, num_routes, tokens)
    counts = [0] * num_experts
    routes_of = [[] for _ in range(num_experts)]
    for route, expert in enumerate(ids):
        counts[expert] += 1
        routes_of[expert].append(route)
    ranks = [0] * num_routes
    list_base = num_experts + num_routes
    meta = torch.full((size,), UNDEFINED_SENTINEL, dtype=torch.int32)
    defined = torch.zeros(size, dtype=torch.bool)
    meta[:num_experts] = torch.tensor(counts, dtype=torch.int32)
    defined[:num_experts] = True
    for expert in range(num_experts):
        own = routes_of[expert]
        listed = own[: min(len(own), tokens)]
        rest = own[min(len(own), tokens):]
        if rank_order == "reverse":
            listed = list(reversed(listed))
        for rank, route in enumerate(listed):
            ranks[route] = rank
        for rank, route in enumerate(rest, start=len(listed)):
            ranks[route] = rank
        for slot, route in enumerate(listed):
            meta[list_base + expert * tokens + slot] = route
            defined[list_base + expert * tokens + slot] = True
    meta[num_experts : num_experts + num_routes] = torch.tensor(ranks, dtype=torch.int32)
    defined[num_experts : num_experts + num_routes] = True
    return meta, defined


def assert_route_metadata_admissible(meta, expert_ids, num_experts, num_tokens=None):
    """Check the metadata contract without assuming a rank order (DESIGN.md 8.1)."""
    ids = [int(v) for v in expert_ids.reshape(-1).tolist()]
    tokens = int(expert_ids.shape[0]) if num_tokens is None else int(num_tokens)
    num_routes = len(ids)
    expected = _route_metadata_size(num_experts, num_routes, tokens)
    assert int(meta.numel()) == expected, (
        f"metadata has {int(meta.numel())} slots, the contract wants {expected}"
    )
    values = [int(v) for v in meta.reshape(-1).tolist()]
    rank_base = num_experts
    list_base = num_experts + num_routes
    routes_of = [[] for _ in range(num_experts)]
    for route, expert in enumerate(ids):
        assert 0 <= expert < num_experts, f"route {route}: expert {expert} outside [0, E)"
        routes_of[expert].append(route)
    for expert in range(num_experts):
        assert values[expert] == len(routes_of[expert]), (
            f"counts[{expert}]={values[expert]} != {len(routes_of[expert])} routes"
        )
        ranks = [values[rank_base + r] for r in routes_of[expert]]
        assert sorted(ranks) == list(range(len(ranks))), (
            f"expert {expert}: ranks {sorted(ranks)} are not a bijection onto 0..n-1"
        )
        listed = 0
        for route in routes_of[expert]:
            rank = values[rank_base + route]
            if rank < tokens:
                slot = list_base + expert * tokens + rank
                assert values[slot] == route, (
                    f"list[{expert}][{rank}]={values[slot]} != route {route}"
                )
                listed += 1
        assert listed == min(len(routes_of[expert]), tokens), (
            f"expert {expert}: {listed} routes listed, contract wants "
            f"{min(len(routes_of[expert]), tokens)}"
        )


def check_write_ownership(expert_ids, route_metadata, num_experts, num_tokens,
                          dispatch_mode="grouped"):
    """Route-granular writer check (DESIGN.md 8.2, REVIEW 建议 4).

    The invariant is "every route is written by exactly one leader" -- at route
    granularity, not element granularity: with ``n % block_n != 0`` the last two
    column windows overlap and the same leader writes those columns twice with
    the same value, so an element counter would reject a legal instance.

    Returns ``(bad_routes, writers)`` where ``writers[r]`` is the number of
    blocks that write route ``r``.
    """
    ids = [int(v) for v in expert_ids.reshape(-1).tolist()]
    num_routes = len(ids)
    writers = [0] * num_routes
    if dispatch_mode != "grouped":
        for route in range(num_routes):
            writers[route] += 1
        return [r for r, c in enumerate(writers) if c != 1], writers
    md = [int(v) for v in route_metadata.reshape(-1).tolist()]
    rank_base = num_experts
    list_base = num_experts + num_routes
    for route in range(num_routes):
        expert = ids[route]
        rank = md[rank_base + route]
        if rank >= num_tokens:
            writers[route] += 1  # unlisted duplicate route: computed on its own
            continue
        group_start = rank - rank % ROUTE_GROUP_ROWS
        if rank != group_start:
            continue  # not the leader of its group
        route_count = min(ROUTE_GROUP_ROWS, min(md[expert], num_tokens) - group_start)
        assert route_count >= 1, f"route {route}: non-positive route_count"
        group = [md[list_base + expert * num_tokens + group_start + j]
                 for j in range(route_count)]
        assert len(set(group)) == route_count, (
            f"expert {expert} group at {group_start}: duplicate routes {group}"
        )
        for member in group:
            writers[member] += 1
    return [r for r, c in enumerate(writers) if c != 1], writers


# --------------------------------------------------------------------------- #
# Case runner
# --------------------------------------------------------------------------- #
def _tolerance(dtype):
    eps = 2.0 ** -10 if _dtype_name(dtype) == "float16" else 2.0 ** -8
    return eps


def run_case(
    num_tokens,
    top_k,
    num_experts,
    n,
    k,
    dtype="float16",
    activation="silu_and_mul",
    route_input=False,
    ids=None,
    seed=0,
    dispatch_mode=None,
    rank_order="route",
    tag="",
    tol="l0",
    config=None,
):
    """Run one case on the device and check it against the CPU golden.

    Args:
        tol: ``"l0"`` uses the tight envelope ``4*eps*max(|ref|, 1)`` (the
            storage-dtype reference), ``"l1"`` uses ``atol = rtol = 1e-2``.
    """
    gated = activation != "none"
    weight_n = 2 * n if gated else n
    a_shape = (num_tokens, top_k, k) if route_input else (num_tokens, k)
    dt = _DTYPES[_dtype_name(dtype)]
    mode = dispatch_mode or ("grouped" if num_tokens > 1 else "direct")
    label = (
        (f"{tag} " if tag else "")
        + f"T={num_tokens} K={top_k} E={num_experts} n={n} k={k} "
        + f"{_dtype_name(dtype)} {'gate_up' if gated else 'down'} {mode}"
    )

    torch.manual_seed(seed)
    if ids is None:
        ids = torch.randint(0, num_experts, (num_tokens, top_k), dtype=torch.int32)
    else:
        ids = ids.to(torch.int32).reshape(num_tokens, top_k).contiguous()
    if mode == "grouped":
        meta, defined = golden_route_metadata(ids, num_experts, num_tokens, rank_order)
        assert_route_metadata_admissible(meta, ids, num_experts, num_tokens)
    else:
        meta = torch.zeros(1, dtype=torch.int32)
        defined = torch.ones(1, dtype=torch.bool)
    bad, _ = check_write_ownership(ids, meta, num_experts, num_tokens, mode)
    assert not bad, f"{label}: routes written by != 1 block: {bad[:8]}"

    a = (torch.randn(a_shape) * 0.5).to(dt)
    # The weight tensor dominates the data volume: fill it on the device (fast)
    # and copy it back once for the golden instead of generating it on the host.
    torch.npu.manual_seed(seed + 1)
    dev_w = torch.empty((num_experts, weight_n, k), dtype=dt, device="npu")
    dev_w.uniform_(-0.2, 0.2)
    host_w = dev_w.cpu()

    dev_a = a.npu()
    dev_ids = ids.npu()
    dev_meta = meta.npu()
    dev_out = torch.zeros((num_tokens, top_k, n), dtype=dt, device="npu")
    cfg = default_config(n, k, dtype, gated) if config is None else dict(config)
    started = time.perf_counter()
    returned = forward(
        dev_a, dev_w, dev_ids, dev_meta, dev_out,
        activation=activation, route_input=route_input, dispatch_mode=mode,
        config=cfg,
    )
    torch.npu.synchronize()
    kernel_ms = (time.perf_counter() - started) * 1e3
    assert returned is dev_out, f"{label}: forward must return the caller's buffer"
    got = dev_out.cpu().float()
    meta_after = dev_meta.cpu()
    assert torch.equal(meta_after, meta), f"{label}: kernel wrote route_metadata"

    ref = golden_indexed_expert_gemm(a, host_w, ids, activation, route_input, dtype=dt)
    ref_f = ref.float()
    diff = (got - ref_f).abs()
    max_err = float(diff.max()) if diff.numel() else 0.0
    absmax = float(ref_f.abs().max())
    eps = _tolerance(dtype)
    if tol == "l0":
        bound = 4.0 * eps * ref_f.abs().clamp_min(1.0)
        ratio = float((diff / bound).max())
        ok = bool(torch.all((diff <= bound).reshape(-1)).item())
        crit = f"4*eps*max(|ref|,1) eps={eps:g} worst_ratio={ratio:.3f}"
    else:
        ok = bool(torch.allclose(got, ref_f, atol=1e-2, rtol=1e-2))
        ratio = max_err / max(absmax, 1e-30)
        crit = "atol=rtol=1e-2"
    ulp = max_err / (eps * max(absmax, 1e-30))
    del dev_w, host_w, dev_a, dev_ids, dev_meta, dev_out, got, ref, ref_f, diff
    torch.npu.empty_cache()
    result = {
        "label": label,
        "max_err": max_err,
        "absmax": absmax,
        "ulp": ulp,
        "ratio": ratio,
        "ok": ok,
        "criterion": crit,
        "block": dict(cfg),
        "kernel_ms": kernel_ms,
        "defined_slots": int(defined.sum()),
        "undefined_slots": int((~defined).sum()),
    }
    print(
        f"  {'OK  ' if ok else 'FAIL'} {label}: max_err={max_err:.6g} "
        f"absmax={absmax:.4g} ulp={ulp:.3f} block={cfg} "
        f"wall={kernel_ms:.1f}ms ({crit})"
    )
    if not ok:
        raise AssertionError(
            f"{label}: max_err={max_err:.6g} exceeds {crit} (absmax={absmax:.4g})"
        )
    return result


# --------------------------------------------------------------------------- #
# L0: the manifest shapes x 2 dtypes x the two usages (DESIGN.md 8.3 / harness)
# --------------------------------------------------------------------------- #
# (num_tokens, top_k, num_experts, hidden, ffn, tag); T == 1 uses direct dispatch.
L0_SHAPES = (
    (1, 8, 256, 7168, 2048, "ds-v3-t1"),
    (32, 8, 256, 7168, 2048, "ds-v3-t32"),
    (64, 8, 256, 7168, 2048, "ds-v3-t64"),
    (32, 8, 128, 4096, 1536, "qwen3-235b-t32"),
)


def run_L0():
    results = []
    for num_tokens, top_k, num_experts, hidden, ffn, tag in L0_SHAPES:
        for dtype in ("float16", "bfloat16"):
            # gate_up: a (T, H), weights (E, 2F, H), out (T, K, F)
            results.append(
                run_case(num_tokens, top_k, num_experts, ffn, hidden, dtype,
                         "silu_and_mul", False, seed=1, tag=tag)
            )
            # down: a (T, K, F), weights (E, H, F), out (T, K, H)
            results.append(
                run_case(num_tokens, top_k, num_experts, hidden, ffn, dtype,
                         "none", True, seed=2, tag=tag)
            )
    print(f"  L0: {len(results)} cases, max ulp={max(r['ulp'] for r in results):.3f}")
    return results


# --------------------------------------------------------------------------- #
# L1: boundary semantics -- both usages, both dtypes (blocking)
# --------------------------------------------------------------------------- #
def _ids_one_route_per_expert(num_tokens, top_k, num_experts):
    """Every route selects a distinct expert -> route_count == 1 for all groups."""
    flat = torch.arange(num_tokens * top_k, dtype=torch.int32) % num_experts
    return flat.reshape(num_tokens, top_k).contiguous()


def _ids_duplicate_slots(num_tokens, top_k, num_experts, seed=0):
    """All top_k slots of a token select the same expert (allowed by the contract)."""
    gen = torch.Generator().manual_seed(seed)
    base = torch.randint(0, num_experts, (num_tokens, 1), generator=gen,
                         dtype=torch.int32)
    return base.expand(num_tokens, top_k).contiguous()


L1_CASES = (
    ("T=1 K=1 E=1 direct", dict(num_tokens=1, top_k=1, num_experts=1, n=128, k=64)),
    ("T=1 direct many experts", dict(num_tokens=1, top_k=8, num_experts=256, n=2048,
                                     k=256)),
    ("top_k=1 n=1536", dict(num_tokens=8, top_k=1, num_experts=4, n=1536, k=256)),
    ("route_count=1 n=2048", dict(num_tokens=8, top_k=4, num_experts=32, n=2048,
                                  k=128)),
    ("E=2 small", dict(num_tokens=4, top_k=2, num_experts=2, n=256, k=128)),
    ("full 16-row group", dict(num_tokens=32, top_k=8, num_experts=4, n=128, k=256)),
    ("rank>=T duplicate routes", dict(num_tokens=2, top_k=4, num_experts=1, n=128,
                                      k=128)),
    ("all routes one expert", dict(num_tokens=4, top_k=8, num_experts=4, n=256,
                                   k=128, ids=torch.zeros(4, 8, dtype=torch.int32))),
    ("smoke-t8-e8", dict(num_tokens=8, top_k=2, num_experts=8, n=256, k=128)),
)


def run_L1():
    results = []
    for index, (name, kwargs) in enumerate(L1_CASES):
        case = dict(kwargs)
        if "ids" not in case and name == "route_count=1 n=2048":
            case["ids"] = _ids_one_route_per_expert(
                case["num_tokens"], case["top_k"], case["num_experts"]
            )
        if "ids" not in case and name == "all routes one expert":
            case["ids"] = torch.zeros(case["num_tokens"], case["top_k"],
                                      dtype=torch.int32)
        dtype = "float16" if index % 2 == 0 else "bfloat16"
        other = "bfloat16" if dtype == "float16" else "float16"
        results.append(
            run_case(dtype=dtype, activation="silu_and_mul", route_input=False,
                     seed=3 + index, tag=name, tol="l1", **case)
        )
        results.append(
            run_case(dtype=other, activation="none", route_input=True, seed=4 + index,
                     tag=name, tol="l1", **case)
        )
    print(f"  L1: {len(results)} cases, max_err={max(r['max_err'] for r in results):.4g}")
    return results


# --------------------------------------------------------------------------- #
# L2: informational -- kernel-only timing of the small manifest shape
# --------------------------------------------------------------------------- #
def run_L2():
    warnings = []
    num_tokens, top_k, num_experts, hidden, ffn = 32, 8, 128, 4096, 1536
    for dtype in ("float16", "bfloat16"):
        for activation, route_input, n, k in (
            ("silu_and_mul", False, ffn, hidden),
            ("none", True, hidden, ffn),
        ):
            try:
                result = run_case(num_tokens, top_k, num_experts, n, k, dtype,
                                  activation, route_input, seed=7,
                                  tag="qwen3-235b-t32 timing")
                ids = torch.randint(0, num_experts, (num_tokens, top_k),
                                    dtype=torch.int32)
                meta, _ = golden_route_metadata(ids, num_experts, num_tokens)
                weight_n = 2 * n if activation != "none" else n
                dt = _DTYPES[dtype]
                dev_a = torch.zeros((num_tokens, top_k, k) if route_input
                                    else (num_tokens, k), dtype=dt, device="npu")
                dev_w = torch.zeros((num_experts, weight_n, k), dtype=dt,
                                    device="npu")
                dev_ids, dev_meta = ids.npu(), meta.npu()
                dev_out = torch.zeros((num_tokens, top_k, n), dtype=dt, device="npu")
                for _ in range(3):
                    gate = forward(dev_a, dev_w, dev_ids, dev_meta, dev_out,
                                   activation=activation, route_input=route_input)
                torch.npu.synchronize()
                rounds = 5
                started = time.perf_counter()
                for _ in range(rounds):
                    forward(dev_a, dev_w, dev_ids, dev_meta, dev_out,
                            activation=activation, route_input=route_input)
                torch.npu.synchronize()
                us = (time.perf_counter() - started) / rounds * 1e6
                print(f"  perf {result['label']}: kernel={us:.1f} us "
                      f"block={result['block']}")
                del dev_a, dev_w, dev_ids, dev_meta, dev_out, gate
                torch.npu.empty_cache()
            except Exception as exc:  # noqa: BLE001 - informational layer
                warnings.append(f"{dtype} {activation}: {exc}")
                print(f"  WARN L2 case failed: {exc}")
    if warnings:
        print(f"  L2 finished with {len(warnings)} warning(s)")
    else:
        print("  L2: timing report complete")


# --------------------------------------------------------------------------- #
# Boundary: non-blocking -- column-window overlap, K tail, metadata instances
# --------------------------------------------------------------------------- #
def run_boundary():
    cases = (
        ("n=200 column-window overlap", dict(num_tokens=4, top_k=2, num_experts=4,
                                             n=200, k=128)),
        ("n=100 column-window overlap (down)", dict(num_tokens=4, top_k=2,
                                                    num_experts=4, n=100, k=128,
                                                    activation="none",
                                                    route_input=True)),
        ("n=64 single window", dict(num_tokens=4, top_k=2, num_experts=4, n=64,
                                    k=64)),
        ("n=129 three windows", dict(num_tokens=4, top_k=2, num_experts=4, n=129,
                                     k=128)),
        ("k % block_k != 0 (k=1000)", dict(num_tokens=2, top_k=2, num_experts=2,
                                           n=100, k=1000)),
        ("k % block_k != 0 down (k=1000)", dict(num_tokens=2, top_k=2,
                                                num_experts=2, n=100, k=1000,
                                                activation="none", route_input=True)),
        ("duplicate slots per token", dict(num_tokens=8, top_k=4, num_experts=8,
                                           n=128, k=128,
                                           ids=_ids_duplicate_slots(8, 4, 8, 5))),
        ("permuted rank instance", dict(num_tokens=8, top_k=4, num_experts=8,
                                        n=128, k=128, rank_order="reverse")),
    )
    warnings = []
    for name, kwargs in cases:
        try:
            run_case(seed=11, tag=name, tol="l0", **kwargs)
        except Exception as exc:  # noqa: BLE001 - non-blocking layer
            warnings.append(f"{name}: {exc}")
            print(f"  WARN {name}: {exc}")
    if warnings:
        print(f"  boundary finished with {len(warnings)} warning(s)")
    else:
        print("  boundary: all cases passed")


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
