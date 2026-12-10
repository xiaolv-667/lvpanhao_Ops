"""IndexedExpertMLPFwdOp NPU kernel wrapper (Kernel class; Stage 3 replaces the kernels).

Route-major small-M expert MLP: each of the ``T * K`` routes is one row of its
expert's gate/up and down GEMM, dispatched per route rather than per expert
segment.  Routes that share an expert are grouped through an on-device route
metadata pass, and only the leader of a group copies that expert's weights, so
the minimum DRAM traffic is one read per distinct expert.

  gate_up     = hidden_states[token] @ w_gate_up[expert].T      # gate rows, then up
  hidden_row  = silu(gate_up[:F]) * gate_up[F:]                # fp32 accumulation
  down        = hidden_row @ w_down[expert].T
  output      = routed_scaling_factor * sum_k topk_weights[token, k] * down_k

Ported from the GPU kernel file
``{gpu_repo_root}/tileops/kernels/moe/indexed_expert_gemm.py``, which declares
four Kernel classes (``IndexedRouteStatsKernel``,
``IndexedExpertGateUpKernel``, ``IndexedExpertDownKernel``,
``IndexedWeightedReduceKernel``; the two GEMM classes share the
``IndexedExpertGemmTemplate`` base).

Adaptation summary (GPU -> NPU):

  **Part A -- TileLang kernel functions** (extracted + imported):
    The GPU TileLang factories ``_route_stats``, ``_indexed_expert_gemm`` and
    ``_weighted_reduce`` are extracted from the GPU repo by
    ``extract_tl_kernel.py`` (resolution pattern B: three of the four kernel
    classes reach the two builders of ``IndexedExpertGemmTemplate``) and imported
    as-is from ``_indexed_expert_mlp_fwd_kernels.py`` -- the single output file
    shared by all per-kernel migration prompts for this op.  The shared helper
    ``_route_metadata_size`` is appended verbatim (the extractor drops plain
    helper functions) so the package is self-contained.  K1-K4 adaptations
    (decorator target, grid/sync semantics, ``threads`` removal, boundary-mask
    strategy) belong to the NPU kernel component.

  **Part B -- Kernel class** (ported, one class for the four GPU stages):
    The GPU's four Kernel classes are carried as four ``forward_*`` methods of a
    single ``IndexedExpertMLPKernel``.  The Stage 5 integrator
    (``integrate_kernel.py``) requires exactly one ``Kernel`` class in the
    wrapper file, and the four stages share one kernel-build identity (tokens,
    experts, top-k, widths, dtype) -- so the split into classes carries no
    information the constructor arguments do not already hold.  Per-stage
    validation, config heuristics and dispatch order are preserved verbatim:

      | GPU class                        | NPU method                      |
      | -------------------------------- | ------------------------------- |
      | ``IndexedRouteStatsKernel``      | ``forward_route_stats``         |
      | ``IndexedExpertGateUpKernel``    | ``forward_gate_up``             |
      | ``IndexedExpertDownKernel``      | ``forward_down``                |
      | ``IndexedWeightedReduceKernel``  | ``forward_weighted_reduce``     |

    K5: ``supported_archs = None`` (was ``[80, 86, 89, 90]``, CUDA SM ints).
    K6: ``get_shared_memory_optin(device_index)`` ->
        ``get_device_backend().shared_memory_budget(device_index)``.
    K8: autotune removed -- ``default_config`` is the GPU heuristic only,
        ``init_config(config)`` takes no ``tune`` argument.
    K9/K11: ``threads`` removed from every stage's config.  The two grid-stride
        passes collapse the GPU ``threads`` count into ``block_size``
        (``route_stats`` 128, ``weighted_reduce`` 256, as the GPU default);
        the two GEMM stages keep ``block_n`` / ``block_k`` / ``num_stages``.
    O6: the GPU Op allocated the route metadata and the two route-major
        intermediates from the call spec; with one kernel object owning all four
        stages, ``forward`` allocates them here and runs the same pipeline
        (route_stats -> gate_up -> down -> weighted_reduce).

  Pre-Stage-3 note: the imported factories are still the GPU (CUDA target)
  implementations whose inner callables take ``threads`` (GEMM stages also take
  ``num_stages``).  The dispatch below passes the NPU-shaped argument lists, so
  it becomes callable once the NPU kernel component rewrites the three factories
  for the ascend target and drops ``threads`` from their callables (K3/K9).
  Running ``forward`` before that rewrite fails -- this is the expected scaffold
  state.
"""

from __future__ import annotations

from typing import Optional

import torch

from tileops.kernels.kernel_base import Kernel

# Part A: the GPU TileLang kernel factories extracted by extract_tl_kernel.py
# (single output file ``_indexed_expert_mlp_fwd_kernels.py``).  They are the GPU
# (CUDA-target) implementations imported as-is -- the reference the NPU kernel
# component rewrites for the ascend target.  A later Stage 5 integration replaces
# this import with its baseline/perf_opt source-selection block.
# ---------------------------------------------------------------------------
# Kernel source selection: baseline vs perf_opt (Stage 4 tuned)
#
# Exactly one source block below is active; toggle by swapping the comment.
# Default policy: the perf_opt source becomes active once tuned drop-in
# kernels (same factory signatures) land at
# .indexed_expert_mlp_kernel/perf_opt/{func}.py and pass their L0/L1 regression;
# the baseline (Stage 3) source is active otherwise.  ``pytest tests/ops/``
# and ``pytest benchmarks/ops/`` dispatch through whichever source is
# active here.
# ---------------------------------------------------------------------------
# --- baseline (Stage 3) ------------------------------------------------------
# from .indexed_expert_mlp_kernel import _indexed_expert_gemm, _route_stats, _weighted_reduce
# --- perf_opt (Stage 4 tuned) ------------------------------------------------
from .indexed_expert_mlp_kernel.perf_opt._indexed_expert_gemm import _indexed_expert_gemm
from .indexed_expert_mlp_kernel.perf_opt._route_stats import _route_stats
from .indexed_expert_mlp_kernel.perf_opt._weighted_reduce import _weighted_reduce

# Stage 5 glue: the delivered GEMM factory validates its tiling against the
# ascend on-chip budgets (L1/L0A/L0B/L0C/UB) and raises when one does not fit,
# so the wrapper takes its per-specialization config from the same module
# instead of re-deriving the GPU-era shared-memory heuristic.  A Stage 4
# perf_opt drop-in must ship a same-named ``default_config`` for this line to
# follow the active source block.
from .indexed_expert_mlp_kernel.perf_opt._indexed_expert_gemm import default_config as _gemm_default_config

__all__ = ["IndexedExpertMLPKernel"]

# The GPU ``_indexed_expert_gemm`` pins the routed GEMM's row tile to 16
# (``block_m = 16`` inside the factory, not a config knob); the route-group
# metadata is laid out in groups of this height.
_ROUTE_GROUP_ROWS = 16


def _route_metadata_size(num_experts: int, num_routes: int, num_tokens: int) -> int:
    """Per-expert route counts, per-route ranks, then up to ``num_tokens`` routes per expert.

    The GPU ``_route_metadata_size`` arithmetic, duplicated here so the wrapper's
    validation does not depend on the Stage 5 per-function integration (whose
    generated package re-exports exactly the three extracted kernel functions).
    The extracted kernel file keeps its own copy for the kernels themselves.
    """
    return num_experts + num_routes + num_experts * num_tokens


class IndexedExpertMLPKernel(Kernel):
    """Route-indexed small-M expert MLP: route stats, gate/up, down, weighted reduce.

    One instance owns all four stages of one kernel-build identity, so the
    constructor arguments are the GPU call's facts:

    Args:
        num_tokens: ``T`` — number of tokens.  ``T > 1`` selects the grouped
            dispatch (routes sharing an expert are computed as one group and the
            route-statistics pass runs); ``T == 1`` computes each route directly.
        num_experts: ``E`` — ``w_gate_up`` / ``w_down`` first axis.
        top_k: ``K`` — routes per token.
        hidden_size: ``H`` — hidden width.
        ffn_size: ``F`` — ffn width (``w_gate_up`` has ``2 * F`` rows per expert).
        dtype: storage dtype of ``hidden_states`` / weights / ``output``.
        routed_scaling_factor: scalar baked into the reduce stage.
        config: optional per-stage config override, keyed by stage
            (``route_stats`` / ``gate_up`` / ``down`` / ``weighted_reduce``).
        device_index: device the kernels are built for.

    NPU adaptations:
        K5: ``supported_archs = None`` (all architectures).
        ``ascend_mode`` stays ``None``: the ascend backend has no
        Developer/Expert mode declaration (platform rules).
    """

    # ascend: no Developer/Expert mode declaration (platform rules).
    ascend_mode = "Developer"

    # K5: [80, 86, 89, 90] (CUDA SM) -> None (all architectures).
    supported_archs: Optional[list] = None

    def __init__(
        self,
        num_tokens: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        ffn_size: int,
        dtype: torch.dtype,
        routed_scaling_factor: float = 1.0,
        config: Optional[dict] = None,
        device_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.num_tokens = num_tokens
        self.num_experts = num_experts
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.ffn_size = ffn_size
        self.dtype = dtype
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.device_index = device_index

        # GPU ``IndexedExpertCall.grouped_dispatch``: several tokens make groups
        # worth describing; one token has one route per expert at most, so each
        # GEMM computes its own route and no metadata is produced.
        self.grouped_dispatch = num_tokens > 1
        self.dispatch_mode = "grouped" if self.grouped_dispatch else "direct"

        self.route_stats_kernel = _route_stats(num_tokens, top_k, num_experts)
        self.gate_up_kernel = _indexed_expert_gemm(
            num_tokens,
            top_k,
            num_experts,
            ffn_size,
            hidden_size,
            self.dtype_str,
            "silu_and_mul",
            False,
            self.dispatch_mode,
        )
        self.down_kernel = _indexed_expert_gemm(
            num_tokens,
            top_k,
            num_experts,
            hidden_size,
            ffn_size,
            self.dtype_str,
            "none",
            True,
            self.dispatch_mode,
        )
        self.weighted_reduce_kernel = _weighted_reduce(
            num_tokens,
            top_k,
            hidden_size,
            self.dtype_str,
            self.routed_scaling_factor,
        )
        self.init_config(config)

    # ------------------------------------------------------------------ #
    # config (K6/K8/K9/K11)
    # ------------------------------------------------------------------ #

    def _route_stats_config(self) -> dict:
        """Route statistics pass: no tiling knob.

        The delivered ``_route_stats`` factory bakes the expert partitioning
        (core count, experts per core) at build time from ``(T, K, E)``, so this
        entry is kept for the per-stage config surface only; the kernel is
        invoked without per-call keywords (K9: the GPU ``threads=128`` count is
        absorbed into the factory's own ``T.SimtVF(threads=128)``).
        """
        return {"block_size": 128}

    def _weighted_reduce_config(self) -> dict:
        """Weighted reduce: no tiling knob.

        The delivered ``_weighted_reduce`` factory plans ``block_h`` / tiles /
        cores from ``(T, K, H, dtype, scaling)`` at build time (K11: the GPU
        ``threads * npt`` product is absorbed into that plan); this entry is
        kept for the per-stage config surface only.
        """
        return {"block_size": 256}

    def _gemm_config(self, route_input: bool, gated: bool) -> dict:
        """The delivered ``_indexed_expert_gemm.default_config`` for this stage.

        Stage 3 replaced the GPU ``IndexedExpertGemmTemplate.default_config``
        with a tiling heuristic checked against the ascend L1/L0A/L0B/L0C/UB
        budgets (the factory asserts them), so the glue layer asks that module
        rather than re-deriving a budget the delivered kernel does not own.
        """
        n = self.ffn_size if gated else self.hidden_size
        k = self.hidden_size if gated else self.ffn_size
        return dict(_gemm_default_config(n, k, self.dtype_str, gated))

    @property
    def default_config(self) -> dict:
        """Per-stage heuristic config (K8: heuristic only, no autotune)."""
        return {
            "route_stats": self._route_stats_config(),
            "gate_up": self._gemm_config(route_input=False, gated=True),
            "down": self._gemm_config(route_input=True, gated=False),
            "weighted_reduce": self._weighted_reduce_config(),
        }

    # ------------------------------------------------------------------ #
    # pipeline
    # ------------------------------------------------------------------ #

    def forward(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w_gate_up: torch.Tensor,
        w_down: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Write the weighted and reduced expert result into ``output`` and return it.

        The GPU Op allocated the route metadata and the two route-major
        intermediates; with the four stages owned by this one kernel object the
        allocation happens here, and the dispatch order is unchanged.

        Args:
            output: contiguous ``(T, H)`` in ``dtype``; written in place.
            hidden_states: contiguous ``(T, H)`` in ``dtype``.
            w_gate_up: contiguous ``(E, 2 * F, H)`` in ``dtype`` (gate rows, then up).
            w_down: contiguous ``(E, H, F)`` in ``dtype``.
            topk_weights: contiguous float32 ``(T, K)``, the routing weights.
            topk_ids: contiguous int32 ``(T, K)``, each in ``[0, E)``.

        Returns:
            ``output``.
        """
        tokens, top_k = topk_ids.shape
        if tokens != self.num_tokens or top_k != self.top_k:
            raise ValueError(
                f"topk_ids must be ({self.num_tokens}, {self.top_k}), got "
                f"{tuple(topk_ids.shape)}"
            )

        metadata = None
        if self.grouped_dispatch:
            size = _route_metadata_size(
                self.num_experts, self.num_tokens * self.top_k, self.num_tokens
            )
            metadata = torch.empty(size, dtype=torch.int32, device=topk_ids.device)
            self.forward_route_stats(topk_ids, metadata)

        hidden_rows = hidden_states.new_empty(self.num_tokens, self.top_k, self.ffn_size)
        route_output = hidden_states.new_empty(self.num_tokens, self.top_k, self.hidden_size)
        self.forward_gate_up(hidden_states, w_gate_up, topk_ids, metadata, out=hidden_rows)
        self.forward_down(hidden_rows, w_down, topk_ids, metadata, out=route_output)
        self.forward_weighted_reduce(route_output, topk_weights, output)
        return output

    # ------------------------------------------------------------------ #
    # stage 1 -- route statistics (GPU IndexedRouteStatsKernel)
    # ------------------------------------------------------------------ #

    def forward_route_stats(self, expert_ids: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Describe same-expert route groups on device.

        Args:
            expert_ids: contiguous int32 ``(T, K)``.
            out: int32 buffer of ``_route_metadata_size(E, T * K, T)`` elements:
                per-expert route counts, each route's rank within its expert,
                then up to ``T`` routes listed per expert.

        Returns:
            ``out``.
        """
        expected = (self.num_tokens, self.top_k)
        if tuple(expert_ids.shape) != expected or expert_ids.dtype is not torch.int32:
            raise ValueError(f"expert_ids must be {expected} int32")
        size = _route_metadata_size(
            self.num_experts, self.num_tokens * self.top_k, self.num_tokens
        )
        if tuple(out.shape) != (size,) or out.dtype is not torch.int32:
            raise ValueError(f"out must be ({size},) int32")
        # The delivered factory returns the compiled kernel itself; it reads the
        # flattened route axis (T*K,) and has no per-call tiling knob.
        self.route_stats_kernel(expert_ids.reshape(-1), out)
        return out

    # ------------------------------------------------------------------ #
    # stages 2-3 -- the indexed GEMMs (GPU IndexedExpertGateUpKernel / DownKernel)
    # ------------------------------------------------------------------ #

    def _forward_indexed_gemm(
        self,
        stage: str,
        n: int,
        k: int,
        gated: bool,
        route_input: bool,
        a: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
        route_metadata: Optional[torch.Tensor],
        out: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """The GPU ``IndexedExpertGemmTemplate.forward`` validation + dispatch, shared by
        the gate/up and down stages."""
        expected_a = (
            (self.num_tokens, self.top_k, k) if route_input else (self.num_tokens, k)
        )
        expected_weight_n = 2 * n if gated else n
        if tuple(a.shape) != expected_a:
            raise ValueError(f"a must have shape {expected_a}")
        if tuple(weights.shape) != (self.num_experts, expected_weight_n, k):
            raise ValueError(
                f"weights must have shape {(self.num_experts, expected_weight_n, k)}"
            )
        if (
            tuple(expert_ids.shape) != (self.num_tokens, self.top_k)
            or expert_ids.dtype is not torch.int32
        ):
            raise ValueError("expert_ids must be [num_tokens, top_k] int32")
        if a.dtype is not self.dtype or weights.dtype is not self.dtype:
            raise TypeError("a and weights must match the kernel dtype")
        if route_metadata is None:
            if self.dispatch_mode == "grouped":
                raise ValueError("route_metadata is required for grouped dispatch")
            route_metadata = expert_ids.reshape(-1)[:1]
        expected_metadata = (
            _route_metadata_size(
                self.num_experts, self.num_tokens * self.top_k, self.num_tokens
            )
            if self.dispatch_mode == "grouped"
            else 1
        )
        if (
            tuple(route_metadata.shape) != (expected_metadata,)
            or route_metadata.dtype is not torch.int32
        ):
            raise ValueError(f"route_metadata must be ({expected_metadata},) int32")
        expected_out = (self.num_tokens, self.top_k, n)
        if out is None:
            out = a.new_empty(expected_out)
        if tuple(out.shape) != expected_out or out.dtype is not self.dtype:
            raise ValueError(f"out must be {expected_out} with dtype {self.dtype}")
        kernel = self.gate_up_kernel if gated else self.down_kernel
        kernel(**self.config[stage])(a, weights, expert_ids, route_metadata, out)
        return out

    def forward_gate_up(
        self,
        a: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
        route_metadata: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Project each token onto its routed experts and apply ``silu(gate) * up``.

        Args:
            a: contiguous ``(T, H)`` in ``dtype`` — one row per token.
            weights: contiguous ``(E, 2 * F, H)`` in ``dtype``, gate rows then up rows.
            expert_ids: contiguous int32 ``(T, K)``.
            route_metadata: what :meth:`forward_route_stats` wrote, passed exactly
                when the grouped dispatch runs (``T > 1``).
            out: optional ``(T, K, F)`` buffer in ``dtype``; ``None`` allocates one.

        Returns:
            ``(T, K, F)`` in ``dtype``.
        """
        return self._forward_indexed_gemm(
            "gate_up",
            self.ffn_size,
            self.hidden_size,
            True,
            False,
            a,
            weights,
            expert_ids,
            route_metadata,
            out,
        )

    def forward_down(
        self,
        a: torch.Tensor,
        weights: torch.Tensor,
        expert_ids: torch.Tensor,
        route_metadata: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Contract each route's activated hidden row with its expert's down projection.

        Args:
            a: contiguous ``(T, K, F)`` in ``dtype`` — the route axis is already
                materialized, one row per route.
            weights: contiguous ``(E, H, F)`` in ``dtype``.
            expert_ids: contiguous int32 ``(T, K)``.
            route_metadata: what :meth:`forward_route_stats` wrote, passed exactly
                when the grouped dispatch runs (``T > 1``).
            out: optional ``(T, K, H)`` buffer in ``dtype``; ``None`` allocates one.

        Returns:
            ``(T, K, H)`` in ``dtype``.
        """
        return self._forward_indexed_gemm(
            "down",
            self.hidden_size,
            self.ffn_size,
            False,
            True,
            a,
            weights,
            expert_ids,
            route_metadata,
            out,
        )

    # ------------------------------------------------------------------ #
    # stage 4 -- weighted reduce (GPU IndexedWeightedReduceKernel)
    # ------------------------------------------------------------------ #

    def forward_weighted_reduce(
        self,
        expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        """Apply routing weights and reduce the route-major expert output to tokens.

        The sum accumulates in float32 and is cast to ``dtype`` on the store,
        scaled by the op's ``routed_scaling_factor``.

        Args:
            expert_output: contiguous ``(T, K, H)`` in ``dtype``.
            topk_weights: contiguous float32 ``(T, K)``.
            output: contiguous ``(T, H)`` in ``dtype``, written in place.

        Returns:
            ``output``.
        """
        if tuple(expert_output.shape) != (self.num_tokens, self.top_k, self.hidden_size):
            raise ValueError("expert_output has the wrong shape")
        if tuple(topk_weights.shape) != (self.num_tokens, self.top_k):
            raise ValueError("topk_weights has the wrong shape")
        if tuple(output.shape) != (self.num_tokens, self.hidden_size):
            raise ValueError("output has the wrong shape")
        if expert_output.dtype is not self.dtype or output.dtype is not self.dtype:
            raise TypeError("expert_output and output must match the kernel dtype")
        if topk_weights.dtype is not torch.float32:
            raise TypeError("topk_weights must be float32")
        # The delivered factory returns the compiled kernel itself; its tile plan
        # is baked in at build time (no per-call tiling knob).
        self.weighted_reduce_kernel(expert_output, topk_weights, output)
        return output
