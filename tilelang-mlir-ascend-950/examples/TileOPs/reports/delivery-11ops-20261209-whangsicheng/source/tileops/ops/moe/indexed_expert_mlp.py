"""Indexed small-route expert MLP operator (NPU).

Each of the ``T * K`` routes is a row of its expert's gate/up and down GEMM,
dispatched per route rather than per expert segment: routes that share an expert
are grouped, and only the leader copies that expert's weights, so the minimum
DRAM traffic the roofline prices is one read per distinct expert.

  gate_up    = hidden_states[token] @ w_gate_up[expert].T   # gate rows, then up
  hidden_row = silu(gate_up[:F]) * gate_up[F:]             # fp32 accumulation
  down       = hidden_row @ w_down[expert].T
  output     = routed_scaling_factor * sum_k topk_weights[token, k] * down_k

Adaptation from GPU (TileOPs) to NPU:

- ``forward``: ``backend.is_device_tensor(x)`` device checks instead of
  ``x.is_cuda`` (O1); no hard-coded ``"cuda"`` (O2).
- ``tune`` parameter removed (O3); the kernel constructor takes
  ``(num_tokens, num_experts, top_k, hidden_size, ffn_size, dtype,
  routed_scaling_factor, config=None, device_index=None)``.
- ``from tileops.utils import get_sm_version`` / ``register_instance`` are not
  used (O4/O5); the only device surface is :func:`get_device_backend`.
- The GPU's CallSpec-driven ``kernel_types`` / ``kernel_for`` dispatch (four
  Kernel classes selected per key) becomes one ``IndexedExpertMLPKernel`` in the
  kernel map plus a ``_kernel_cache`` keyed on the call extents, the NPU op
  convention (O6: the flow -- validate, allocate the route-major intermediates,
  dispatch route_stats -> gate_up -> down -> weighted_reduce -- is unchanged).
- ``eval_roofline``: the GPU
  ``tileops.perf.formulas.routed_expert_mlp_roofline`` re-implemented inline (the
  NPU project has no ``tileops.perf`` module; the arithmetic is
  device-agnostic and reads the last call's own ``topk_ids`` for the distinct
  experts the routing selected).
- ``forward`` returns the mutated ``output`` buffer.  The GPU op writes
  ``output`` in place and returns ``None``; returning the buffer lets
  ``TestBase.check`` and ``ManifestBenchmark`` consume the op without an
  out-of-band handle.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from tileops.device import get_device_backend
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.moe import IndexedExpertMLPKernel
from tileops.ops.op_base import Op

__all__ = ["IndexedExpertMLPFwdOp"]

_KERNEL_KEY = "indexed_expert_mlp"


class IndexedExpertMLPFwdOp(Op):
    """Route-major expert MLP with device-side reuse dispatch.

    Args:
        routed_scaling_factor: Scalar applied to the final reduced output.
        kernel_map: Optional override for kernel dispatch.
    """

    def __init__(
        self,
        routed_scaling_factor: float = 1.0,
        *,
        kernel_map: Optional[Dict[str, Kernel]] = None,
    ):
        if routed_scaling_factor <= 0:
            raise ValueError("routed_scaling_factor must be > 0")
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.dtype: Optional[torch.dtype] = None
        # The call facts the roofline prices, recorded by ``forward``.
        self._last_call: Optional[dict] = None
        self.dispatch_kernel(kernel_map)
        self._kernel_cache: Dict[tuple, Kernel] = {}
        self.kernel: Optional[Kernel] = None

    @property
    def default_kernel_map(self) -> Dict[str, Kernel]:
        """The single NPU kernel class that owns all four stages."""
        return {_KERNEL_KEY: IndexedExpertMLPKernel}

    # ------------------------------------------------------------------ #
    # validation
    # ------------------------------------------------------------------ #

    def _validate(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w_gate_up: torch.Tensor,
        w_down: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> None:
        """Check the routed-expert call contract (O1: device via the backend)."""
        backend = get_device_backend()
        for name, tensor in (
            ("output", output),
            ("hidden_states", hidden_states),
            ("w_gate_up", w_gate_up),
            ("w_down", w_down),
            ("topk_weights", topk_weights),
            ("topk_ids", topk_ids),
        ):
            if not backend.is_device_tensor(tensor):
                raise ValueError(f"{name} must be on the {backend.name} device")
        if topk_ids.dim() != 2:
            raise ValueError("topk_ids must be 2-D [T, K]")
        if topk_weights.shape != topk_ids.shape:
            raise ValueError("topk_weights must have the same [T, K] shape as topk_ids")
        if topk_weights.dtype is not torch.float32:
            raise TypeError("topk_weights must be float32")
        if topk_ids.dtype is not torch.int32:
            raise TypeError("topk_ids must be int32")
        if w_gate_up.dim() != 3 or w_down.dim() != 3:
            raise ValueError("w_gate_up and w_down must be 3-D")
        num_tokens, top_k = topk_ids.shape
        num_experts, gate_up_rows, hidden_1 = w_gate_up.shape
        down_experts, hidden_2, ffn_1 = w_down.shape
        if gate_up_rows % 2 != 0:
            raise ValueError("w_gate_up must have 2 * F rows per expert")
        ffn_size = gate_up_rows // 2
        hidden_size = hidden_1
        if (
            down_experts != num_experts
            or hidden_2 != hidden_size
            or ffn_1 != ffn_size
        ):
            raise ValueError(
                "w_down must be [E, H, F] matching w_gate_up's [E, 2 * F, H]"
            )
        if tuple(hidden_states.shape) != (num_tokens, hidden_size):
            raise ValueError("hidden_states must be [T, H]")
        if tuple(output.shape) != (num_tokens, hidden_size):
            raise ValueError("output must be [T, H]")
        if hidden_states.dtype != w_gate_up.dtype or hidden_states.dtype != w_down.dtype:
            raise TypeError("hidden_states, w_gate_up and w_down must share one dtype")
        if output.dtype is not hidden_states.dtype:
            raise TypeError("output must match hidden_states' dtype")
        if num_tokens <= 0 or top_k <= 0 or hidden_size <= 0 or ffn_size <= 0:
            raise ValueError("T, K, H and F must all be > 0")
        if int(topk_ids.min()) < 0 or int(topk_ids.max()) >= num_experts:
            raise ValueError(f"topk_ids must lie in [0, {num_experts})")

    # ------------------------------------------------------------------ #
    # kernel dispatch
    # ------------------------------------------------------------------ #

    def _get_or_create_kernel(
        self,
        num_tokens: int,
        num_experts: int,
        top_k: int,
        hidden_size: int,
        ffn_size: int,
        dtype: torch.dtype,
        device_index: Optional[int],
    ) -> Kernel:
        """One kernel build per route extents, widths, dtype, scale and device."""
        key = (
            num_tokens,
            num_experts,
            top_k,
            hidden_size,
            ffn_size,
            dtype,
            self.routed_scaling_factor,
            device_index,
        )
        if key not in self._kernel_cache:
            self._kernel_cache[key] = self.kernel_map[_KERNEL_KEY](
                num_tokens,
                num_experts,
                top_k,
                hidden_size,
                ffn_size,
                dtype,
                self.routed_scaling_factor,
                device_index=device_index,
            )
        return self._kernel_cache[key]

    # ------------------------------------------------------------------ #
    # forward / roofline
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

        Args:
            output: (T, H) output buffer, written in place, same dtype as
                ``hidden_states``.
            hidden_states: (T, H) tokens.
            w_gate_up: (E, 2 * F, H) per-expert gate/up weights (gate rows first).
            w_down: (E, H, F) per-expert down weights.
            topk_weights: (T, K) float32 routing weights.
            topk_ids: (T, K) int32 expert indices in [0, E).

        Returns:
            (T, H) — ``output``.
        """
        self._validate(
            output, hidden_states, w_gate_up, w_down, topk_weights, topk_ids
        )
        num_tokens, top_k = topk_ids.shape
        num_experts, gate_up_rows, hidden_size = w_gate_up.shape
        ffn_size = gate_up_rows // 2
        device_index = hidden_states.device.index
        kernel = self._get_or_create_kernel(
            num_tokens,
            num_experts,
            top_k,
            hidden_size,
            ffn_size,
            hidden_states.dtype,
            device_index,
        )
        self.kernel = kernel
        self.dtype = hidden_states.dtype
        self._last_call = {
            "num_tokens": num_tokens,
            "top_k": top_k,
            "num_experts": num_experts,
            "hidden_size": hidden_size,
            "ffn_size": ffn_size,
            "dtype": hidden_states.dtype,
            "routed_scaling_factor": self.routed_scaling_factor,
            # GPU ``tileops.perf.formulas.routed_active_experts``: the distinct
            # experts this call's ``topk_ids`` selects.
            "active_experts": int(torch.unique(topk_ids).numel()),
        }
        return kernel(output, hidden_states, w_gate_up, w_down, topk_weights, topk_ids)

    def eval_roofline(self) -> tuple[int, int]:
        """Return ``(flops, bytes)`` for the last call this op ran.

        Ported verbatim (device-agnostic arithmetic) from the GPU repo's
        ``tileops.perf.formulas.routed_expert_mlp_roofline``: per route the expert
        MLP (gate/up ``6 * F * H``, the gated activation's 6 ops per gated
        element, down ``6 * F * H``) and the weighted combine (2 per hidden
        element), plus the scale per output element when
        ``routed_scaling_factor`` differs from one; the bytes are one read per
        expert the routing selected (``w_gate_up`` + ``w_down``), the tokens read
        and the output written, and the routing tensors moved once.
        """
        if self._last_call is None:
            raise RuntimeError(
                "IndexedExpertMLPFwdOp.eval_roofline() needs a call: the routed "
                "experts are data-dependent, so run forward() first."
            )
        call = self._last_call
        tokens = call["num_tokens"]
        top_k = call["top_k"]
        ffn = call["ffn_size"]
        hidden = call["hidden_size"]
        scale = call["routed_scaling_factor"]

        routes = tokens * top_k
        flops = routes * (6 * ffn * hidden + 6 * ffn + 2 * hidden)
        if scale != 1.0:
            flops += tokens * hidden

        elem_bytes = call["dtype"].itemsize
        # One expert's w_gate_up [2F, H] and w_down [H, F].
        nbytes = call["active_experts"] * (3 * ffn * hidden) * elem_bytes
        nbytes += 2 * tokens * hidden * elem_bytes  # tokens read, output written
        nbytes += tokens * top_k * 4 + tokens * top_k * 4  # topk_ids, topk_weights
        return int(flops), int(nbytes)
