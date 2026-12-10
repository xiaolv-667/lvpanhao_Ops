"""MLAVarlenFwdOp — NPU kernel wrapper (Kernel class; Stage 3 replaces the kernel).

Packed variable-length MLA prefill forward, THD layout: the key of head ``h`` is
``k_nope[:, h] | k_pe`` with ``k_pe`` shared by every head, queries and keys are
the same tokens, and ``lse`` is returned in float32.

Ported from the GPU kernel class ``MLAVarlenPrefillFwdKernel``
(``{gpu_repo_root}/tileops/kernels/attention/mla/prefill_varlen.py``).

Adaptation summary (GPU -> NPU):

  **Part A — TileLang kernel functions** (extracted + imported):
    The GPU TileLang factory ``_mla_varlen_fwd_kernel`` is extracted from the GPU
    repo by ``extract_tl_kernel.py`` and imported as-is from
    ``_gpu_kernels.py`` (single output file, shared by all per-kernel migration
    prompts for this op).  It is the GPU (CUDA-target) implementation and the
    reference the NPU kernel component rewrites for the ascend target.
    K1-K4 adaptations (decorator, grid/sync semantics, ``threads`` removal,
    boundary-mask strategy) belong to that component.

  **Part B — Kernel class** (ported):
    K5: ``supported_archs = None`` (was ``[80, 89, 90]``, CUDA SM ints).
    K8: autotune removed — ``autotune_configs`` / ``autotune_supply_prog`` /
        ``refusal`` (a CallSpec-driven CUDA selection hook) are dropped;
        heuristic ``default_config`` only, ``init_config(config)`` takes no
        ``tune`` argument.
    K9: ``threads`` removed from ``default_config`` and from the factory call in
        ``forward`` (the GPU candidate list's ``256`` / ``128`` threads-per-block
        entries collapse away, keeping ``block_m`` / ``block_n`` / ``num_stages``).
    O6: the op-specific call shape still comes from the call itself (``T_q`` is
        dynamic), so the factory is built per ``(batch, heads, dim_nope, dim_pe,
        dim_v, dtype)`` by the Op's ``_get_or_create_kernel`` cache.

  **Scope note**: the GPU also declares ``mla_varlen_fwd_ws ->
  MLAVarlenPrefillWSFwdKernel`` (Hopper warp-specialized); NPU collapses to the
  architecture-generic kernel, so only ``mla_varlen_fwd`` is in the op's kernel
  map.

Until the NPU kernel component rewrites the extracted factory for the ascend
target, ``forward`` cannot run: the imported factory is still the CUDA-target one
(and still takes ``threads``).  ``_build_program`` reports that as pending Stage 3
work instead of a bare signature error.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple

import torch

from tileops.device import get_device_backend
from tileops.kernels.kernel_base import Kernel

# Part A: the GPU TileLang kernel factory extracted by extract_tl_kernel.py
# (single output file ``_gpu_kernels.py``).  It is the GPU (CUDA-target)
# implementation imported as-is -- the reference the NPU kernel component
# rewrites for the ascend target.  A later Stage 5 integration replaces this
# import with its baseline/perf_opt source-selection block.
# ---------------------------------------------------------------------------
# Kernel source selection: baseline vs perf_opt (Stage 4 tuned)
#
# Exactly one source block below is active; toggle by swapping the comment.
# Default policy: the perf_opt source becomes active once tuned drop-in
# kernels (same factory signatures) land at
# .mla_varlen_kernel/perf_opt/{func}.py and pass their L0/L1 regression;
# the baseline (Stage 3) source is active otherwise.  ``pytest tests/ops/``
# and ``pytest benchmarks/ops/`` dispatch through whichever source is
# active here.
# ---------------------------------------------------------------------------
# --- baseline (Stage 3) ------------------------------------------------------
# from .mla_varlen_kernel import _mla_varlen_fwd_kernel
# --- perf_opt (Stage 4 tuned) ------------------------------------------------
from .mla_varlen_kernel.perf_opt._mla_varlen_fwd_kernel import _mla_varlen_fwd_kernel

__all__ = ["MLAVarlenKernel"]


class MLAVarlenKernel(Kernel):
    """MLA varlen prefill forward kernel (THD packed requests, flash-attention style).

    Online-softmax attention over the packed request layout: the score of a query
    row against a key row is a ``dim_nope``-wide contraction against
    ``k_nope[:, h]`` plus a ``dim_pe``-wide one against the head-shared ``k_pe``,
    both accumulated into one tile.  Queries and keys are the same tokens, so one
    ``cu_seqlens`` describes both and the causal mask sits on the diagonal.

    NPU adaptations:

    - K5: ``supported_archs = None`` (all architectures).
    - K8: autotune removed; heuristic config selection only,
      ``init_config(config)`` takes no ``tune`` argument.
    - K9: ``threads`` removed from ``default_config`` and from the ``forward``
      dispatch.

    Args:
        batch: Requests the packing carries (``len(cu_seqlens) - 1``).
        heads: Query heads.
        dim_nope: Width of the key's per-head half.
        dim_pe: Width of the key's shared rope half.
        dim_v: Width of a value row.
        is_causal: Whether a query row reads only keys at or before its position.
        dtype: Input and output dtype (float16 or bfloat16).
        sm_scale: Score scale, or ``None`` for ``(dim_nope + dim_pe) ** -0.5``.
        config: Optional dict with ``block_m``, ``block_n``, ``num_stages``.
        device_index: Device the program is built for.
    """

    # K5: [80, 89, 90] (CUDA SM) -> None (all architectures).
    supported_archs: Optional[list] = None

    # The integrated kernel sources the packed-tiling schedule through
    # ``T.alloc_shared``-style buffers, which the ascend adapter classifies as
    # Developer mode; keep the declaration so a pre-integration call is scoped the
    # same way the integrated one will be.
    ascend_mode = "Developer"

    def __init__(
        self,
        batch: int,
        heads: int,
        dim_nope: int,
        dim_pe: int,
        dim_v: int,
        is_causal: bool,
        dtype: torch.dtype,
        sm_scale: Optional[float] = None,
        config: Optional[Dict[str, Any]] = None,
        *,
        device_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.batch = batch
        self.heads = heads
        self.dim_nope = dim_nope
        self.dim_pe = dim_pe
        self.dim_v = dim_v
        self.is_causal = is_causal
        self.dtype = dtype
        self.sm_scale = (dim_nope + dim_pe) ** -0.5 if sm_scale is None else sm_scale
        self.device_index = device_index

        # Build the factory callable for this call shape.  No TileLang JIT
        # compilation happens here -- that happens when the returned program is
        # invoked inside ``forward``.  The imported function is the GPU
        # implementation; the NPU kernel component rewrites it for the ascend
        # target.
        self.kernel = _mla_varlen_fwd_kernel(
            self.batch,
            self.heads,
            self.dim_nope,
            self.dim_pe,
            self.dim_v,
            self.is_causal,
            self.sm_scale,
            self.dtype_str,
        )

        self.init_config(config)

    @property
    def default_config(self) -> Dict[str, Any]:
        """Tiling config of the integrated Stage 3 kernel (DESIGN 5.2).

        K9: ``threads`` (a CUDA execution detail) is dropped; the GPU candidate
        ladder (``(128, 128, 2)``, ``(128, 64, 2)``, ``(64, 64, 2)``) has no NPU
        analogue -- the NPU kernel fixes ``block_m = 64`` (query rows per task)
        and ``block_n = 128`` (key rows per chunk, one vector width) at trace
        time and rejects any other pair, so the Stage 3 values are passed
        through here.  ``num_stages`` is not part of the SIMD schedule and is
        carried for signature compatibility only.  Stage 4 tunes these values.
        """
        return {"block_m": 64, "block_n": 128, "num_stages": 1}

    def _build_program(self) -> Callable:
        """Bind the imported factory to the configured tile shape.

        K3/K9: the NPU-shaped callable takes no ``threads``.  While the imported
        factory is still the GPU implementation (before the NPU kernel component
        rewrites it) that call raises ``TypeError``; report it as the pending
        Stage 3 re-implementation rather than a bare signature error.
        """
        try:
            return self.kernel(
                self.config["block_m"],
                self.config["block_n"],
                self.config["num_stages"],
            )
        except TypeError as exc:
            raise NotImplementedError(
                "MLAVarlenKernel.forward needs the NPU rewrite of "
                "_mla_varlen_fwd_kernel: the extracted factory is still the GPU "
                "(CUDA-target) implementation whose callable takes "
                "(block_m, block_n, num_stages, threads). Stage 3 reimplements it "
                "for the ascend target with the NPU-shaped signature."
            ) from exc

    def forward(
        self,
        q: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Attend each query row to the keys its own request's mask admits.

        Args:
            q: ``(total_tokens, heads, dim_nope + dim_pe)``.
            k_nope: ``(total_tokens, heads, dim_nope)``.
            k_pe: ``(total_tokens, dim_pe)``, one row per token for every head.
            v: ``(total_tokens, heads, dim_v)``.
            cu_seqlens: ``(batch + 1)`` packed request offsets.

        Returns:
            The ``(total_tokens, heads, dim_v)`` output and its float32
            ``(total_tokens, heads)`` log-sum-exp.
        """
        backend = get_device_backend()
        for name, tensor in (("q", q), ("k_nope", k_nope), ("k_pe", k_pe), ("v", v)):
            if not backend.is_device_tensor(tensor):
                raise ValueError(
                    f"{type(self).__name__} runs on {backend.name}; got {name} on "
                    f"{tensor.device}"
                )
        return self._build_program()(q, k_nope, k_pe, v, cu_seqlens)
