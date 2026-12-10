"""GQADenseFwdOp -- NPU kernel wrapper (Kernel classes; Stage 3 replaces the kernels).

Dense (contiguous BSHD) grouped-query attention forward::

    o = softmax(alpha * q @ k^T + mask) @ v    (B, S_q, H, D)

with ``alpha`` = ``sm_scale`` (default ``D ** -0.5``), a bottom-right-aligned
causal mask, optional left/right window bounds, an optional logit softcap, and an
optional fused rotation of Q at positions ``i + S_kv - S_q`` and of K at ``j``.
Accumulation is FP32; the output takes the input dtype.

Ported from the GPU kernel module
``{gpu_repo_root}/src/tileops/kernels/attention/gqa/dense.py``, which declares
two maintained regions:

* ``gqa_dense`` -> ``GQADenseWSKernel`` -- every contiguous call without a
  window (the FA3 warp-specialized pipeline);
* ``gqa_dense_sliding_window`` -> ``GQADenseSlidingWindowKernel`` -- the
  windowed region, one square ``S x S`` sequence.

Adaptation summary (GPU -> NPU):

  **Part A -- TileLang kernel functions** (extracted + imported):
    ``_gqa_dense_ws_kernel``, ``_gqa_dense_rope_qk_kernel`` and
    ``_gqa_sw_fwd_wgmma_pipelined_kernel`` are extracted from the GPU repo by
    ``extract_tl_kernel.py`` and imported as-is from ``_gpu_kernels.py`` (one
    output file, shared by all per-kernel migration prompts for this op).  They
    are the GPU (CUDA-target) implementations and the reference the NPU kernel
    component rewrites for the ascend target.  K1-K4 and K11 adaptations
    (decorator, grid/sync semantics, ``threads`` removal, boundary-mask
    strategy, ``threads * num_per_thread`` -> ``block_size`` for the
    elementwise RoPE kernel) belong to that component.

  **Part B -- Kernel classes + RoPE preprocessor** (ported):
    K5: ``supported_archs = None`` (was ``[90]``, a CUDA SM int -- both GPU
        classes are SM90 warp-specialized).  The GPU kernel roster around this
        op -- ``gqa_dense_prefill``, ``gqa_dense_decode``,
        ``gqa_dense_decode_bs1``, ``gqa_dense_decode_long_context`` and the FP8
        pair -- is CUDA regime/arch specialization, so NPU keeps the two
        maintained regions: the dense kernel serves every query length
        (``S_q == 1`` included) and the windowed kernel serves the windowed
        region, whose GPU form also requires ``S_q == S_kv``.
    K8: ``autotune_configs`` / ``autotune`` / ``tune`` removed -- heuristic
        config selection only, ``init_config(config)`` takes no ``tune``
        argument.  The GPU CallSpec selection hooks (``refusal``/``entry_for``)
        are CUDA-side kernel selection and are dropped as on the MLA port.
    K9: ``threads`` removed from ``default_config`` and from the factory call in
        ``forward``.

  ``ascend_mode`` stays ``None``: the ascend backend does not use the NPUIR
  Developer/Expert mode declaration.  The NPU re-implementation targets the
  platform's SIMD programming mode.

Until the NPU kernel component rewrites the extracted factories for the ascend
target, the imported functions are still the CUDA-target ones (whose tiling
callables take ``threads``); ``forward`` therefore cannot run.  The structure
(config selection, cache, RoPE stage, dispatch) is ported so it is ready once
the kernels are rewritten.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch

from tileops.device import get_device_backend
from tileops.kernels.kernel_base import Kernel

# Part A: the ascend SIMD kernel factories produced by the conductor pipeline
# (``examples/gqa_dense/{func}/{func}.py``) and copied into
# ``./gqa_dense_kernel/`` by ``integrate_kernel.py``.
# ---------------------------------------------------------------------------
# Kernel source selection: baseline vs perf_opt (Stage 4 tuned)
#
# Exactly one source block below is active; toggle by swapping the comment.
# Default policy: the perf_opt source becomes active once tuned drop-in
# kernels (same factory signatures) land at
# .gqa_dense_kernel/perf_opt/{func}.py and pass their L0/L1 regression;
# the baseline (Stage 3) source is active otherwise.  ``pytest tests/ops/``
# and ``pytest benchmarks/ops/`` dispatch through whichever source is
# active here.
# ---------------------------------------------------------------------------
# --- baseline (Stage 3) ------------------------------------------------------
# from .gqa_dense_kernel import (
#     _gqa_dense_rope_qk_kernel,
#     _gqa_dense_ws_kernel,
#     _gqa_sw_fwd_wgmma_pipelined_kernel,
# )

# --- perf_opt (Stage 4 tuned) ------------------------------------------------
from .gqa_dense_kernel.perf_opt._gqa_dense_rope_qk_kernel import _gqa_dense_rope_qk_kernel
from .gqa_dense_kernel.perf_opt._gqa_dense_ws_kernel import _gqa_dense_ws_kernel
from .gqa_dense_kernel.perf_opt._gqa_sw_fwd_wgmma_pipelined_kernel import _gqa_sw_fwd_wgmma_pipelined_kernel

__all__ = ["GQADenseSlidingWindowKernel", "GQADenseWSKernel"]


def _require_device_tensors(owner: str, **named: torch.Tensor) -> None:
    """Raise unless every named tensor already lives on the device backend.

    K6/O1: the GPU classes called ``Kernel._require_devices``; the device test
    on NPU goes through :func:`tileops.device.get_device_backend`.
    """
    backend = get_device_backend()
    for name, tensor in named.items():
        if not backend.is_device_tensor(tensor):
            raise ValueError(
                f"{owner} runs on {backend.name}; got {name} on {tensor.device}"
            )


class _DenseQKRoPEPreprocessor:
    """Rotate dense Q and K once before an attention implementation consumes them."""

    def __init__(
        self,
        batch: int,
        heads: int,
        heads_kv: int,
        seq_len_q: int,
        seq_len_kv: int,
        dim: int,
        max_position: int,
        rotary_dim: int,
        rope_layout: str,
        dtype: str,
        rope_dtype: Optional[str] = None,
    ) -> None:
        # K3/K11: ``threads`` / ``num_per_thread`` are left at the GPU defaults
        # here; the ascend rewrite of ``_gqa_dense_rope_qk_kernel`` collapses
        # them into a single ``block_size`` and drops them from the callable.
        self.kernel = _gqa_dense_rope_qk_kernel(
            batch,
            heads,
            heads_kv,
            seq_len_q,
            seq_len_kv,
            dim,
            max_position,
            rotary_dim,
            rope_layout,
            dtype,
            rope_dtype,
        )

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        rope_cos: Optional[torch.Tensor],
        rope_sin: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Rotate ``q`` and ``k``; the tables are required together."""
        if rope_cos is None or rope_sin is None:
            raise ValueError("fused RoPE requires rope_cos and rope_sin")
        q_rot, k_rot = self.kernel(q.reshape(-1), k.reshape(-1), rope_cos, rope_sin)
        return q_rot.reshape_as(q), k_rot.reshape_as(k)


def make_dense_qk_rope_preprocessor(
    *,
    fuse_rope: bool,
    batch: int,
    heads: int,
    heads_kv: int,
    seq_len_q: int,
    seq_len_kv: int,
    dim: int,
    max_position: int,
    rotary_dim: int,
    rope_layout: str,
    dtype: str,
    rope_dtype: Optional[str] = None,
) -> Optional[_DenseQKRoPEPreprocessor]:
    """Build the shared dense Q/K RoPE stage when requested."""
    if not fuse_rope:
        return None
    return _DenseQKRoPEPreprocessor(
        batch,
        heads,
        heads_kv,
        seq_len_q,
        seq_len_kv,
        dim,
        max_position,
        rotary_dim,
        rope_layout,
        dtype,
        rope_dtype,
    )


class _GQADenseKernelBase(Kernel):
    """Shared NPU adaptation surface of the two ``gqa_dense`` regions.

    Both Kernel classes below are one op's two maintained regions (K5) and are
    the same kind of ascend kernel: a SIMD ``T.SimtVF``/UB program with no
    architecture gate.  Declaring the two backend facts once here keeps them
    from drifting apart:

    - K5: ``supported_archs = None`` (all architectures; the GPU classes pinned
      the CUDA SM ``[90]``).
    - ``ascend_mode = "Developer"``: the mode the SelectedToolchain adapter's
      ``integration_mode`` derives from the integrated sources (they contain
      ``T.SimtVF``).  :meth:`Kernel.__call__` scopes ``TILELANG_ASCEND_MODE``
      around ``forward`` with it (CG-2026-0010).
    """

    # K5: [90] (CUDA SM) -> None (all architectures).
    supported_archs: Optional[list] = None
    ascend_mode = "Developer"


class GQADenseWSKernel(_GQADenseKernelBase):
    """Dense GQA forward kernel (contiguous BSHD, online softmax, no window).

    Serves the whole unwindowed contiguous region: any query length (``1``
    included), any ``S_q <= S_kv`` under the causal mask, with the score scale,
    the logit softcap and the fused Q/K rotation the call asks for.  The GPU
    form of this class is the SM90 two-consumer warp-specialized pipeline
    (``GQADenseWSKernel``, ``supported_archs = [90]``) and refuses the decode
    region, which the GPU routes to its decode kernels; NPU's ascend rewrite is
    a single general kernel, so the region check is dropped (K5, K8).

    NPU adaptations:

    - K5: ``supported_archs = None`` (all architectures; was ``[90]``).
    - K8: autotune and the CallSpec selection hooks removed; heuristic config
      selection only, ``init_config(config)`` takes no ``tune`` argument.
    - K9: ``threads`` absent from ``default_config`` and the dispatch.

    Args:
        batch: Batch size.
        heads: Number of query heads.
        heads_kv: Number of KV heads (``heads % heads_kv == 0``).
        seq_len_q: Query sequence length; the GPU program reads it at runtime
            (it is a dynamic extent) and this value only feeds the RoPE stage.
        seq_len_kv: KV sequence length (``>= seq_len_q`` when causal).
        dim: Head dimension.
        is_causal: Whether to apply the bottom-right-aligned causal mask.
        dtype: Input and output dtype (float16 or bfloat16).
        sm_scale: Score scale, or ``None`` for ``dim ** -0.5``.
        softcap: Logit softcap (``0.0`` disables it).
        config: Optional dict of tiling knobs.
        fuse_rope: Whether to rotate Q and K before the attention program.
        max_position: Rows of the RoPE tables.
        rotary_dim: Rotated width of each head (``0`` without ``fuse_rope``).
        rope_layout: ``"neox"`` or ``"interleaved"``.
        device_index: Device the program is built for.

    Raises:
        ValueError: ``heads % heads_kv != 0`` or causal with
            ``seq_len_q > seq_len_kv``.
    """

    def __init__(
        self,
        batch: int,
        heads: int,
        heads_kv: int,
        seq_len_q: int,
        seq_len_kv: int,
        dim: int,
        is_causal: bool,
        dtype: torch.dtype,
        sm_scale: Optional[float] = None,
        softcap: float = 0.0,
        config: Optional[dict] = None,
        *,
        fuse_rope: bool = False,
        max_position: int = 1,
        rotary_dim: int = 0,
        rope_layout: str = "neox",
        device_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        if heads_kv <= 0 or heads % heads_kv != 0:
            raise ValueError("heads must be divisible by heads_kv")
        if is_causal and seq_len_q > seq_len_kv:
            raise ValueError("causal prefill requires seq_len_q <= seq_len_kv")
        self.batch = batch
        self.heads = heads
        self.heads_kv = heads_kv
        self.seq_len_q = seq_len_q
        self.seq_len_kv = seq_len_kv
        self.dim = dim
        self.is_causal = is_causal
        self.dtype = dtype
        self.sm_scale = dim**-0.5 if sm_scale is None else sm_scale
        self.softcap = softcap
        self.device_index = device_index

        # Build the factory callable for this call shape.  No TileLang JIT
        # compilation happens here -- that happens when the returned program is
        # invoked inside ``forward``.  The imported function is the GPU
        # implementation; the NPU kernel component rewrites it for the ascend
        # target.
        # K3/S5: the ascend factory inserts the two static sequence lengths after
        # ``dim`` -- this toolchain has no verified dynamic-extent path, so the
        # call shape is part of the factory signature (DESIGN 0.2, 4.6).
        self.kernel = _gqa_dense_ws_kernel(
            batch,
            heads,
            heads_kv,
            dim,
            seq_len_q,
            seq_len_kv,
            is_causal,
            self.sm_scale,
            softcap,
            self.dtype_str,
        )
        self.rope = make_dense_qk_rope_preprocessor(
            fuse_rope=fuse_rope,
            batch=batch,
            heads=heads,
            heads_kv=heads_kv,
            seq_len_q=seq_len_q,
            seq_len_kv=seq_len_kv,
            dim=dim,
            max_position=max_position,
            rotary_dim=rotary_dim,
            rope_layout=rope_layout,
            dtype=self.dtype_str,
        )

        self.init_config(config)

    @property
    def default_config(self) -> Dict[str, Any]:
        """No tiling knob: the GPU factory carries its own defaults.

        The GPU program is built with ``block_M = 128``, ``block_N = 128``,
        ``nsK = 2``, ``nsV = 2`` and ``threads = 384`` as factory defaults and
        the GPU class reports ``{}`` here.  K9 drops ``threads``; the ascend
        rewrite fixes its own tile shape at trace time, so the NPU kernel
        component decides which knobs (if any) this dict carries.  Stage 4 tunes
        them.
        """
        return {}

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run the dense attention program; returns ``o`` shaped like ``q``.

        Args:
            q: ``(B, S_q, H, D)``.
            k: ``(B, S_kv, H_kv, D)``.
            v: ``(B, S_kv, H_kv, D)``.
            rope_cos: ``(max_position, rotary_dim // 2)``, passed exactly when
                the kernel was built with ``fuse_rope``.
            rope_sin: The same layout, passed together with ``rope_cos``.
        """
        _require_device_tensors(type(self).__name__, q=q, k=k, v=v)
        if self.rope is not None:
            q, k = self.rope(q, k, rope_cos, rope_sin)
        return self.kernel(q, k, v)


class GQADenseSlidingWindowKernel(_GQADenseKernelBase):
    """Dense sliding-window GQA forward kernel (BSHD, one square sequence).

    Same online-softmax attention as the dense kernel, over the keys a query row
    admits under the causal flag and the window bounds, on one square
    ``(B, S, H, D)`` Q/K/V call -- the windowed region's GPU form also requires
    ``S_q == S_kv``.  The GPU class is the SM90 pipelined kernel
    (``supported_archs = [90]``).

    NPU adaptations:

    - K5: ``supported_archs = None`` (all architectures; was ``[90]``).
    - K8: ``autotune_configs`` removed -- heuristic ``default_config`` only,
      ``init_config(config)`` takes no ``tune`` argument; the CallSpec selection
      hooks are dropped.
    - K9: ``threads`` removed from ``default_config`` and from the factory call
      in ``forward``.

    Args:
        batch: Batch size.
        heads: Number of query heads.
        heads_kv: Number of KV heads (``heads % heads_kv == 0``).
        seq_len: Sequence length shared by Q and KV.
        dim: Head dimension.
        is_causal: Whether to apply the causal mask.
        window_size_left: Keys admitted left of the query row, ``-1`` unlimited.
        window_size_right: Keys admitted right of it, ``-1`` unlimited.
        dtype: Input and output dtype (float16 or bfloat16).
        sm_scale: Score scale, or ``None`` for ``dim ** -0.5``.
        softcap: Logit softcap (``0.0`` disables it).
        config: Optional dict with ``block_m``, ``block_n``, ``num_stages``.
        fuse_rope: Whether to rotate Q and K before the attention program.
        max_position: Rows of the RoPE tables.
        rotary_dim: Rotated width of each head (``0`` without ``fuse_rope``).
        rope_layout: ``"neox"`` or ``"interleaved"``.
        device_index: Device the program is built for.

    Raises:
        ValueError: ``heads % heads_kv != 0``.
    """

    def __init__(
        self,
        batch: int,
        heads: int,
        heads_kv: int,
        seq_len: int,
        dim: int,
        is_causal: bool,
        window_size_left: int,
        window_size_right: int,
        dtype: torch.dtype,
        sm_scale: Optional[float] = None,
        softcap: float = 0.0,
        config: Optional[dict] = None,
        *,
        fuse_rope: bool = False,
        max_position: int = 1,
        rotary_dim: int = 0,
        rope_layout: str = "neox",
        device_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        if heads_kv <= 0 or heads % heads_kv != 0:
            raise ValueError("heads must be divisible by heads_kv")
        self.batch = batch
        self.heads = heads
        self.heads_kv = heads_kv
        self.seq_len = seq_len
        self.dim = dim
        self.is_causal = is_causal
        self.window_size_left = window_size_left
        self.window_size_right = window_size_right
        self.dtype = dtype
        self.sm_scale = dim**-0.5 if sm_scale is None else sm_scale
        self.softcap = softcap
        self.device_index = device_index
        self.rope = make_dense_qk_rope_preprocessor(
            fuse_rope=fuse_rope,
            batch=batch,
            heads=heads,
            heads_kv=heads_kv,
            seq_len_q=seq_len,
            seq_len_kv=seq_len,
            dim=dim,
            max_position=max_position,
            rotary_dim=rotary_dim,
            rope_layout=rope_layout,
            dtype=self.dtype_str,
        )

        # The outer factory returns the jitted tiling callable; the program is
        # bound in ``_build_program`` from ``self.config``.
        self.kernel = _gqa_sw_fwd_wgmma_pipelined_kernel(
            self.batch,
            self.heads,
            self.heads_kv,
            self.seq_len,
            self.dim,
            self.is_causal,
            self.window_size_left,
            self.window_size_right,
            self.sm_scale,
            self.softcap,
            self.dtype_str,
        )

        self.init_config(config)

    @property
    def default_config(self) -> Dict[str, Any]:
        """No tiling knob by default: the ascend factory's host cost model picks.

        DESIGN 9.1 risk 11: the GPU default (``block_m``/``block_n``/``num_stages``
        = 128/128/3) is a CUDA tile and would override the NPU cost model, so the
        wrapper reports ``{}`` and Stage 4 (``perf_opt``) can still pin a tile
        through ``config``.
        """
        return {}

    def _build_program(self) -> Any:
        """Bind the imported factory to the configured tile shape.

        DESIGN 9.1 risk 11: every knob is optional -- ``self.config.get(...)``
        returns ``None`` for an absent key, which the ascend tiling callable reads
        as "the host cost model chooses" (and accepts an explicit
        ``(block_m, block_n, num_stages)`` override from Stage 4).
        """
        return self.kernel(
            self.config.get("block_m"),
            self.config.get("block_n"),
            self.config.get("num_stages"),
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rope_cos: Optional[torch.Tensor] = None,
        rope_sin: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run the windowed program; returns ``o`` shaped like ``q``.

        The GPU program emits ``(output, lse)``; the op's contract is the output
        alone, so ``lse`` is dropped as in the GPU ``forward``.
        """
        _require_device_tensors(type(self).__name__, q=q, k=k, v=v)
        if self.rope is not None:
            q, k = self.rope(q, k, rope_cos, rope_sin)
        output, _ = self._build_program()(q, k, v)
        return output
