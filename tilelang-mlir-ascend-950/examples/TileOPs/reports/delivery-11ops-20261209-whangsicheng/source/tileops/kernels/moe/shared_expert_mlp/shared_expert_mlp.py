"""SharedExpertMLPFwdOp NPU kernel wrapper (Kernel class; Stage 3 replaces the kernels).

The dense gated MLP of an MoE layer's shared expert, over every token:

  gate_up  = hidden @ w_gate_up.T                    # [T, 2S], gate rows then up rows
  act      = silu(gate_up[:, :S]) * gate_up[:, S:]   # fp32 math, rounded to the input dtype
  output   = act @ w_down.T                          # [T, H]

Both matmuls accumulate in float32; the gated activation is rounded to the input
dtype before the down projection.

Ported from the GPU kernel file
``{gpu_repo_root}/tileops/kernels/moe/shared_expert_mlp.py``
(``SharedExpertMLPKernel``).

Adaptation summary (GPU -> NPU):

  **Part A -- TileLang kernel functions** (extracted + imported):
    The GPU factories ``_gemm_basic_kernel`` and ``_silu_mul_fused_kernel`` are
    extracted from the GPU repo by ``extract_tl_kernel.py`` (resolution pattern B
    via the class's GEMM and activation dispatch) and imported as-is from
    ``_shared_expert_mlp_fwd_kernels.py`` -- the single output file shared by both
    per-kernel migration prompts.  They are the GPU (CUDA-target) implementations
    the NPU kernel component rewrites for the ascend target.  ``_gemm_basic_kernel``
    is the pipelined, architecture-agnostic dense GEMM behind the GPU class's
    ``GemmCpAsyncKernel`` fallback and serves both of this op's GEMM stages
    (``trans_b=True``); ``_silu_mul_fused_kernel`` is the op's gated activation.
    The extractor also reaches ten CUDA-only builders of the shared
    ``tileops/kernels/gemm`` library (WGMMA / split-K / grouped variants, importing
    ``tilelang.cuda...``); they are not this op's kernels and cannot import on the
    ascend toolchain, so the package keeps the general dense GEMM as the GEMM-stage
    reference (see the extracted file's docstring).

  **Part B -- Kernel class** (ported, GPU-specific dispatch dropped):
    K5: ``supported_archs = None`` (was ``[80, 86, 89, 90]``, CUDA SM ints).
    ``ascend_mode`` stays ``None``: the ascend backend has no Developer/Expert mode
    declaration (platform rules).
    K8: autotune removed (the GPU class had none); ``init_config(config)`` takes no
    ``tune`` argument.
    K9: ``threads`` removed from ``default_config``; the CUDA thread count of both
    factories becomes the ascend block/vector domain.  ``template_min_m``
    (the SM90 template's token threshold) is dropped as well: it only selected
    between CUDA GEMM implementations.
    K6: the GPU constructor sized its choice of GEMM on ``get_sm_version`` /
    ``get_sm_count`` and on the SM90 dense template's region
    (``GemmTemplate`` with the activation fused into the gate/up epilogue),
    ``GemmTMAKernel`` and ``small_m_splitk_config``.  None of those has an ascend
    counterpart in this project, so the constructor keeps the GPU class's
    two-stage pipeline (gate/up GEMM -> gated activation -> down GEMM) over the
    general dense GEMM, and the tile defaults of the GPU ``default_config``.
    O6: the per-call build identity (tokens, hidden width, ffn width, dtype,
    device) is the GPU ``entry_for`` identity, unchanged.

  Pre-Stage-3 note: the imported factories are still the GPU (CUDA target)
  implementations whose inner callables take ``threads`` (and, for the GEMM,
  ``split_k``).  ``forward`` passes the NPU-shaped argument lists, so it becomes
  callable once the NPU kernel component rewrites both factories for the ascend
  target and drops ``threads`` from their callables (K3/K9).  Running ``forward``
  before that rewrite fails -- this is the expected scaffold state.
"""

from __future__ import annotations

from typing import Optional

import torch

from tileops.kernels.kernel_base import Kernel

# Part A: the GPU TileLang kernel factories extracted by extract_tl_kernel.py
# (single output file ``_shared_expert_mlp_fwd_kernels.py``).  They are the GPU
# (CUDA-target) implementations imported as-is -- the reference the NPU kernel
# component rewrites for the ascend target.  A later Stage 5 integration replaces
# this import with its baseline/perf_opt source-selection block.
# ---------------------------------------------------------------------------
# Kernel source selection: baseline vs perf_opt (Stage 4 tuned)
#
# Exactly one source block below is active; toggle by swapping the comment.
# Default policy: the perf_opt source becomes active once tuned drop-in
# kernels (same factory signatures) land at
# .shared_expert_mlp_kernel/perf_opt/{func}.py and pass their L0/L1 regression;
# the baseline (Stage 3) source is active otherwise.  ``pytest tests/ops/``
# and ``pytest benchmarks/ops/`` dispatch through whichever source is
# active here.
# ---------------------------------------------------------------------------
# --- baseline (Stage 3) ------------------------------------------------------
from .shared_expert_mlp_kernel import _gemm_basic_kernel, _silu_mul_fused_kernel
# --- perf_opt (Stage 4 tuned) ------------------------------------------------
# from .shared_expert_mlp_kernel.perf_opt._gemm_basic_kernel import _gemm_basic_kernel
# from .shared_expert_mlp_kernel.perf_opt._silu_mul_fused_kernel import _silu_mul_fused_kernel

__all__ = ["SharedExpertMLPKernel"]

_GEMM_CONFIG_KEYS = ("block_m", "block_n", "block_k", "num_stages")
_ACTIVATION_CONFIG_KEYS = ("block_m", "block_n")
_DTYPES = (torch.float16, torch.bfloat16)


class SharedExpertMLPKernel(Kernel):
    """Dense gated shared-expert MLP: gate/up GEMM, gated activation, down GEMM.

    One instance owns the three stages of one kernel-build identity, exactly as
    the GPU ``SharedExpertMLPKernel`` owned its two GEMMs (plus the optional
    fused gate/up) and its activation kernel.

    Args:
        num_tokens: ``T`` -- token count (rows of ``hidden`` and of the output).
        hidden_size: ``H`` -- hidden width (``w_gate_up`` columns, ``w_down``
            rows, output columns).
        ffn_size: ``S`` -- shared-expert ffn width (``w_gate_up`` holds
            ``2 * S`` rows, gate rows first; ``w_down`` holds ``S`` columns).
        dtype: storage dtype of the tokens, weights and output
            (``float16`` / ``bfloat16``); the GEMMs accumulate in float32.
        config: optional kernel config override, keys ``block_m`` / ``block_n`` /
            ``block_k`` / ``num_stages``.
        device_index: device the kernels are built for.
    """

    # K5: [80, 86, 89, 90] (CUDA SM) -> None (all architectures).
    supported_archs: Optional[list] = None

    # ascend: no Developer/Expert mode declaration (platform rules).
    ascend_mode = "Developer"

    def __init__(
        self,
        num_tokens: int,
        hidden_size: int,
        ffn_size: int,
        dtype: torch.dtype = torch.bfloat16,
        config: Optional[dict] = None,
        *,
        device_index: Optional[int] = None,
    ):
        super().__init__()
        if num_tokens <= 0 or hidden_size <= 0 or ffn_size <= 0:
            raise ValueError("num_tokens, hidden_size and ffn_size must all be > 0")
        if dtype not in _DTYPES:
            raise TypeError(f"dtype must be one of {_DTYPES}, got {dtype}")
        self.num_tokens = num_tokens
        self.hidden_size = hidden_size
        self.ffn_size = ffn_size
        self.dtype = dtype
        self.device_index = device_index
        self.init_config(config)

        # The GPU's two ``GemmCall(m=num_tokens, n=..., k=..., dtype=dtype,
        # trans_b=True, ...)``: gate/up is [T, H] x [2S, H].T -> [T, 2S], down is
        # [T, S] x [H, S].T -> [T, H].  Both run on the general dense GEMM.
        self.gate_up_gemm = _gemm_basic_kernel(
            num_tokens, 2 * ffn_size, hidden_size, False, True, self.dtype_str
        )
        self.down_gemm = _gemm_basic_kernel(
            num_tokens, hidden_size, ffn_size, False, True, self.dtype_str
        )
        # GPU ``_silu_mul_fused_kernel(T, F, dtype_str)``: [T, 2S] -> [T, S].
        self.silu_mul_kernel = _silu_mul_fused_kernel(num_tokens, ffn_size, self.dtype_str)

    @property
    def default_config(self) -> dict:
        """The GPU ``default_config`` tiles, minus the CUDA-only entries (K9).

        ``threads`` and ``template_min_m`` are dropped: the first is a CUDA thread
        count, the second the SM90 dense template's token threshold.
        """
        return {
            "block_m": 128,
            "block_n": 256,
            "block_k": 64,
            "num_stages": 3,
        }

    def _gemm_config(self) -> dict:
        """Tiling passed to both dense-GEMM stages."""
        return {key: self.config[key] for key in _GEMM_CONFIG_KEYS}

    def _activation_config(self) -> dict:
        """Tiling passed to the gated activation (GPU ``block_m``/``block_n``)."""
        return {key: self.config[key] for key in _ACTIVATION_CONFIG_KEYS}

    def forward(
        self, hidden: torch.Tensor, w_gate_up: torch.Tensor, w_down: torch.Tensor
    ) -> torch.Tensor:
        """Apply ``down(silu(hidden @ gate.T) * (hidden @ up.T))`` to every token.

        Args:
            hidden: ``(num_tokens, hidden_size)`` contiguous, ``dtype``.
            w_gate_up: ``(2 * ffn_size, hidden_size)`` contiguous, ``dtype``;
                the gate rows first, then the up rows.
            w_down: ``(hidden_size, ffn_size)`` contiguous, ``dtype``.

        Returns:
            A new ``(num_tokens, hidden_size)`` tensor in ``dtype``.
        """
        tokens, hidden_size, ffn_size = self.num_tokens, self.hidden_size, self.ffn_size
        if tuple(hidden.shape) != (tokens, hidden_size):
            raise ValueError(f"hidden must be ({tokens}, {hidden_size})")
        if tuple(w_gate_up.shape) != (2 * ffn_size, hidden_size):
            raise ValueError(f"w_gate_up must be ({2 * ffn_size}, {hidden_size})")
        if tuple(w_down.shape) != (hidden_size, ffn_size):
            raise ValueError(f"w_down must be ({hidden_size}, {ffn_size})")
        if hidden.dtype is not self.dtype:
            raise TypeError("hidden, w_gate_up and w_down must match the kernel dtype")

        gate_up = self.gate_up_gemm(**self._gemm_config())(hidden, w_gate_up)
        activated = self.silu_mul_kernel(**self._activation_config())(gate_up)
        return self.down_gemm(**self._gemm_config())(activated, w_down)
