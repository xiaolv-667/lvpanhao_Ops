"""Mamba-2 State-Space Dual (SSD) recurrent decode (step) kernel (NPU-adapted).

A single decode step of the Mamba-2 SSM core: the recurrent state is advanced
in place and the output projection for the current token is read off it.

Math (for each b, h, p, n):

  g                = h // (n_heads // n_groups)
  dA[b, h, p, n]   = exp(dt[b, h, p] * A[h, p, n])
  dBx[b, h, p, n]  = dt[b, h, p] * B_in[b, g, n] * x[b, h, p]
  state[b,h,p,n]  <- dA[b,h,p,n] * state[b,h,p,n] + dBx[b,h,p,n]   (in place)
  y_out[b, h, p]   = sum_n  state[b, h, p, n] * C_in[b, g, n]

Inputs:
  A:      (n_heads, d_head, d_state)           float32 -- SSM decay parameter (A <= 0)
  dt:     (batch, n_heads, d_head)             float32 -- discretization step (post-softplus)
  x:      (batch, n_heads, d_head)             dtype   -- input features per head
  B_in:   (batch, n_groups, d_state)           dtype   -- SSM B matrix (per group)
  C_in:   (batch, n_groups, d_state)           dtype   -- SSM C matrix (per group)
  state:  (batch, n_heads, d_head, d_state)    float32 -- recurrent state (mutated in place)

Output:
  y_out:  (batch, n_heads, d_head)             float32

The skip connection (D * x) and the output gate (z * silu) are not fused here;
the caller applies them after this kernel.

Adaptation summary (GPU -> NPU):

  **Part A -- TileLang kernel functions** (extracted + imported):
    The GPU TileLang kernel factory (``_ssd_decode_kernel``) was extracted
    from the GPU repo via ``extract_tl_kernel.py`` (resolution pattern A, the
    class's ``self.kernel`` member) and is imported as-is.  It serves as the
    reference for the NPU kernel component to reimplement for the Ascend
    target.  K1-K4 adaptations (decorator/target, grid and sync semantics,
    ``threads`` removal, padding strategy) are handled by the NPU kernel
    component during re-implementation.

    ``_ssd_recurrent_ascend_reference.py`` in this package additionally holds
    verbatim copies of the GPU repo's own Ascend implementations of the same
    step (``_recurrent`` SIMT and ``_recurrent_simd`` SIMD) -- the performance
    baseline candidate #0 and porting drafts for the re-implementation.

  **Part B -- Kernel class** (fully ported):
    K5: ``supported_archs = None`` (was ``[80, 86, 89, 90]``).
    K6: no device shared-memory budget query exists in the GPU kernel class
        (the shared tile is a compile-time ``block_p * block_n`` scratch), so
        nothing had to be re-pointed at ``tileops.utils.tiling``.
    K7: the GPU source has no ``@torch.library.custom_op`` wrapper for this
        kernel (``forward`` calls the factory directly), so none is ported.
        That also keeps the in-place ``state`` update free of a
        ``mutates_args`` declaration.
    K8: ``autotune_configs`` removed; heuristic ``default_config`` only,
        ``init_config(config)`` takes no ``tune`` argument.
    K9: ``threads`` removed from ``default_config``, the factory dispatch and
        the ``forward`` call.  ``block_p`` / ``block_n`` are the remaining
        tiling parameters; the GPU ``threads == block_p * block_n``
        consistency check goes with it (the NPU 2D tile is not thread-based).

  **Platform note**: the Ascend toolchain does not use the NPUIR
  Developer/Expert mode declaration; ``ascend_mode`` stays ``None`` (the
  kernel-base default), matching the Stage 5 integration rule.

  Pre-Stage-3 note: the imported factory is still the GPU (CUDA target)
  implementation whose inner callable takes ``(block_p, block_n, threads)``.
  The dispatch below passes the NPU-shaped argument list (no ``threads``); it
  becomes callable once the NPU kernel component rewrites the factory for the
  Ascend target and drops ``threads`` from the callable signature (K3).
  Running ``forward`` before that rewrite fails -- this is the expected
  scaffold state.
"""

from typing import Optional

import torch

from tileops.kernels.kernel_base import Kernel

# Part A: GPU TileLang kernel factory extracted by extract_tl_kernel.py
# (pattern A) from {gpu_repo_root}/tileops/kernels/mamba/ssd_recurrent.py.
# ---------------------------------------------------------------------------
# Kernel source selection: baseline vs perf_opt (Stage 4 tuned)
#
# Exactly one source block below is active; toggle by swapping the comment.
# Default policy: the perf_opt source becomes active once tuned drop-in
# kernels (same factory signatures) land at
# .ssd_recurrent_kernel/perf_opt/{func}.py and pass their L0/L1 regression;
# the baseline (Stage 3) source is active otherwise.  ``pytest tests/ops/``
# and ``pytest benchmarks/ops/`` dispatch through whichever source is
# active here.
# ---------------------------------------------------------------------------
# --- baseline (Stage 3) ------------------------------------------------------
# from .ssd_recurrent_kernel import _ssd_decode_kernel

# ``pick_rows`` is the DESIGN 5.2 ROWS rule exported by the same integrated
# module (pure-Python helper, not a kernel); it is imported from that module
# file so the ROWS default always matches the integrated kernel's rule.
# from .ssd_recurrent_kernel._ssd_decode_kernel import pick_rows

# --- perf_opt (Stage 4 tuned) ------------------------------------------------
from .ssd_recurrent_kernel.perf_opt._ssd_decode_kernel import _ssd_decode_kernel
from .ssd_recurrent_kernel.perf_opt._ssd_decode_kernel import pick_rows

__all__ = ["SSDRecurrentFwdKernel"]


class SSDRecurrentFwdKernel(Kernel):
    """Mamba-2 SSD recurrent decode (step) kernel.

    Advances the caller-owned recurrent state by one token and returns the
    output projection for that token:

      g                = h // (n_heads // n_groups)
      dA[b, h, p, n]   = exp(dt[b, h, p] * A[h, p, n])
      state[b,h,p,n]  <- dA[b,h,p,n] * state[b,h,p,n]
                         + dt[b,h,p] * B_in[b,g,n] * x[b,h,p]
      y_out[b, h, p]   = sum_n  state[b, h, p, n] * C_in[b, g, n]

    Inputs:  A (n_heads, d_head, d_state), dt (batch, n_heads, d_head),
             x, B_in, C_in, state (mutated in place)
    Output:  y_out  (batch, n_heads, d_head), float32

    Matches the interface of the official Mamba-2 selective_state_update
    triton kernel (selective_state_update.py in mamba_ssm).

    NPU adaptations:
      K5: ``supported_archs = None`` (all architectures; the GPU pinned CUDA
          SM ints).
      K8: autotune removed -- heuristic config selection only;
          ``init_config(config)`` takes no ``tune`` argument.
      K9: ``threads`` removed from ``default_config`` and the ``forward``
          dispatch (GPU default was ``{"block_p", "block_n", "threads"}``).
    """

    # Ascend backend: no NPUIR Developer/Expert mode declaration.
    ascend_mode = None

    # K5: [80, 86, 89, 90] (CUDA SM) -> None (all architectures).
    supported_archs: Optional[list] = None

    # This backend's own capability, which may be narrower than the manifest
    # union the op enforces.
    SUPPORTED_DTYPES = (torch.float16, torch.bfloat16)

    def __init__(
        self,
        batch: int,
        n_heads: int,
        d_head: int,
        d_state: int,
        n_groups: int = 1,
        dtype: torch.dtype = torch.float16,
        config: Optional[dict] = None,
        device_index: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.batch = batch
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_state = d_state
        self.n_groups = n_groups
        self.dtype = dtype
        self.device_index = device_index
        self.kernel = _ssd_decode_kernel(
            batch,
            n_heads,
            d_head,
            d_state,
            n_groups,
            self.dtype_str,
        )
        self.init_config(config)
        bn = self.config.get("block_n")
        # The log-depth tree reduction over the state axis needs a power-of-two
        # tile; kept from the GPU class.  ``threads == block_p * block_n`` is
        # the CUDA 2D launch constraint and is dropped with ``threads`` (K9).
        if bn is None or bn <= 0 or (bn & (bn - 1)) != 0:
            raise ValueError(
                f"SSDRecurrentFwdKernel requires block_n to be a power of 2 for the "
                f"log-depth tree reduction, but got block_n={bn}."
            )

    @property
    def default_config(self) -> dict:
        # K9: ``threads`` is gone (GPU: block_p * block_n = 128).
        # ``block_p`` is the integrated kernel's ROWS (d_head rows per task),
        # chosen by the DESIGN 5.2 rule exported as ``pick_rows``; ``block_n``
        # must be one fp32 vector register (VEC = 64) -- the factory raises
        # ValueError for any other width.
        return {
            "block_p": pick_rows(self.batch, self.n_heads, self.d_head),
            "block_n": 64,
        }

    def forward(
        self,
        A: torch.Tensor,
        dt: torch.Tensor,
        x: torch.Tensor,
        B_in: torch.Tensor,
        C_in: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        """Run one decode step, updating *state* in place.

        Args:
            A:     (n_heads, d_head, d_state) float32 -- SSM decay parameters.
            dt:    (batch, n_heads, d_head) float32 -- post-softplus step sizes.
            x:     (batch, n_heads, d_head) dtype -- input features per head.
            B_in:  (batch, n_groups, d_state) dtype -- SSM B matrix (per group).
            C_in:  (batch, n_groups, d_state) dtype -- SSM C matrix (per group).
            state: (batch, n_heads, d_head, d_state) float32 -- recurrent state,
                advanced in place.

        Returns:
            y_out: (batch, n_heads, d_head) float32.
        """
        # K3/K9: the NPU-shaped dispatch passes no ``threads``.
        return self.kernel(self.config["block_p"], self.config["block_n"])(
            A, dt, x, B_in, C_in, state
        )
