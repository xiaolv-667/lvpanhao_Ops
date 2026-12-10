"""Mamba-2 State-Space Dual (SSD) recurrent decode operator (NPU).

One decode step of the Mamba-2 SSM core: the recurrent state is advanced in
place and the output projection for the current token is read off it.

  g                = h // (n_heads // n_groups)
  dA[b, h, p, n]   = exp(dt[b, h, p] * A[h, p, n])
  state[b,h,p,n]  <- dA[b,h,p,n] * state[b,h,p,n]
                     + dt[b,h,p] * B_in[b,g,n] * x[b,h,p]     (in place)
  y_out[b, h, p]   = sum_n  state[b, h, p, n] * C_in[b, g, n]

``y_out`` is the only returned tensor; ``state`` is a required input that the
op overwrites (manifest ``mutated: true``).  The skip connection (D * x) and
the output gate (z * silu) are not fused here and must be applied by the
caller.

Adaptation from GPU (TileOPs) to NPU:

- ``forward`` validates inputs through ``backend.is_device_tensor`` instead of
  CUDA-only checks (O1); the output device is the input's device (O2).
- ``_validate_dtypes`` validates the manifest's dtype contract (``T`` =
  float16 | bfloat16 for x/B_in/C_in, float32 for A/dt/state) as a concrete
  Op method; the NPU ``Op`` base has no manifest codegen for it.
- ``tune`` parameter removed (O3); the kernel constructor takes
  ``(batch, n_heads, d_head, d_state, n_groups, dtype, config=None,
  device_index=None)``.
- The GPU op selects its kernel through a per-call ``SSDDecodeCall`` +
  target map; on NPU the same facts are passed as explicit kernel arguments
  and cached per call signature (the GPU ``tileops.kernels.call_spec`` layer
  is not part of the NPU project).
- ``state`` is passed through without ``.contiguous()``: the op advances the
  caller's buffer in place, exactly as the GPU op does, so re-materialising it
  would silently break the mutation contract.
- ``eval_roofline``: the GPU manifest's flops formula is kept verbatim; the
  byte count is the op's tensor I/O traffic (the GPU entry carries flops
  only, roofline arithmetic is device-agnostic).
- Forward flow (shape validation -> kernel dispatch -> contiguous inputs) is
  preserved from the GPU op (O6).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from tileops.device import get_device_backend
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.mamba import SSDRecurrentFwdKernel
from tileops.ops.op_base import Op

__all__ = ["SSDRecurrentFwdOp"]


class SSDRecurrentFwdOp(Op):
    """Mamba-2 SSD recurrent decode (step) operator.

    Args:
        kernel_map: Optional override for kernel dispatch.

    Shapes and dtype are taken from each call, as in the GPU op: nothing about
    the decode step is fixed at construction time.
    """

    def __init__(
        self,
        kernel_map: Optional[Dict[str, Kernel]] = None,
    ):
        # Bound by forward(); read by eval_roofline().
        self.batch: Optional[int] = None
        self.n_heads: Optional[int] = None
        self.d_head: Optional[int] = None
        self.d_state: Optional[int] = None
        self.n_groups: Optional[int] = None
        self.dtype: Optional[torch.dtype] = None
        self.dispatch_kernel(kernel_map)
        self._kernel_cache: Dict[tuple, Kernel] = {}
        self.kernel = None

    @property
    def default_kernel_map(self) -> Dict[str, Kernel]:
        return {"ssd_decode": SSDRecurrentFwdKernel}

    def _get_kernel(
        self,
        batch: int,
        n_heads: int,
        d_head: int,
        d_state: int,
        n_groups: int,
        dtype: torch.dtype,
        device_index: Optional[int],
    ) -> Kernel:
        key = (batch, n_heads, d_head, d_state, n_groups, dtype, device_index)
        if key not in self._kernel_cache:
            self._kernel_cache[key] = self.kernel_map["ssd_decode"](
                batch,
                n_heads,
                d_head,
                d_state,
                n_groups,
                dtype,
                device_index=device_index,
            )
        return self._kernel_cache[key]

    def _validate_dtypes(
        self,
        A: torch.Tensor,
        dt: torch.Tensor,
        x: torch.Tensor,
        B_in: torch.Tensor,
        C_in: torch.Tensor,
        state: torch.Tensor,
    ) -> None:
        """Validate the op's dtype contract.

        NPU adaptation: the concrete op implements this directly (the NPU
        ``Op`` base has no manifest codegen for a dtype validator).  ``x``,
        ``B_in`` and ``C_in`` share one low-precision dtype (the manifest's
        ``T``: float16 or bfloat16); ``A``, ``dt`` and ``state`` are float32.
        """
        if not (x.dtype == B_in.dtype == C_in.dtype):
            raise ValueError(
                f"x, B_in and C_in must share one dtype, got {x.dtype}, {B_in.dtype}, {C_in.dtype}"
            )
        if x.dtype not in SSDRecurrentFwdKernel.SUPPORTED_DTYPES:
            raise ValueError(
                f"x/B_in/C_in dtype must be one of "
                f"{SSDRecurrentFwdKernel.SUPPORTED_DTYPES}, got {x.dtype}"
            )
        if not (A.dtype == dt.dtype == state.dtype == torch.float32):
            raise ValueError(
                f"A, dt and state must be float32, got {A.dtype}, {dt.dtype}, {state.dtype}"
            )

    def forward(
        self,
        A: torch.Tensor,
        dt: torch.Tensor,
        x: torch.Tensor,
        B_in: torch.Tensor,
        C_in: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        """Run a single Mamba-2 decode step.

        Args:
            A:     (n_heads, d_head, d_state) float32 -- SSM decay parameter (A <= 0).
            dt:    (batch, n_heads, d_head) float32 -- discretization step
                   (post-softplus).
            x:     (batch, n_heads, d_head) dtype -- input features per head.
            B_in:  (batch, n_groups, d_state) dtype -- SSM B matrix (per group).
            C_in:  (batch, n_groups, d_state) dtype -- SSM C matrix (per group).
            state: (batch, n_heads, d_head, d_state) float32 -- recurrent state,
                   mutated in place.

        Returns:
            y_out: (batch, n_heads, d_head) float32.
        """
        backend = get_device_backend()
        if not backend.is_device_tensor(x):
            raise ValueError(f"x must be a {backend.name} tensor, got device {x.device}")
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, n_heads, d_head]")
        batch, n_heads, d_head = x.shape
        if state.ndim != 4:
            raise ValueError("state must have shape [batch, n_heads, d_head, d_state]")
        d_state = state.shape[3]
        if tuple(state.shape[:3]) != (batch, n_heads, d_head) or d_state <= 0:
            raise ValueError(
                f"state shape {tuple(state.shape)} must be "
                f"(batch, n_heads, d_head, d_state) = ({batch}, {n_heads}, {d_head}, d_state)"
            )
        if tuple(A.shape) != (n_heads, d_head, d_state):
            raise ValueError(
                f"A must have shape [n_heads, d_head, d_state] = "
                f"({n_heads}, {d_head}, {d_state}), got {tuple(A.shape)}"
            )
        if tuple(dt.shape) != (batch, n_heads, d_head):
            raise ValueError(
                f"dt must have shape [batch, n_heads, d_head] = "
                f"({batch}, {n_heads}, {d_head}), got {tuple(dt.shape)}"
            )
        if B_in.ndim != 3 or C_in.ndim != 3 or tuple(B_in.shape) != tuple(C_in.shape):
            raise ValueError("B_in and C_in must both have shape [batch, n_groups, d_state]")
        n_groups = B_in.shape[1]
        if tuple(B_in.shape) != (batch, n_groups, d_state):
            raise ValueError(
                f"B_in/C_in must have shape [batch, n_groups, d_state] = "
                f"({batch}, {n_groups}, {d_state}), got {tuple(B_in.shape)}"
            )
        if n_groups <= 0 or n_heads % n_groups != 0:
            raise ValueError(
                f"n_heads ({n_heads}) must be a positive multiple of n_groups ({n_groups})"
            )
        self._validate_dtypes(A, dt, x, B_in, C_in, state)

        self.batch = batch
        self.n_heads = n_heads
        self.d_head = d_head
        self.d_state = d_state
        self.n_groups = n_groups
        self.dtype = x.dtype
        self.kernel = self._get_kernel(
            batch,
            n_heads,
            d_head,
            d_state,
            n_groups,
            x.dtype,
            x.device.index,
        )

        # ``state`` stays the caller's buffer: the kernel advances it in place.
        return self.kernel(
            A.contiguous(),
            dt.contiguous(),
            x.contiguous(),
            B_in.contiguous(),
            C_in.contiguous(),
            state,
        )

    def eval_roofline(self) -> tuple[int, int]:
        """Return ``(flops, bytes)`` for this op instance.

        The flops expression is the GPU manifest formula verbatim:
        ``8 * B * H * P * N`` (one dt * A, one exp, two products for dt * x * B,
        the decay multiply, the state add and the multiply-add against C, per
        state element).  The byte count is the op's tensor I/O traffic, with
        the float32 state counted once for the read and once for the in-place
        write.
        """
        if self.batch is None or self.n_heads is None or self.d_head is None:
            raise RuntimeError(
                f"{type(self).__name__}.eval_roofline() requires a prior forward() "
                "call to bind dynamic input shape"
            )
        batch = int(self.batch)
        n_heads = int(self.n_heads)
        d_head = int(self.d_head)
        d_state = int(self.d_state)
        n_groups = int(self.n_groups)
        elem = torch.tensor([], dtype=self.dtype).element_size()

        flops = 8 * batch * n_heads * d_head * d_state
        nbytes = (
            n_heads * d_head * d_state * 4  # A
            + batch * n_heads * d_head * 4  # dt
            + batch * n_heads * d_head * elem  # x
            + batch * n_groups * d_state * elem  # B_in
            + batch * n_groups * d_state * elem  # C_in
            + 2 * batch * n_heads * d_head * d_state * 4  # state read + in-place write
            + batch * n_heads * d_head * 4  # y_out
        )
        return int(flops), int(nbytes)
