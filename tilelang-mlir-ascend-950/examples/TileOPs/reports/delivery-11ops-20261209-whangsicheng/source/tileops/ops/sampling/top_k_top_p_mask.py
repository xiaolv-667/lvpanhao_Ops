"""Top-k then top-p logit filter op (NPU).

Apply the top-k mask of ``TopKMaskFwdOp`` first, then the top-p mask of
``TopPMaskFwdOp`` over the tokens it kept::

    masked_logits = TopPMaskFwdOp(TopKMaskFwdOp(logits, k), p)

Top-p's probabilities are the softmax over each row's survivors, so a row's
first filter decides which masses the nucleus compares.  Kept logits are passed
through bit for bit, except a NaN, which comes back as a quiet NaN rather than
its own payload.

Every logit equal to the ``k[b]``-th largest is kept, and every token tied at
the top-p boundary is kept or masked together, so a tie at either boundary
keeps more than ``k[b]`` / moves the cut by a whole tie group.  A row with
``k[b] >= V`` is top-k's identity, and a row whose largest surviving logit is
NaN or ``+inf`` has no finite probability for top-p to compare, so top-p
removes nothing from it.  ``0 <= p <= 1`` is the caller's obligation, as on the
GPU: ``p = 0`` masks the row whole and ``p = 1`` keeps every survivor.

Adaptation from GPU (TileOPs) to NPU:

- O1: ``backend.is_device_tensor(...)`` device checks instead of the GPU's
  device-type guard; no hard-coded ``"cuda"`` (O2).
- O3: no ``tune`` parameter; the kernel constructor takes
  ``(batch, vocab, dtype, config=None, device_index=None)``.
- O4/O5: ``get_sm_version`` / ``register_instance`` are not used; the only
  device surface is :func:`get_device_backend`.
- O6: the GPU flow is preserved -- ``contiguous()`` all three inputs, read the
  call extents off the tensors, dispatch the single kernel by its
  ``(B, V, dtype)`` specialization, and return the kernel's new output tensor.
  The GPU ``SamplingCall`` (CallSpec) and its ``kernel_types`` /
  ``built_entries`` registry have no NPU counterpart, so the extents travel as
  kernel constructor arguments, and the NPU addition checks the ``k`` range
  here, since the manifest declares ``in_range(1, 2**31)`` and a ``k`` below 1
  would index the select's rank-1-th largest out of the row.
- ``eval_roofline``: the GPU entry's
  ``tileops.perf.formulas.top_k_top_p_mask_roofline`` inlined.  Per row:
  the top-k threshold (one comparison per logit) where ``k`` restricts the row,
  over its ``min(k, V)`` survivors the softmax numerator (max, subtract, exp,
  sum) and the weighted threshold selection (compare, accumulate) at six per
  survivor, ``p`` times the sum, and the final mask (one per logit).
  ``bytes`` = every tensor the call binds, moved once.  The per-row ``k``
  settles the counts, so they are recorded by ``forward``.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from tileops.device import get_device_backend
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.sampling import TopKTopPMaskFwdKernel
from tileops.ops.op_base import Op

__all__ = ["TopKTopPMaskFwdOp"]

_KERNEL_KEY = "top_k_top_p_mask_fwd"
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class TopKTopPMaskFwdOp(Op):
    """Top-k then top-p logit filter: keep each row's top ``k[b]``, then their nucleus.

    Shapes and dtypes come from each call, as on the GPU.

    Args:
        kernel_map: Optional override for kernel dispatch.
    """

    def __init__(self, *, kernel_map: Optional[Dict[str, Kernel]] = None) -> None:
        self.dtype: Optional[torch.dtype] = None
        # The call facts the roofline prices, recorded by ``forward``.
        self._last_call: Optional[dict] = None
        self.dispatch_kernel(kernel_map)
        self._kernel_cache: Dict[tuple, Kernel] = {}
        self.kernel: Optional[Kernel] = None

    @property
    def default_kernel_map(self) -> Dict[str, Kernel]:
        """The single kernel class the GPU op installs for this op."""
        return {_KERNEL_KEY: TopKTopPMaskFwdKernel}

    # ------------------------------------------------------------------ #
    # validation
    # ------------------------------------------------------------------ #

    def _validate(
        self, logits: torch.Tensor, k: torch.Tensor, p: torch.Tensor
    ) -> None:
        """Check the fused mask call contract (O1: device via the backend)."""
        backend = get_device_backend()
        for name, tensor in (("logits", logits), ("k", k), ("p", p)):
            if not backend.is_device_tensor(tensor):
                raise ValueError(f"{name} must be on the {backend.name} device")
        if logits.dim() != 2:
            raise ValueError("logits must be 2-D [B, V]")
        if logits.dtype not in _SUPPORTED_DTYPES:
            supported = ", ".join(str(dt) for dt in _SUPPORTED_DTYPES)
            raise TypeError(f"logits must be one of [{supported}], got {logits.dtype}")
        if k.dtype is not torch.int32:
            raise TypeError(f"k must be int32, got {k.dtype}")
        if p.dtype is not torch.float32:
            raise TypeError(f"p must be float32, got {p.dtype}")
        if k.dim() != 1 or k.shape[0] != logits.shape[0]:
            raise ValueError(
                f"k must be 1-D with one entry per row, got {tuple(k.shape)} "
                f"for {tuple(logits.shape)} logits"
            )
        if p.dim() != 1 or p.shape[0] != logits.shape[0]:
            raise ValueError(
                f"p must be 1-D with one entry per row, got {tuple(p.shape)} "
                f"for {tuple(logits.shape)} logits"
            )
        batch, vocab = (int(dim) for dim in logits.shape)
        if batch <= 0 or vocab <= 0:
            raise ValueError("B and V must both be > 0")
        # The manifest's ``in_range(1, 2147483648)`` on ``k``.
        if k.numel() and int(k.min()) < 1:
            raise ValueError(f"k must be at least 1, got {int(k.min())}")

    # ------------------------------------------------------------------ #
    # kernel dispatch
    # ------------------------------------------------------------------ #

    def _get_or_create_kernel(
        self,
        batch: int,
        vocab: int,
        dtype: torch.dtype,
        device_index: Optional[int],
    ) -> Kernel:
        """One kernel build per call extents, dtype and device."""
        key = (batch, vocab, dtype, device_index)
        if key not in self._kernel_cache:
            self._kernel_cache[key] = self.kernel_map[_KERNEL_KEY](
                batch,
                vocab,
                dtype,
                device_index=device_index,
            )
        return self._kernel_cache[key]

    # ------------------------------------------------------------------ #
    # forward / roofline
    # ------------------------------------------------------------------ #

    def forward(
        self, logits: torch.Tensor, k: torch.Tensor, p: torch.Tensor
    ) -> torch.Tensor:
        """Mask each row of ``logits`` to its top ``k``, then to the nucleus of those.

        Args:
            logits: ``[B, V]`` logits, float16, bfloat16 or float32.
            k: ``[B]`` int32 number of logits each row keeps, at least 1.
            p: ``[B]`` float32 probability mass each row keeps among its top ``k``.

        Returns:
            ``[B, V]`` logits of ``logits``' dtype, ``-inf`` where masked.
        """
        logits = logits.contiguous()
        k = k.contiguous()
        p = p.contiguous()
        self._validate(logits, k, p)
        batch, vocab = (int(dim) for dim in logits.shape)
        kernel = self._get_or_create_kernel(
            batch, vocab, logits.dtype, logits.device.index
        )
        self.kernel = kernel
        self.dtype = logits.dtype
        self._last_call = {
            "batch": batch,
            "vocab": vocab,
            "dtype": logits.dtype,
            "elem_bytes": logits.dtype.itemsize,
            # A row with k[b] >= V is top-k's identity, so only the others are
            # selected; top-p weighs min(k[b], V) survivors of every row.
            "restricted_rows": int((k < vocab).sum()),
            "survivors": int(k.clamp(max=vocab).sum()),
        }
        return kernel(logits, k, p)

    def eval_roofline(self) -> tuple[int, int]:
        """Return ``(flops, bytes)`` for the last call this op ran.

        ``flops`` is the GPU ``top_k_top_p_mask_roofline`` inlined: per row
        ``V`` comparisons where the top-k select works on it (``k[b] < V``; a
        row with ``k[b] >= V`` is the identity), six per surviving value for the
        softmax numerator and the weighted threshold selection over them, one
        for ``p`` times the sum, and ``V`` for the final mask.  ``bytes`` is
        every tensor the call binds, moved once: ``logits`` read,
        ``masked_logits`` written, ``k`` and ``p`` read.
        """
        if self._last_call is None:
            raise RuntimeError(
                "TopKTopPMaskFwdOp.eval_roofline() needs a call: the per-row "
                "survivor counts depend on the k of the call, so run forward() first."
            )
        call = self._last_call
        flops = call["vocab"] * call["restricted_rows"]
        flops += 6 * call["survivors"] + call["batch"] + call["batch"] * call["vocab"]
        nbytes = 2 * call["batch"] * call["vocab"] * call["elem_bytes"]
        nbytes += 2 * call["batch"] * 4  # k and p read (int32 / float32)
        return int(flops), int(nbytes)
