"""Top-k logit filter op (NPU).

Keep each row's ``k[b]`` largest logits and replace the rest with ``-inf``::

    masked_logits[b, v] = logits[b, v]   if logits[b, v] >= kth largest of row b
                        = -inf          otherwise

Every logit equal to the ``k[b]``-th largest is kept, so a tie at the threshold
keeps more than ``k[b]``, and a row with ``k[b] >= V`` is returned unchanged, as
FlashInfer's ``top_k_mask_logits`` does.  The output has the shape and dtype of
``logits``, and each kept logit is passed through bit for bit.  NaN ranks above
every number, as ``torch.sort`` places it, and is masked wherever the row is
filtered, as ``logits >= kth`` is false at a NaN; a row with ``k[b] >= V`` keeps
its NaNs.

Adaptation from GPU (TileOPs) to NPU:

- O1: ``backend.is_device_tensor(...)`` device checks instead of the GPU's
  device-type guard; no hard-coded ``"cuda"`` (O2).
- O3: no ``tune`` parameter; the kernel constructor takes
  ``(batch, vocab, dtype, config=None, device_index=None)``.
- O4/O5: ``get_sm_version`` / ``register_instance`` are not used; the only
  device surface is :func:`get_device_backend`.
- O6: the GPU flow is preserved -- ``contiguous()`` both inputs, read the call
  extents off the tensors, dispatch the single kernel by its
  ``(B, V, dtype)`` specialization, and return the kernel's new output tensor.
  The GPU ``SamplingCall`` (CallSpec) and its ``kernel_types`` /
  ``built_entries`` registry have no NPU counterpart, so the extents travel as
  kernel constructor arguments and an NPU addition checks the ``k`` range here,
  since the manifest declares ``in_range(1, 2**31)`` and a ``k`` below 1 would
  index the select's rank-1-th largest out of the row.
- ``eval_roofline``: the GPU entry's
  ``tileops.perf.formulas.top_k_mask_roofline`` inlined -- ``flops = 2 * V`` per
  row the select works on (``k[b] < V``; a row with ``k[b] >= V`` is the
  identity) and ``bytes`` = every tensor the call binds, moved once.  The
  restricted row count depends on the ``k`` of the call, so it is recorded by
  ``forward``.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from tileops.device import get_device_backend
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.sampling import TopKMaskFwdKernel
from tileops.ops.op_base import Op

__all__ = ["TopKMaskFwdOp"]

_KERNEL_KEY = "top_k_mask_fwd"
_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class TopKMaskFwdOp(Op):
    """Top-k logit filter: keep the ``k[b]`` largest logits of row ``b``, the rest ``-inf``.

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
        return {_KERNEL_KEY: TopKMaskFwdKernel}

    # ------------------------------------------------------------------ #
    # validation
    # ------------------------------------------------------------------ #

    def _validate(self, logits: torch.Tensor, k: torch.Tensor) -> None:
        """Check the top-k mask call contract (O1: device via the backend)."""
        backend = get_device_backend()
        for name, tensor in (("logits", logits), ("k", k)):
            if not backend.is_device_tensor(tensor):
                raise ValueError(f"{name} must be on the {backend.name} device")
        if logits.dim() != 2:
            raise ValueError("logits must be 2-D [B, V]")
        if logits.dtype not in _SUPPORTED_DTYPES:
            supported = ", ".join(str(dt) for dt in _SUPPORTED_DTYPES)
            raise TypeError(f"logits must be one of [{supported}], got {logits.dtype}")
        if k.dtype is not torch.int32:
            raise TypeError(f"k must be int32, got {k.dtype}")
        if k.dim() != 1 or k.shape[0] != logits.shape[0]:
            raise ValueError(
                f"k must be 1-D with one entry per row, got {tuple(k.shape)} "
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

    def forward(self, logits: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        """Mask each row of ``logits`` to its ``k`` largest.

        Args:
            logits: ``[B, V]`` logits, float16, bfloat16 or float32.
            k: ``[B]`` int32 number of logits each row keeps, at least 1.

        Returns:
            ``[B, V]`` logits of ``logits``' dtype, ``-inf`` where masked.
        """
        logits = logits.contiguous()
        k = k.contiguous()
        self._validate(logits, k)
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
            # A row with k[b] >= V is the identity, so only the others are selected.
            "restricted_rows": int((k < vocab).sum()),
        }
        return kernel(logits, k)

    def eval_roofline(self) -> tuple[int, int]:
        """Return ``(flops, bytes)`` for the last call this op ran.

        ``flops`` is one selection comparison and one mask comparison per logit
        on the rows the select works on (``2 * V * restricted_rows``); a row with
        ``k[b] >= V`` is the identity.  ``bytes`` is the signature traffic the
        GPU roofline codegen settles: ``logits`` read once, ``masked_logits``
        written once, ``k`` read once.
        """
        if self._last_call is None:
            raise RuntimeError(
                "TopKMaskFwdOp.eval_roofline() needs a call: the restricted row "
                "count depends on the k of the call, so run forward() first."
            )
        call = self._last_call
        flops = 2 * call["vocab"] * call["restricted_rows"]
        nbytes = 2 * call["batch"] * call["vocab"] * call["elem_bytes"]
        nbytes += call["batch"] * 4  # k read (int32)
        return int(flops), int(nbytes)
