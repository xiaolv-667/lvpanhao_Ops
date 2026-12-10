"""FP8 per-row quantization operator (NPU-adapted).

Quantize each row of an index tensor to ``float8_e4m3fn`` against its own maximum.

Ported from the GPU TileOPs ``tileops/ops/quantization/fp8_quant.py``
(``FP8QuantFwdOp``).

Adaptation from GPU (TileOPs) to NPU:

- O1: the input device check goes through ``backend.is_device_tensor(x)`` instead
  of the GPU ``target``/device machinery.
- O2: nothing is hard-coded to ``"cuda"``; the device surface is
  :func:`get_device_backend`.
- O3: no ``tune`` parameter -- the kernel constructor takes
  ``(batch, seq_len_kv, kv_group, index_dim, dtype, config=None,
  device_index=None)``.
- O4: ``from tileops.utils import get_sm_version`` is not used; device queries go
  through the device backend.
- O5: ``from .compile_boundary import register_instance`` is not used on NPU.
- O6: the op-specific flow is preserved unchanged -- contiguous, read the call's
  four extents, dispatch the per-call kernel, return the two outputs.

The GPU class dispatches through a ``CallSpec`` (``FP8QuantCall`` /
``FP8QuantFwdInterface``) and ``kernel_for``; the NPU Op convention is one
``FP8QuantKernel`` in the kernel map plus a ``_kernel_cache`` keyed on the call's
facts and the device (the same conversion as ``FusedTopKFwdOp``).

``eval_roofline`` is the GPU manifest entry's ``flops`` expression in plain Python
(device-agnostic), plus the traffic model the NPU manifest entry declares as
``bytes``.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from tileops.device import get_device_backend
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.quantization import FP8QuantKernel
from tileops.ops.op_base import Op

__all__ = ["FP8QuantFwdOp"]

_KERNEL_KEY = "fp8_quant"

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


class FP8QuantFwdOp(Op):
    """Quantize each row of an index tensor to ``float8_e4m3fn``.

    ``scale_tensor`` is the row's absolute maximum, floored at ``1e-4``, over 448,
    to within one float32 ulp.  ``output_tensor`` is the row scaled by the
    reciprocal of that scale, so for a finite row every element is within one
    ``float8_e4m3fn`` code of ``clamp(input / scale, -448, 448)`` rather than
    equal to it.

    A row holding an infinity or a NaN has no defined result: whether the row
    maximum and the clamp carry the non-finite value depends on the kernel
    serving the call.

    Args:
        kernel_map: Optional override for kernel dispatch.
    """

    def __init__(self, *, kernel_map: Optional[Dict[str, Kernel]] = None):
        self.dtype: Optional[torch.dtype] = None
        # The call facts ``eval_roofline`` prices, recorded by ``forward``.
        self._last_call: Optional[dict] = None
        self.dispatch_kernel(kernel_map)
        self._kernel_cache: Dict[tuple, Kernel] = {}
        self.kernel: Optional[Kernel] = None

    @property
    def default_kernel_map(self) -> Dict[str, Kernel]:
        return {_KERNEL_KEY: FP8QuantKernel}

    # ------------------------------------------------------------------ #
    # validation
    # ------------------------------------------------------------------ #

    def _validate(self, input_tensor: torch.Tensor) -> None:
        """Check the call's tensor and the manifest ``shape_rules``.

        O1: the device test goes through the backend instead of ``is_cuda``.  The
        rules are the GPU entry's ``shape_rules`` (``index_dim > 0``), checked in
        the order that makes each of them report itself.
        """
        backend = get_device_backend()
        if not backend.is_device_tensor(input_tensor):
            raise ValueError(f"input_tensor must be on the {backend.name} device")
        if input_tensor.dim() != 4:
            raise ValueError(
                "input_tensor must be 4-D [batch, seq_len_kv, kv_group, index_dim], "
                f"got {input_tensor.dim()}-D"
            )
        if not input_tensor.is_floating_point():
            raise TypeError("input_tensor must be a floating-point tensor")
        if input_tensor.dtype not in _SUPPORTED_DTYPES:
            raise TypeError(
                f"input_tensor dtype must be one of {_SUPPORTED_DTYPES}, got {input_tensor.dtype}"
            )
        if not input_tensor.shape[-1] > 0:
            raise ValueError("index_dim > 0")

    # ------------------------------------------------------------------ #
    # kernel dispatch
    # ------------------------------------------------------------------ #

    def _get_or_create_kernel(
        self,
        batch: int,
        seq_len_kv: int,
        kv_group: int,
        index_dim: int,
        dtype: torch.dtype,
        device_index: Optional[int],
    ) -> Kernel:
        """One build per call shape, dtype and device -- the GPU call identity
        without the device-name field."""
        key = (batch, seq_len_kv, kv_group, index_dim, dtype, device_index)
        if key not in self._kernel_cache:
            self._kernel_cache[key] = FP8QuantKernel(
                batch,
                seq_len_kv,
                kv_group,
                index_dim,
                dtype,
                device_index=device_index,
            )
        return self._kernel_cache[key]

    # ------------------------------------------------------------------ #
    # forward / roofline
    # ------------------------------------------------------------------ #

    def forward(
        self, input_tensor: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Quantize ``input_tensor`` row by row.

        Args:
            input_tensor: ``[B, S, G, D]``, ``float16``, ``bfloat16`` or
                ``float32``, on the target device.

        Returns:
            ``scale_tensor`` ``[B, S, G]`` in ``float32`` and ``output_tensor``
            ``[B, S, G, D]`` in ``float8_e4m3fn``.

        Raises:
            ValueError: If the tensor is not on the target device, is not 4-D, or
                has a non-positive ``index_dim``.
            TypeError: If the dtype is not float16 / bfloat16 / float32.
        """
        self._validate(input_tensor)
        # The GPU op makes the input contiguous in the axis order it documents.
        input_tensor = input_tensor.contiguous()
        batch, seq_len_kv, kv_group, index_dim = input_tensor.shape
        kernel = self._get_or_create_kernel(
            batch, seq_len_kv, kv_group, index_dim, input_tensor.dtype, input_tensor.device.index
        )
        self.kernel = kernel
        self.dtype = input_tensor.dtype
        self._last_call = {
            "batch": batch,
            "seq_len_kv": seq_len_kv,
            "kv_group": kv_group,
            "index_dim": index_dim,
            "dtype": input_tensor.dtype,
        }
        return kernel(input_tensor)

    def eval_roofline(self) -> Tuple[int, int]:
        """Return ``(flops, bytes)`` for the last call this op ran.

        ``flops`` is the GPU manifest entry's expression in plain Python: per
        element the absolute value, the row-max comparison, the scaling and the
        clamp; per row the amax floor and the scale.  ``bytes`` is the traffic
        model the NPU entry declares: the ``elem_bytes`` input read, the
        ``float8_e4m3fn`` output write (one byte per element) and the ``float32``
        scale write.
        """
        if self._last_call is None:
            raise RuntimeError(
                "FP8QuantFwdOp.eval_roofline() needs a call: the row count, the index "
                "dimension and the input dtype come from the call."
            )
        call = self._last_call
        rows = call["batch"] * call["seq_len_kv"] * call["kv_group"]
        index_dim = call["index_dim"]
        flops = 4 * rows * index_dim + 2 * rows
        elem_bytes = call["dtype"].itemsize
        nbytes = rows * index_dim * (elem_bytes + 1) + 4 * rows
        return int(flops), int(nbytes)
