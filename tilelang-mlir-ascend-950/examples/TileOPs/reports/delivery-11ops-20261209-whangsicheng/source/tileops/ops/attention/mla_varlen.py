"""MLAVarlenFwdOp — packed varlen MLA prefill forward (NPU).

Ported from the GPU op ``MLAVarlenFwdOp``
(``{gpu_repo_root}/tileops/ops/attention/mla.py``).  Layout: THD.

The key of head ``h`` is ``k_nope[:, h]`` followed by ``k_pe``, which holds one
row per token and is shared by every head.  Queries and keys are the same
tokens, so one ``cu_seqlens`` describes both and the causal mask sits on the
diagonal.  ``lse`` is returned in float32 so a caller merging chunked-context
partials can combine them.

NPU adaptations (O1-O6):

- O1: input device validation goes through
  :func:`tileops.device.get_device_backend` (``is_device_tensor``) instead of
  ``tensor.is_cuda``.
- O2: no hard-coded ``device="cuda"`` -- the kernel is built for the device the
  inputs arrive on.
- O3: no ``tune`` parameter (heuristic config selection only); the kernel
  constructor takes the call shape, ``dtype``, ``sm_scale`` and an optional
  ``config``.
- O4: ``get_sm_version`` is not imported; the op is device-agnostic and the
  architecture gate lives in ``Op._install_kernel_map`` (kernel
  ``supported_archs``).
- O5: no ``compile_boundary.register_instance`` (not used on NPU).
- O6: the op-specific flow is preserved unchanged -- the GPU op states the call
  as an ``MLAVarlenCall`` and lets kernel selection dispatch on it
  (``kernel_for("mla_varlen_fwd", call)``), with two kernel variants declared
  (``mla_varlen_fwd`` and the Hopper ``mla_varlen_fwd_ws``).  The NPU port keeps
  the same kernel key and the same dispatch point (``_get_or_create_kernel``
  caching one kernel per call shape) but collapses the selection to the
  architecture-generic kernel: the NPU has no ``MLAVarlenCall`` CallSpec, and the
  warp-specialized variant is a CUDA SM90 specialization (K5) that is not
  migrated.
"""

from typing import Any, Dict, Optional

import torch

from tileops.device import get_device_backend
from tileops.kernels.attention.mla_varlen import MLAVarlenKernel
from tileops.kernels.kernel_base import Kernel
from tileops.ops.op_base import Op

__all__ = ["MLAVarlenFwdOp"]

_ATTENTION_DTYPES = (torch.float16, torch.bfloat16)


class MLAVarlenFwdOp(Op):
    """Multi-head latent attention prefill over packed requests, after the latent is
    decompressed.  Layout: THD.

    Args:
        is_causal: Whether a query row reads only keys at or before its own position.
        sm_scale: Score scale, or ``None`` for ``(dim_nope + dim_pe) ** -0.5``.
        kernel_map: Optional override for kernel dispatch.

    Note:
        Tensor shapes and the input dtype come from each call: ``T_q`` and the
        number of requests are carried by the packed tensors, not by this op.
    """

    def __init__(
        self,
        is_causal: bool = True,
        sm_scale: Optional[float] = None,
        kernel_map: Optional[Dict[str, Kernel]] = None,
    ) -> None:
        self.is_causal = is_causal
        self.sm_scale = sm_scale
        self.dispatch_kernel(kernel_map)
        self._kernel_cache: Dict[tuple, Kernel] = {}
        self._last_call: Optional[Dict[str, Any]] = None
        self._last_cu_seqlens: Optional[torch.Tensor] = None

    @property
    def default_kernel_map(self) -> Dict[str, Kernel]:
        # K5: the GPU declares both ``mla_varlen_fwd`` (generic) and
        # ``mla_varlen_fwd_ws`` (Hopper warp-specialized); the NPU port keeps the
        # architecture-generic key only.
        return {"mla_varlen_fwd": MLAVarlenKernel}

    def _validate(
        self,
        q: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> None:
        """Check the manifest's dtype and shape rules (O1: via the device backend).

        The ``cu_seqlens`` contents are the caller's obligation (the manifest
        states ``values: prefix_sum(seq_lens)``); reading them here would put a
        device synchronisation in the hot path, so only the static contract is
        checked.
        """
        backend = get_device_backend()
        for name, tensor in (
            ("q", q),
            ("k_nope", k_nope),
            ("k_pe", k_pe),
            ("v", v),
            ("cu_seqlens", cu_seqlens),
        ):
            if not backend.is_device_tensor(tensor):
                raise ValueError(
                    f"{type(self).__name__} runs on {backend.name}; got {name} on "
                    f"{tensor.device}"
                )
        if q.dtype not in _ATTENTION_DTYPES:
            raise ValueError(f"q must be float16 or bfloat16, got {q.dtype}")
        for name, tensor in (("k_nope", k_nope), ("k_pe", k_pe), ("v", v)):
            if tensor.dtype != q.dtype:
                raise ValueError(f"{name} must share q's dtype {q.dtype}, got {tensor.dtype}")
        if cu_seqlens.dtype != torch.int32:
            raise ValueError(f"cu_seqlens must be int32, got {cu_seqlens.dtype}")
        if q.dim() != 3 or k_nope.dim() != 3 or v.dim() != 3 or k_pe.dim() != 2:
            raise ValueError("q / k_nope / v must be 3-D (T_q, H, D) and k_pe 2-D (T_q, PE)")
        if cu_seqlens.dim() != 1:
            raise ValueError("cu_seqlens must be 1-D (B + 1,)")

        total_q, heads, dim_qk = q.shape
        dim_nope, dim_pe = k_nope.shape[2], k_pe.shape[1]
        if k_nope.shape[:2] != (total_q, heads):
            raise ValueError(f"k_nope must be (T_q, H, DN) = {(total_q, heads, dim_nope)}")
        if v.shape[:2] != (total_q, heads):
            raise ValueError(f"v must be (T_q, H, DV), got {tuple(v.shape)}")
        if k_pe.shape[0] != total_q:
            raise ValueError(f"k_pe must be (T_q, PE) = {(total_q, dim_pe)}")
        if dim_qk != dim_nope + dim_pe:
            raise ValueError(
                f"q's head width {dim_qk} must be k_nope's {dim_nope} plus k_pe's {dim_pe}"
            )
        if dim_qk <= 0:
            raise ValueError("DN + PE > 0 is required")
        if cu_seqlens.shape[0] < 2:
            raise ValueError("cu_seqlens must carry at least one request (B + 1 >= 2)")

    def varlen_call(
        self,
        q: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> Dict[str, Any]:
        """State what one call is: the batch, the head dims and the dtype.

        The device-side analogue of the GPU ``MLAVarlenCall`` (whose properties
        drive kernel selection); on NPU it is the cache key of
        :meth:`_get_or_create_kernel` and the roofline's shape record.
        """
        return {
            "batch": int(cu_seqlens.shape[0] - 1),
            "total_q": int(q.shape[0]),
            "heads": int(q.shape[1]),
            "dim_nope": int(k_nope.shape[2]),
            "dim_pe": int(k_pe.shape[1]),
            "dim_v": int(v.shape[2]),
            "dtype": q.dtype,
        }

    def _get_or_create_kernel(self, call: Dict[str, Any]) -> Kernel:
        """Return the kernel for this call shape, building it once (GPU cache logic)."""
        key = (
            call["batch"],
            call["heads"],
            call["dim_nope"],
            call["dim_pe"],
            call["dim_v"],
            call["dtype"],
            self.is_causal,
            self.sm_scale,
        )
        kernel = self._kernel_cache.get(key)
        if kernel is None:
            kernel = self.kernel_map["mla_varlen_fwd"](
                call["batch"],
                call["heads"],
                call["dim_nope"],
                call["dim_pe"],
                call["dim_v"],
                self.is_causal,
                call["dtype"],
                sm_scale=self.sm_scale,
            )
            self._kernel_cache[key] = kernel
        return kernel

    def forward(
        self,
        q: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the op on the inputs the manifest declares.

        Args:
            q: ``(T_q, H, DN + PE)``, the nope half then the rope half.
            k_nope: ``(T_q, H, DN)``.
            k_pe: ``(T_q, PE)``, one row per token for every head.
            v: ``(T_q, H, DV)``.
            cu_seqlens: ``(B + 1)`` packed request offsets, int32.

        Returns:
            ``o`` ``(T_q, H, DV)`` in the query dtype and ``lse`` ``(T_q, H)``
            float32, as the manifest declares.
        """
        tensors = tuple(tensor.contiguous() for tensor in (q, k_nope, k_pe, v, cu_seqlens))
        q, k_nope, k_pe, v, cu_seqlens = tensors
        self._validate(q, k_nope, k_pe, v, cu_seqlens)
        call = self.varlen_call(q, k_nope, k_pe, v, cu_seqlens)
        kernel = self._get_or_create_kernel(call)
        self._last_call = call
        # Kept for eval_roofline: the per-request lengths live in the offsets.
        self._last_cu_seqlens = cu_seqlens
        self.dtype = call["dtype"]
        return kernel(q, k_nope, k_pe, v, cu_seqlens)

    def eval_roofline(self) -> tuple[int, int]:
        """Return ``(flops, bytes)`` for the last call this op ran.

        Ported verbatim (device-agnostic arithmetic) from the GPU repo's
        ``tileops.perf.formulas.mla_varlen_fwd_roofline``: per score a QK
        contraction over ``DN + PE`` and a PV contraction over ``DV`` (2 FLOP per
        multiply-add) plus the softmax's 5 ops, and a normalizing divide per output
        element; the scores a request of length ``n`` sees are ``n * (n + 1) / 2``
        when causal and ``n * n`` otherwise, over its ``n`` query rows.  Every
        tensor moves once.
        """
        if self._last_call is None:
            raise RuntimeError(
                "MLAVarlenFwdOp.eval_roofline() needs a call: shapes and the per-request "
                "lengths come from the packed tensors, so run forward() first."
            )
        call = self._last_call
        cu_seqlens = self._last_cu_seqlens
        bounds = cu_seqlens.tolist()
        seq_lens = [end - start for start, end in zip(bounds, bounds[1:], strict=False)]

        heads = call["heads"]
        total_q = call["total_q"]
        dim_nope, dim_pe, dim_v = call["dim_nope"], call["dim_pe"], call["dim_v"]
        if self.is_causal:
            pairs = sum(n * (n + 1) // 2 for n in seq_lens)
        else:
            pairs = sum(n * n for n in seq_lens)
        rows = sum(seq_lens)
        flops = heads * (pairs * (2 * (dim_nope + dim_pe) + 2 * dim_v + 5) + rows * dim_v)

        elem_bytes = call["dtype"].itemsize
        moved_elems = (
            total_q * heads * (dim_nope + dim_pe)
            + total_q * heads * dim_nope
            + total_q * dim_pe
            + 2 * total_q * heads * dim_v
        )
        # lse is float32 and the offsets int32, whatever the storage dtype is.
        mem_bytes = moved_elems * elem_bytes + total_q * heads * 4 + (len(seq_lens) + 1) * 4
        return int(flops), int(mem_bytes)
