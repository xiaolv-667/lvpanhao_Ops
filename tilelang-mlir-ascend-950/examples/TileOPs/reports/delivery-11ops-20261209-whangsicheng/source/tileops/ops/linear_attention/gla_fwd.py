"""GLAFwdOp -- Gated Linear Attention inference forward (NPU).

Ported from the GPU op ``{gpu_repo_root}/src/tileops/ops/linear_attention/gla/fwd.py``
(manifest key ``GLAFwdOp``, reference ``fla.ops.gla.chunk_gla``).

The input layout is ``[B, T, H, D]``.  One call is equal-length prefill with a
caller-owned FP32 recurrent state, and the whole recurrence -- per key channel::

    S_t = exp(g_t) * S_{t-1} + k_t v_t^T
    o_t = scale * q_t^T S_t
    o, S_T

The state is FP32 and belongs to the caller: ``initial_state`` is optional (absent
starts from zero, which is the manifest's absent input) and ``(o, final_state)`` is
always returned, so one call's state feeds the next.  ``g`` is the log-space, per-key
gate: no cumulative sum, exp or bound is applied to it by the caller.

Region dispatch (the GPU ``kernel_types`` roster, K5/K8): the GPU op declares five
regions and let the device's CUDA SM choose between them.  The manifest declares one --
``gla_dense_prefill_partitioned`` -- and that is the region this port carries
(``tileops/kernels/linear_attention/gla_fwd/gla_fwd.py`` documents the four that are not
migrated).  Ascend has no SM number, so the partitioned dense-prefill program is the
roster and the op's ``_kernel_key`` spells its call limits out through
:func:`tileops.kernels.linear_attention.gla_fwd.gla_fwd.partitioned_refusal`; a call it
does not serve raises instead of being mis-served.

NPU adaptations (O1-O6):

- O1: device validation goes through :func:`tileops.device.get_device_backend`
  (``is_device_tensor``) instead of ``tensor.is_cuda``.
- O2: no hard-coded ``device="cuda"`` -- the kernels allocate on the backend.
- O3: no ``tune`` parameter and no ``target`` (heuristic config selection only); a kernel
  is built once per call shape and cached.
- O4: ``get_sm_version`` is not imported, and the GPU ``roof_key`` -- which priced a
  decode step on CUDA cores and a prefill on tensor cores through
  ``tileops.perf.tensor_core_roof`` -- has no NPU counterpart (no ``tileops.perf``).
- O5: no ``compile_boundary.register_instance`` (not used on NPU).
- O6: the op-specific flow is preserved -- the GPU op states the call as a ``GLACall``
  and lets ``kernel_for("gla", call)`` dispatch over the roster in ``kernel_types``; the
  NPU port keeps the same call record and the same dispatch point
  (``_get_or_create_kernel``), with the roster resolution spelled out in ``_kernel_key``
  because the NPU ``Kernel`` base has no ``refusal``/``entry_for`` machinery.
"""

from typing import Dict, Optional, Tuple

import torch

from tileops.device import get_device_backend
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.gla_fwd import GLADensePrefillPartitionedKernel
from tileops.kernels.linear_attention.gla_fwd.gla_fwd import (
    GLACall,
    partitioned_refusal,
)
from tileops.ops.op_base import Op

__all__ = ["GLAFwdOp"]

_GLA_DTYPES = (torch.float16, torch.bfloat16)

# The single migrated region's manifest key (GPU ``source.kernel_map``).
_PARTITIONED = "gla_dense_prefill_partitioned"


class GLAFwdOp(Op):
    """Gated Linear Attention (GLA) for inference, with caller-owned FP32 state.

    Args:
        scale: Positive query scale, or ``None`` for ``K**-0.5``.
        kernel_map: Optional override of the region roster (O3/O6).
    """

    def __init__(
        self,
        scale: Optional[float] = None,
        kernel_map: Optional[Dict[str, Kernel]] = None,
    ) -> None:
        if scale is not None and not (-float("inf") < scale < float("inf")):
            raise ValueError(f"scale must be finite, got {scale}")
        self.scale = scale
        self.dispatch_kernel(kernel_map)
        self._kernel_cache: Dict[tuple, Kernel] = {}
        self._last_call: Optional[GLACall] = None

    @property
    def default_kernel_map(self) -> Dict[str, Kernel]:
        """The regions this port carries (the GPU ``kernel_types`` roster, less the four
        the manifest does not declare and the kernel component has not migrated)."""
        return {_PARTITIONED: GLADensePrefillPartitionedKernel}

    def _validate(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        initial_state: Optional[torch.Tensor],
        cu_seqlens: Optional[torch.Tensor],
        cu_seqlens_cpu: Optional[torch.Tensor],
    ) -> None:
        """Check the manifest's dtype and shape rules (O1: via the device backend)."""
        backend = get_device_backend()
        named = {"q": q, "k": k, "v": v, "g": g}
        for name, tensor in named.items():
            if not backend.is_device_tensor(tensor):
                raise ValueError(
                    f"{type(self).__name__} runs on {backend.name}; got {name} on {tensor.device}"
                )
        if q.dtype not in _GLA_DTYPES:
            raise ValueError(f"q must be float16 or bfloat16, got {q.dtype}")
        for name, tensor in (("k", k), ("v", v), ("g", g)):
            if tensor.dtype != q.dtype:
                raise ValueError(f"{name} must share q's dtype {q.dtype}, got {tensor.dtype}")
        if q.dim() != 4 or k.dim() != 4 or v.dim() != 4 or g.dim() != 4:
            raise ValueError("q, k, v, g must be 4-D (B, S, H, D)")

        batch, seq_len, heads, dim_k = q.shape
        if tuple(k.shape) != (batch, seq_len, heads, dim_k):
            raise ValueError(f"k must be shaped like q {tuple(q.shape)}, got {tuple(k.shape)}")
        if tuple(g.shape) != (batch, seq_len, heads, dim_k):
            raise ValueError(f"g must be shaped like q {tuple(q.shape)}, got {tuple(g.shape)}")
        if v.shape[:3] != (batch, seq_len, heads):
            raise ValueError(
                f"v must be (B, S, H, V) with q's prefix {(batch, seq_len, heads)}, "
                f"got {tuple(v.shape)}"
            )
        dim_v = v.shape[-1]
        if dim_k <= 0 or dim_v <= 0:
            raise ValueError(f"K and V must be positive, got K={dim_k}, V={dim_v}")

        if cu_seqlens is not None:
            if cu_seqlens.dim() != 1 or cu_seqlens.numel() < 2:
                raise ValueError("cu_seqlens must be a 1-D prefix sum with at least two entries")
            if cu_seqlens.dtype != torch.int64:
                raise ValueError(f"cu_seqlens must be int64, got {cu_seqlens.dtype}")
            if not backend.is_device_tensor(cu_seqlens):
                raise ValueError("cu_seqlens must live on the device")
            if batch != 1:
                raise ValueError(f"a packed call carries one row axis, got B={batch}")
            if int(cu_seqlens[-1]) != seq_len:
                raise ValueError(f"cu_seqlens must end at S={seq_len}, got {int(cu_seqlens[-1])}")
        if cu_seqlens_cpu is not None:
            if cu_seqlens is None:
                raise ValueError("cu_seqlens_cpu is valid only with cu_seqlens")
            if backend.is_device_tensor(cu_seqlens_cpu):
                raise ValueError("cu_seqlens_cpu must be a host tensor")
            if cu_seqlens_cpu.dtype != torch.int64:
                raise ValueError(f"cu_seqlens_cpu must be int64, got {cu_seqlens_cpu.dtype}")
            if int(cu_seqlens_cpu[-1]) != seq_len:
                raise ValueError(
                    f"cu_seqlens_cpu must end at S={seq_len}, got {int(cu_seqlens_cpu[-1])}"
                )

        if initial_state is not None:
            sequences = batch if cu_seqlens is None else int(cu_seqlens.numel() - 1)
            expected = (sequences, heads, dim_k, dim_v)
            if tuple(initial_state.shape) != expected:
                raise ValueError(
                    f"initial_state must be {expected}, got {tuple(initial_state.shape)}"
                )
            if initial_state.dtype != torch.float32:
                raise ValueError(
                    f"initial_state is the FP32 recurrent state, got {initial_state.dtype}"
                )
            if not backend.is_device_tensor(initial_state):
                raise ValueError("initial_state must live on the device")

    def gla_call(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        initial_state: Optional[torch.Tensor],
        cu_seqlens: Optional[torch.Tensor],
    ) -> GLACall:
        """State what one call is (the GPU ``GLACall``'s fields).

        On NPU it is the region-selection input, the kernel cache key and the roofline's
        shape record.
        """
        batch, seq_len, heads, dim_k = q.shape
        varlen = cu_seqlens is not None
        return GLACall(
            batch=int(batch),
            seq_len=int(seq_len),
            heads=int(heads),
            dim_k=int(dim_k),
            dim_v=int(v.shape[-1]),
            dtype=q.dtype,
            scale=self.scale if self.scale is not None else dim_k**-0.5,
            varlen=varlen,
            has_initial_state=initial_state is not None,
            num_sequences=int(batch) if not varlen else int(cu_seqlens.numel() - 1),
            device_index=q.device.index,
        )

    def _kernel_key(self, call: GLACall) -> str:
        """Pick the region that serves this call (the GPU roster's order).

        The GPU asked each implementation's ``refusal`` and took the one no other was
        preferred over; here the roster holds one region, so the call is either served by
        it or refused (K8).
        """
        reason = partitioned_refusal(call)
        if reason is None:
            return _PARTITIONED
        raise ValueError(
            f"no GLA forward region serves this call: {_PARTITIONED} ({reason}). Call: {call}"
        )

    def _get_or_create_kernel(self, call: GLACall) -> Kernel:
        """Return the kernel for this call shape, building it once."""
        key = (
            self._kernel_key(call),
            call.batch,
            call.seq_len,
            call.heads,
            call.dim_k,
            call.dim_v,
            call.dtype,
            call.scale,
            call.has_initial_state,
            call.num_sequences,
            call.device_index,
        )
        kernel = self._kernel_cache.get(key)
        if kernel is not None:
            return kernel
        kernel = self.kernel_map[key[0]](
            call.batch,
            call.seq_len,
            call.heads,
            call.dim_k,
            call.dim_v,
            call.scale,
            call.dtype,
            has_initial_state=call.has_initial_state,
            device_index=call.device_index,
        )
        self._kernel_cache[key] = kernel
        return kernel

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        cu_seqlens_cpu: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run GLA prefill and return ``(o, final_state)``.

        Args:
            q: Queries, ``(B, S, H, K)``; float16 or bfloat16.
            k: Keys, the same shape and dtype as ``q``.
            v: Values, ``(B, S, H, V)``, the same dtype; ``V`` may differ from ``K``.
            g: Log-space gate, the same shape and dtype as ``q``.
            initial_state: FP32 ``(N, H, K, V)`` state to continue from, or ``None`` to
                start from zero.  ``N`` is ``B``, or the packed sequence count.
            cu_seqlens: Device int64 prefix sum of the packed row lengths, ``B == 1``.
            cu_seqlens_cpu: The same offsets on the host.

        Returns:
            ``o`` like ``v`` and the FP32 ``final_state`` of every sequence.

        Raises:
            ValueError: Shapes, dtypes, devices or optional-input combinations violate
                the contract above, or no migrated region serves the call.  A packed
                (``cu_seqlens``) call, a single-token decode and a row that is not a
                whole number of 1024-token partitions are all refused, because the four
                regions that served them on the GPU are not migrated.
        """
        tensors = tuple(
            tensor.contiguous() if tensor is not None else None
            for tensor in (q, k, v, g, initial_state, cu_seqlens, cu_seqlens_cpu)
        )
        q, k, v, g, initial_state, cu_seqlens, cu_seqlens_cpu = tensors
        self._validate(q, k, v, g, initial_state, cu_seqlens, cu_seqlens_cpu)
        call = self.gla_call(q, k, v, initial_state, cu_seqlens)
        kernel = self._get_or_create_kernel(call)
        self._last_call = call
        self.dtype = call.dtype
        return kernel(q, k, v, g, initial_state, cu_seqlens, cu_seqlens_cpu)

    def eval_roofline(self) -> tuple[int, int]:
        """Return ``(flops, bytes)`` for the last call this op ran.

        ``flops`` is the GPU manifest formula verbatim: the GLA recurrence per token and
        head costs five ``K x V`` products (the decay scaling, the ``k v^T`` update, the
        ``q^T S`` readout twice) plus ``K + V`` elementwise terms.

        ``bytes`` is the arithmetic the GPU op counted (its smoke test pins the tiny
        packed call at 2568 bytes): ``q``, ``k``, ``g`` (``K`` wide each), ``v`` and ``o``
        (``V`` wide) move once in ``elem_bytes``; the FP32 state is written once and, when
        the call is seeded, read once more; a packed call also reads its device int64
        offset vector (the host copy is not device traffic).
        """
        call = self._last_call
        if call is None:
            raise RuntimeError(
                "GLAFwdOp.eval_roofline() needs a call: shapes come from the tensors, so "
                "run forward() first."
            )
        flops = (
            call.batch
            * call.heads
            * call.seq_len
            * (5 * call.dim_k * call.dim_v + call.dim_k + call.dim_v)
        )
        tokens = call.batch * call.seq_len * call.heads
        elem_bytes = call.dtype.itemsize
        activation_elems = tokens * (3 * call.dim_k + 2 * call.dim_v)
        state_elems = call.num_sequences * call.heads * call.dim_k * call.dim_v
        state_copies = 2 if call.has_initial_state else 1
        offset_bytes = (call.num_sequences + 1) * 8 if call.varlen else 0
        total_bytes = activation_elems * elem_bytes + state_copies * state_elems * 4 + offset_bytes
        return int(flops), int(total_bytes)
