"""DeltaNetFwdOp -- ungated delta-rule inference forward (NPU).

Ported from the GPU op ``{gpu_repo_root}/src/tileops/ops/linear_attention/deltanet/fwd.py``.

The input layout is ``[B, T, H, D]``.  One call covers equal-length prefill,
packed-varlen prefill and single-token decode::

    S_0 given (else zero)
    for each chunk / token:
        v_new = beta * (v - K S)          # the delta-rule update
        o     = scale * Q S + tril(scale Q K^T) v_new
        S    += K^T v_new
    o, S_final

The recurrent state is FP32 and belongs to the caller: ``initial_state`` is
optional, while ``(o, final_state)`` is always returned.  ``beta`` carries the
already-transformed update strength; this op applies no sigmoid or other beta
transform.  ``use_qk_l2norm_in_kernel`` takes Q and K unnormalized and
normalizes each head vector inside the programs.

Region dispatch (the GPU ``kernel_types`` roster, K5/K8):

===========================  ===========================================================
kernel key                   serves
===========================  ===========================================================
``deltanet_dense_decode``    one token per sequence, no packed offsets
``deltanet_dense_prefill``   every other call (equal-length or packed)
``deltanet_chunk_prefill``   the GPU's SM89 prefill form, kept in the roster
===========================  ===========================================================

The GPU selected between the two prefill regions by CUDA SM (the partitioned
program on SM90, the chunked program on SM89); ascend has no SM number, so the
partitioned program is the prefill region and the chunked one is retained with
its migrated kernels for a caller that installs it through ``kernel_map``.

NPU adaptations (O1-O6):

- O1: device validation goes through :func:`tileops.device.get_device_backend`
  (``is_device_tensor``) instead of ``tensor.is_cuda``.
- O2: no hard-coded ``device="cuda"`` -- the kernels allocate on the backend.
- O3: no ``tune`` parameter (heuristic config selection only); a kernel is built
  once per call shape and cached.
- O4: ``get_sm_version`` is not imported; the region predicates replace the GPU
  arch check (``Kernel.unavailable``).
- O5: no ``compile_boundary.register_instance`` (not used on NPU).
- O6: the op-specific flow is preserved -- the GPU op states the call as a
  ``DeltaNetCall`` and lets ``kernel_for("deltanet", call)`` dispatch over the
  roster in ``kernel_types``; the NPU port keeps the same call record and the
  same dispatch point (``_get_or_create_kernel``), with the roster resolution
  spelled out in ``_kernel_key`` because the NPU ``Kernel`` base has no
  ``refusal``/``entry_for`` machinery.
"""

from typing import Dict, Optional, Tuple

import torch

from tileops.device import get_device_backend
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.linear_attention.deltanet_fwd import (
    DeltaNetChunkPrefillFwdKernel,
    DeltaNetDenseDecodeFwdKernel,
    DeltaNetDensePrefillFwdKernel,
)
from tileops.kernels.linear_attention.deltanet_fwd.deltanet_fwd import (
    DeltaNetCall,
    chunk_prefill_refusal,
    decode_refusal,
    prefill_refusal,
)
from tileops.ops.op_base import Op

__all__ = ["DeltaNetFwdOp"]

_DELTANET_DTYPES = (torch.float16, torch.bfloat16)


class DeltaNetFwdOp(Op):
    """Inference forward for the ungated delta rule.

    Args:
        scale: Query scale, or ``None`` for ``K**-0.5``.
        use_qk_l2norm_in_kernel: Normalize Q and K inside the programs.
        kernel_map: Optional override of the region roster (O3/O6).
    """

    def __init__(
        self,
        scale: Optional[float] = None,
        use_qk_l2norm_in_kernel: bool = False,
        kernel_map: Optional[Dict[str, Kernel]] = None,
    ) -> None:
        if scale is not None and not (-float("inf") < scale < float("inf")):
            raise ValueError(f"scale must be finite, got {scale}")
        self.scale = scale
        self.use_qk_l2norm_in_kernel = use_qk_l2norm_in_kernel
        self.dispatch_kernel(kernel_map)
        self._kernel_cache: Dict[tuple, Kernel] = {}
        self._last_call: Optional[DeltaNetCall] = None

    @property
    def default_kernel_map(self) -> Dict[str, Kernel]:
        """The GPU ``kernel_types`` roster, kept in full (K5)."""
        return {
            "deltanet_dense_decode": DeltaNetDenseDecodeFwdKernel,
            "deltanet_dense_prefill": DeltaNetDensePrefillFwdKernel,
            "deltanet_chunk_prefill": DeltaNetChunkPrefillFwdKernel,
        }

    def _validate(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        initial_state: Optional[torch.Tensor],
        cu_seqlens: Optional[torch.Tensor],
        cu_seqlens_cpu: Optional[torch.Tensor],
    ) -> None:
        """Check the manifest's dtype and shape rules (O1: via the device backend)."""
        backend = get_device_backend()
        named = {"q": q, "k": k, "v": v, "beta": beta}
        for name, tensor in named.items():
            if not backend.is_device_tensor(tensor):
                raise ValueError(
                    f"{type(self).__name__} runs on {backend.name}; got {name} on {tensor.device}"
                )
        if q.dtype not in _DELTANET_DTYPES:
            raise ValueError(f"q must be float16 or bfloat16, got {q.dtype}")
        for name, tensor in (("k", k), ("v", v), ("beta", beta)):
            if tensor.dtype != q.dtype:
                raise ValueError(f"{name} must share q's dtype {q.dtype}, got {tensor.dtype}")
        if q.dim() != 4 or k.dim() != 4 or v.dim() != 4 or beta.dim() != 3:
            raise ValueError("q, k, v must be 4-D (B, S, H, D) and beta 3-D (B, S, H)")

        batch, seq_len, heads, dim_k = q.shape
        _, k_seq, k_heads, k_dim = k.shape
        if (k_seq, k_heads, k_dim) != (seq_len, heads, dim_k):
            raise ValueError(f"k must be shaped like q {tuple(q.shape)}, got {tuple(k.shape)}")
        if v.shape[:3] != (batch, seq_len, heads):
            raise ValueError(
                f"v must be (B, S, H, V) with q's prefix {(batch, seq_len, heads)}, "
                f"got {tuple(v.shape)}"
            )
        dim_v = v.shape[-1]
        if beta.shape != (batch, seq_len, heads):
            raise ValueError(
                f"beta must be (B, S, H) = {(batch, seq_len, heads)}, got {tuple(beta.shape)}"
            )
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
                raise ValueError(
                    f"cu_seqlens must end at S={seq_len}, got {int(cu_seqlens[-1])}"
                )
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

    def deltanet_call(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        initial_state: Optional[torch.Tensor],
        cu_seqlens: Optional[torch.Tensor],
    ) -> DeltaNetCall:
        """State what one call is (the GPU ``DeltaNetCall``'s fields).

        On NPU it is the region-selection input, the kernel cache key and the
        roofline's shape record.
        """
        del beta
        batch, seq_len, heads, dim_k = q.shape
        varlen = cu_seqlens is not None
        return DeltaNetCall(
            batch=int(batch),
            seq_len=int(seq_len),
            heads=int(heads),
            dim_k=int(dim_k),
            dim_v=int(v.shape[-1]),
            dtype=q.dtype,
            scale=self.scale if self.scale is not None else dim_k**-0.5,
            l2norm=self.use_qk_l2norm_in_kernel,
            varlen=varlen,
            has_initial_state=initial_state is not None,
            num_sequences=int(batch) if not varlen else int(cu_seqlens.numel() - 1),
            device_index=q.device.index,
        )

    def _kernel_key(self, call: DeltaNetCall) -> str:
        """Pick the region that serves this call (the GPU roster's order).

        The GPU asked each implementation's ``refusal`` and took the one no other
        was preferred over; the two prefill regions never overlapped there because
        the SM availability split them (K5).  Here the roster is walked in the
        declared order; the chunked region's predicate is a superset of the
        partitioned one's, so a call the partitioned region accepts never reaches
        it -- it stays selectable through ``kernel_map``.
        """
        if decode_refusal(call) is None:
            return "deltanet_dense_decode"
        prefill = prefill_refusal(call)
        if prefill is None:
            return "deltanet_dense_prefill"
        chunked = chunk_prefill_refusal(call)
        if chunked is None:
            return "deltanet_chunk_prefill"
        raise ValueError(
            "no DeltaNet forward region serves this call: "
            f"deltanet_dense_decode ({decode_refusal(call)}); "
            f"deltanet_dense_prefill ({prefill}); "
            f"deltanet_chunk_prefill ({chunked}). Call: {call}"
        )

    def _get_or_create_kernel(self, call: DeltaNetCall) -> Kernel:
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
            call.l2norm,
            call.varlen,
            call.has_initial_state,
            call.num_sequences,
            call.device_index,
        )
        kernel = self._kernel_cache.get(key)
        if kernel is not None:
            return kernel
        region = key[0]
        if region == "deltanet_dense_decode":
            kernel = self.kernel_map[region](
                call.batch,
                call.heads,
                call.dim_k,
                call.scale,
                call.dtype,
                call.l2norm,
                call.has_initial_state,
                device_index=call.device_index,
            )
        else:
            # Both prefill regions take the partitioned call's facts; the chunked
            # region derives its own build from them.
            kernel = self.kernel_map[region](
                call.batch,
                call.heads,
                call.seq_len,
                call.num_sequences,
                call.varlen,
                call.dim_k,
                call.scale,
                call.dtype,
                l2norm=call.l2norm,
                device_index=call.device_index,
            )
        self._kernel_cache[key] = kernel
        return kernel

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        beta: torch.Tensor,
        initial_state: Optional[torch.Tensor] = None,
        cu_seqlens: Optional[torch.Tensor] = None,
        cu_seqlens_cpu: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run prefill or decode and return ``(o, final_state)``.

        Args:
            q: Queries, ``(B, S, H, K)``; float16 or bfloat16.
            k: Keys, the same shape and dtype as ``q``.
            v: Values, ``(B, S, H, V)``, the same dtype; ``V`` may differ from ``K``.
            beta: Step sizes, ``(B, S, H)``, the input dtype, already transformed.
            initial_state: FP32 ``(N, H, K, V)`` state to continue from, or ``None``
                to start from zero.  ``N`` is ``B``, or the packed sequence count.
            cu_seqlens: Device int64 prefix sum of the packed row lengths, ``B == 1``.
            cu_seqlens_cpu: The same offsets on the host; a packed call that passes
                them may be partitioned across the device's cores.

        Returns:
            ``o`` like ``v`` and the FP32 ``final_state`` of every sequence.

        Raises:
            ValueError: Shapes, dtypes, devices or optional-input combinations
                violate the contract above, or no region serves the call.
        """
        tensors = tuple(
            tensor.contiguous() if tensor is not None else None
            for tensor in (q, k, v, beta, initial_state, cu_seqlens, cu_seqlens_cpu)
        )
        q, k, v, beta, initial_state, cu_seqlens, cu_seqlens_cpu = tensors
        self._validate(q, k, v, beta, initial_state, cu_seqlens, cu_seqlens_cpu)
        call = self.deltanet_call(q, k, v, beta, initial_state, cu_seqlens)
        kernel = self._get_or_create_kernel(call)
        self._last_call = call
        self.dtype = call.dtype
        return kernel(q, k, v, beta, initial_state, cu_seqlens, cu_seqlens_cpu)

    def eval_roofline(self) -> tuple[int, int]:
        """Return ``(flops, bytes)`` for the last call this op ran.

        Ported from the GPU entry's roofline: the state contraction is
        ``6 * K * V`` FLOP per token and head (three GEMM pairs over the chunk /
        recurrence), plus ``2 * K`` for the query contraction; a normalized call
        adds ``3 * K + 2`` per Q and per K head vector (sum of squares, epsilon,
        reciprocal square root, scale).  Bytes are the arithmetic the GPU op
        counted: every activation moves once in ``elem_bytes``, the FP32 state is
        read and written once, and a packed call also reads both offset vectors.
        """
        call = self._last_call
        if call is None:
            raise RuntimeError(
                "DeltaNetFwdOp.eval_roofline() needs a call: shapes come from the "
                "tensors, so run forward() first."
            )
        tokens = call.batch * call.seq_len * call.heads
        flops = tokens * (6 * call.dim_k * call.dim_v + 2 * call.dim_k)
        if call.l2norm:
            flops += 2 * tokens * (3 * call.dim_k + 2)
        elem_bytes = call.dtype.itemsize
        # q, k, v and beta read, o written -- all in the input dtype.
        activation_elems = tokens * (2 * call.dim_k + 2 * call.dim_v + 1)
        state_elems = call.num_sequences * call.heads * call.dim_k * call.dim_v
        offset_bytes = 2 * (call.num_sequences + 1) * 8 if call.varlen else 0
        total_bytes = activation_elems * elem_bytes + 2 * state_elems * 4 + offset_bytes
        return int(flops), int(total_bytes)
