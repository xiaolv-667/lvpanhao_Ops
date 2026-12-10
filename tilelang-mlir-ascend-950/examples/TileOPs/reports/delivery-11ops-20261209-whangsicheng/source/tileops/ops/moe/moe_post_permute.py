"""MoE post-permute operator (NPU).

Restore token order and apply the routing epilogue::

    output[t] = sum_k topk_weights[t, k] * expert_output[inverse_indices[t*K + k]]

The kernel takes the expert-major slab ``[T * K, H]`` and the inverse indices the
pre-permute stage produced, and writes ``[T, H]``.

Adaptation from GPU (TileOPs) to NPU:

- The GPU op delegates to ``MoEPostPermuteFwdOp`` inside a staged pipeline; the
  NPU project keeps the kernel from the 2026-11-23 migration and had no Op
  wrapper, so this class adds one (needed by ``FusedMoEExpertsFwdOp``).
- ``eval_roofline`` uses the GPU manifest entry's expressions: ``flops = 2*T*K*H``
  and the traffic model recorded there (the expert slab, one weight per route and
  the inverse indices read once, the ``[T, H]`` output written).
"""

from __future__ import annotations

from typing import Dict, Optional

import torch

from tileops.device import get_device_backend
from tileops.kernels.kernel_base import Kernel
from tileops.kernels.moe import MoEPostPermuteKernel
from tileops.ops.op_base import Op

__all__ = ["MoEPostPermuteFwdOp"]

_KERNEL_KEY = "post_permute"
_DTYPES = (torch.float16, torch.bfloat16)


class MoEPostPermuteFwdOp(Op):
    """``[T*K, H]`` expert slab + weights -> ``[T, H]`` token-major output.

    Args:
        routed_scaling_factor: Multiplies the reduced result (GPU epilogue).
        out_dtype: Optional output dtype override.
        kernel_map: Optional override for kernel dispatch.
    """

    def __init__(
        self,
        *,
        routed_scaling_factor: float = 1.0,
        out_dtype: Optional[torch.dtype] = None,
        kernel_map: Optional[Dict[str, Kernel]] = None,
    ) -> None:
        self.routed_scaling_factor = routed_scaling_factor
        self.out_dtype = out_dtype
        self._last_call: Optional[dict] = None
        self.dispatch_kernel(kernel_map)
        self.kernel: Optional[Kernel] = None

    @property
    def default_kernel_map(self) -> Dict[str, Kernel]:
        return {_KERNEL_KEY: MoEPostPermuteKernel}

    def _validate(self, expert_output, topk_weights, inverse_indices, out) -> None:
        backend = get_device_backend()
        for name, tensor in (
            ("expert_output", expert_output),
            ("topk_weights", topk_weights),
            ("inverse_indices", inverse_indices),
        ):
            if not backend.is_device_tensor(tensor):
                raise ValueError(f"{name} must be on the {backend.name} device")
        if expert_output.dim() != 2:
            raise ValueError("expert_output must be [T * K, H]")
        if topk_weights.dim() != 2:
            raise ValueError("topk_weights must be [T, K]")
        if inverse_indices.dim() != 1:
            raise ValueError("inverse_indices must be [T * K]")
        num_routes, hidden = expert_output.shape
        tokens, top_k = topk_weights.shape
        if num_routes != tokens * top_k:
            raise ValueError(
                "expert_output's row count must be T * K (%d != %d)"
                % (num_routes, tokens * top_k)
            )
        if inverse_indices.numel() != num_routes:
            raise ValueError("inverse_indices must hold T * K entries")
        if expert_output.dtype not in _DTYPES:
            raise TypeError(f"expert_output dtype must be one of {_DTYPES}")
        if out is not None and out.shape != (tokens, hidden):
            raise ValueError("out must be [T, H]")

    def forward(
        self,
        expert_output: torch.Tensor,
        topk_weights: torch.Tensor,
        inverse_indices: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        self._validate(expert_output, topk_weights, inverse_indices, out)
        kernel = self.kernel_map[_KERNEL_KEY]()
        self.kernel = kernel
        tokens, top_k = topk_weights.shape
        self._last_call = {
            "tokens": tokens,
            "top_k": top_k,
            "hidden": expert_output.shape[1],
            "dtype": expert_output.dtype,
        }
        return kernel(
            expert_output,
            inverse_indices,
            topk_weights,
            out=out,
            out_dtype=self.out_dtype,
            routed_scaling_factor=self.routed_scaling_factor,
        )

    def eval_roofline(self) -> tuple[int, int]:
        if self._last_call is None:
            raise RuntimeError("MoEPostPermuteFwdOp.eval_roofline() needs a call first")
        call = self._last_call
        tokens, top_k, hidden = call["tokens"], call["top_k"], call["hidden"]
        flops = 2 * tokens * top_k * hidden
        elem = call["dtype"].itemsize
        nbytes = (tokens * top_k * hidden + 2 * tokens * top_k) * elem + tokens * hidden * elem
        return int(flops), int(nbytes)
