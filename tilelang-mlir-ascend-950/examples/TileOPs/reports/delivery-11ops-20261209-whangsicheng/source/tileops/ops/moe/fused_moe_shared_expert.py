"""Fused MoE with a shared expert (NPU).

Two branches over the same tokens:

  routed  = FusedMoEFwdOp(hidden_states, gating_output, w_gate_up, w_down, ...)
  shared  = SharedExpertMLPFwdOp(hidden_states, shared_w_gate_up, shared_w_down)
  return (shared, routed)

A **composite**: no kernel of its own. The GPU op extends ``FusedMoE`` and adds
``shared_expert`` to its delegates; the NPU ``Op`` base has no delegate
machinery, so this class subclasses ``FusedMoEFwdOp`` and holds the shared
expert directly.

``tp_size`` / ``tp_rank`` sharding is not carried: the NPU port serves the
single-rank contract the manifest's migrated region declares, and the shared
weights are taken whole.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch

from tileops.ops.moe.fused_moe import FusedMoEFwdOp
from tileops.ops.moe.shared_expert_mlp import SharedExpertMLPFwdOp

__all__ = ["FusedMoESharedExpertFwdOp"]


class FusedMoESharedExpertFwdOp(FusedMoEFwdOp):
    """Return ``(shared_output, routed_output)``, both ``[T, H]``.

    Args:
        layout: Contiguous layout shared by the expert stages.
        num_local_experts: Experts this rank owns.
        top_k: Routes per token.
        scoring_func, renormalize, routed_scaling_factor, num_expert_group,
        topk_group, activation: As ``FusedMoEFwdOp``.
    """

    def __init__(
        self,
        layout,
        num_local_experts: int,
        top_k: int,
        scoring_func: str = "softmax",
        renormalize: bool = False,
        routed_scaling_factor: float = 1.0,
        num_expert_group: int = 1,
        topk_group: int = 1,
        activation: str = "silu_and_mul",
        *,
        kernel_map: Optional[dict] = None,
    ) -> None:
        super().__init__(
            layout,
            num_local_experts,
            top_k,
            scoring_func=scoring_func,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            activation=activation,
            kernel_map=kernel_map,
        )
        self.shared_expert = SharedExpertMLPFwdOp(kernel_map=kernel_map)

    def forward(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        w_gate_up: torch.Tensor,
        w_down: torch.Tensor,
        shared_w_gate_up: Optional[torch.Tensor] = None,
        shared_w_down: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
        *,
        correction_bias: Optional[torch.Tensor] = None,
        b_gate_up: Optional[torch.Tensor] = None,
        b_down: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        routed = super().forward(
            hidden_states,
            gating_output,
            w_gate_up,
            w_down,
            out=out,
            correction_bias=correction_bias,
            b_gate_up=b_gate_up,
            b_down=b_down,
        )
        shared = None
        if shared_w_gate_up is not None:
            if shared_w_down is None:
                raise ValueError("shared_w_down is required with shared_w_gate_up")
            shared = self.shared_expert(hidden_states, shared_w_gate_up, shared_w_down)
        return shared, routed

    def eval_roofline(self) -> tuple[int, int]:
        flops, nbytes = super().eval_roofline()
        if self.shared_expert is not None:
            try:
                f, b = self.shared_expert.eval_roofline()
            except RuntimeError:
                return int(flops), int(nbytes)
            flops += f
            nbytes += b
        return int(flops), int(nbytes)
