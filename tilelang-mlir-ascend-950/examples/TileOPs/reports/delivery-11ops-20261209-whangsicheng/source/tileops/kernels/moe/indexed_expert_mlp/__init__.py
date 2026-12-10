"""NPU kernel package for IndexedExpertMLPFwdOp (one class, four stages)."""

from tileops.kernels.moe.indexed_expert_mlp.indexed_expert_mlp import IndexedExpertMLPKernel

__all__ = ["IndexedExpertMLPKernel"]
