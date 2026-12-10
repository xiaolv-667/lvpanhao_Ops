"""NPU kernel package for TopKTopPMaskFwdOp (one fused top-k + top-p Kernel class)."""

from tileops.kernels.sampling.top_k_top_p_mask.top_k_top_p_mask import TopKTopPMaskFwdKernel

__all__ = ["TopKTopPMaskFwdKernel"]
