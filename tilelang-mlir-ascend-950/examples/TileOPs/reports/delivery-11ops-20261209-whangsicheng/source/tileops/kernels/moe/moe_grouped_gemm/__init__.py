"""NPU kernel package for MoEGroupedGemmFwdOp (one Kernel class)."""

from tileops.kernels.moe.moe_grouped_gemm.moe_grouped_gemm import (
    MGroupedGemmCall,
    MoEGroupedGemmKernel,
)

__all__ = ["MGroupedGemmCall", "MoEGroupedGemmKernel"]
