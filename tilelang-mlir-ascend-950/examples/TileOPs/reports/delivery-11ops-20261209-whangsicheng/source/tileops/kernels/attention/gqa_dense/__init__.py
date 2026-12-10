"""Dense GQA forward kernel package (``GQADenseWSKernel`` / ``GQADenseSlidingWindowKernel``)."""

from tileops.kernels.attention.gqa_dense.gqa_dense import (
    GQADenseSlidingWindowKernel,
    GQADenseWSKernel,
)

__all__ = ["GQADenseSlidingWindowKernel", "GQADenseWSKernel"]
