"""MoEPostPermuteFwdOp NPU kernel wrapper (Stage 5 integration package)."""

from tileops.kernels.kernel_base import Kernel

# baseline / perf_opt 双 import 切换块（两路导出符号成对切换，禁止只切一半）
# baseline 分支：
# from tileops.kernels.moe.moe_post_permute.moe_post_permute_kernel import (
#     MoEPostPermuteKernel as _NPUKernel,
#     moe_post_permute_fwd as _moe_post_permute_fwd,
# )

# Stage 4 采纳（perf_opt 激活）：
from tileops.kernels.moe.moe_post_permute.moe_post_permute_kernel.perf_opt.moe_post_permute_fwd import (  # noqa: E501
    MoEPostPermuteKernel as _NPUKernel,
    moe_post_permute_fwd as _moe_post_permute_fwd,
)

moe_post_permute_fwd = _moe_post_permute_fwd


class MoEPostPermuteKernel(Kernel):
    """Wrapper Kernel exposing the integrated package under the NPU project."""

    ascend_mode = "Developer"

    def __call__(self, expert_output, inverse_indices, topk_weights, out=None,
                 out_dtype=None, routed_scaling_factor=1.0):
        return _NPUKernel()(
            expert_output, inverse_indices, topk_weights, out=out,
            out_dtype=out_dtype, routed_scaling_factor=routed_scaling_factor,
        )

    def forward(self, *args, **kwargs):
        """``Kernel`` declares ``forward`` abstract; the NPU wrapper calls through."""
        return self(*args, **kwargs)


__all__ = ["MoEPostPermuteKernel", "moe_post_permute_fwd"]
