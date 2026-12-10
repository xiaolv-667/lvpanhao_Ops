"""Benchmark for MoEPostPermuteFwdOp (NPU, report only)."""

import torch

from tileops.kernels.moe.moe_post_permute.moe_post_permute import moe_post_permute_fwd


def bench_case(T, K, H, dtype=torch.bfloat16, iters=50):
    torch.manual_seed(0)
    eo = (torch.randn(T * K, H) * 0.5).to(dtype).npu()
    w = torch.rand(T, K, dtype=torch.float32, device="npu")
    idx = torch.arange(T * K, dtype=torch.int32, device="npu")
    return moe_post_permute_fwd, (eo, w, idx), iters


if __name__ == "__main__":
    print(bench_case(100, 8, 7168))
