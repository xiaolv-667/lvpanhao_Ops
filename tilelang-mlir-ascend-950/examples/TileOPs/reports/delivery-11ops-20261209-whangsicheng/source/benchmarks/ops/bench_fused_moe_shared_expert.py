"""Performance benchmark for FusedMoESharedExpertFwdOp (NPU, report only).

The composite's FLOPs and bytes come from ``Op.eval_roofline()``, which sums the
stages' rooflines; ``ManifestBenchmark`` reads them the same way it does for the
leaf ops, so the numbers stay on the 378 TFLOPS / 1.6 TB/s口径.

Baselines: the GPU file compared against vLLM / FlashInfer / quack; none has an
Ascend backend, so the NPU run records the TileOps composite only.
"""

import pytest
import torch

from tileops.benchmark.benchmark_base import BenchmarkReport, ManifestBenchmark
from tileops.manifest import load_workloads
from tileops.ops.moe.fused_moe_shared_expert import FusedMoESharedExpertFwdOp
from tileops.workloads.moe import FusedMoESharedExpertWorkload

_OP = "FusedMoESharedExpertFwdOp"


def _manifest_params(workloads: list[dict]) -> list:
    params = []
    for workload in workloads:
        label = workload.get("label", "manifest")
        for dtype_name in workload["dtypes"]:
            dtype = getattr(torch, dtype_name)
            params.append(
                pytest.param(
                    workload["T"], workload["E"], workload["H"], workload["F"],
                    workload["S"], workload["top_k"], dtype,
                    id=f"{label}-{dtype_name}",
                )
            )
    return params


_PARAMS = _manifest_params(load_workloads(_OP))


@pytest.mark.parametrize("T, E, H, F, S, top_k, dtype", _PARAMS)
def test_fused_moe_shared_expert_bench(T, E, H, F, S, top_k, dtype) -> None:
    workload = FusedMoESharedExpertWorkload(T, E, H, F, S, top_k, dtype)
    inputs = workload.gen_inputs()

    op = FusedMoESharedExpertFwdOp(
        workload.layout, E, top_k, routed_scaling_factor=2.5, renormalize=True
    )
    bm = ManifestBenchmark(_OP, op, workload)
    result = bm.profile(op, *inputs)
    BenchmarkReport.record(op, locals(), result, tag="tileops")


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
