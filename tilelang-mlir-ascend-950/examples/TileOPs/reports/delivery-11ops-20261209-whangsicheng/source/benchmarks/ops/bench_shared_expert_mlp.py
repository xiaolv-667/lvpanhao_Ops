"""Performance benchmarks for SharedExpertMLPFwdOp (NPU).

Ported from the GPU TileOPs ``benchmarks/ops/bench_fused_moe.py`` -- the
``test_shared_expert_mlp_bench`` case only.  That GPU file is shared with the
routed MoE family (``FusedMoEFwdOp``, ``FusedMoESharedExpertFwdOp`` and their
vLLM / FlashInfer / quack baselines), which is not migrated.

Baselines: the GPU case compared against ``torch-cublas`` (``F.linear`` twice
around the gated activation) and ``quack``'s fused ``gemm_act`` + ``gemm``.
Neither is benchmarked here: quack has no Ascend backend, and the PyTorch path is
a composition of three separate operators (two matmuls and the activation), so
the msprof-based per-case attribution -- which prices one kernel per case -- would
mix them; it stays the correctness reference in
``tests/ops/test_shared_expert_mlp.py``.  The NPU benchmark records the TileOps
kernel only.

Multi-input note: ``SharedExpertMLPFwdOp`` has three tensor inputs, so
``workloads_to_params`` cannot be used (its single-input workload contract raises
``KeyError`` for multi-input ops).  ``_manifest_params`` turns the manifest
workloads into params, the same pattern as ``bench_fused_moe_experts.py``.

Adaptations (T3-T4):

- T3: the GPU ``bench.cases`` / ``request_tune`` policy knob is removed -- NPU
  uses heuristic config selection only.
- T4: there is no "No configurations to tune" try/except to remove.
"""

import pytest
import torch

from tileops.benchmark.benchmark_base import BenchmarkReport, ManifestBenchmark
from tileops.manifest import load_workloads
from tileops.ops.moe.shared_expert_mlp import SharedExpertMLPFwdOp
from tileops.workloads.moe import SharedExpertMLPWorkload

_SHARED_EXPERT_MLP_OP = "SharedExpertMLPFwdOp"


def _shared_expert_mlp_args(workload: dict) -> tuple:
    """The op's call extents of one manifest workload: (T, H, S)."""
    return (workload["T"], workload["H"], workload["S"])


def _manifest_params(workloads: list[dict]) -> list:
    """Params from manifest workloads (multi-input op -- no ``workloads_to_params``)."""
    params = []
    for workload in workloads:
        label = workload.get("label", "manifest")
        marks = ()
        if reason := workload.get("bench_skip_reason"):
            marks = (pytest.mark.skip(reason=reason),)
        for dtype_name in workload["dtypes"]:
            dtype = getattr(torch, dtype_name)
            params.append(
                pytest.param(
                    *_shared_expert_mlp_args(workload),
                    dtype,
                    id=f"{label}-{dtype_name}",
                    marks=marks,
                )
            )
    return params


_SHARED_EXPERT_MLP_BENCH_PARAMS = _manifest_params(load_workloads(_SHARED_EXPERT_MLP_OP))


@pytest.mark.parametrize("T, H, S, dtype", _SHARED_EXPERT_MLP_BENCH_PARAMS)
def test_shared_expert_mlp_bench(T: int, H: int, S: int, dtype: torch.dtype) -> None:
    test = SharedExpertMLPWorkload(T, H, S, dtype)
    inputs = test.gen_inputs()

    op = SharedExpertMLPFwdOp()
    bm = ManifestBenchmark(_SHARED_EXPERT_MLP_OP, op, test)
    result = bm.profile(op, *inputs)
    BenchmarkReport.record(op, locals(), result, tag="tileops")


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
