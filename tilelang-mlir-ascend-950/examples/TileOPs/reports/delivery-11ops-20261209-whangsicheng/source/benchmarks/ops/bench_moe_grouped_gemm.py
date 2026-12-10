"""Performance benchmarks for MoEGroupedGemmFwdOp (NPU).

Ported from the GPU TileOPs ``benchmarks/ops/bench_moe_staged.py`` -- the
``test_moe_grouped_gemm_bench`` case only.  That GPU file is shared by the staged
MoE boundaries (``MoEPrePermuteFwdOp``, ``MoEPostPermuteFwdOp``,
``MoEExpertMLPFwdOp``), which are not migrated.

Baselines: the GPU case timed ``torch._grouped_mm`` on the tight-psum layout,
optionally with the per-expert bias and gated activation built around it.
``torch._grouped_mm`` is a CUDA-only kernel with no Ascend backend, so the NPU
benchmark records the TileOps kernel only.  PyTorch stays the correctness
reference in ``tests/ops/test_moe_grouped_gemm.py`` -- accuracy-only references
are not benchmarked.

Multi-input note: ``MoEGroupedGemmFwdOp`` has four tensor inputs (one optional), so
``workloads_to_params`` cannot be used (its single-input workload contract raises
``KeyError`` for multi-input ops).  ``_manifest_params`` turns the manifest
workloads into params, the same pattern as ``bench_fused_moe_experts.py``,
``bench_multi_head_attention.py`` and ``bench_mla.py``; the workload's ``layout``
mapping is resolved through ``layout_spec_from_manifest``.

Adaptations (T3-T4):

- T3: the GPU ``bench.cases`` / ``request_tune`` policy knob is removed -- NPU uses
  heuristic config selection only.
- T4: there is no "No configurations to tune" try/except to remove.
"""

import pytest
import torch

from tileops.benchmark.benchmark_base import BenchmarkReport, ManifestBenchmark
from tileops.manifest import load_workloads
from tileops.ops.moe.moe_grouped_gemm import MoEGroupedGemmFwdOp, layout_spec_from_manifest
from tileops.workloads.moe import MoEGroupedGemmWorkload

_MOE_GROUPED_GEMM_OP = "MoEGroupedGemmFwdOp"


def _workload_of(manifest_workload: dict, dtype: torch.dtype) -> MoEGroupedGemmWorkload:
    """The workload of one manifest entry at one dtype.

    A masked layout has no ``P`` (its rows are ``E * max_m``); a workload that
    passes ``bias`` in ``some`` builds the biased kernel, and ``out_dtype`` is the
    manifest's dtype name resolved to ``torch``.
    """
    out_dtype = manifest_workload.get("out_dtype")
    return MoEGroupedGemmWorkload(
        manifest_workload.get("P"),
        manifest_workload["K"],
        manifest_workload["E"],
        manifest_workload["N"],
        layout_spec_from_manifest(manifest_workload["layout"]),
        dtype,
        activation=manifest_workload.get("activation"),
        out_dtype=None if out_dtype is None else getattr(torch, out_dtype),
        with_bias="bias" in (manifest_workload.get("some") or ()),
    )


def _manifest_params(workloads: list[dict]) -> list:
    """Params from manifest workloads (multi-input op -- no ``workloads_to_params``)."""
    params = []
    for workload in workloads:
        label = workload.get("label", "manifest")
        marks = ()
        if reason := workload.get("bench_skip_reason"):
            marks = (pytest.mark.skip(reason=reason),)
        for dtype_name in workload["dtypes"]:
            params.append(
                pytest.param(
                    workload,
                    getattr(torch, dtype_name),
                    id=f"{label}-{dtype_name}",
                    marks=marks,
                )
            )
    return params


_MOE_GROUPED_GEMM_BENCH_PARAMS = _manifest_params(load_workloads(_MOE_GROUPED_GEMM_OP))


@pytest.mark.parametrize("manifest_workload, dtype", _MOE_GROUPED_GEMM_BENCH_PARAMS)
def test_moe_grouped_gemm_bench(manifest_workload: dict, dtype: torch.dtype) -> None:
    test = _workload_of(manifest_workload, dtype)
    inputs = test.gen_inputs()

    op = MoEGroupedGemmFwdOp(test.layout, **test.op_kwargs)
    bm = ManifestBenchmark(_MOE_GROUPED_GEMM_OP, op, test)
    result = bm.profile(op, *inputs)
    BenchmarkReport.record(op, locals(), result, tag="tileops")


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
