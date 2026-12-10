"""Performance benchmarks for TopKTopPMaskFwdOp (NPU).

Ported from the GPU TileOPs ``benchmarks/ops/bench_top_k_top_p_mask.py``.  There
the case came from the ops manifest (``bench.cases(TopKTopPMaskFwdOp)``: the
entry's workload rows) and compared the TileOps kernel against three baselines:

- ``torch-ref`` -- the ``workloads/sampling.py``
  ``top_p_mask(top_k_mask(logits, k), p)`` reference.  It is an accuracy-only
  golden (S6 rule): it stays in ``tests/ops/test_top_k_top_p_mask.py`` and is
  not benchmarked here.
- ``torch-compile`` -- that same reference under ``torch.compile``, so also an
  accuracy reference, not a performance baseline.
- vLLM's ``apply_top_k_top_p`` -- a real baseline, but vLLM has no Ascend build
  in this environment, so the NPU benchmark records the TileOps kernel only.

The roofline FLOP and byte counts come from ``TopKTopPMaskFwdOp.eval_roofline()``
(the GPU file took them from the same method).

Multi-input note: ``TopKTopPMaskFwdOp`` has three tensor inputs (``logits``,
``k`` and ``p``), so ``workloads_to_params`` cannot be used (its single-input
workload contract raises ``KeyError`` for multi-input ops).  ``_manifest_params``
turns the manifest workloads into params, the same pattern as
``bench_top_k_mask.py``.

Adaptations (T3-T4):

- T3: the GPU ``bench.cases`` policy knob (and its ``request_tune``) is removed
  -- the NPU project uses heuristic config selection only.
- T4: there is no "No configurations to tune" try/except to remove.
"""

import pytest
import torch

from tileops.benchmark.benchmark_base import BenchmarkReport, ManifestBenchmark
from tileops.manifest import load_workloads
from tileops.ops.sampling.top_k_top_p_mask import TopKTopPMaskFwdOp
from tileops.workloads.sampling import TopKTopPMaskWorkload

_TOP_K_TOP_P_MASK_OP = "TopKTopPMaskFwdOp"


def _top_k_top_p_mask_args(workload: dict) -> tuple:
    """The op's call extents of one manifest workload: (B, V, k_list)."""
    return (workload["B"], workload["V"], workload["k_list"])


def _manifest_params(workloads: list[dict]) -> list:
    """Params from manifest workloads (multi-input op -- no ``workloads_to_params``)."""
    params = []
    for workload in workloads:
        label = workload.get("label", "manifest")
        marks = ()
        if reason := workload.get("bench_skip_reason"):
            marks = (pytest.mark.skip(reason=reason),)
        args = _top_k_top_p_mask_args(workload)
        for dtype_name in workload["dtypes"]:
            dtype = getattr(torch, dtype_name)
            params.append(
                pytest.param(
                    *args,
                    dtype,
                    id=f"{label}-{dtype_name}",
                    marks=marks,
                )
            )
    return params


_TOP_K_TOP_P_MASK_BENCH_PARAMS = _manifest_params(load_workloads(_TOP_K_TOP_P_MASK_OP))


@pytest.mark.parametrize("B, V, k_list, dtype", _TOP_K_TOP_P_MASK_BENCH_PARAMS)
def test_top_k_top_p_mask_bench(B: int, V: int, k_list: list, dtype: torch.dtype) -> None:
    workload = TopKTopPMaskWorkload(B, V, k_list, dtype)
    inputs = workload.gen_inputs()

    op = TopKTopPMaskFwdOp()
    bm = ManifestBenchmark(_TOP_K_TOP_P_MASK_OP, op, workload)
    result = bm.profile(op, *inputs)
    BenchmarkReport.record(op, locals(), result, tag="tileops")


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
