"""Benchmarks for GLAFwdOp (NPU).

Ported from the GPU TileOPs ``benchmarks/ops/bench_gla.py`` -- the
``test_gla_fwd_bench`` case only.  That GPU file is shared by ``GLAChunkFwdOp`` /
``GLAChunkBwdOp`` / ``GLARecurrentFwdOp`` (not migrated), and its case objects come from
``benchmarks.api`` (manifest calls) timed against FLA.

Baselines: the GPU case compared the TileOps kernel with FLA's ``chunk_gla``.  FLA does
not run on NPU, and the PyTorch per-token recurrence that serves as the ground truth
lives in ``tests/ops/test_gla.py`` -- an accuracy-only reference is not benchmarked
(SKILL S6).  The NPU benchmark therefore records the TileOps kernel alone.

``GLAFwdOp`` is a multi-input op (q, k, v, g plus the optional state), so the
single-input ``workloads_to_params`` contract does not apply; the manifest workloads are
turned into params by ``_manifest_params`` (the same multi-input pattern as
``bench_deltanet_fwd.py``).

Adaptations (T3-T4):

- T3: no ``tune`` policy knob on the op or the run -- heuristic config selection only.
- T4: there is no "No configurations to tune" try/except to remove.
"""

import pytest
import torch

from tileops.benchmark.benchmark_base import BenchmarkReport, ManifestBenchmark
from tileops.manifest import load_workloads
from tileops.ops.linear_attention.gla_fwd import GLAFwdOp
from tileops.workloads.linear_attention import GLAFwdWorkload

_GLA_FWD_OP = "GLAFwdOp"


def _workload_args(workload: dict) -> tuple:
    """Extract the workload arguments of one manifest workload."""
    present = set(workload.get("some") or ())
    return (
        workload["B"],
        workload["S"],
        workload["H"],
        workload["K"],
        workload["V"],
        workload.get("scale"),
        "initial_state" in present,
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
            dtype = getattr(torch, dtype_name)
            params.append(
                pytest.param(
                    *_workload_args(workload),
                    dtype,
                    id=f"{label}-{dtype_name}",
                    marks=marks,
                )
            )
    return params


_GLA_FWD_BENCH_PARAMS = _manifest_params(load_workloads(_GLA_FWD_OP))


@pytest.mark.parametrize(
    "batch, seq_len, heads, dim_k, dim_v, scale, has_initial_state, dtype",
    _GLA_FWD_BENCH_PARAMS,
)
def test_gla_fwd_bench(
    batch: int,
    seq_len: int,
    heads: int,
    dim_k: int,
    dim_v: int,
    scale: float | None,
    has_initial_state: bool,
    dtype: torch.dtype,
) -> None:
    test = GLAFwdWorkload(
        batch,
        seq_len,
        heads,
        dim_k,
        dim_v,
        dtype,
        scale,
        has_initial_state,
    )
    inputs = test.gen_inputs()

    op = GLAFwdOp(scale)
    bm = ManifestBenchmark(_GLA_FWD_OP, op, test)
    result = bm.profile(op, *inputs)
    BenchmarkReport.record(op, locals(), result, tag="tileops")


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
