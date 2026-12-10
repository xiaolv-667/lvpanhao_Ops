"""Benchmarks for DeltaNetFwdOp (NPU).

Ported from the GPU TileOPs ``benchmarks/ops/bench_deltanet.py`` -- the
``test_deltanet_fwd_bench`` case only.  That GPU file is shared by
``DeltaNetChunkFwdOp`` / ``DeltaNetChunkBwdOp`` / ``DeltaNetRecurrentFwdOp`` (not
migrated), and its case objects come from ``benchmarks.api`` (manifest calls) with
an FLA baseline.

Baselines: the GPU case timed FLA's ``chunk_delta_rule`` /
``fused_recurrent_delta_rule`` beside the TileOps kernel.  FLA does not run on NPU,
and the PyTorch form of the recurrence is the accuracy reference that stays in
``tests/ops/test_deltanet_fwd.py`` -- an accuracy-only reference is not benchmarked
(SKILL S6).  The NPU benchmark therefore records the TileOps kernel alone.

DeltaNetFwdOp is a multi-input op (q, k, v, beta plus the optional state and
packed offsets), so the single-input ``workloads_to_params`` contract does not
apply; the manifest workloads are turned into params by ``_manifest_params`` (the
same multi-input pattern as ``bench_gqa_dense.py``).

Adaptations (T3-T4):

- T3: no ``tune`` policy knob on the op or the run -- heuristic config selection
  only.
- T4: there is no "No configurations to tune" try/except to remove.
"""

import re

import pytest
import torch

from tileops.benchmark.benchmark_base import BenchmarkReport, ManifestBenchmark
from tileops.manifest import load_workloads
from tileops.ops.linear_attention.deltanet_fwd import DeltaNetFwdOp
from tileops.workloads.linear_attention import DeltaNetFwdWorkload

_DELTANET_FWD_OP = "DeltaNetFwdOp"
_REPEAT = re.compile(r"repeat\((\d+),\s*(\d+)\)")


def _sequence_lengths(workload: dict) -> tuple[int, ...] | None:
    """The packed row lengths a manifest workload declares, or ``None``.

    The GPU manifest writes them as the ``seq_lens`` field, either a literal list
    or the ``repeat(len, count)`` shorthand.
    """
    raw = workload.get("seq_lens")
    if raw is None:
        return None
    if isinstance(raw, str):
        match = _REPEAT.fullmatch(raw.strip())
        if match is None:
            raise ValueError(f"unsupported seq_lens expression {raw!r}")
        return (int(match.group(1)),) * int(match.group(2))
    return tuple(int(value) for value in raw)


def _workload_args(workload: dict) -> tuple:
    """Extract the workload arguments of one manifest workload."""
    if workload["K"] != workload["V"]:
        raise ValueError(
            f"workload {workload.get('label')!r}: the migrated workload generates one "
            f"head width, got K={workload['K']} V={workload['V']}"
        )
    present = set(workload.get("some") or ())
    return (
        workload["B"],
        workload["S"],
        workload["H"],
        workload["K"],
        _sequence_lengths(workload),
        bool(workload.get("use_qk_l2norm_in_kernel", False)),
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


_DELTANET_FWD_BENCH_PARAMS = _manifest_params(load_workloads(_DELTANET_FWD_OP))


@pytest.mark.parametrize(
    "batch, seq_len, heads, dim, sequence_lengths, l2norm, has_initial_state, dtype",
    _DELTANET_FWD_BENCH_PARAMS,
)
def test_deltanet_fwd_bench(
    batch: int,
    seq_len: int,
    heads: int,
    dim: int,
    sequence_lengths: tuple[int, ...] | None,
    l2norm: bool,
    has_initial_state: bool,
    dtype: torch.dtype,
) -> None:
    test = DeltaNetFwdWorkload(
        batch,
        seq_len,
        heads,
        dim,
        dtype,
        sequence_lengths=sequence_lengths,
        l2norm=l2norm,
        has_initial_state=has_initial_state,
    )
    inputs = test.gen_inputs()

    op = DeltaNetFwdOp(use_qk_l2norm_in_kernel=l2norm)
    bm = ManifestBenchmark(_DELTANET_FWD_OP, op, test)
    result = bm.profile(op, *inputs)
    BenchmarkReport.record(op, locals(), result, tag="tileops")


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
