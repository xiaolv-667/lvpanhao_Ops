"""Performance benchmarks for SSDRecurrentFwdOp (NPU).

Adapted from TileOPs ``benchmarks/ops/bench_mamba.py`` -- the ``ssd_decode``
subset only (the shared GPU file also covers the other mamba stages, which are
not part of this op's migration).

NPU adaptations (T3/T4): the ``tune`` dimension and the autotune try/except are
gone.  The GPU benchmark's baselines are the mamba_ssm Triton
``selective_state_update`` and a flashinfer op, neither of which exists on
NPU, and the PyTorch ``ssd_decode_ref`` is an accuracy-only golden that the
skill excludes from the benchmark.  Only the TileOPs kernel is profiled and
recorded.

Multi-input note: ``SSDRecurrentFwdOp`` has six tensor inputs, so
``workloads_to_params`` (single-input contract) cannot drive it; the
parametrization below reads the manifest workloads directly, as
``benchmarks/ops/bench_ssd_chunk_cumsum.py`` does.

In-place note: every case advances the recurrent ``state`` in place, so the
timed iterations compound on one buffer.  ``dA = exp(dt * A)`` lies in (0, 1)
because the workload keeps ``A < 0`` and ``dt > 0``, so the recursion has a
fixed point and the buffer stays bounded; no per-iteration reset is timed.
"""

from typing import Optional

import pytest
import torch

from tileops.benchmark.benchmark_base import BenchmarkReport, ManifestBenchmark
from tileops.manifest import load_workloads
from tileops.ops.mamba.ssd_recurrent import SSDRecurrentFwdOp
from tileops.workloads.mamba import SSDRecurrentFwdWorkload

_SSD_RECURRENT_OP = "SSDRecurrentFwdOp"


def _mark(idx: int):
    # First manifest workload is the smoke case (manifest contract).
    return pytest.mark.smoke if idx == 0 else pytest.mark.full


def _decode_manifest_params(workloads: list[dict]) -> list:
    """Parametrize the op's call facts from the manifest workloads (multi-input)."""
    params = []
    for idx, w in enumerate(workloads):
        A_shape = tuple(w["A_shape"])
        dt_shape = tuple(w["dt_shape"])
        x_shape = tuple(w["x_shape"])
        b_shape = tuple(w["B_in_shape"])
        c_shape = tuple(w["C_in_shape"])
        state_shape = tuple(w["state_shape"])
        label = w.get("label", "x".join(str(dim) for dim in x_shape))
        for dtype_name in w["dtypes"]:
            params.append(
                pytest.param(
                    A_shape,
                    dt_shape,
                    x_shape,
                    b_shape,
                    c_shape,
                    state_shape,
                    getattr(torch, dtype_name),
                    id=f"{label}-{dtype_name}",
                    marks=_mark(idx),
                )
            )
    return params


@pytest.mark.parametrize(
    "A_shape, dt_shape, x_shape, B_in_shape, C_in_shape, state_shape, dtype",
    _decode_manifest_params(load_workloads(_SSD_RECURRENT_OP)),
)
def test_ssd_recurrent_fwd_bench(
    A_shape: tuple[int, ...],
    dt_shape: tuple[int, ...],
    x_shape: tuple[int, ...],
    B_in_shape: tuple[int, ...],
    C_in_shape: tuple[int, ...],
    state_shape: tuple[int, ...],
    dtype: torch.dtype,
) -> None:
    batch, n_heads, d_head = x_shape
    d_state = state_shape[3]
    n_groups = B_in_shape[1]
    if tuple(A_shape) != (n_heads, d_head, d_state):
        raise ValueError(f"A_shape {A_shape} must be (n_heads, d_head, d_state)")
    if tuple(dt_shape) != (batch, n_heads, d_head):
        raise ValueError(f"dt_shape {dt_shape} must be (batch, n_heads, d_head)")
    if tuple(B_in_shape) != (batch, n_groups, d_state) or tuple(C_in_shape) != tuple(B_in_shape):
        raise ValueError("B_in_shape / C_in_shape must both be (batch, n_groups, d_state)")
    if tuple(state_shape) != (batch, n_heads, d_head, d_state):
        raise ValueError(f"state_shape {state_shape} must be (batch, n_heads, d_head, d_state)")

    test = SSDRecurrentFwdWorkload(batch, n_heads, d_head, d_state, n_groups, dtype)
    op = SSDRecurrentFwdOp()
    bm = ManifestBenchmark(_SSD_RECURRENT_OP, op, test)
    inputs = test.gen_inputs()  # A, dt, x, B_in, C_in, state

    result: Optional[dict] = bm.profile(op, *inputs)
    BenchmarkReport.record(op, locals(), result, tag="tileops")


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
