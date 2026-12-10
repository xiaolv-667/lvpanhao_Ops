"""Benchmarks for GQADenseFwdOp (NPU).

Ported from the GPU TileOPs ``benchmarks/ops/bench_gqa.py`` -- the
``test_gqa_dense_fwd_bench`` case only.  That GPU file is shared by GQA backward,
paged/varlen prefill, MLA and the other attention ops (not migrated), so their
cases and their wiring (``benchmarks.api`` case objects, ``benchmarks.baselines``)
are not ported.  The GPU case ran one implementation per manifest call, choosing
the decode or prefill baselines by whether the call passes scales or tables.

Baselines: the GPU case timed FA3 (``flash_attn_func`` /
``flash_attn_with_kvcache``) and, for prefill, a ``torch.compile``d PyTorch
reference beside the TileOps kernel.  FA3 does not run on NPU, and the PyTorch
form is the accuracy reference that stays in ``tests/ops/test_gqa_dense.py`` --
an accuracy-only reference is not benchmarked (SKILL S6).  The NPU benchmark
therefore records the TileOps kernel alone.

GQADenseFwdOp is a multi-input op (q, k, v and the optional RoPE tables), so the
single-input ``workloads_to_params`` contract does not apply; the manifest
workloads are turned into params by ``_manifest_params`` (the same multi-input
pattern as ``bench_mla.py``).

Adaptations (T3-T4):

- T3: no ``tune`` policy knob on the op or the run -- heuristic config selection
  only.
- T4: there is no "No configurations to tune" try/except to remove.
"""

import pytest
import torch

from tileops.benchmark.benchmark_base import BenchmarkReport, ManifestBenchmark
from tileops.manifest import load_workloads
from tileops.ops.attention.gqa_dense import GQADenseFwdOp
from tileops.workloads.attention import GQADenseWorkload

_GQA_DENSE_OP = "GQADenseFwdOp"


def _workload_args(workload: dict) -> tuple:
    """Extract the op arguments of one manifest workload.

    ``P_pad`` is the RoPE table's padding: a rotating call's tables carry
    ``S_kv + P_pad`` positions, which is the only place it appears.
    """
    rotary_dim = workload.get("rotary_dim")
    return (
        workload["B"],
        workload["S_q"],
        workload["S_kv"],
        workload["H"],
        workload["H_kv"],
        workload["D"],
        workload.get("is_causal", True),
        workload.get("sm_scale"),
        workload.get("softcap"),
        workload.get("window_size_left", -1),
        workload.get("window_size_right", -1),
        rotary_dim,
        workload.get("rope_layout", "neox"),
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


_GQA_DENSE_BENCH_PARAMS = _manifest_params(load_workloads(_GQA_DENSE_OP))


@pytest.mark.parametrize(
    "batch, seq_len_q, seq_len_kv, heads, heads_kv, dim, is_causal, sm_scale, softcap, "
    "window_size_left, window_size_right, rotary_dim, rope_layout, dtype",
    _GQA_DENSE_BENCH_PARAMS,
)
def test_gqa_dense_fwd_bench(
    batch: int,
    seq_len_q: int,
    seq_len_kv: int,
    heads: int,
    heads_kv: int,
    dim: int,
    is_causal: bool,
    sm_scale: float | None,
    softcap: float | None,
    window_size_left: int,
    window_size_right: int,
    rotary_dim: int | None,
    rope_layout: str,
    dtype: torch.dtype,
) -> None:
    test = GQADenseWorkload(
        batch,
        seq_len_q,
        seq_len_kv,
        heads,
        heads_kv,
        dim,
        dtype,
        is_causal=is_causal,
        sm_scale=sm_scale,
        softcap=softcap,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        rotary_dim=rotary_dim,
        rope_layout=rope_layout,
    )
    inputs = test.gen_inputs()

    op = GQADenseFwdOp(
        is_causal=is_causal,
        window_size_left=window_size_left,
        window_size_right=window_size_right,
        sm_scale=sm_scale,
        softcap=softcap,
        pos_encoding_mode="rope" if rotary_dim is not None else "none",
        rotary_dim=rotary_dim,
        rope_layout=rope_layout,
    )
    bm = ManifestBenchmark(_GQA_DENSE_OP, op, test)
    result = bm.profile(op, *inputs)
    BenchmarkReport.record(op, locals(), result, tag="tileops")


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
