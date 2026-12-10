"""Performance benchmarks for FP8QuantFwdOp (NPU).

Ported from the GPU TileOPs ``benchmarks/ops/bench_fp8_quant.py`` -- the
``test_fp8_quant_bench`` case only, driven by the NPU manifest workloads.

Baselines: the GPU case compared against vLLM's
``per_token_group_quant_fp8`` (the op's ``ref_api``) and two PyTorch-compile
builds of the workload's ``reference``.  vLLM has no Ascend backend and the NPU
project does not depend on it; the PyTorch ``ref_program`` is the correctness
reference in ``tests/ops/test_fp8_quant.py`` (an accuracy-only reference is not
benchmarked).  So no external baseline is recorded here and the TileOPs run is
the measurement.

Single-input note: ``FP8QuantFwdOp`` declares exactly one tensor input
(``input_tensor``), so ``workloads_to_params`` reads the manifest's
``input_tensor_shape`` / ``dtypes`` and the op has no constructor parameters to
carry (``op_params`` is empty).

Adaptations (T3-T4):

- T3: the GPU ``op.request_tune()`` call is removed -- NPU kernels use heuristic
  config selection only.
- T4: there is no "No configurations to tune" try/except to remove.
"""

import pytest
import torch

from tileops.benchmark.benchmark_base import (
    BenchmarkReport,
    ManifestBenchmark,
    workloads_to_params,
)
from tileops.ops.quantization.fp8_quant import FP8QuantFwdOp
from tileops.workloads.quantization import FP8QuantWorkload

_FP8_QUANT_OP = "FP8QuantFwdOp"


@pytest.mark.parametrize(
    "shape, dtype, op_params",
    workloads_to_params(_FP8_QUANT_OP, include_extra=True),
)
def test_fp8_quant_bench(shape: tuple, dtype: torch.dtype, op_params: dict) -> None:
    test = FP8QuantWorkload(shape, dtype)
    inputs = test.gen_inputs()

    op = FP8QuantFwdOp(**op_params)
    bm = ManifestBenchmark(_FP8_QUANT_OP, op, test)
    result = bm.profile(op, *inputs)
    BenchmarkReport.record(op, locals(), result, tag="tileops")


if __name__ == "__main__":
    pytest.main([__file__, "-vvs"])
