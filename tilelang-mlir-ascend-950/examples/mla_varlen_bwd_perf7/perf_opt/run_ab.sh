#!/usr/bin/env bash
# perf7 varlen A/B: baseline (production perf_opt) vs candidate, 3 interleaved reps.
set -x
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs
source /workspace/tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/env-950pr.sh >/dev/null 2>&1
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-r2atom2
export PYTHONPATH="/workspace/tilelang-mlir-ascend-950/examples/TileOPs:/workspace/tilelang-mlir-ascend-950/examples/mla_varlen_bwd_perf7/perf_opt:${PYTHONPATH}"
OPT=/workspace/tilelang-mlir-ascend-950/examples/mla_varlen_bwd_perf7/perf_opt
PY=/workspace/venv-ascend950/bin/python
BASE=/workspace/tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py
CAND=$OPT/MLAVarlenBwdOp.py
$PY "$OPT/run_bench.py" --impl "$BASE" --tag r0_base --cases all --repeat 2
echo "BASE_RC $?"
$PY "$OPT/run_bench.py" --impl "$CAND" --tag r0_cand --cases all --repeat 2
echo "CAND_RC $?"
echo ALL_DONE
