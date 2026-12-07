#!/usr/bin/env bash
# Task perf9 (MLADenseBwdOp, Stage 4: P0-b MTE2 diagnosis / P0-a Nk=128 proto / P1 tail / P2 prefetch)
#   source examples/mla_dense_bwd_perf9/perf_opt/env.sh
#   then run the measurement runners from examples/TileOPs (platform working_directory).
_here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
_repo=$(cd -- "$_here/../../.." && pwd)
source "$_repo/.agents/platforms/toolchains/ascend/env-950pr.sh" >/dev/null 2>&1
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-mlad-l2
export PY=/workspace/venv-ascend950/bin/python
export PYTHONPATH="$_repo/examples/TileOPs:$_here:${PYTHONPATH}"
export OPT_DIR="$_here"
export TASK_DIR="$_here/.."
export TILEOPS_TASK_DIR="$_here/.."
export BASE_KERNEL="$_repo/examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py"
