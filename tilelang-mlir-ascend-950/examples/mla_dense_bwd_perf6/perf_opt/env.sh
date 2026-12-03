#!/usr/bin/env bash
# Stage 4 execution context for MLADenseBwdOp task perf6 (persistent grid).
#   source examples/mla_dense_bwd_perf6/perf_opt/env.sh
_here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
_repo=$(cd -- "$_here/../../.." && pwd)
source "$_repo/.agents/platforms/toolchains/ascend/env-950pr.sh" >/dev/null 2>&1
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-mlad6
export PY=/workspace/venv-ascend950/bin/python
export PYTHONPATH="$_repo/examples/TileOPs:$_here:${PYTHONPATH}"
export OPT_DIR="$_here"
export BASE_KERNEL="$_repo/examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py"
