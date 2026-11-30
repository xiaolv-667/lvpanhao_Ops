#!/usr/bin/env bash
# Task perf5 (MLAVarlenBwdOp, SIMD epilogue port) execution context.
#   source examples/mla_varlen_bwd_perf5/perf_opt/env.sh
#   then run the benchmark/collect runners from examples/TileOPs.
_here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
_repo=$(cd -- "$_here/../../.." && pwd)
source "$_repo/.agents/platforms/toolchains/ascend/env-950pr.sh" >/dev/null 2>&1
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-mlav5
export PY=/workspace/venv-ascend950/bin/python
export PYTHONPATH="$_repo/examples/TileOPs:$_here:${PYTHONPATH}"
export OPT_DIR="$_here"
export TASK_DIR="$_here/.."
export TILEOPS_TASK_DIR="$_here/.."
