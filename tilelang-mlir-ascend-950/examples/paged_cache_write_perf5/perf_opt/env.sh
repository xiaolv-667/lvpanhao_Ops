#!/usr/bin/env bash
# Task perf5 (PagedKVCacheWriteFwdOp, L2 write policy + row/tile density) execution context.
#   source examples/paged_cache_write_perf5/perf_opt/env.sh
#   then run the measurement runners from examples/TileOPs.
_here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
_repo=$(cd -- "$_here/../../.." && pwd)
source "$_repo/.agents/platforms/toolchains/ascend/env-950pr.sh" >/dev/null 2>&1
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-l2
export PY=/workspace/venv-ascend950/bin/python
export PYTHONPATH="$_repo/examples/TileOPs:$_here:${PYTHONPATH}"
export OPT_DIR="$_here"
export TASK_DIR="$_here/.."
export TILEOPS_TASK_DIR="$_here/.."
export BASE_KERNEL="$_repo/examples/TileOPs/tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py"
