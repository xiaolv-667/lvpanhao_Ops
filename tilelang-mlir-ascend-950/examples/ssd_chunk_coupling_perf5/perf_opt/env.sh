#!/usr/bin/env bash
# Stage 4 perf5 measurement environment (task examples/ssd_chunk_coupling_perf5).
# Usage:  source perf_opt/env.sh
source /workspace/tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/env-950pr.sh
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd5
export PYTHONPATH=/workspace/tilelang-mlir-ascend-950/examples/TileOPs:${PYTHONPATH:-}
export PERF5=/workspace/tilelang-mlir-ascend-950/examples/ssd_chunk_coupling_perf5/perf_opt
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs
