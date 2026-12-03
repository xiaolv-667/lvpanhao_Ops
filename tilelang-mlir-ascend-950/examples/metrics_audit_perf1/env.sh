#!/usr/bin/env bash
# Audit environment (task examples/metrics_audit_perf1). Read-only.
# Usage:  source examples/metrics_audit_perf1/env.sh
source /workspace/tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/env-950pr.sh
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-audit
export PYTHONPATH=/workspace/tilelang-mlir-ascend-950/examples/TileOPs:${PYTHONPATH:-}
export AUDIT=/workspace/tilelang-mlir-ascend-950/examples/metrics_audit_perf1
export PY="$TILEOPS_950PR_VENV/bin/python"
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs
