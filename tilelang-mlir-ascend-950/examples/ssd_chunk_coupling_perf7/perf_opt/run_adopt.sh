#!/usr/bin/env bash
# Production adoption regressions + single-operator reports (chain spec | SSD).
set -u
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs
source ../../.agents/platforms/toolchains/ascend/env-950pr.sh >/dev/null 2>&1
export TMPDIR=/workspace
PY=$TILEOPS_950PR_VENV/bin/python
R=/workspace/tilelang-mlir-ascend-950
P5=$R/examples/chain_speculative_sampling_perf5/perf_opt
P7=$R/examples/ssd_chunk_coupling_perf7/perf_opt

echo "=== SSD pytest"
rm -rf /tmp/tileops_msprof_*
TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd7 $PY -m pytest tests/ops/test_mamba.py -k ssd_chunk_coupling -q \
  > "$P7/logs/prod_adopt/pytest_mamba.log" 2>&1
echo "rc=$?"; tail -2 "$P7/logs/prod_adopt/pytest_mamba.log"

echo "=== SSD deployed L0"
rm -rf /tmp/tileops_msprof_*
TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd7 $PY \
  "$R/examples/TileOPs/tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/_ssd_chunk_coupling_kernel.py" \
  --level L0 > "$P7/logs/prod_adopt/L0_deployed.log" 2>&1
echo "rc=$?"; grep -E "cases passed|PRECISION" "$P7/logs/prod_adopt/L0_deployed.log" | tail -3

echo "=== ChainSpec report"
rm -rf /tmp/tileops_msprof_*
TILEOPS_TASK_DIR=$R/examples/chain_speculative_sampling \
TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-chain5 \
  $PY -m tileops.reporting.cli run --op ChainSpeculativeSamplingFwdOp --prof-mode msprof \
  > "$P5/logs/prod_adopt/report_r1.log" 2>&1
echo "rc=$?"; grep -E "run-id|status|invalid|t_op|passed" "$P5/logs/prod_adopt/report_r1.log" | tail -8

echo "=== SSD report"
rm -rf /tmp/tileops_msprof_*
TILEOPS_TASK_DIR=$R/examples/ssd_chunk_coupling \
TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd7 \
  $PY -m tileops.reporting.cli run --op SSDChunkCouplingFwdOp --prof-mode msprof \
  --pytest-arg=-k --pytest-arg=ssd_chunk_coupling \
  > "$P7/logs/prod_adopt/report_r1.log" 2>&1
echo "rc=$?"; grep -E "run-id|status|invalid|t_op|passed" "$P7/logs/prod_adopt/report_r1.log" | tail -8

echo "ADOPT DONE"
rm -rf /tmp/tileops_msprof_*
