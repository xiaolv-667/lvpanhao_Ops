#!/usr/bin/env bash
# Stage 4 aux-region task: the platform measurement batch, run unattended.
#
#   cd examples/TileOPs && source ../mla_dense_bwd_aux_perf1/perf_opt/env.sh \
#       && bash ../mla_dense_bwd_aux_perf1/perf_opt/run_batch.sh
#
# Order matters (one process at a time on the single card):
#   1. baseline  = production perf_opt/_bwd_kernel.py copy, 3 independent processes
#   2. final     = the delivered perf_opt/MLADenseBwdOp.py (byte-identical here), 3 reps
#   3. r1_c1     = the rejected "first write owns the rows" candidate, 8k only,
#                  1 rep: its launch table is the evidence that ZerosLike vanishes
set -u
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs || exit 1
source ../mla_dense_bwd_aux_perf1/perf_opt/env.sh
OPT="$OPT_DIR"
LOG="$OPT/logs"
run() {  # run <tag> <impl> <repeat> [cases]
  local tag=$1 impl=$2 rep=$3 cases=${4:-all}
  mkdir -p "$LOG/$(dirname "$tag")"
  echo "=== $tag ($impl) repeat=$rep cases=$cases $(date -u +%H:%M:%S)" | tee -a "$LOG/batch.log"
  "$PY" "$OPT/run_bench.py" --impl "$impl" --tag "$tag" --cases "$cases" \
      --repeat "$rep" 2>&1 | grep -v "^\[inputs\]" | tee -a "$LOG/batch_$(echo "$tag" | tr '/' '_').log"
}
run round0/baseline ../mla_dense_bwd_aux_perf1/perf_opt/MLADenseBwdOp_baseline_prod.py 3
run round3/final    ../mla_dense_bwd_aux_perf1/perf_opt/MLADenseBwdOp.py 3
run round1/c1_nolz  ../mla_dense_bwd_aux_perf1/perf_opt/MLADenseBwdOp_r1_c1_firstwrite.py 1 ds-v3-b2-8k-bfloat16
echo "=== done $(date -u +%H:%M:%S)" | tee -a "$LOG/batch.log"
