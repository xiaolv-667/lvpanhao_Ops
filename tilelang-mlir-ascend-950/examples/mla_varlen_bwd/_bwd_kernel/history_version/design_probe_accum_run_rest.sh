#!/usr/bin/env bash
# PA-B round: the remaining A/B runs on ds-v3-mixed, one session, sequential.
#   bash design_probe_accum_run_rest.sh
set -u
cd "$(dirname "$0")"
source /workspace/tilelang-mlir-ascend-950/examples/mla_varlen_bwd_perf6/perf_opt/env.sh
rm -rf /tmp/tileops_msprof_*
set -x
$PY design_probe_accum_run_ab.py --case ds-v3-mixed-bfloat16 --probe p1_swap --order A,B,B,A \
    > design_probe_accum_p1_swap_run.log 2>&1
$PY design_probe_accum_run_ab.py --case ds-v3-mixed-bfloat16 --probe p0_no_atomic --order A,B \
    > design_probe_accum_p0_no_atomic_run.log 2>&1
$PY design_probe_accum_run_ab.py --case ds-v3-mixed-bfloat16 --probe p4_double_atomic --order A,B \
    > design_probe_accum_p4_double_atomic_run.log 2>&1
$PY design_probe_accum_run_ab.py --case ds-v3-8x4k-bfloat16 --probe p3_half_atomic --order A,B \
    > design_probe_accum_p3_half_atomic_8x4k_run.log 2>&1
echo "ALL_DONE"
