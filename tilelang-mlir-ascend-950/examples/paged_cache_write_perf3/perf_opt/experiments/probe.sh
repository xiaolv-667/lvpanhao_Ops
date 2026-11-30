#!/usr/bin/env bash
# Probe batch: measure one variant on one workload with the platform protocol.
#   probe.sh <variant-name> <workload> <reps> [metrics]
set -u
VARIANT=$1; WL=$2; REPS=${3:-2}; METRICS=${4:-BasicInfo}
PY=${TILEOPS_950PR_VENV:-/workspace/venv-ascend950}/bin/python
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PERF_OPT=$(dirname "$HERE")
LOGDIR=$PERF_OPT/logs/probes
mkdir -p "$LOGDIR"
LOG=$LOGDIR/${VARIANT}_${WL}.log
$PY "$HERE/bench_one.py" --module "$PERF_OPT/PagedKVCacheWriteFwdOp_${VARIANT}.py" \
    --workload "$WL" --reps "$REPS" --no-l0 --metrics "$METRICS" > "$LOG" 2>&1
rc=$?
echo "PROBE_DONE variant=$VARIANT wl=$WL reps=$REPS metrics=$METRICS rc=$rc"
grep -E '"median_us"' "$LOG" | tail -1
exit $rc
