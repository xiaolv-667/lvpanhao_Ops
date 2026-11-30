#!/usr/bin/env bash
# Rows sweep on one variant / one workload, platform protocol.
#   sweep_rows.sh <variant> <workload> <reps> <rows1> [rows2 ...]
set -u
VARIANT=$1; WL=$2; REPS=$3; shift 3
PY=${TILEOPS_950PR_VENV:-/workspace/venv-ascend950}/bin/python
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PERF_OPT=$(dirname "$HERE")
LOGDIR=$PERF_OPT/logs/sweeps; mkdir -p "$LOGDIR"
for R in "$@"; do
  LOG=$LOGDIR/${VARIANT}_${WL}_r${R}.log
  $PY "$HERE/bench_one.py" --module "$PERF_OPT/PagedKVCacheWriteFwdOp_${VARIANT}.py" \
      --workload "$WL" --reps "$REPS" --no-l0 --block-rows "$R" > "$LOG" 2>&1
  rc=$?
  echo -n "SWEEP variant=$VARIANT wl=$WL rows=$R rc=$rc  "
  grep -oE '"samples": \[[^]]*\], "median_us": [0-9.]+' "$LOG" | tail -1
  [ $rc -ne 0 ] && tail -3 "$LOG"
done
echo "SWEEP_DONE variant=$VARIANT"
