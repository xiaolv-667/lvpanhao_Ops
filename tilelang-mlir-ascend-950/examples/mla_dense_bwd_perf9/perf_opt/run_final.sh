#!/usr/bin/env bash
# perf9: final-artifact measurements.  The delivered file is byte-identical to the
# deployed baseline (nothing was adopted), so one capture serves both the
# phase=baseline and phase=final record of that workload.
set -e
_here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$_here/env.sh"
cd "$_here/../../../examples/TileOPs"
$PY "$_here/run_bench.py" --impl "$_here/MLADenseBwdOp.py" --tag p9_final --repeat 1 \
  --cases ds-v3-4k-bfloat16,ds-v3-4k-float16,kimi-k2-8k-bfloat16,ds-v2-lite-3k-bfloat16
