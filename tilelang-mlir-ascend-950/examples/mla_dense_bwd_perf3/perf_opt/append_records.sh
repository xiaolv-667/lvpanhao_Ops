#!/usr/bin/env bash
# Append one perf_records.jsonl row per workload from the collector JSONs.
#   source perf_opt/env.sh
#   bash perf_opt/append_records.sh 0 baseline round0/base  MLADenseBwdOp_baseline_prod.py baseline-r0
#   bash perf_opt/append_records.sh 2 final    final        MLADenseBwdOp.py                final-r2
# args: round|-phase-tag-|-cand-id- as: <round> <phase> <capture-tag> <artifact> <cand-id>
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
round="$1"; phase="$2"; tag="$3"; artifact="$4"; cand="$5"
for case in ds-v3-b2-8k-bfloat16 kimi-k2-8k-bfloat16 ds-v3-4k-bfloat16 \
            ds-v3-4k-float16 ds-v2-lite-3k-bfloat16; do
  "$PY" "$here/write_records.py" --round "$round" --candidate-id "$cand" \
    --artifact "$artifact" --phase "$phase" --l0-pass true \
    --capture "profiles/$tag/$case.json" \
    --note "T_op = sum of one call's 6 launches (msprof Task Duration); value is the median of the collector repeats"
done
