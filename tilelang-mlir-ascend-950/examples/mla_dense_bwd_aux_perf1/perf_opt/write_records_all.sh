#!/usr/bin/env bash
# Append every measurement row of this task to perf_opt/perf_records.jsonl
# (append-only; run once after run_batch.sh).  Values are read from the
# collector JSONs by write_records.py -- nothing is retyped.
set -eu
cd /workspace/tilelang-mlir-ascend-950/examples/mla_dense_bwd_aux_perf1/perf_opt
PY=/workspace/venv-ascend950/bin/python
CASES="ds-v3-b2-8k-bfloat16 ds-v3-4k-bfloat16 ds-v3-4k-float16 kimi-k2-8k-bfloat16 ds-v2-lite-3k-bfloat16"

for c in $CASES; do
  "$PY" write_records.py --round 0 --candidate-id baseline-prod-perfopt \
    --artifact perf_opt/MLADenseBwdOp_baseline_prod.py --phase baseline \
    --l0-pass true --capture "profiles/round0/baseline/$c.json" \
    --note "production perf_opt kernel (sha256 cc5e7db1...) measured as this task's baseline"
done

# NOTE: the rejected c1 candidate gets NO perf_records row: gate 4 requires
# ``l0_pass is True`` on every record (S4-PERF-RECORDS-SCHEMA) and c1 fails L0-14.
# Its launch table (ZerosLike absent, 6 -> 5 launches) is reported in
# opt_log.md §5.3 from profiles/round1/c1_nolz/ instead.

for c in $CASES; do
  "$PY" write_records.py --round 2 --candidate-id prod-baseline-unchanged \
    --parent-id baseline-prod-perfopt \
    --artifact perf_opt/MLADenseBwdOp.py --phase final \
    --l0-pass true --capture "profiles/round3/final/$c.json" \
    --note "delivered candidate == production perf_opt kernel byte-for-byte (no admissible change in the aux launch region, see opt_log.md 0-3)"
done
echo "rows now: $(wc -l < perf_records.jsonl)"
