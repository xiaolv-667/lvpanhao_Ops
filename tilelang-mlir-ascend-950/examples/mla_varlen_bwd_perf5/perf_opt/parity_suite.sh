#!/usr/bin/env bash
# Parity matrix of task perf5 (SIMD epilogue) against current production.
#   6 small geometries (edge classes of the v5 equivalence table) +
#   ds-v3-mixed / ds-v3-8x4k / 1x16384 full geometry (cached benchmark inputs) +
#   the two smoke cases.
# dk/dv must be bitwise; dq_acc within DESIGN 8.2 (1e-3 rel), 0 cells over tol.
set -u
cd "$(dirname -- "${BASH_SOURCE[0]}")/../../TileOPs" || exit 1
CAND=${CAND:-../mla_varlen_bwd_perf5/perf_opt/MLAVarlenBwdOp_r1_simd.py}
OUT=../mla_varlen_bwd_perf5/perf_opt/logs/precision
mkdir -p "$OUT"
IN=/workspace/mla_bwd_opt/inputs
run() {  # run <tag> <extra args...>
  local tag=$1; shift
  echo "================ $tag ================"
  "$PY" ../mla_varlen_bwd_perf5/perf_opt/verify_parity.py --case "$tag" --cand "$CAND" "$@" \
    >"$OUT/parity_r1_${tag}.log" 2>&1
  local rc=$?
  grep -E "^\[|PARITY_|bitwise=|^  " "$OUT/parity_r1_${tag}.log" | tail -10
  echo "rc=$rc"
}

run small-2key      --custom '{"q_lens":[192,192],"kv_lens":[192,192],"heads":2,"dtype":"bfloat16"}'
run small-ragged    --custom '{"q_lens":[128,320],"kv_lens":[128,320],"heads":2,"dtype":"bfloat16"}'
run small-shiftneg  --custom '{"q_lens":[320,128],"kv_lens":[128,320],"heads":2,"dtype":"bfloat16"}'
run small-headslab  --custom '{"q_lens":[192,320],"kv_lens":[192,320],"heads":3,"dtype":"bfloat16"}'
run small-tailzero  --custom '{"q_lens":[300,512,0,65],"kv_lens":[700,96,64,65],"heads":3,"dtype":"bfloat16"}'
run small-fp16      --custom '{"q_lens":[500,96],"kv_lens":[96,500],"heads":5,"dtype":"float16"}'
if [ "${SUITE:-all}" != "big" ]; then
run mla-varlen-bwd-smoke-bfloat16
run mla-varlen-bwd-smoke-float16
fi
if [ "${SUITE:-all}" != "small" ]; then
run ds-v3-mixed-bfloat16 --inputs "$IN/ds-v3-mixed-bfloat16.pt"
run ds-v3-8x4k-bfloat16  --inputs "$IN/ds-v3-8x4k-bfloat16.pt"
run probe-1x16384        --inputs "$IN/probe-1x16384.pt"
fi
