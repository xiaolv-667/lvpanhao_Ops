#!/usr/bin/env bash
# Final platform collection on perf_opt/ChainSpeculativeSamplingFwdOp.py.
# Small shapes: 3 independent processes (median).  Others: 2.  msprof Task Duration.
set -u
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs
source ../../.agents/platforms/toolchains/ascend/env-950pr.sh >/dev/null 2>&1
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-chain3
P=/workspace/tilelang-mlir-ascend-950/examples/chain_speculative_sampling_perf3/perf_opt
IMPL=$P/ChainSpeculativeSamplingFwdOp.py
OUT=$P/profiles/final
mkdir -p "$OUT" "$P/logs/final"

run() {  # label n_runs
  local L=$1 N=$2 i
  for i in $(seq 1 "$N"); do
    echo "### $L run $i"
    "$TILEOPS_950PR_VENV/bin/python" "$P/collect.py" --impl "$IMPL" --label "$L" \
      --out "$OUT/${L}_r$i" --launch-count 15 --warm-up 5 \
      --json "$OUT/${L}_r$i.json" > "$P/logs/final/${L}_r$i.log" 2>&1
    "$TILEOPS_950PR_VENV/bin/python" - "$OUT/${L}_r$i.json" <<'EOF'
import json,sys
try:
    d=json.load(open(sys.argv[1])); m=d["ops"]["main_kernel"]
    print(f'  t_op={d["t_op_us"]} chain={m["min_us"]} locate={m["median_us"]} fold={m["max_us"]}')
except Exception as e:
    print("  FAIL", e)
EOF
  done
}

run qwen3-235b-eagle-n5 3
run llama-8b-b16-n4 3
run llama-8b-b17-n8 3
run ds-v3-mtp-n1 2
run ds-v3-mtp-n3 2
run llama-8b-b64-n4 2
run llama2-7b-b256-n1 1
echo "ALL DONE"
