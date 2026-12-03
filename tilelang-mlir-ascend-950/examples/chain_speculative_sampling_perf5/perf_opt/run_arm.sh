#!/usr/bin/env bash
# Collect one arm:  ./run_arm.sh <impl.py> <tag> <runs> [cases...]
set -u
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs
source ../../.agents/platforms/toolchains/ascend/env-950pr.sh >/dev/null 2>&1
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-chain5
P=/workspace/tilelang-mlir-ascend-950/examples/chain_speculative_sampling_perf5/perf_opt
IMPL=$1
TAG=$2
NRUN=${3:-1}
shift 3
CASES="${*:-qwen3-235b-eagle-n5 ds-v3-mtp-n3 ds-v3-mtp-n1 llama-8b-b16-n4 llama-8b-b17-n8 llama-8b-b64-n4 llama2-7b-b256-n1}"
OUT=$P/profiles/$TAG
mkdir -p "$OUT" "$P/logs/$TAG"
KN=${KNOBS:-}
for L in $CASES; do
  for i in $(seq 1 "$NRUN"); do
    rm -rf /tmp/tileops_msprof_*
    "$TILEOPS_950PR_VENV/bin/python" "$P/collect.py" --impl "$IMPL" --label "$L" \
      --out "$OUT/${L}_r$i" --launch-count 15 --warm-up 5 ${KN:+--knobs "$KN"} \
      --json "$OUT/${L}_r$i.json" --tag "$TAG" > "$P/logs/$TAG/${L}_r$i.log" 2>&1
    "$TILEOPS_950PR_VENV/bin/python" - "$OUT/${L}_r$i.json" "$L" "$i" <<'EOF'
import json,sys
try:
    d=json.load(open(sys.argv[1])); s=d["stages"]
    print("%-24s r%s t_op=%6.1f chain=%5.1f fold=%6.1f locate=%5.1f us | fold_cyc=%7.0f vec=%.3f scalar=%.3f mte2=%.3f" % (
        sys.argv[2], sys.argv[3], d["t_op_us"], s["chain"]["duration_us"],
        s["fold"]["duration_us"], s["locate"]["duration_us"],
        s["fold"]["aiv_total_cycles"] or 0, s["fold"]["aiv_vec_ratio"] or 0,
        s["fold"]["aiv_scalar_ratio"] or 0, s["fold"]["aiv_mte2_ratio"] or 0))
except Exception as e:
    print("%-24s r%s FAIL %s" % (sys.argv[2], sys.argv[3], e))
EOF
  done
done
echo "ARM DONE"
