#!/usr/bin/env bash
# Baseline (round 0) collection on the deployed perf_opt file the wrapper imports.
# sha256 46fdd3f76b2a76d2… (ChainSpeculativeSamplingFwdOp.py, perf_opt of the
# integration package).  One run a workload; the per-stage split comes from the
# launch order of the three stage kernels.
set -u
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs
source ../../.agents/platforms/toolchains/ascend/env-950pr.sh >/dev/null 2>&1
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-chain4
P=/workspace/tilelang-mlir-ascend-950/examples/chain_speculative_sampling_perf4/perf_opt
IMPL=/workspace/tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel/perf_opt/ChainSpeculativeSamplingFwdOp.py
OUT=$P/profiles/r0
mkdir -p "$OUT" "$P/logs/r0"
CASES="${*:-qwen3-235b-eagle-n5 ds-v3-mtp-n3 ds-v3-mtp-n1 llama-8b-b16-n4 llama-8b-b17-n8 llama-8b-b64-n4 llama2-7b-b256-n1}"
for L in $CASES; do
  echo "### $L"
  rm -rf /tmp/tileops_msprof_*
  "$TILEOPS_950PR_VENV/bin/python" "$P/collect.py" --impl "$IMPL" --label "$L" \
    --out "$OUT/${L}_r1" --launch-count 15 --warm-up 5 \
    --json "$OUT/${L}_r1.json" --tag baseline > "$P/logs/r0/${L}_r1.log" 2>&1
  "$TILEOPS_950PR_VENV/bin/python" - "$OUT/${L}_r1.json" <<'EOF'
import json,sys
try:
    d=json.load(open(sys.argv[1])); s=d["stages"]
    print("  t_op=%.1f chain=%.1f fold=%.1f locate=%.1f (us) fold_cycles=%.0f fold_ubload=%.2f" % (
        d["t_op_us"], s["chain"]["duration_us"], s["fold"]["duration_us"],
        s["locate"]["duration_us"], s["fold"]["aiv_total_cycles"],
        s["fold"]["aiv_ub_read_bw_vector(GB/s)"]))
except Exception as e:
    print("  FAIL", e)
EOF
done
echo "ALL DONE"
