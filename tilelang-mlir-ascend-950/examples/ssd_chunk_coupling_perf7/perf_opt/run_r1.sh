#!/usr/bin/env bash
# SSD round 1: L0 correctness of the SimdVF corner epilogue, then interleaved
# base-vs-candidate captures for 780m (wl1), 2p7b (wl2) and grouped (wl3).
set -u
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs
source ../../.agents/platforms/toolchains/ascend/env-950pr.sh >/dev/null 2>&1
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-ssd7
P=/workspace/tilelang-mlir-ascend-950/examples/ssd_chunk_coupling_perf7/perf_opt
PY=$TILEOPS_950PR_VENV/bin/python
mkdir -p "$P/logs/r1"

echo "=== L0 candidate"
rm -rf /tmp/tileops_msprof_*
$PY "$P/SSDChunkCouplingFwdOp_round1_A.py" --level L0 > "$P/logs/r1/L0_simd.log" 2>&1
echo "rc=$?"
grep -E "^\[(PASS|FAIL)\]|PRECISION|TIME" "$P/logs/r1/L0_simd.log" | tail -12

for wl in wl1 wl2 wl3; do
  case $wl in wl1) rounds=3;; wl2) rounds=3;; wl3) rounds=2;; esac
  echo "=== $wl"
  rm -rf /tmp/tileops_msprof_*
  $PY "$P/tri_runner.py" --workload $wl --rounds $rounds \
      --arms base="$P/SSDChunkCouplingFwdOp.py" simd="$P/SSDChunkCouplingFwdOp_round1_A.py" \
      --label r1_$wl --json "$P/profiles/r1_$wl.json" > "$P/logs/r1/tri_$wl.log" 2>&1
  echo "rc=$?"
  grep -E '"median_us"|delta_pct|"arm"' "$P/logs/r1/tri_$wl.log" | tail -8
done
echo "SSD R1 DONE"
