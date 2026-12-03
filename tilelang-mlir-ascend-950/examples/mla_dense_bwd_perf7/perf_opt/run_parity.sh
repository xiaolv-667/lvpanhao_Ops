#!/usr/bin/env bash
# perf7 dense parity vs current production (perf_opt body)
set -x
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs
source /workspace/tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/env-950pr.sh >/dev/null 2>&1
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-r2atom2
export PYTHONPATH="/workspace/tilelang-mlir-ascend-950/examples/TileOPs:/workspace/tilelang-mlir-ascend-950/examples/mla_dense_bwd_perf7/perf_opt:${PYTHONPATH}"
OPT=/workspace/tilelang-mlir-ascend-950/examples/mla_dense_bwd_perf7/perf_opt
PY=/workspace/venv-ascend950/bin/python
CAND=$OPT/MLADenseBwdOp.py
for c in ds-v3-b2-8k-bfloat16 ds-v3-4k-bfloat16 ds-v3-4k-float16 kimi-k2-8k-bfloat16 ds-v2-lite-3k-bfloat16; do
  $PY "$OPT/verify_parity.py" --case "$c" --cand "$CAND"; echo "PARITY_RC $?"
done
$PY "$OPT/verify_parity.py" --case noncausal-512 --cand "$CAND" --custom '{"batch":1,"seq_q":512,"seq_kv":512,"heads":8,"is_causal":false}'
echo "PARITY_RC $?"
echo ALL_PARITY_DONE
