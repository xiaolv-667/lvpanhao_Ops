#!/usr/bin/env bash
# perf7 varlen parity vs current production (perf_opt body)
set -x
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs
source /workspace/tilelang-mlir-ascend-950/.agents/platforms/toolchains/ascend/env-950pr.sh >/dev/null 2>&1
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-r2atom2
export PYTHONPATH="/workspace/tilelang-mlir-ascend-950/examples/TileOPs:/workspace/tilelang-mlir-ascend-950/examples/mla_varlen_bwd_perf7/perf_opt:${PYTHONPATH}"
OPT=/workspace/tilelang-mlir-ascend-950/examples/mla_varlen_bwd_perf7/perf_opt
PY=/workspace/venv-ascend950/bin/python
CAND=$OPT/MLAVarlenBwdOp.py
IN=/workspace/mla_bwd_opt/inputs

run_case () { $PY "$OPT/verify_parity.py" --case "$1" --cand "$CAND" ${2:+--inputs "$2"}; echo "PARITY_RC $?"; }
run_custom () { $PY "$OPT/verify_parity.py" --case "$1" --cand "$CAND" --custom "$2"; echo "PARITY_RC $?"; }

# production workloads (cached benchmark inputs)
run_case ds-v3-mixed-bfloat16        "$IN/ds-v3-mixed-bfloat16.pt"
run_case ds-v3-8x4k-bfloat16         "$IN/ds-v3-8x4k-bfloat16.pt"
run_case ds-v3-8x4k-float16          "$IN/ds-v3-8x4k-float16.pt"
run_case kimi-k2-4x8k-bfloat16       "$IN/kimi-k2-4x8k-bfloat16.pt"
# 6 small geometries (mirror the L0 small cases)
run_custom small-192      '{"q_lens":[192],"kv_lens":[192],"heads":2}'
run_custom small-96-fp16  '{"q_lens":[96],"kv_lens":[96],"heads":2,"dtype":"float16"}'
run_custom small-100x205  '{"q_lens":[100,205],"kv_lens":[100,205],"heads":2}'
run_custom small-tails    '{"q_lens":[1,47,48,49,95],"kv_lens":[1,47,48,49,95],"heads":2}'
run_custom small-ragged   '{"q_lens":[300,512],"kv_lens":[700,96],"heads":4}'
run_custom small-shiftneg '{"q_lens":[128],"kv_lens":[64],"heads":2}'
# extreme single request
run_custom one-16384      '{"q_lens":[16384],"kv_lens":[16384],"heads":128}'
echo ALL_PARITY_DONE
