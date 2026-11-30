#!/usr/bin/env bash
# Wall-clock screening sweeps for round 1 (not a reported metric; ordering only).
# Self-locating: everything is derived from this file's directory.
set -u
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
REPO=/workspace/tilelang-mlir-ascend-950
source "$REPO/.agents/platforms/toolchains/ascend/env-950pr.sh" >/dev/null 2>&1
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-se3
PY=/workspace/venv-ascend950/bin/python
cd "$HERE"
IMPL=$(readlink -f "${IMPL:-../_r1_base.py}")
REPS=${REPS:-5}
ONLY=${ONLY:-all}
echo "[sweeps] impl=$IMPL reps=$REPS only=$ONLY"

if [ "$ONLY" = "all" ] || [ "$ONLY" = "prefill" ]; then
echo "=== A: gate_up m=4096 s=2048 k=7168"
$PY sweep.py --impl "$IMPL" --kind gate_up --m 4096 --s 2048 --k 7168 --reps $REPS --configs '[
 {"block_m":256,"block_n":128,"block_k":128,"num_stages":3},
 {"block_m":256,"block_n":128,"block_k":128,"num_stages":2},
 {"block_m":256,"block_n":128,"block_k":256,"num_stages":2},
 {"block_m":128,"block_n":256,"block_k":128,"num_stages":3}]'

echo "=== B: down m=4096 n=7168 k=2048"
$PY sweep.py --impl "$IMPL" --kind gemm --m 4096 --n 7168 --k 2048 --reps $REPS --configs '[
 {"block_m":256,"block_n":256,"block_k":128,"num_stages":3,"split_k":1},
 {"block_m":256,"block_n":256,"block_k":128,"num_stages":2,"split_k":1},
 {"block_m":256,"block_n":256,"block_k":256,"num_stages":2,"split_k":1},
 {"block_m":128,"block_n":512,"block_k":128,"num_stages":3,"split_k":1}]'
fi

if [ "$ONLY" = "all" ] || [ "$ONLY" = "decode" ]; then
echo "=== C: gate_up m=32 s=1536 k=5120 (glm45)"
$PY sweep.py --impl "$IMPL" --kind gate_up --m 32 --s 1536 --k 5120 --reps $REPS --configs '[
 {"block_m":32,"block_n":128,"block_k":128,"num_stages":3},
 {"block_m":32,"block_n":64,"block_k":128,"num_stages":3},
 {"block_m":16,"block_n":128,"block_k":128,"num_stages":3}]'

echo "=== D: gate_up m=32 s=2048 k=7168 (ds-v3-t32)"
$PY sweep.py --impl "$IMPL" --kind gate_up --m 32 --s 2048 --k 7168 --reps $REPS --configs '[
 {"block_m":32,"block_n":128,"block_k":128,"num_stages":3},
 {"block_m":32,"block_n":64,"block_k":128,"num_stages":3}]'

echo "=== E: down m=32 n=5120 k=1536 (glm45)"
$PY sweep.py --impl "$IMPL" --kind gemm --m 32 --n 5120 --k 1536 --reps $REPS --configs '[
 {"block_m":32,"block_n":256,"block_k":128,"num_stages":3,"split_k":1},
 {"block_m":32,"block_n":128,"block_k":128,"num_stages":3,"split_k":1},
 {"block_m":32,"block_n":64,"block_k":128,"num_stages":3,"split_k":1}]'

echo "=== F: down m=32 n=7168 k=2048 (ds-v3-t32)"
$PY sweep.py --impl "$IMPL" --kind gemm --m 32 --n 7168 --k 2048 --reps $REPS --configs '[
 {"block_m":32,"block_n":256,"block_k":128,"num_stages":3,"split_k":1},
 {"block_m":32,"block_n":128,"block_k":128,"num_stages":3,"split_k":1}]'
fi
echo "=== sweeps done"
