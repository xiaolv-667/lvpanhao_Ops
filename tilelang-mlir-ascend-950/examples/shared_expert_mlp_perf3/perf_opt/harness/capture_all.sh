#!/usr/bin/env bash
# Capture every tune workload for one candidate tag.
# Self-locating (R-950-HARNESS-SELF-LOCATING): HERE/REPO are absolute, and the
# implementation path is resolved to an absolute path and printed before use.
set -u
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
REPO=/workspace/tilelang-mlir-ascend-950
source "$REPO/.agents/platforms/toolchains/ascend/env-950pr.sh" >/dev/null 2>&1
export TMPDIR=/workspace
export TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-se3
mkdir -p "$TILELANG_CACHE_DIR"
PY=/workspace/venv-ascend950/bin/python
cd "$HERE"

TAG=${TAG:-round0-baseline}
IMPL=${IMPL:-baseline}
case "$IMPL" in
  baseline|torch) ;;
  *) IMPL=$(readlink -f "$IMPL") ;;
esac
REPEATS=${REPEATS:-3}
WORKLOADS=${WORKLOADS:-"kimi-k2-t512 ds-v3-t4096 kimi-k2-t1 ds-v3-t32-bf16 ds-v3-t32-fp16 glm45-t32"}
CONFIG=${CONFIG:-}

echo "[capture_all] here=$HERE impl=$IMPL tag=$TAG repeats=$REPEATS cache=$TILELANG_CACHE_DIR"
for w in $WORKLOADS; do
  extra=""
  if [ -n "$CONFIG" ]; then extra="--config $CONFIG"; fi
  echo "=== $TAG / $w"
  $PY capture.py --impl "$IMPL" --workload "$w" --tag "$TAG" --repeats "$REPEATS" $extra 2>&1 | tail -12
done
echo "=== done $TAG"
