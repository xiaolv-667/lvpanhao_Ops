#!/usr/bin/env bash
# perf9: interleaved A/B (base first, then candidate) for the Nk=128 prototype.
#   bash perf_opt/run_ab_bn128.sh <tag> <cases> <reps>
set -e
_here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$_here/env.sh"
cd "$_here/../../../examples/TileOPs"
$PY "$_here/ab.py" --cand p9_round2_bn128.py --cases "$2" --reps "$3" --tag "$1"
