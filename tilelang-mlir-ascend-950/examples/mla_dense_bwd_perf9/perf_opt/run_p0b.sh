#!/usr/bin/env bash
# perf9 P0-b: 8k, grid=tiles (baseline) vs 28-block persistent (p9_round1_persistall).
#   (1) full metric set (PipeUtilization / Memory / L2Cache) for the byte+L2 account
#   (2) PipeTimeline of the main pass for the burst/gap structure
set -e
_here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$_here/env.sh"
cd "$_here/../../../examples/TileOPs"
CASE=ds-v3-b2-8k-bfloat16
for pair in "base:baseline" "persist:p9_round2_bn128.py"; do :; done
$PY "$_here/collect.py" --impl baseline --case $CASE --metrics full \
    --out "$_here/profiles/p0b/base8k_full" --json "$_here/profiles/p0b/base8k_full.json"
$PY "$_here/collect.py" --impl "$_here/p9_round1_persistall.py" --case $CASE --metrics full \
    --out "$_here/profiles/p0b/persist8k_full" --json "$_here/profiles/p0b/persist8k_full.json"
$PY "$_here/diag_timeline.py" --impl baseline --case $CASE --tag p0b_base8k_tl
$PY "$_here/diag_timeline.py" --impl "$_here/p9_round1_persistall.py" --case $CASE --tag p0b_persist8k_tl
