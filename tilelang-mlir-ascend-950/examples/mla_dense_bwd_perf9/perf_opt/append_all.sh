#!/usr/bin/env bash
set -e
_here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$_here"
$PY append_record.py --payload profiles/p0b/base8k_full.json --round 0 --candidate-id p9-baseline-deployed \
  --phase baseline --artifact deployed_baseline_bwd.py --l0-pass true \
  --note "8k baseline capture of the deployed body (grid=tiles arm); also the P0-b grid=tiles arm"
$PY append_record.py --payload profiles/p9_final/ds-v3-4k-bfloat16_r0.json --round 0 --candidate-id p9-baseline-deployed \
  --phase baseline --artifact deployed_baseline_bwd.py --l0-pass true --note "4k bf16 baseline"
$PY append_record.py --payload profiles/p9_final/ds-v3-4k-float16_r0.json --round 0 --candidate-id p9-baseline-deployed \
  --phase baseline --artifact deployed_baseline_bwd.py --l0-pass true --note "4k fp16 baseline"
$PY append_record.py --payload profiles/p9_final/kimi-k2-8k-bfloat16_r0.json --round 0 --candidate-id p9-baseline-deployed \
  --phase baseline --artifact deployed_baseline_bwd.py --l0-pass true --note "kimi baseline"
$PY append_record.py --payload profiles/p9_final/ds-v2-lite-3k-bfloat16_r0.json --round 0 --candidate-id p9-baseline-deployed \
  --phase baseline --artifact deployed_baseline_bwd.py --l0-pass true --note "3k baseline"
$PY append_record.py --payload profiles/p0a_8k_r1/ds-v3-b2-8k-bfloat16/cand_r0.json --round 1 --candidate-id p9-bn128-proto \
  --parent-id p9-baseline-deployed --phase candidate --artifact p9_round2_bn128.py --l0-pass true \
  --note "P0-a Nk=128 prototype (st/dP shared L0C, dV through a_k, dQ split 2xK=64, one fp32 tail tile): +11.13% at 8k -> rejected"
$PY append_record.py --payload profiles/p0b/persist8k_full.json --round 1 --candidate-id p9-persistall-diag \
  --parent-id p9-baseline-deployed --phase candidate --artifact p9_round1_persistall.py --l0-pass true \
  --note "P0-b diagnostic: 28-block persistent arm at 8k (786 tiles/core), not adopted"
for c in ds-v3-b2-8k-bfloat16 p9_final/ds-v3-4k-bfloat16 p9_final/ds-v3-4k-float16 p9_final/kimi-k2-8k-bfloat16 p9_final/ds-v2-lite-3k-bfloat16; do :; done
$PY append_record.py --payload profiles/p0b/base8k_full.json --round 2 --candidate-id p9-final-merged \
  --phase final --artifact MLADenseBwdOp.py --l0-pass true \
  --note "final artifact is byte-identical to the deployed body (sha 604a54de); no candidate adopted, so the 8k final capture is the baseline capture of the same file"
$PY append_record.py --payload profiles/p9_final/ds-v3-4k-bfloat16_r0.json --round 2 --candidate-id p9-final-merged \
  --phase final --artifact MLADenseBwdOp.py --l0-pass true --note "final 4k bf16 (same file as baseline)"
$PY append_record.py --payload profiles/p9_final/ds-v3-4k-float16_r0.json --round 2 --candidate-id p9-final-merged \
  --phase final --artifact MLADenseBwdOp.py --l0-pass true --note "final 4k fp16 (same file as baseline)"
$PY append_record.py --payload profiles/p9_final/kimi-k2-8k-bfloat16_r0.json --round 2 --candidate-id p9-final-merged \
  --phase final --artifact MLADenseBwdOp.py --l0-pass true --note "final kimi (same file as baseline)"
$PY append_record.py --payload profiles/p9_final/ds-v2-lite-3k-bfloat16_r0.json --round 2 --candidate-id p9-final-merged \
  --phase final --artifact MLADenseBwdOp.py --l0-pass true --note "final 3k (same file as baseline)"
