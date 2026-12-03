# PagedKV scalar audit + branch raw summary

Baseline (production report 20261126_144507): decode-bf16 3.218, decode-fp16 3.194, prefill 43.368,
fp8 14.781, gpt-oss 4.865, odd 1.866, fp8-fp16 5.655 us.

Per-case PipeUtilization (direct msopprof, max across blocks):
 decode: vec 0.00 scalar 0.867 mte2 0.551 mte3 0.719
 decode-fp16: vec 0.00 scalar 1.026 mte2 0.564 mte3 0.730
 gpt-oss: vec 2.501 scalar 0.790 mte2 0.633 mte3 0.002
 odd: vec 0.00 scalar 0.693 mte2 0.366 mte3 0.182 (launch-count=1) / scalar 0.898 at launch-count=10
 fp8-fp16: vec 2.002 scalar 2.780 mte2 1.492 mte3 0.745
 fp8: vec 3.226 scalar 3.926 mte2 3.212 mte3 1.339
 prefill: vec 7.738 scalar 0.909 mte2 5.495 mte3 0.002

Branches (direct unless noted):
 c1 manual16 per-tensor flags, keep one_16bit serial load/store: decode 2.833, odd 2.242
 c2 + load-before-store, one drain/block: decode 1.995, odd 1.921 (L0 caught int64->int32 DMA; fixed)
 c3 + slot staged before MTE2 barrier: decode 2.2, odd 1.83 (L0 10/10, L1 2/2, L2 3/3, boundary 10/10)
 c3 production (20261202_034225): decode-bf16 2.399, decode-fp16 2.372, odd 2.215, others unchanged
 c4 = c3 gated to rows>=2: production (20261202_035207) decode-bf16 2.634, decode-fp16 2.481, odd 1.889,
    prefill 42.674, fp8 14.385, gpt-oss 4.938, fp8-fp16 5.636, correctness 15/15.
 c5 force SIMT for rows==1 (odd): 2.738 -> rejected.
