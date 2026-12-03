# NPU Benchmark Report
Generated: 2026-12-01 04:42:45

## Environment

- **Torch version**: 2.13.0+cpu
- **torch_npu version**: 2.13.0.rc1
- **NPU model**: Ascend950PR_9579
- **NPU count**: 1
- **Profiling mode**: msprof

## MLAVarlenBwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | prof_mode | dim_qk | dim_v | heads | is_causal | kv_lens | q_lens | sm_scale | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ds-v3-8x4k | 140978.9078 | 101.7257 | 0.0763 | events | 192 | 128 | 128 | True | [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096] | [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096] | None | bfloat16 |
| ds-v3-8x4k | 145157.7606 | 98.7972 | 0.0741 | events | 192 | 128 | 128 | True | [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096] | [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096] | None | float16 |
| kimi-k2-4x8k | 140349.5682 | 102.1655 | 0.0383 | events | 192 | 128 | 64 | True | [8192, 8192, 8192, 8192] | [8192, 8192, 8192, 8192] | None | bfloat16 |
