# NPU Benchmark Report
Generated: 2026-12-01 05:03:59

## Environment

- **Torch version**: 2.13.0+cpu
- **torch_npu version**: 2.13.0.rc1
- **NPU model**: Ascend950PR_9579
- **NPU count**: 1
- **Profiling mode**: events

## MLAVarlenBwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | prof_mode | dim_qk | dim_v | heads | is_causal | kv_lens | q_lens | sm_scale | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ds-v3-8x4k | 141520.3354 | 101.3365 | 0.0760 | events | 192 | 128 | 128 | True | [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096] | [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096] | None | bfloat16 |
| ds-v3-8x4k | 145154.8264 | 98.7992 | 0.0741 | events | 192 | 128 | 128 | True | [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096] | [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096] | None | float16 |
| ds-v3-mixed | 393809.4452 | 97.0675 | 0.0269 | events | 192 | 128 | 128 | True | [512, 1024, 2048, 4096, 8192, 16384] | [512, 1024, 2048, 4096, 8192, 16384] | None | bfloat16 |
| kimi-k2-4x8k | 143090.3015 | 100.2087 | 0.0376 | events | 192 | 128 | 64 | True | [8192, 8192, 8192, 8192] | [8192, 8192, 8192, 8192] | None | bfloat16 |
