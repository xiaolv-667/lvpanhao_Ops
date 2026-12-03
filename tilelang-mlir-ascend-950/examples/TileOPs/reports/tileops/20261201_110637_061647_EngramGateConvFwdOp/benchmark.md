# NPU Benchmark Report
Generated: 2026-12-01 11:07:37

## Environment

- **Torch version**: 2.13.0+cpu
- **torch_npu version**: 2.13.0.rc1
- **NPU model**: Ascend950PR_9579
- **NPU count**: 1
- **Profiling mode**: msprof

## EngramGateConvFwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | M | d | eps | seq_len | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-s64 | 6.4740 | 0.2919 | 0.1025 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_110637_061647_EngramGateConvFwdOp/artifacts/msprof/main_kernel_roo97eeo | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.474, 'max_latency_us': 6.474, 'min_latency_us': 6.474, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 6.474} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.6590 | 0.1677 | 0.0588 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_110637_061647_EngramGateConvFwdOp/artifacts/msprof/main_kernel_81xaqyk4 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.659, 'max_latency_us': 5.659, 'min_latency_us': 5.659, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 5.659} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 8.1100 | 0.7880 | 0.2744 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_110637_061647_EngramGateConvFwdOp/artifacts/msprof/main_kernel_fq0p81zx | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 8.11, 'max_latency_us': 8.11, 'min_latency_us': 8.11, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 8.11} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |
