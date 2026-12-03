# NPU Benchmark Report
Generated: 2026-12-01 11:02:18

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
| train-s64 | 6.4910 | 0.2912 | 0.1022 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_110114_102107_EngramGateConvFwdOp/artifacts/msprof/main_kernel_03i7wvrr | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.491, 'max_latency_us': 6.491, 'min_latency_us': 6.491, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 6.491} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.5980 | 0.1695 | 0.0594 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_110114_102107_EngramGateConvFwdOp/artifacts/msprof/main_kernel_nu5m4wa2 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.598, 'max_latency_us': 5.598, 'min_latency_us': 5.598, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 5.598} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 8.3000 | 0.7700 | 0.2682 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_110114_102107_EngramGateConvFwdOp/artifacts/msprof/main_kernel_2aaqwxft | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 8.3, 'max_latency_us': 8.3, 'min_latency_us': 8.3, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 8.3} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |
