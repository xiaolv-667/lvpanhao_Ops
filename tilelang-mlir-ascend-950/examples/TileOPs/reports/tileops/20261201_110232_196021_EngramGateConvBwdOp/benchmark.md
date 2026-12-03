# NPU Benchmark Report
Generated: 2026-12-01 11:04:14

## Environment

- **Torch version**: 2.13.0+cpu
- **torch_npu version**: 2.13.0.rc1
- **NPU model**: Ascend950PR_9579
- **NPU count**: 1
- **Profiling mode**: msprof

## EngramGateConvBwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | M | d | eps | seq_len | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-s64 | 6.1460 | 0.7300 | 0.1739 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_110232_196021_EngramGateConvBwdOp/artifacts/msprof/main_kernel_dumctokb | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.146, 'max_latency_us': 6.146, 'min_latency_us': 2.637, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 8.783} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 4.8520 | 0.4644 | 0.1104 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_110232_196021_EngramGateConvBwdOp/artifacts/msprof/main_kernel_gaz0wcyv | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 4.852, 'max_latency_us': 4.852, 'min_latency_us': 2.239, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 7.091} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 10.0980 | 1.5034 | 0.3537 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_110232_196021_EngramGateConvBwdOp/artifacts/msprof/main_kernel_ktcuxeg8 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 10.098, 'max_latency_us': 10.098, 'min_latency_us': 2.669, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 12.767000000000001} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |
