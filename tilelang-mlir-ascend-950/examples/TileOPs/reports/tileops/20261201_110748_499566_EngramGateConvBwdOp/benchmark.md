# NPU Benchmark Report
Generated: 2026-12-01 11:08:49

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
| train-s64 | 5.8870 | 0.7621 | 0.1816 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_110748_499566_EngramGateConvBwdOp/artifacts/msprof/main_kernel_84whkkbj | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.887, 'max_latency_us': 5.887, 'min_latency_us': 2.701, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 8.588} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.0510 | 0.4461 | 0.1060 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_110748_499566_EngramGateConvBwdOp/artifacts/msprof/main_kernel_i43awdsa | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.051, 'max_latency_us': 5.051, 'min_latency_us': 2.051, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 7.102} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 10.3620 | 1.4651 | 0.3446 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_110748_499566_EngramGateConvBwdOp/artifacts/msprof/main_kernel_v53v_l8v | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 10.362, 'max_latency_us': 10.362, 'min_latency_us': 2.741, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 13.103} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |
