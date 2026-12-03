# NPU Benchmark Report
Generated: 2026-12-02 03:57:21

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
| train-s64 | 6.6920 | 0.2824 | 0.0992 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035425_771579_EngramGateConvFwdOp/artifacts/msprof/main_kernel_j9a0s9o_ | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.692, 'max_latency_us': 6.692, 'min_latency_us': 6.692, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 6.692}, 't_op_us': 6.692} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.6370 | 0.1684 | 0.0590 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035425_771579_EngramGateConvFwdOp/artifacts/msprof/main_kernel_jwr3i4yj | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.637, 'max_latency_us': 5.637, 'min_latency_us': 5.637, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 5.637}, 't_op_us': 5.637} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 8.5390 | 0.7484 | 0.2606 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035425_771579_EngramGateConvFwdOp/artifacts/msprof/main_kernel_4naltfg8 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 8.539, 'max_latency_us': 8.539, 'min_latency_us': 8.539, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 8.539}, 't_op_us': 8.539} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramGateConvBwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | M | d | eps | seq_len | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-s64 | 5.8480 | 0.7672 | 0.1828 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035425_771579_EngramGateConvFwdOp/artifacts/msprof/main_kernel_mz3tr_1y | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.848, 'max_latency_us': 5.848, 'min_latency_us': 2.73, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {'main_kernel': 8.578}, 't_op_us': 8.578} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 4.8500 | 0.4645 | 0.1104 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035425_771579_EngramGateConvFwdOp/artifacts/msprof/main_kernel_gglpk217 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 4.85, 'max_latency_us': 4.85, 'min_latency_us': 2.389, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {'main_kernel': 7.238999999999999}, 't_op_us': 7.238999999999999} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 9.8270 | 1.5449 | 0.3634 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035425_771579_EngramGateConvFwdOp/artifacts/msprof/main_kernel_uuhp1awb | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 9.827, 'max_latency_us': 9.827, 'min_latency_us': 2.731, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {'main_kernel': 12.558}, 't_op_us': 12.558} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramDecodeFwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | batch | conv_kernel_size | conv_len | d | d_mem | dilation | eps | max_conv_len | config | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serving-b1 | 3.0460 | 0.1741 | 0.1778 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035425_771579_EngramGateConvFwdOp/artifacts/msprof/engram_decode_step_kernel_pb30mq0j | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.046, 'max_latency_us': 3.046, 'min_latency_us': 3.044, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {'engram_decode_step_kernel': 3.044, 'engram_project_kernel': 3.046}, 't_op_us': 6.09} | msprof | 1 | 4 | 12 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b4 | 4.9280 | 1.7122 | 0.4634 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035425_771579_EngramGateConvFwdOp/artifacts/msprof/engram_decode_step_kernel_n_15mvvc | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 4.928, 'max_latency_us': 4.928, 'min_latency_us': 3.303, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {'engram_decode_step_kernel': 3.303, 'engram_project_kernel': 4.928}, 't_op_us': 8.231} | msprof | 4 | 4 | 20 | 512 | 1024 | 5 | 1e-06 | 20 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b8 | 3.2720 | 1.2969 | 0.2112 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035425_771579_EngramGateConvFwdOp/artifacts/msprof/engram_decode_step_kernel_teo3tu5k | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.272, 'max_latency_us': 3.272, 'min_latency_us': 3.267, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {'engram_decode_step_kernel': 3.272, 'engram_project_kernel': 3.267}, 't_op_us': 6.539} | msprof | 8 | 4 | 18 | 256 | 512 | 3 | 1e-06 | 18 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | bfloat16 |
| decode-partial-cache | 2.8510 | 0.3721 | 0.1925 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035425_771579_EngramGateConvFwdOp/artifacts/msprof/PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021_tupn2s58 | {'captured_op_count': 3, 'captured_op_names': ['PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 2.851, 'max_latency_us': 2.971, 'min_latency_us': 2.788, 'op_name': 'PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'sample_count': 3, 't_op_breakdown': {'PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021': 2.788, 'engram_decode_step_kernel': 2.851, 'engram_project_kernel': 2.971}, 't_op_us': 8.61} | msprof | 2 | 4 | 5 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
