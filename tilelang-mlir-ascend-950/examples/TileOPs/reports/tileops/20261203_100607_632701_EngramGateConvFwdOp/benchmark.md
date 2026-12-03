# NPU Benchmark Report
Generated: 2026-12-03 10:10:42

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
| train-s64 | 6.3260 | 0.2988 | 0.1049 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_100607_632701_EngramGateConvFwdOp/artifacts/msprof/main_kernel_tme62x6p | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.326, 'max_latency_us': 6.326, 'min_latency_us': 6.326, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 6.326} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.8050 | 0.1635 | 0.0573 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_100607_632701_EngramGateConvFwdOp/artifacts/msprof/main_kernel_7xsr6pfh | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.805, 'max_latency_us': 5.805, 'min_latency_us': 5.805, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 5.805} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 8.5270 | 0.7495 | 0.2610 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_100607_632701_EngramGateConvFwdOp/artifacts/msprof/main_kernel_lor2fk_y | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 8.527, 'max_latency_us': 8.527, 'min_latency_us': 8.527, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 8.527} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramGateConvBwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | M | d | eps | seq_len | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-s64 | 5.9620 | 0.7525 | 0.1793 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_100607_632701_EngramGateConvFwdOp/artifacts/msprof/main_kernel_mj0jec7k | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.962, 'max_latency_us': 5.962, 'min_latency_us': 2.732, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 8.693999999999999} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.3410 | 0.4218 | 0.1003 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_100607_632701_EngramGateConvFwdOp/artifacts/msprof/main_kernel_bhe_25au | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.341, 'max_latency_us': 5.341, 'min_latency_us': 2.015, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 7.356} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 10.3700 | 1.4640 | 0.3444 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_100607_632701_EngramGateConvFwdOp/artifacts/msprof/main_kernel_5tv890k2 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 10.37, 'max_latency_us': 10.37, 'min_latency_us': 2.801, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 13.171} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramDecodeFwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | batch | conv_kernel_size | conv_len | d | d_mem | dilation | eps | max_conv_len | config | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serving-b1 | 3.0900 | 0.1717 | 0.1753 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_100607_632701_EngramGateConvFwdOp/artifacts/msprof/engram_decode_step_kernel_9zzanyqq | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.09, 'max_latency_us': 3.09, 'min_latency_us': 2.991, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.0809999999999995} | msprof | 1 | 4 | 12 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b4 | 4.8370 | 1.7444 | 0.4721 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_100607_632701_EngramGateConvFwdOp/artifacts/msprof/engram_decode_step_kernel_ovn4w951 | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 4.837, 'max_latency_us': 4.837, 'min_latency_us': 3.297, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 8.134} | msprof | 4 | 4 | 20 | 512 | 1024 | 5 | 1e-06 | 20 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b8 | 3.1320 | 1.3549 | 0.2207 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_100607_632701_EngramGateConvFwdOp/artifacts/msprof/engram_decode_step_kernel_qedqf819 | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.132, 'max_latency_us': 3.132, 'min_latency_us': 2.82, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 5.952} | msprof | 8 | 4 | 18 | 256 | 512 | 3 | 1e-06 | 18 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | bfloat16 |
| decode-partial-cache | 2.7910 | 0.3801 | 0.1967 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_100607_632701_EngramGateConvFwdOp/artifacts/msprof/PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021_5016cjky | {'captured_op_count': 3, 'captured_op_names': ['PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 2.791, 'max_latency_us': 2.96, 'min_latency_us': 2.774, 'op_name': 'PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'sample_count': 3, 't_op_breakdown': {}, 't_op_us': 8.525} | msprof | 2 | 4 | 5 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
