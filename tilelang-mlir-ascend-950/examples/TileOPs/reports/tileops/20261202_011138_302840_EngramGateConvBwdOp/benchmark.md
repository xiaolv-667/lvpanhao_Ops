# NPU Benchmark Report
Generated: 2026-12-02 01:14:33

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
| train-s64 | 6.4460 | 0.2932 | 0.1029 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011138_302840_EngramGateConvBwdOp/artifacts/msprof/main_kernel_8hdbuwah | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.446, 'max_latency_us': 6.446, 'min_latency_us': 6.446, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 6.446} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 6.0450 | 0.1570 | 0.0551 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011138_302840_EngramGateConvBwdOp/artifacts/msprof/main_kernel_buj4rsw3 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.045, 'max_latency_us': 6.045, 'min_latency_us': 6.045, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 6.045} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 8.1620 | 0.7830 | 0.2727 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011138_302840_EngramGateConvBwdOp/artifacts/msprof/main_kernel__7deu6dt | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 8.162, 'max_latency_us': 8.162, 'min_latency_us': 8.162, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 8.162} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramGateConvBwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | M | d | eps | seq_len | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-s64 | 5.9140 | 0.7586 | 0.1808 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011138_302840_EngramGateConvBwdOp/artifacts/msprof/main_kernel_vex3aniu | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.914, 'max_latency_us': 5.914, 'min_latency_us': 2.413, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 8.327} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.2810 | 0.4266 | 0.1014 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011138_302840_EngramGateConvBwdOp/artifacts/msprof/main_kernel_qejeq0h2 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.281, 'max_latency_us': 5.281, 'min_latency_us': 2.304, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 7.584999999999999} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 10.5590 | 1.4378 | 0.3382 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011138_302840_EngramGateConvBwdOp/artifacts/msprof/main_kernel_o7fkr1_l | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 10.559, 'max_latency_us': 10.559, 'min_latency_us': 2.907, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 13.466} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramDecodeFwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | batch | conv_kernel_size | conv_len | d | d_mem | dilation | eps | max_conv_len | config | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serving-b1 | 3.3050 | 0.1605 | 0.1639 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011138_302840_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_fhllurmm | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.305, 'max_latency_us': 3.305, 'min_latency_us': 3.234, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.539} | msprof | 1 | 4 | 12 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b4 | 5.1990 | 1.6230 | 0.4392 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011138_302840_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_np20g_9a | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 5.199, 'max_latency_us': 5.199, 'min_latency_us': 3.563, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 8.762} | msprof | 4 | 4 | 20 | 512 | 1024 | 5 | 1e-06 | 20 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b8 | 3.2240 | 1.3163 | 0.2144 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011138_302840_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_lr8_4dgw | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.224, 'max_latency_us': 3.224, 'min_latency_us': 3.069, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.293} | msprof | 8 | 4 | 18 | 256 | 512 | 3 | 1e-06 | 18 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | bfloat16 |
| decode-partial-cache | 3.1430 | 0.3375 | 0.1746 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011138_302840_EngramGateConvBwdOp/artifacts/msprof/PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021_bgilparv | {'captured_op_count': 3, 'captured_op_names': ['PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.143, 'max_latency_us': 3.197, 'min_latency_us': 3.067, 'op_name': 'PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'sample_count': 3, 't_op_breakdown': {}, 't_op_us': 9.407} | msprof | 2 | 4 | 5 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
