# NPU Benchmark Report
Generated: 2026-12-02 01:08:31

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
| train-s64 | 6.2800 | 0.3010 | 0.1057 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_010504_707088_EngramGateConvBwdOp/artifacts/msprof/main_kernel_kg1xp6dg | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.28, 'max_latency_us': 6.28, 'min_latency_us': 6.28, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 6.28} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 6.0790 | 0.1561 | 0.0547 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_010504_707088_EngramGateConvBwdOp/artifacts/msprof/main_kernel_ms297lbi | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.079, 'max_latency_us': 6.079, 'min_latency_us': 6.079, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 6.079} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 8.5640 | 0.7462 | 0.2599 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_010504_707088_EngramGateConvBwdOp/artifacts/msprof/main_kernel_yhr4inf5 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 8.564, 'max_latency_us': 8.564, 'min_latency_us': 8.564, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 8.564} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramGateConvBwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | M | d | eps | seq_len | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-s64 | 5.9400 | 0.7553 | 0.1800 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_010504_707088_EngramGateConvBwdOp/artifacts/msprof/main_kernel_6t51qs8j | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.94, 'max_latency_us': 5.94, 'min_latency_us': 2.358, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 8.298} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 4.7580 | 0.4735 | 0.1126 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_010504_707088_EngramGateConvBwdOp/artifacts/msprof/main_kernel_ug65r5y_ | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 4.758, 'max_latency_us': 4.758, 'min_latency_us': 2.126, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.884} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 9.9860 | 1.5203 | 0.3576 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_010504_707088_EngramGateConvBwdOp/artifacts/msprof/main_kernel_c8xflbgz | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 9.986, 'max_latency_us': 9.986, 'min_latency_us': 2.76, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 12.746} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramDecodeFwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | batch | conv_kernel_size | conv_len | d | d_mem | dilation | eps | max_conv_len | config | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serving-b1 | 3.1190 | 0.1701 | 0.1737 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_010504_707088_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_ttw_h7nl | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.119, 'max_latency_us': 3.119, 'min_latency_us': 2.96, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.079000000000001} | msprof | 1 | 4 | 12 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b4 | 4.6050 | 1.8323 | 0.4959 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_010504_707088_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_kgufa2pr | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 4.605, 'max_latency_us': 4.605, 'min_latency_us': 3.102, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 7.707000000000001} | msprof | 4 | 4 | 20 | 512 | 1024 | 5 | 1e-06 | 20 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b8 | 3.2090 | 1.3224 | 0.2154 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_010504_707088_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_fvswfgyo | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.209, 'max_latency_us': 3.209, 'min_latency_us': 2.843, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.052} | msprof | 8 | 4 | 18 | 256 | 512 | 3 | 1e-06 | 18 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | bfloat16 |
| decode-partial-cache | 3.0010 | 0.3535 | 0.1829 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_010504_707088_EngramGateConvBwdOp/artifacts/msprof/PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021_b93oszmg | {'captured_op_count': 3, 'captured_op_names': ['PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.001, 'max_latency_us': 3.103, 'min_latency_us': 2.974, 'op_name': 'PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'sample_count': 3, 't_op_breakdown': {}, 't_op_us': 9.078} | msprof | 2 | 4 | 5 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
