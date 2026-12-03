# NPU Benchmark Report
Generated: 2026-12-03 10:17:38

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
| train-s64 | 6.8490 | 0.2760 | 0.0969 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101426_789861_EngramGateConvBwdOp/artifacts/msprof/main_kernel_c1sfwaj3 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.849, 'max_latency_us': 6.849, 'min_latency_us': 6.849, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 6.849} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.6850 | 0.1669 | 0.0585 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101426_789861_EngramGateConvBwdOp/artifacts/msprof/main_kernel_gbzic8np | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.685, 'max_latency_us': 5.685, 'min_latency_us': 5.685, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 5.685} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 8.3290 | 0.7673 | 0.2672 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101426_789861_EngramGateConvBwdOp/artifacts/msprof/main_kernel_dknd88fm | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 8.329, 'max_latency_us': 8.329, 'min_latency_us': 8.329, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 8.329} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramGateConvBwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | M | d | eps | seq_len | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-s64 | 6.0890 | 0.7368 | 0.1756 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101426_789861_EngramGateConvBwdOp/artifacts/msprof/main_kernel_oqw0k3pb | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.089, 'max_latency_us': 6.089, 'min_latency_us': 2.758, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 8.847000000000001} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 4.9850 | 0.4520 | 0.1074 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101426_789861_EngramGateConvBwdOp/artifacts/msprof/main_kernel_oj2cmd5i | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 4.985, 'max_latency_us': 4.985, 'min_latency_us': 2.014, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.9990000000000006} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 10.1020 | 1.5028 | 0.3535 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101426_789861_EngramGateConvBwdOp/artifacts/msprof/main_kernel_pqy6da4i | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 10.102, 'max_latency_us': 10.102, 'min_latency_us': 2.634, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 12.736} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramDecodeFwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | batch | conv_kernel_size | conv_len | d | d_mem | dilation | eps | max_conv_len | config | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serving-b1 | 3.0750 | 0.1725 | 0.1762 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101426_789861_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_uuz2v5pz | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.075, 'max_latency_us': 3.075, 'min_latency_us': 2.983, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.058} | msprof | 1 | 4 | 12 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b4 | 4.7450 | 1.7783 | 0.4812 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101426_789861_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_l7mzedjt | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 4.745, 'max_latency_us': 4.745, 'min_latency_us': 3.199, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 7.944} | msprof | 4 | 4 | 20 | 512 | 1024 | 5 | 1e-06 | 20 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b8 | 3.1910 | 1.3299 | 0.2166 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101426_789861_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_a_wbfwgd | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.191, 'max_latency_us': 3.191, 'min_latency_us': 2.847, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.038} | msprof | 8 | 4 | 18 | 256 | 512 | 3 | 1e-06 | 18 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | bfloat16 |
| decode-partial-cache | 3.2150 | 0.3300 | 0.1707 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101426_789861_EngramGateConvBwdOp/artifacts/msprof/PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021_ivmp_slw | {'captured_op_count': 3, 'captured_op_names': ['PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.215, 'max_latency_us': 3.218, 'min_latency_us': 3.177, 'op_name': 'PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'sample_count': 3, 't_op_breakdown': {}, 't_op_us': 9.61} | msprof | 2 | 4 | 5 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
