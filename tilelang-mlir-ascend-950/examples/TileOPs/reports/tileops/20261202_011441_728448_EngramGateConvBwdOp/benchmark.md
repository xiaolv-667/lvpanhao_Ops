# NPU Benchmark Report
Generated: 2026-12-02 01:17:40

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
| train-s64 | 6.3120 | 0.2994 | 0.1051 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011441_728448_EngramGateConvBwdOp/artifacts/msprof/main_kernel_xbzjwzxw | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.312, 'max_latency_us': 6.312, 'min_latency_us': 6.312, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 6.312} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.7650 | 0.1646 | 0.0577 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011441_728448_EngramGateConvBwdOp/artifacts/msprof/main_kernel_6337suq3 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.765, 'max_latency_us': 5.765, 'min_latency_us': 5.765, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 5.765} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 8.5990 | 0.7432 | 0.2588 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011441_728448_EngramGateConvBwdOp/artifacts/msprof/main_kernel_3e5tifjb | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 8.599, 'max_latency_us': 8.599, 'min_latency_us': 8.599, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 8.599} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramGateConvBwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | M | d | eps | seq_len | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-s64 | 5.9590 | 0.7529 | 0.1794 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011441_728448_EngramGateConvBwdOp/artifacts/msprof/main_kernel_ihf0q4fm | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.959, 'max_latency_us': 5.959, 'min_latency_us': 2.807, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 8.766} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.1130 | 0.4407 | 0.1047 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011441_728448_EngramGateConvBwdOp/artifacts/msprof/main_kernel_6udpcefh | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.113, 'max_latency_us': 5.113, 'min_latency_us': 2.32, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 7.433} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 10.2800 | 1.4768 | 0.3474 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011441_728448_EngramGateConvBwdOp/artifacts/msprof/main_kernel_qz0xyq74 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 10.28, 'max_latency_us': 10.28, 'min_latency_us': 2.935, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 13.215} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramDecodeFwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | batch | conv_kernel_size | conv_len | d | d_mem | dilation | eps | max_conv_len | config | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serving-b1 | 3.2930 | 0.1611 | 0.1645 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011441_728448_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_lhjc2gy0 | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.293, 'max_latency_us': 3.293, 'min_latency_us': 3.186, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.479} | msprof | 1 | 4 | 12 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b4 | 5.0520 | 1.6702 | 0.4520 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011441_728448_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_815vv0wg | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 5.052, 'max_latency_us': 5.052, 'min_latency_us': 3.317, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 8.369} | msprof | 4 | 4 | 20 | 512 | 1024 | 5 | 1e-06 | 20 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b8 | 3.2160 | 1.3195 | 0.2149 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011441_728448_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_mhw5gl75 | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.216, 'max_latency_us': 3.216, 'min_latency_us': 2.832, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.048} | msprof | 8 | 4 | 18 | 256 | 512 | 3 | 1e-06 | 18 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | bfloat16 |
| decode-partial-cache | 3.0700 | 0.3456 | 0.1788 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_011441_728448_EngramGateConvBwdOp/artifacts/msprof/PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021_x3y64on6 | {'captured_op_count': 3, 'captured_op_names': ['PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.07, 'max_latency_us': 3.295, 'min_latency_us': 2.837, 'op_name': 'PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'sample_count': 3, 't_op_breakdown': {}, 't_op_us': 9.202} | msprof | 2 | 4 | 5 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
