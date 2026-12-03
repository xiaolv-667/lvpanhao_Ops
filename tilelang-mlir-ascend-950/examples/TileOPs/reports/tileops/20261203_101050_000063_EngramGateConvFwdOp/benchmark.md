# NPU Benchmark Report
Generated: 2026-12-03 10:13:52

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
| train-s64 | 6.3470 | 0.2978 | 0.1045 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101050_000063_EngramGateConvFwdOp/artifacts/msprof/main_kernel_g7sf_rc0 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.347, 'max_latency_us': 6.347, 'min_latency_us': 6.347, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 6.347} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.6720 | 0.1673 | 0.0587 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101050_000063_EngramGateConvFwdOp/artifacts/msprof/main_kernel_ne21y9vm | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.672, 'max_latency_us': 5.672, 'min_latency_us': 5.672, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 5.672} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 8.0740 | 0.7915 | 0.2757 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101050_000063_EngramGateConvFwdOp/artifacts/msprof/main_kernel_4ymlnr7q | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 8.074, 'max_latency_us': 8.074, 'min_latency_us': 8.074, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 8.074} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramGateConvBwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | M | d | eps | seq_len | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-s64 | 5.8810 | 0.7629 | 0.1818 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101050_000063_EngramGateConvFwdOp/artifacts/msprof/main_kernel_ibxhze6e | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.881, 'max_latency_us': 5.881, 'min_latency_us': 2.559, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 8.440000000000001} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.0880 | 0.4428 | 0.1053 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101050_000063_EngramGateConvFwdOp/artifacts/msprof/main_kernel_s_vi9_yo | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.088, 'max_latency_us': 5.088, 'min_latency_us': 2.458, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 7.546} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 10.0480 | 1.5109 | 0.3554 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101050_000063_EngramGateConvFwdOp/artifacts/msprof/main_kernel_80tk31pp | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 10.048, 'max_latency_us': 10.048, 'min_latency_us': 2.595, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 12.643} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramDecodeFwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | batch | conv_kernel_size | conv_len | d | d_mem | dilation | eps | max_conv_len | config | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serving-b1 | 3.3460 | 0.1585 | 0.1619 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101050_000063_EngramGateConvFwdOp/artifacts/msprof/engram_decode_step_kernel_hdgzrr0y | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.346, 'max_latency_us': 3.346, 'min_latency_us': 3.237, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.583} | msprof | 1 | 4 | 12 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b4 | 4.7890 | 1.7619 | 0.4768 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101050_000063_EngramGateConvFwdOp/artifacts/msprof/engram_decode_step_kernel_9_5uazez | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 4.789, 'max_latency_us': 4.789, 'min_latency_us': 3.144, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 7.933} | msprof | 4 | 4 | 20 | 512 | 1024 | 5 | 1e-06 | 20 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b8 | 3.1520 | 1.3463 | 0.2193 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101050_000063_EngramGateConvFwdOp/artifacts/msprof/engram_decode_step_kernel_0v6d3z3w | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.152, 'max_latency_us': 3.152, 'min_latency_us': 3.019, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.171} | msprof | 8 | 4 | 18 | 256 | 512 | 3 | 1e-06 | 18 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | bfloat16 |
| decode-partial-cache | 3.0410 | 0.3489 | 0.1805 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101050_000063_EngramGateConvFwdOp/artifacts/msprof/PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021_ftrvt7k4 | {'captured_op_count': 3, 'captured_op_names': ['PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.041, 'max_latency_us': 3.068, 'min_latency_us': 2.899, 'op_name': 'PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'sample_count': 3, 't_op_breakdown': {}, 't_op_us': 9.008} | msprof | 2 | 4 | 5 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
