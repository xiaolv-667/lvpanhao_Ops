# NPU Benchmark Report
Generated: 2026-12-03 10:20:52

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
| train-s64 | 6.3980 | 0.2954 | 0.1037 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101746_464199_EngramGateConvBwdOp/artifacts/msprof/main_kernel__xnfp5yz | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.398, 'max_latency_us': 6.398, 'min_latency_us': 6.398, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 6.398} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.7020 | 0.1664 | 0.0584 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101746_464199_EngramGateConvBwdOp/artifacts/msprof/main_kernel_r5hxjhut | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.702, 'max_latency_us': 5.702, 'min_latency_us': 5.702, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 5.702} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 8.1320 | 0.7859 | 0.2737 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101746_464199_EngramGateConvBwdOp/artifacts/msprof/main_kernel_2owdjbq7 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 8.132, 'max_latency_us': 8.132, 'min_latency_us': 8.132, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {}, 't_op_us': 8.132} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramGateConvBwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | M | d | eps | seq_len | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-s64 | 5.9790 | 0.7504 | 0.1788 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101746_464199_EngramGateConvBwdOp/artifacts/msprof/main_kernel_bxt80yil | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.979, 'max_latency_us': 5.979, 'min_latency_us': 2.54, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 8.519} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.1590 | 0.4367 | 0.1038 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101746_464199_EngramGateConvBwdOp/artifacts/msprof/main_kernel_bkeo4afd | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.159, 'max_latency_us': 5.159, 'min_latency_us': 2.349, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 7.508} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 10.2560 | 1.4803 | 0.3482 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101746_464199_EngramGateConvBwdOp/artifacts/msprof/main_kernel_1g_pcuf5 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 10.256, 'max_latency_us': 10.256, 'min_latency_us': 2.939, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 13.195} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramDecodeFwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | batch | conv_kernel_size | conv_len | d | d_mem | dilation | eps | max_conv_len | config | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serving-b1 | 3.1330 | 0.1693 | 0.1729 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101746_464199_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_uoln_6sc | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.133, 'max_latency_us': 3.133, 'min_latency_us': 3.008, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.141} | msprof | 1 | 4 | 12 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b4 | 4.8160 | 1.7520 | 0.4742 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101746_464199_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_dm7g_mcq | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 4.816, 'max_latency_us': 4.816, 'min_latency_us': 3.345, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 8.161} | msprof | 4 | 4 | 20 | 512 | 1024 | 5 | 1e-06 | 20 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b8 | 3.2950 | 1.2879 | 0.2098 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101746_464199_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_0j5hn7_q | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.295, 'max_latency_us': 3.295, 'min_latency_us': 3.278, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {}, 't_op_us': 6.573} | msprof | 8 | 4 | 18 | 256 | 512 | 3 | 1e-06 | 18 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | bfloat16 |
| decode-partial-cache | 3.1340 | 0.3385 | 0.1751 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_101746_464199_EngramGateConvBwdOp/artifacts/msprof/PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021_q2pj4l84 | {'captured_op_count': 3, 'captured_op_names': ['PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.134, 'max_latency_us': 3.36, 'min_latency_us': 2.863, 'op_name': 'PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'sample_count': 3, 't_op_breakdown': {}, 't_op_us': 9.357} | msprof | 2 | 4 | 5 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
