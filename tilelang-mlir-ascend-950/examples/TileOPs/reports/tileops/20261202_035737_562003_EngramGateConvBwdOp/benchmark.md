# NPU Benchmark Report
Generated: 2026-12-02 04:00:32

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
| train-s64 | 6.5770 | 0.2874 | 0.1009 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035737_562003_EngramGateConvBwdOp/artifacts/msprof/main_kernel_kqm6dej6 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.577, 'max_latency_us': 6.577, 'min_latency_us': 6.577, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 6.577}, 't_op_us': 6.577} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 5.4520 | 0.1741 | 0.0610 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035737_562003_EngramGateConvBwdOp/artifacts/msprof/main_kernel_dd5xsds5 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.452, 'max_latency_us': 5.452, 'min_latency_us': 5.452, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 5.452}, 't_op_us': 5.452} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 8.7920 | 0.7269 | 0.2531 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035737_562003_EngramGateConvBwdOp/artifacts/msprof/main_kernel_b8nflwg3 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 8.792, 'max_latency_us': 8.792, 'min_latency_us': 8.792, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 8.792}, 't_op_us': 8.792} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramGateConvBwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | M | d | eps | seq_len | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train-s64 | 6.1700 | 0.7271 | 0.1733 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035737_562003_EngramGateConvBwdOp/artifacts/msprof/main_kernel_advyktgm | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.17, 'max_latency_us': 6.17, 'min_latency_us': 2.712, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {'main_kernel': 8.882}, 't_op_us': 8.882} | msprof | 2 | 512 | 1e-06 | 64 | float16 |
| train-s128 | 4.8830 | 0.4614 | 0.1097 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035737_562003_EngramGateConvBwdOp/artifacts/msprof/main_kernel_c9ib20_g | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 4.883, 'max_latency_us': 4.883, 'min_latency_us': 2.273, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {'main_kernel': 7.156000000000001}, 't_op_us': 7.156000000000001} | msprof | 1 | 256 | 1e-06 | 128 | bfloat16 |
| train-s96 | 10.1590 | 1.4944 | 0.3515 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035737_562003_EngramGateConvBwdOp/artifacts/msprof/main_kernel_1dc0syjk | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 10.159, 'max_latency_us': 10.159, 'min_latency_us': 2.96, 'op_name': 'main_kernel', 'sample_count': 2, 't_op_breakdown': {'main_kernel': 13.119}, 't_op_us': 13.119} | msprof | 3 | 768 | 1e-06 | 96 | bfloat16 |

## EngramDecodeFwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | batch | conv_kernel_size | conv_len | d | d_mem | dilation | eps | max_conv_len | config | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serving-b1 | 3.1590 | 0.1679 | 0.1715 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035737_562003_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_jqsmpdj3 | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.159, 'max_latency_us': 3.159, 'min_latency_us': 3.155, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {'engram_decode_step_kernel': 3.159, 'engram_project_kernel': 3.155}, 't_op_us': 6.314} | msprof | 1 | 4 | 12 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b4 | 5.3270 | 1.5840 | 0.4287 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035737_562003_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_u7hgc_m2 | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 5.327, 'max_latency_us': 5.327, 'min_latency_us': 3.492, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {'engram_decode_step_kernel': 3.492, 'engram_project_kernel': 5.327}, 't_op_us': 8.818999999999999} | msprof | 4 | 4 | 20 | 512 | 1024 | 5 | 1e-06 | 20 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
| serving-b8 | 3.2120 | 1.3212 | 0.2152 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035737_562003_EngramGateConvBwdOp/artifacts/msprof/engram_decode_step_kernel_1dwntjv0 | {'captured_op_count': 2, 'captured_op_names': ['engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 3.212, 'max_latency_us': 3.212, 'min_latency_us': 3.171, 'op_name': 'engram_decode_step_kernel', 'sample_count': 2, 't_op_breakdown': {'engram_decode_step_kernel': 3.171, 'engram_project_kernel': 3.212}, 't_op_us': 6.383} | msprof | 8 | 4 | 18 | 256 | 512 | 3 | 1e-06 | 18 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | bfloat16 |
| decode-partial-cache | 2.9940 | 0.3543 | 0.1833 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_035737_562003_EngramGateConvBwdOp/artifacts/msprof/PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021_e5emr4f1 | {'captured_op_count': 3, 'captured_op_names': ['PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'engram_decode_step_kernel', 'engram_project_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 2.994, 'max_latency_us': 3.325, 'min_latency_us': 2.817, 'op_name': 'PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021', 'sample_count': 3, 't_op_breakdown': {'PadV3_e1345c336ff11c15a25aa8fa9e41b47b_high_performance_30021': 2.994, 'engram_decode_step_kernel': 2.817, 'engram_project_kernel': 3.325}, 't_op_us': 9.136000000000001} | msprof | 2 | 4 | 5 | 256 | 512 | 3 | 1e-06 | 12 | {'block_k': 256, 'block_m': 16, 'block_n': 64, 'num_stages': 2} | float16 |
