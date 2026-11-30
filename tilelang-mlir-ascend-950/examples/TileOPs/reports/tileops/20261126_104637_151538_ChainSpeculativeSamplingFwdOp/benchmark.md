# NPU Benchmark Report
Generated: 2026-11-26 10:48:56

## Environment

- **Torch version**: 2.13.0+cpu
- **torch_npu version**: 2.13.0.rc1
- **NPU model**: Ascend950PR_9579
- **NPU count**: 1
- **Profiling mode**: msprof

## ChainSpeculativeSamplingFwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | batch | num_draft | vocab |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| llama-8b-b16-n4-float32 | 44.5900 | 0.1381 | 0.1841 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261126_104637_151538_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_mquupik9 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 44.59, 'max_latency_us': 78.748001, 'min_latency_us': 9.347, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 132.685001}, 't_op_us': 132.685001} | msprof | 16 | 4 | 128256 |
| llama-8b-b64-n4-float32 | 83.8780 | 0.2936 | 0.3915 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261126_104637_151538_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_mgefxvsp | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 83.877998, 'max_latency_us': 293.408997, 'min_latency_us': 17.254999, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 394.541994}, 't_op_us': 394.541994} | msprof | 64 | 4 | 128256 |
| ds-v3-mtp-n1-float32 | 84.8040 | 0.2927 | 0.3903 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261126_104637_151538_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_vu54lhlu | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 84.804001, 'max_latency_us': 221.319016, 'min_latency_us': 8.715, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 314.83801700000004}, 't_op_us': 314.83801700000004} | msprof | 64 | 1 | 129280 |
| ds-v3-mtp-n3-float32 | 85.7760 | 0.2894 | 0.3859 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261126_104637_151538_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_3g7g1i57 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 85.776001, 'max_latency_us': 246.600006, 'min_latency_us': 12.981, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 345.357007}, 't_op_us': 345.357007} | msprof | 64 | 3 | 129280 |
| qwen3-235b-eagle-n5-float32 | 47.1330 | 0.3095 | 0.4127 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261126_104637_151538_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_hdnp_fi6 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 47.132999, 'max_latency_us': 296.016998, 'min_latency_us': 12.634, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 355.783997}, 't_op_us': 355.783997} | msprof | 32 | 5 | 151936 |
| llama-8b-b17-n8-float32 | 44.5860 | 0.1467 | 0.1957 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261126_104637_151538_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_vvg1oxd5 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 44.585999, 'max_latency_us': 79.760002, 'min_latency_us': 14.851, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 139.197001}, 't_op_us': 139.197001} | msprof | 17 | 8 | 128256 |
| llama2-7b-b256-n1-float32 | 191.5080 | 0.1283 | 0.1711 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261126_104637_151538_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_u2pc_h5h | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 191.507996, 'max_latency_us': 192.832001, 'min_latency_us': 17.134001, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 401.473998}, 't_op_us': 401.473998} | msprof | 256 | 1 | 32000 |
