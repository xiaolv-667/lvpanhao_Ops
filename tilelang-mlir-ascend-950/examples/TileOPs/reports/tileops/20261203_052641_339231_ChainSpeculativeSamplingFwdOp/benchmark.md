# NPU Benchmark Report
Generated: 2026-12-03 05:28:58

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
| llama-8b-b16-n4-float32 | 24.0140 | 0.2564 | 0.3419 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_052641_339231_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_6d532ny9 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 24.014, 'max_latency_us': 49.439999, 'min_latency_us': 7.278, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 80.731999}, 't_op_us': 80.731999} | msprof | 16 | 4 | 128256 |
| llama-8b-b64-n4-float32 | 45.3570 | 0.5429 | 0.7240 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_052641_339231_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_hkq5s6ra | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 45.356998, 'max_latency_us': 100.866997, 'min_latency_us': 13.125, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 159.348995}, 't_op_us': 159.348995} | msprof | 64 | 4 | 128256 |
| ds-v3-mtp-n1-float32 | 46.1810 | 0.5375 | 0.7167 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_052641_339231_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_rc8f157f | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 46.181, 'max_latency_us': 71.258003, 'min_latency_us': 8.686, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 126.125003}, 't_op_us': 126.125003} | msprof | 64 | 1 | 129280 |
| ds-v3-mtp-n3-float32 | 46.4900 | 0.5339 | 0.7120 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_052641_339231_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_fgzzwt_4 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 46.490002, 'max_latency_us': 81.693001, 'min_latency_us': 11.404, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 139.58700299999998}, 't_op_us': 139.58700299999998} | msprof | 64 | 3 | 129280 |
| qwen3-235b-eagle-n5-float32 | 25.9630 | 0.5618 | 0.7492 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_052641_339231_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_auud8dvy | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 25.962999, 'max_latency_us': 76.655998, 'min_latency_us': 9.817, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 112.43599699999999}, 't_op_us': 112.43599699999999} | msprof | 32 | 5 | 151936 |
| llama-8b-b17-n8-float32 | 23.6010 | 0.2772 | 0.3696 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_052641_339231_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_ctae5xs_ | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 23.601, 'max_latency_us': 50.298, 'min_latency_us': 9.874, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 83.773}, 't_op_us': 83.773} | msprof | 17 | 8 | 128256 |
| llama2-7b-b256-n1-float32 | 85.8370 | 0.2863 | 0.3818 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_052641_339231_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_x96xfh2l | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 85.836998, 'max_latency_us': 100.539001, 'min_latency_us': 17.966, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 204.341999}, 't_op_us': 204.341999} | msprof | 256 | 1 | 32000 |
