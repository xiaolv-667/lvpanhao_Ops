# NPU Benchmark Report
Generated: 2026-12-01 10:46:23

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
| llama-8b-b16-n4-float32 | 24.1600 | 0.2548 | 0.3398 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_104402_889979_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_4ezbt0b_ | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 24.16, 'max_latency_us': 56.821999, 'min_latency_us': 7.122, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 88.103999}, 't_op_us': 88.103999} | msprof | 16 | 4 | 128256 |
| llama-8b-b64-n4-float32 | 44.9870 | 0.5474 | 0.7299 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_104402_889979_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_wa9t9l9v | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 44.987, 'max_latency_us': 112.688004, 'min_latency_us': 12.677, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 170.352004}, 't_op_us': 170.352004} | msprof | 64 | 4 | 128256 |
| ds-v3-mtp-n1-float32 | 47.1170 | 0.5268 | 0.7024 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_104402_889979_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_i9qfxbyp | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 47.117001, 'max_latency_us': 85.432999, 'min_latency_us': 8.612, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 141.16199999999998}, 't_op_us': 141.16199999999998} | msprof | 64 | 1 | 129280 |
| ds-v3-mtp-n3-float32 | 46.8360 | 0.5300 | 0.7067 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_104402_889979_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_a234p5q5 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 46.835999, 'max_latency_us': 90.913002, 'min_latency_us': 11.757, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 149.50600100000003}, 't_op_us': 149.50600100000003} | msprof | 64 | 3 | 129280 |
| qwen3-235b-eagle-n5-float32 | 26.1310 | 0.5582 | 0.7444 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_104402_889979_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_gwhsyu19 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 26.131001, 'max_latency_us': 80.917999, 'min_latency_us': 9.873, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 116.922}, 't_op_us': 116.922} | msprof | 32 | 5 | 151936 |
| llama-8b-b17-n8-float32 | 24.0510 | 0.2720 | 0.3627 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_104402_889979_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_8p_92zqn | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 24.051001, 'max_latency_us': 49.901001, 'min_latency_us': 9.917, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 83.869002}, 't_op_us': 83.869002} | msprof | 17 | 8 | 128256 |
| llama2-7b-b256-n1-float32 | 91.3760 | 0.2690 | 0.3587 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_104402_889979_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_wj6n7j3g | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 91.375999, 'max_latency_us': 99.894997, 'min_latency_us': 17.112, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 208.382996}, 't_op_us': 208.382996} | msprof | 256 | 1 | 32000 |
