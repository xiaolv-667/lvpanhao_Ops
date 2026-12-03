# NPU Benchmark Report
Generated: 2026-12-01 10:43:43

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
| llama-8b-b16-n4-float32 | 23.9420 | 0.2571 | 0.3429 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_103941_976532_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_tx1d00h0 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 23.941999, 'max_latency_us': 50.875999, 'min_latency_us': 7.191, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 82.008998}, 't_op_us': 82.008998} | msprof | 16 | 4 | 128256 |
| llama-8b-b64-n4-float32 | 45.8230 | 0.5374 | 0.7166 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_103941_976532_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_56e9kg6q | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 45.823002, 'max_latency_us': 110.685997, 'min_latency_us': 13.504, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 170.012999}, 't_op_us': 170.012999} | msprof | 64 | 4 | 128256 |
| ds-v3-mtp-n1-float32 | 46.1110 | 0.5383 | 0.7178 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_103941_976532_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_d0oxox6g | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 46.111, 'max_latency_us': 86.574997, 'min_latency_us': 8.666, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 141.35199699999998}, 't_op_us': 141.35199699999998} | msprof | 64 | 1 | 129280 |
| ds-v3-mtp-n3-float32 | 46.5890 | 0.5328 | 0.7105 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_103941_976532_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_vqonv391 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 46.589001, 'max_latency_us': 91.022003, 'min_latency_us': 11.71, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 149.321004}, 't_op_us': 149.321004} | msprof | 64 | 3 | 129280 |
| qwen3-235b-eagle-n5-float32 | 26.5280 | 0.5498 | 0.7332 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_103941_976532_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_zopzpxga | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 26.528, 'max_latency_us': 81.217003, 'min_latency_us': 9.922, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 117.667003}, 't_op_us': 117.667003} | msprof | 32 | 5 | 151936 |
| llama-8b-b17-n8-float32 | 23.6250 | 0.2769 | 0.3693 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_103941_976532_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_lvilxo12 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 23.625, 'max_latency_us': 49.993999, 'min_latency_us': 9.884, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 83.502999}, 't_op_us': 83.502999} | msprof | 17 | 8 | 128256 |
| llama2-7b-b256-n1-float32 | 90.0910 | 0.2728 | 0.3638 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_103941_976532_ChainSpeculativeSamplingFwdOp/artifacts/msprof/main_kernel_e5tn47at | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 90.091003, 'max_latency_us': 99.966003, 'min_latency_us': 17.791, 'op_name': 'main_kernel', 'sample_count': 3, 't_op_breakdown': {'main_kernel': 207.848006}, 't_op_us': 207.848006} | msprof | 256 | 1 | 32000 |
