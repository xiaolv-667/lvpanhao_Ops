# NPU Benchmark Report
Generated: 2026-12-02 08:43:05

## Environment

- **Torch version**: 2.13.0+cpu
- **torch_npu version**: 2.13.0.rc1
- **NPU model**: Ascend950PR_9579
- **NPU count**: 1
- **Profiling mode**: msprof

## SSDChunkCouplingFwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | batch | chunk_len | d_state | n_groups | num_chunks | config | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mamba2-780m | 6.0920 | 22.0318 | 0.6885 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_084203_213634_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_2ypu7ygg | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.092, 'max_latency_us': 6.092, 'min_latency_us': 6.092, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 6.092}, 't_op_us': 6.092} | msprof | 1 | 256 | 128 | 1 | 16 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
| mamba2-2p7b | 10.0030 | 26.8355 | 0.8386 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_084203_213634_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_6ur1fv_y | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 10.003, 'max_latency_us': 10.003, 'min_latency_us': 10.003, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 10.003}, 't_op_us': 10.003} | msprof | 4 | 256 | 128 | 1 | 8 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | bfloat16 |
| mamba2-grouped-prefill | 43.2000 | 55.9241 | 1.7476 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_084203_213634_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_to9hdzc1 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 43.200001, 'max_latency_us': 43.200001, 'min_latency_us': 43.200001, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 43.200001}, 't_op_us': 43.200001} | msprof | 3 | 256 | 128 | 8 | 12 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
