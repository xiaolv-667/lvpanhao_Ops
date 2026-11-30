# NPU Benchmark Report
Generated: 2026-11-30 00:07:03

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
| mamba2-780m | 6.0500 | 22.1847 | 0.6933 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261130_000603_663812_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_yivzc74m | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.05, 'max_latency_us': 6.05, 'min_latency_us': 6.05, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 6.05}, 't_op_us': 6.05} | msprof | 1 | 256 | 128 | 1 | 16 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
| mamba2-2p7b | 10.4600 | 25.6630 | 0.8020 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261130_000603_663812_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_hvpws202 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 10.46, 'max_latency_us': 10.46, 'min_latency_us': 10.46, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 10.46}, 't_op_us': 10.46} | msprof | 4 | 256 | 128 | 1 | 8 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | bfloat16 |
| mamba2-grouped-prefill | 42.5340 | 56.7997 | 1.7750 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261130_000603_663812_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_4qukjjr9 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 42.534, 'max_latency_us': 42.534, 'min_latency_us': 42.534, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 42.534}, 't_op_us': 42.534} | msprof | 3 | 256 | 128 | 8 | 12 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
