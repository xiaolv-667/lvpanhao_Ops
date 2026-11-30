# NPU Benchmark Report
Generated: 2026-11-29 18:29:47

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
| mamba2-780m | 6.0420 | 22.2141 | 0.6942 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261129_182843_223687_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_2jnid5bd | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.042, 'max_latency_us': 6.042, 'min_latency_us': 6.042, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 6.042}, 't_op_us': 6.042} | msprof | 1 | 256 | 128 | 1 | 16 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
| mamba2-2p7b | 11.1800 | 24.0103 | 0.7503 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261129_182843_223687_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_wdw6jzye | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 11.18, 'max_latency_us': 11.18, 'min_latency_us': 11.18, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 11.18}, 't_op_us': 11.18} | msprof | 4 | 256 | 128 | 1 | 8 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | bfloat16 |
| mamba2-grouped-prefill | 54.4940 | 44.3337 | 1.3854 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261129_182843_223687_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_e62vyjl9 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 54.493999, 'max_latency_us': 54.493999, 'min_latency_us': 54.493999, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 54.493999}, 't_op_us': 54.493999} | msprof | 3 | 256 | 128 | 8 | 12 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
