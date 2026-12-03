# NPU Benchmark Report
Generated: 2026-12-03 05:30:04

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
| mamba2-780m | 5.6360 | 23.8144 | 0.7442 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_052906_725766_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_wkntv54i | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 5.636, 'max_latency_us': 5.636, 'min_latency_us': 5.636, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 5.636}, 't_op_us': 5.636} | msprof | 1 | 256 | 128 | 1 | 16 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
| mamba2-2p7b | 7.4200 | 36.1773 | 1.1305 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_052906_725766_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_czovnxq6 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 7.42, 'max_latency_us': 7.42, 'min_latency_us': 7.42, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 7.42}, 't_op_us': 7.42} | msprof | 4 | 256 | 128 | 1 | 8 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | bfloat16 |
| mamba2-grouped-prefill | 41.6950 | 57.9427 | 1.8107 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261203_052906_725766_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_k6obgir0 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 41.695, 'max_latency_us': 41.695, 'min_latency_us': 41.695, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 41.695}, 't_op_us': 41.695} | msprof | 3 | 256 | 128 | 8 | 12 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
