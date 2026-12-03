# NPU Benchmark Report
Generated: 2026-12-02 09:03:51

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
| mamba2-780m | 6.0900 | 22.0390 | 0.6887 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_090252_916114_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_yasw51yi | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.09, 'max_latency_us': 6.09, 'min_latency_us': 6.09, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 6.09}, 't_op_us': 6.09} | msprof | 1 | 256 | 128 | 1 | 16 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
| mamba2-2p7b | 9.3860 | 28.5996 | 0.8937 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_090252_916114_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_6vms29no | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 9.386, 'max_latency_us': 9.386, 'min_latency_us': 9.386, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 9.386}, 't_op_us': 9.386} | msprof | 4 | 256 | 128 | 1 | 8 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | bfloat16 |
| mamba2-grouped-prefill | 41.2120 | 58.6217 | 1.8319 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_090252_916114_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_ex6a1253 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 41.212002, 'max_latency_us': 41.212002, 'min_latency_us': 41.212002, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 41.212002}, 't_op_us': 41.212002} | msprof | 3 | 256 | 128 | 8 | 12 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
