# NPU Benchmark Report
Generated: 2026-12-01 07:34:43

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
| mamba2-780m | 6.2230 | 21.5680 | 0.6740 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_073345_270369_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_24_7ao8r | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.223, 'max_latency_us': 6.223, 'min_latency_us': 6.223, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 6.223}, 't_op_us': 6.223} | msprof | 1 | 256 | 128 | 1 | 16 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
| mamba2-2p7b | 8.2430 | 32.5653 | 1.0177 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_073345_270369_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_pvnbl7ew | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 8.243, 'max_latency_us': 8.243, 'min_latency_us': 8.243, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 8.243}, 't_op_us': 8.243} | msprof | 4 | 256 | 128 | 1 | 8 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | bfloat16 |
| mamba2-grouped-prefill | 43.4230 | 55.6369 | 1.7387 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_073345_270369_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_zac3uxf4 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 43.423, 'max_latency_us': 43.423, 'min_latency_us': 43.423, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 43.423}, 't_op_us': 43.423} | msprof | 3 | 256 | 128 | 8 | 12 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
