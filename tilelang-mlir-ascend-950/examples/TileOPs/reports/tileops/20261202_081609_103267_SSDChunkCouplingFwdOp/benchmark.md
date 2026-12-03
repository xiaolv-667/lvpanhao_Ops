# NPU Benchmark Report
Generated: 2026-12-02 08:16:39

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
| mamba2-780m | 6.0470 | 22.1958 | 0.6936 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_081609_103267_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_xsfkfh6o | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.047, 'max_latency_us': 6.047, 'min_latency_us': 6.047, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 6.047}, 't_op_us': 6.047} | msprof | 1 | 256 | 128 | 1 | 16 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
