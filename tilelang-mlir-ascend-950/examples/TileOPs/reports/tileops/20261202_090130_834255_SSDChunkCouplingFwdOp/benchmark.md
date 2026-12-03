# NPU Benchmark Report
Generated: 2026-12-02 09:02:30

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
| mamba2-780m | 6.1520 | 21.8169 | 0.6818 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_090130_834255_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_q58o6bpn | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.152, 'max_latency_us': 6.152, 'min_latency_us': 6.152, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 6.152}, 't_op_us': 6.152} | msprof | 1 | 256 | 128 | 1 | 16 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
| mamba2-2p7b | 10.3110 | 26.0339 | 0.8136 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_090130_834255_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_nl_aun6k | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 10.311, 'max_latency_us': 10.311, 'min_latency_us': 10.311, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 10.311}, 't_op_us': 10.311} | msprof | 4 | 256 | 128 | 1 | 8 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | bfloat16 |
| mamba2-grouped-prefill | 43.7510 | 55.2197 | 1.7256 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261202_090130_834255_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_zu604dmi | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 43.750999, 'max_latency_us': 43.750999, 'min_latency_us': 43.750999, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 43.750999}, 't_op_us': 43.750999} | msprof | 3 | 256 | 128 | 8 | 12 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
