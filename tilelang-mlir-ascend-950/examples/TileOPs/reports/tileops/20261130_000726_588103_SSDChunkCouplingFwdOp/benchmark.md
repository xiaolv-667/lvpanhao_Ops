# NPU Benchmark Report
Generated: 2026-11-30 00:08:24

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
| mamba2-780m | 6.0770 | 22.0862 | 0.6902 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261130_000726_588103_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_os3sg3k1 | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 6.077, 'max_latency_us': 6.077, 'min_latency_us': 6.077, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 6.077}, 't_op_us': 6.077} | msprof | 1 | 256 | 128 | 1 | 16 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
| mamba2-2p7b | 9.5020 | 28.2504 | 0.8828 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261130_000726_588103_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_5tv774fr | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 9.502, 'max_latency_us': 9.502, 'min_latency_us': 9.502, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 9.502}, 't_op_us': 9.502} | msprof | 4 | 256 | 128 | 1 | 8 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | bfloat16 |
| mamba2-grouped-prefill | 45.1690 | 53.4862 | 1.6714 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261130_000726_588103_SSDChunkCouplingFwdOp/artifacts/msprof/main_kernel_q_knu6vk | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 45.168999, 'max_latency_us': 45.168999, 'min_latency_us': 45.168999, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 45.168999}, 't_op_us': 45.168999} | msprof | 3 | 256 | 128 | 8 | 12 | {'block_l': 64, 'block_n': 64, 'block_s': 64} | float16 |
