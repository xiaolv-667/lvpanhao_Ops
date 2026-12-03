# NPU Benchmark Report
Generated: 2026-12-01 12:04:08

## Environment

- **Torch version**: 2.13.0+cpu
- **torch_npu version**: 2.13.0.rc1
- **NPU model**: Ascend950PR_9579
- **NPU count**: 1
- **Profiling mode**: msprof

## RoPEFwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | base | head_size | is_neox_style | key_shape | max_position_embeddings | position_dtype | positions_shape | query_shape | rotary_dim | config | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| phi-2-query-only | 7.6380 | 0.4022 | 1.3479 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_120340_284873_RoPEFwdOp/artifacts/msprof/main_kernel_5cz9t2om | {'captured_op_count': 1, 'captured_op_names': ['main_kernel'], 'kernel_name_attempts': ['main'], 'kernel_name_requested': 'main', 'kernel_name_resolved': 'main', 'latency_us': 7.638, 'max_latency_us': 7.638, 'min_latency_us': 7.638, 'op_name': 'main_kernel', 'sample_count': 1, 't_op_breakdown': {'main_kernel': 7.638}, 't_op_us': 7.638} | msprof | 10000.0 | 80 | True | None | 2048 | int32 | [1000] | [1000, 2560] | 32 | {'units_per_block': 2048} | bfloat16 |
