# NPU Benchmark Report
Generated: 2026-12-01 04:25:54

## Environment

- **Torch version**: 2.13.0+cpu
- **torch_npu version**: 2.13.0.rc1
- **NPU model**: Ascend950PR_9579
- **NPU count**: 1
- **Profiling mode**: msprof

## MLAVarlenBwdOp

### tileops

| Label | Latency (us) | Derived TFLOP/s | Derived TB/s | artifact_dir | msprof | prof_mode | dim_qk | dim_v | heads | is_causal | kv_lens | q_lens | sm_scale | dtype |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ds-v3-8x4k | 31403.0469 | 456.6810 | 0.3425 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_041026_200296_MLAVarlenBwdOp/artifacts/msprof/ZerosLike_4_BYTES_high_performance_1_m2znkeib | {'captured_op_count': 4, 'captured_op_names': ['ZerosLike_4_BYTES_high_performance_1', '_bwd_main_kernel', '_delta_main_kernel', '_dq_land_main_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 31403.046875, 'max_latency_us': 31453.482422, 'min_latency_us': 1398.445068, 'op_name': 'ZerosLike_4_BYTES_high_performance_1', 'sample_count': 7, 't_op_breakdown': {'ZerosLike_4_BYTES_high_performance_1': 1965.760986, '_bwd_main_kernel': 125719.876953, '_delta_main_kernel': 1398.445068, '_dq_land_main_kernel': 3212.052002}, 't_op_us': 132296.135009} | msprof | 192 | 128 | 128 | True | [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096] | [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096] | None | bfloat16 |
| ds-v3-8x4k | 31307.8477 | 458.0696 | 0.3435 | /workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops/20261201_041026_200296_MLAVarlenBwdOp/artifacts/msprof/ZerosLike_4_BYTES_high_performance_1_ettx1zlc | {'captured_op_count': 4, 'captured_op_names': ['ZerosLike_4_BYTES_high_performance_1', '_bwd_main_kernel', '_delta_main_kernel', '_dq_land_main_kernel'], 'kernel_name_attempts': [None], 'kernel_name_requested': None, 'kernel_name_resolved': None, 'latency_us': 31307.847656, 'max_latency_us': 31428.425781, 'min_latency_us': 1410.89502, 'op_name': 'ZerosLike_4_BYTES_high_performance_1', 'sample_count': 7, 't_op_breakdown': {'ZerosLike_4_BYTES_high_performance_1': 1961.369995, '_bwd_main_kernel': 125464.224609, '_delta_main_kernel': 1410.89502, '_dq_land_main_kernel': 3209.530029}, 't_op_us': 132046.019653} | msprof | 192 | 128 | 128 | True | [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096] | [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096] | None | float16 |
| kimi-k2-4x8k | 140876.7227 | 101.7832 | 0.0382 | N/A | N/A | events | 192 | 128 | 64 | True | [8192, 8192, 8192, 8192] | [8192, 8192, 8192, 8192] | None | bfloat16 |
