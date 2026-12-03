# TileOPs Evaluation Report: MoEPermuteAlignFwdOp

## Experiment Setup / 评测配置

### Metadata / 元信息

| Item | Value |
|---|---|
| framework | TileOPs Reporting 0.0.0 |
| date | 2026-12-03T09:45:55.729275+00:00 |
| evaluation_scope | MoEPermuteAlignFwdOp |
| benchmark | TileOPs pytest operator suite |
| profiler | msprof |
| run_id | 20261203_094208_079919_MoEPermuteAlignFwdOp |
| git_commit | c17ea4413213689a835ccc491328dbea5b0c691b |
| correctness_target | tests/ops/test_moe_permute_align.py |
| benchmark_target | benchmarks/ops/bench_moe_permute_align.py |

### Environment / 运行环境

| Item | Value |
|---|---|
| npu | Ascend950PR_9579 x 1 |
| cpu | x86_64 |
| cann | 9.2.1 |
| driver | 25.7.rc1.10 |
| pytorch | 2.13.0+cpu |
| pytorch_npu | 2.13.0rc1 |
| tilelang | 0.1.15 |
| python | 3.12.15 |
| os | Linux-6.6.0-159.4.3.154.oe2403sp4.x86_64-x86_64-with-glibc2.35 |
| container | container |

## Results Overview / 结果总览

| Pass Rate | Operators | Total Cases | Failed Cases |
|---:|---:|---:|---:|
| 100.0% | 1 | 30 | 0 |

## Operator Analysis / 算子分析

| Operator | Correctness | Avg Max Abs Error | Performance Shapes | Acceptance |
|---|---:|---:|---:|---:|
| MoEPermuteAlignFwdOp | 100.0% (30/30) | 8.09e+01 | 12 | lat 17.2us (0P/0F) |

> Correctness 格式为通过率 (通过用例/总用例)；Avg Max Abs Error 来自正确性测试；Acceptance 为算子类别对应的指标（计算型 MFU / 访存型 MU / 时延型 latency）与达标计数。

## Operator Details / 算子明细

### MoEPermuteAlignFwdOp

| Label | Latency (us) | T_op (us) | Acceptance | Shape / Parameters | DType | Mode | Kernel | Achieved |
|---|---:|---:|---|---|---|---|---|---:|
| kimi-k2-t1 | 4.4680 | 6.7270 | lat 6.7us | [1, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t32 | 4.3070 | 6.3500 | lat 6.4us | [32, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t512 | 3.7940 | 10.9850 | lat 11.0us | [512, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t4096 | 6.6650 | 17.0370 | lat 17.0us | [4096, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t1 | 4.0520 | 6.1240 | lat 6.1us | [1, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t32 | 4.3370 | 6.3200 | lat 6.3us | [32, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t512 | 3.9060 | 12.0980 | lat 12.1us | [512, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t4096 | 6.2960 | 16.4430 | lat 16.4us | [4096, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t1 | 3.4980 | 5.5530 | lat 5.6us | [1, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t32 | 4.1300 | 6.1420 | lat 6.1us | [32, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t512 | 3.4360 | 11.9880 | lat 12.0us | [512, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t4096 | 6.3450 | 17.1880 | lat 17.2us | [4096, 8] | int32 | msprof | N/A | N/A |
