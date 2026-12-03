# TileOPs Evaluation Report: MoEPermuteAlignFwdOp

## Experiment Setup / 评测配置

### Metadata / 元信息

| Item | Value |
|---|---|
| framework | TileOPs Reporting 0.0.0 |
| date | 2026-12-02T07:14:23.145613+00:00 |
| evaluation_scope | MoEPermuteAlignFwdOp |
| benchmark | TileOPs pytest operator suite |
| profiler | msprof |
| run_id | 20261202_070940_857235_MoEPermuteAlignFwdOp |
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
| MoEPermuteAlignFwdOp | 100.0% (30/30) | 4.45e+01 | 12 | lat 22.0us (0P/0F) |

> Correctness 格式为通过率 (通过用例/总用例)；Avg Max Abs Error 来自正确性测试；Acceptance 为算子类别对应的指标（计算型 MFU / 访存型 MU / 时延型 latency）与达标计数。

## Operator Details / 算子明细

### MoEPermuteAlignFwdOp

| Label | Latency (us) | T_op (us) | Acceptance | Shape / Parameters | DType | Mode | Kernel | Achieved |
|---|---:|---:|---|---|---|---|---|---:|
| kimi-k2-t1 | 4.3230 | 6.6420 | lat 6.6us | [1, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t32 | 4.6930 | 6.8480 | lat 6.8us | [32, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t512 | 3.6510 | 11.6320 | lat 11.6us | [512, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t4096 | 7.4990 | 22.0140 | lat 22.0us | [4096, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t1 | 4.0840 | 6.2530 | lat 6.3us | [1, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t32 | 4.5740 | 6.5310 | lat 6.5us | [32, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t512 | 3.7670 | 12.1270 | lat 12.1us | [512, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t4096 | 7.1110 | 21.2990 | lat 21.3us | [4096, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t1 | 3.7700 | 5.6770 | lat 5.7us | [1, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t32 | 4.0670 | 6.0930 | lat 6.1us | [32, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t512 | 3.7130 | 12.7660 | lat 12.8us | [512, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t4096 | 6.0920 | 20.1980 | lat 20.2us | [4096, 8] | int32 | msprof | N/A | N/A |
