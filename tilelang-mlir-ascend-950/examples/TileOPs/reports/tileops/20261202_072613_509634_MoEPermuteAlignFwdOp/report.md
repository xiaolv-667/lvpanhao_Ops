# TileOPs Evaluation Report: MoEPermuteAlignFwdOp

## Experiment Setup / 评测配置

### Metadata / 元信息

| Item | Value |
|---|---|
| framework | TileOPs Reporting 0.0.0 |
| date | 2026-12-02T07:29:58.509052+00:00 |
| evaluation_scope | MoEPermuteAlignFwdOp |
| benchmark | TileOPs pytest operator suite |
| profiler | msprof |
| run_id | 20261202_072613_509634_MoEPermuteAlignFwdOp |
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
| MoEPermuteAlignFwdOp | 100.0% (30/30) | 4.10e+01 | 12 | lat 18.4us (0P/0F) |

> Correctness 格式为通过率 (通过用例/总用例)；Avg Max Abs Error 来自正确性测试；Acceptance 为算子类别对应的指标（计算型 MFU / 访存型 MU / 时延型 latency）与达标计数。

## Operator Details / 算子明细

### MoEPermuteAlignFwdOp

| Label | Latency (us) | T_op (us) | Acceptance | Shape / Parameters | DType | Mode | Kernel | Achieved |
|---|---:|---:|---|---|---|---|---|---:|
| kimi-k2-t1 | 4.4230 | 6.8880 | lat 6.9us | [1, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t32 | 4.8930 | 7.0380 | lat 7.0us | [32, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t512 | 3.7800 | 12.6660 | lat 12.7us | [512, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t4096 | 6.7910 | 18.3660 | lat 18.4us | [4096, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t1 | 4.4450 | 6.5260 | lat 6.5us | [1, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t32 | 4.2660 | 6.2250 | lat 6.2us | [32, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t512 | 3.4620 | 12.1180 | lat 12.1us | [512, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t4096 | 6.3660 | 18.0470 | lat 18.0us | [4096, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t1 | 3.7900 | 5.8030 | lat 5.8us | [1, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t32 | 4.0000 | 6.1570 | lat 6.2us | [32, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t512 | 3.3130 | 11.9440 | lat 11.9us | [512, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t4096 | 6.2260 | 16.8180 | lat 16.8us | [4096, 8] | int32 | msprof | N/A | N/A |
