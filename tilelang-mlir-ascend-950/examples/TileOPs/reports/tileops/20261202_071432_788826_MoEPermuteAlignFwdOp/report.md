# TileOPs Evaluation Report: MoEPermuteAlignFwdOp

## Experiment Setup / 评测配置

### Metadata / 元信息

| Item | Value |
|---|---|
| framework | TileOPs Reporting 0.0.0 |
| date | 2026-12-02T07:18:18.348064+00:00 |
| evaluation_scope | MoEPermuteAlignFwdOp |
| benchmark | TileOPs pytest operator suite |
| profiler | msprof |
| run_id | 20261202_071432_788826_MoEPermuteAlignFwdOp |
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
| MoEPermuteAlignFwdOp | 100.0% (30/30) | 4.10e+01 | 12 | lat 21.6us (0P/0F) |

> Correctness 格式为通过率 (通过用例/总用例)；Avg Max Abs Error 来自正确性测试；Acceptance 为算子类别对应的指标（计算型 MFU / 访存型 MU / 时延型 latency）与达标计数。

## Operator Details / 算子明细

### MoEPermuteAlignFwdOp

| Label | Latency (us) | T_op (us) | Acceptance | Shape / Parameters | DType | Mode | Kernel | Achieved |
|---|---:|---:|---|---|---|---|---|---:|
| kimi-k2-t1 | 4.5370 | 6.5340 | lat 6.5us | [1, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t32 | 4.7100 | 6.8970 | lat 6.9us | [32, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t512 | 4.0640 | 12.9620 | lat 13.0us | [512, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t4096 | 7.1460 | 21.5360 | lat 21.5us | [4096, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t1 | 4.2890 | 6.0850 | lat 6.1us | [1, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t32 | 4.4470 | 6.4310 | lat 6.4us | [32, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t512 | 3.8080 | 12.1700 | lat 12.2us | [512, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t4096 | 6.8030 | 21.6130 | lat 21.6us | [4096, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t1 | 3.8340 | 5.8110 | lat 5.8us | [1, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t32 | 3.9760 | 5.9080 | lat 5.9us | [32, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t512 | 3.5680 | 12.4450 | lat 12.4us | [512, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t4096 | 6.1210 | 19.7340 | lat 19.7us | [4096, 8] | int32 | msprof | N/A | N/A |
