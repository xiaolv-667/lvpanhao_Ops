# TileOPs Evaluation Report: MoEPermuteAlignFwdOp

## Experiment Setup / 评测配置

### Metadata / 元信息

| Item | Value |
|---|---|
| framework | TileOPs Reporting 0.0.0 |
| date | 2026-12-02T02:41:22.890158+00:00 |
| evaluation_scope | MoEPermuteAlignFwdOp |
| benchmark | TileOPs pytest operator suite |
| profiler | msprof |
| run_id | 20261202_023447_269291_MoEPermuteAlignFwdOp |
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
| MoEPermuteAlignFwdOp | 100.0% (30/30) | 4.45e+01 | 12 | lat 26.5us (0P/0F) |

> Correctness 格式为通过率 (通过用例/总用例)；Avg Max Abs Error 来自正确性测试；Acceptance 为算子类别对应的指标（计算型 MFU / 访存型 MU / 时延型 latency）与达标计数。

## Operator Details / 算子明细

### MoEPermuteAlignFwdOp

| Label | Latency (us) | T_op (us) | Acceptance | Shape / Parameters | DType | Mode | Kernel | Achieved |
|---|---:|---:|---|---|---|---|---|---:|
| kimi-k2-t1 | 6.6070 | 10.7790 | lat 10.8us | [1, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t32 | 6.3290 | 11.2170 | lat 11.2us | [32, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t512 | 5.0900 | 17.4400 | lat 17.4us | [512, 8] | int32 | msprof | N/A | N/A |
| kimi-k2-t4096 | 8.8000 | 26.3170 | lat 26.3us | [4096, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t1 | 6.6040 | 10.6460 | lat 10.6us | [1, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t32 | 6.7100 | 11.2150 | lat 11.2us | [32, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t512 | 5.2500 | 17.3820 | lat 17.4us | [512, 8] | int32 | msprof | N/A | N/A |
| ds-v3-t4096 | 9.3220 | 26.4950 | lat 26.5us | [4096, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t1 | 6.7690 | 10.5200 | lat 10.5us | [1, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t32 | 6.7260 | 10.7130 | lat 10.7us | [32, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t512 | 6.2600 | 17.8390 | lat 17.8us | [512, 8] | int32 | msprof | N/A | N/A |
| qwen3-235b-t4096 | 9.0030 | 24.8770 | lat 24.9us | [4096, 8] | int32 | msprof | N/A | N/A |
