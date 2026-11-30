# TileOPs Evaluation Report: ChainSpeculativeSamplingFwdOp

## Experiment Setup / 评测配置

### Metadata / 元信息

| Item | Value |
|---|---|
| framework | TileOPs Reporting 0.0.0 |
| date | 2026-11-26T10:49:01.575753+00:00 |
| evaluation_scope | ChainSpeculativeSamplingFwdOp |
| benchmark | TileOPs pytest operator suite |
| profiler | msprof |
| run_id | 20261126_104637_151538_ChainSpeculativeSamplingFwdOp |
| git_commit | 04c4357401ab4f212d43a7075dc26e6b1d5c63a7 |
| correctness_target | tests/ops/test_sampling.py |
| benchmark_target | benchmarks/ops/bench_chain_speculative_sampling.py |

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
| 100.0% | 1 | 9 | 0 |

## Operator Analysis / 算子分析

| Operator | Correctness | Avg Max Abs Error | Performance Shapes | Acceptance |
|---|---:|---:|---:|---:|
| ChainSpeculativeSamplingFwdOp | 100.0% (9/9) | 0.00e+00 | 7 | MFU 0.343% (0P/7F) |

> Correctness 格式为通过率 (通过用例/总用例)；Avg Max Abs Error 来自正确性测试；Acceptance 为算子类别对应的指标（计算型 MFU / 访存型 MU / 时延型 latency）与达标计数。

## Operator Details / 算子明细

### ChainSpeculativeSamplingFwdOp

| Label | Latency (us) | T_op (us) | Acceptance | Shape / Parameters | DType | Mode | Kernel | Achieved |
|---|---:|---:|---|---|---|---|---|---:|
| llama-8b-b16-n4-float32 | 44.5900 | 132.6850 | MFU 0.202% (vector, 带宽上限 5.22%) FAIL | {"batch": 16, "num_draft": 4, "vocab": 128256} | N/A | msprof | main | 0.062 TB/s |
| llama-8b-b64-n4-float32 | 83.8780 | 394.5420 | MFU 0.271% (vector, 带宽上限 5.22%) FAIL | {"batch": 64, "num_draft": 4, "vocab": 128256} | N/A | msprof | main | 0.083 TB/s |
| ds-v3-mtp-n1-float32 | 84.8040 | 314.8380 | MFU 0.343% (vector, 带宽上限 5.22%) FAIL | {"batch": 64, "num_draft": 1, "vocab": 129280} | N/A | msprof | main | 0.105 TB/s |
| ds-v3-mtp-n3-float32 | 85.7760 | 345.3570 | MFU 0.312% (vector, 带宽上限 5.22%) FAIL | {"batch": 64, "num_draft": 3, "vocab": 129280} | N/A | msprof | main | 0.096 TB/s |
| qwen3-235b-eagle-n5-float32 | 47.1330 | 355.7840 | MFU 0.178% (vector, 带宽上限 5.22%) FAIL | {"batch": 32, "num_draft": 5, "vocab": 151936} | N/A | msprof | main | 0.055 TB/s |
| llama-8b-b17-n8-float32 | 44.5860 | 139.1970 | MFU 0.204% (vector, 带宽上限 5.22%) FAIL | {"batch": 17, "num_draft": 8, "vocab": 128256} | N/A | msprof | main | 0.063 TB/s |
| llama2-7b-b256-n1-float32 | 191.5080 | 401.4740 | MFU 0.266% (vector, 带宽上限 5.22%) FAIL | {"batch": 256, "num_draft": 1, "vocab": 32000} | N/A | msprof | main | 0.082 TB/s |
