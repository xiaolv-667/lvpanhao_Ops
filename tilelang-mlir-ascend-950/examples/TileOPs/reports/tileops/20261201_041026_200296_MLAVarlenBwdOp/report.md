# TileOPs Evaluation Report: MLAVarlenBwdOp

## Experiment Setup / 评测配置

### Metadata / 元信息

| Item | Value |
|---|---|
| framework | TileOPs Reporting 0.0.0 |
| date | 2026-12-01T04:25:58.206385+00:00 |
| evaluation_scope | MLAVarlenBwdOp |
| benchmark | TileOPs pytest operator suite |
| profiler | msprof |
| run_id | 20261201_041026_200296_MLAVarlenBwdOp |
| git_commit | eb7542de05450abe2790a0e5bc47f6b609161b4a |
| correctness_target | tests/ops/test_mla_varlen_bwd.py |
| benchmark_target | benchmarks/ops/bench_mla_varlen_bwd.py |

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
| 100.0% | 1 | 12 | 0 |

## Operator Analysis / 算子分析

| Operator | Correctness | Avg Max Abs Error | Performance Shapes | Acceptance |
|---|---:|---:|---:|---:|
| MLAVarlenBwdOp | 100.0% (12/12) | 1.77e-02 | 3 | MFU 28.7% (0P/3F) |

> Correctness 格式为通过率 (通过用例/总用例)；Avg Max Abs Error 来自正确性测试；Acceptance 为算子类别对应的指标（计算型 MFU / 访存型 MU / 时延型 latency）与达标计数。

## Operator Details / 算子明细

### MLAVarlenBwdOp

| Label | Latency (us) | T_op (us) | Acceptance | Shape / Parameters | DType | Mode | Kernel | Achieved |
|---|---:|---:|---|---|---|---|---|---:|
| ds-v3-8x4k | 31403.0469 | 132296.1350 | MFU 28.7% (cube, 实测 29.3%) FAIL | {"dim_qk": 192, "dim_v": 128, "heads": 128, "is_causal": true, "kv_lens": [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096], "q_lens": [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096], "sm_scale": null} | bfloat16 | msprof | N/A | 108.4 TFLOP/s |
| ds-v3-8x4k | 31307.8477 | 132046.0197 | MFU 28.7% (cube, 实测 29.3%) FAIL | {"dim_qk": 192, "dim_v": 128, "heads": 128, "is_causal": true, "kv_lens": [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096], "q_lens": [4096, 4096, 4096, 4096, 4096, 4096, 4096, 4096], "sm_scale": null} | float16 | msprof | N/A | 108.6 TFLOP/s |
| kimi-k2-4x8k | 140876.7227 | 140876.7227 | MFU 26.9% (cube, 实测 27.5%) FAIL | {"dim_qk": 192, "dim_v": 128, "heads": 64, "is_causal": true, "kv_lens": [8192, 8192, 8192, 8192], "q_lens": [8192, 8192, 8192, 8192], "sm_scale": null} | bfloat16 | events | N/A | 101.8 TFLOP/s |

## Warnings

- MLAVarlenBwdOp/MLAVarlenBwdOp-40ce6d108415: requested msprof but recorded events
- correctness passed, but the benchmark stage did not produce valid records
- benchmark pytest reported 1 failed/error cases

## Failed Cases / 失败用例

| Stage | Test | Outcome | Message |
|---|---|---|---|
| Benchmark | benchmarks.ops.bench_mla_varlen_bwd::test_mla_varlen_bwd_bench[ds-v3-mixed-bfloat16] | failed | subprocess.TimeoutExpired: Command '['/usr/local/Ascend/cann-9.2.1/bin/msopprof', '--output=/workspace/tileops_msprof_m5tsg1xe/msprof_output', '--launch-count=10', '--warm-up=5', '--aic-metrics=Roofline', '/workspace/venv-ascend950/bin/python', '/workspace/tileops_msprof_m5tsg1xe/prof_script.py']' timed out after 600 seconds |
