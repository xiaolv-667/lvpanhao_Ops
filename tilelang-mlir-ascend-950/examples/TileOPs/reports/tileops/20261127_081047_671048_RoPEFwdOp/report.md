# TileOPs Evaluation Report: RoPEFwdOp

## Experiment Setup / 评测配置

### Metadata / 元信息

| Item | Value |
|---|---|
| framework | TileOPs Reporting 0.0.0 |
| date | 2026-11-27T08:11:08.384439+00:00 |
| evaluation_scope | RoPEFwdOp |
| benchmark | TileOPs pytest operator suite |
| profiler | msprof |
| run_id | 20261127_081047_671048_RoPEFwdOp |
| git_commit | a5733722e6abc94c854b614b8463a720988ab14a |
| correctness_target | tests/ops/test_rope.py |
| benchmark_target | benchmarks/ops/bench_rope.py |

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
| 100.0% | 1 | 34 | 0 |

## Operator Analysis / 算子分析

| Operator | Correctness | Avg Max Abs Error | Performance Shapes | Acceptance |
|---|---:|---:|---:|---:|
| RoPEFwdOp | 100.0% (34/34) | 5.02e-08 | 0 | - |

> Correctness 格式为通过率 (通过用例/总用例)；Avg Max Abs Error 来自正确性测试；Acceptance 为算子类别对应的指标（计算型 MFU / 访存型 MU / 时延型 latency）与达标计数。

## Operator Details / 算子明细

### RoPEFwdOp

| Label | Latency (us) | T_op (us) | Acceptance | Shape / Parameters | DType | Mode | Kernel | Achieved |
|---|---:|---:|---|---|---|---|---|---:|
| - | No performance records | - | - | - | - | - | - | - |

## Warnings

- correctness passed, but the benchmark stage did not produce valid records
- benchmark pytest reported 7 failed/error cases

## Failed Cases / 失败用例

| Stage | Test | Outcome | Message |
|---|---|---|---|
| Benchmark | benchmarks.ops.bench_rope::test_rope_fwd_bench[llama3-8b-decode-b64-bfloat16] | failed | platform_context.PlatformError: no task state found at /workspace/examples/rope |
| Benchmark | benchmarks.ops.bench_rope::test_rope_fwd_bench[llama3-8b-prefill-4k-bfloat16] | failed | platform_context.PlatformError: no task state found at /workspace/examples/rope |
| Benchmark | benchmarks.ops.bench_rope::test_rope_fwd_bench[llama3-8b-prefill-4k-float16] | failed | platform_context.PlatformError: no task state found at /workspace/examples/rope |
| Benchmark | benchmarks.ops.bench_rope::test_rope_fwd_bench[llama3-8b-b2-2k-float32] | failed | platform_context.PlatformError: no task state found at /workspace/examples/rope |
| Benchmark | benchmarks.ops.bench_rope::test_rope_fwd_bench[gptj-6b-prefill-float16] | failed | platform_context.PlatformError: no task state found at /workspace/examples/rope |
| Benchmark | benchmarks.ops.bench_rope::test_rope_fwd_bench[gptj-6b-decode-b32-float16] | failed | platform_context.PlatformError: no task state found at /workspace/examples/rope |
| Benchmark | benchmarks.ops.bench_rope::test_rope_fwd_bench[phi-2-query-only-bfloat16] | failed | platform_context.PlatformError: no task state found at /workspace/examples/rope |
