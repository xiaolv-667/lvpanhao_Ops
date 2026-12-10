# 11 算子交付材料

[交付总报告](../DELIVERY_11OPS_20261209.md) · [文件与证据索引](evidence-index.json)

历史回归与 A/B 来自原任务记录。两类证据和待确认的项目验收项见总报告。归档的源码和测试入口需要原框架依赖，放在本目录供复核。

| 算子 | 源码文件数 | 测试或 benchmark 入口 | 性能记录与专项说明 |
|---|---:|---|---|
| GQADenseFwdOp | 11 | [bench_gqa_dense.py](source/benchmarks/ops/bench_gqa_dense.py), [test_gqa_dense.py](source/tests/ops/test_gqa_dense.py) | [perf_records_gqa_opt_r5.jsonl](evidence/perf_records_gqa_opt_r5.jsonl) |
| IndexedExpertMLPFwdOp | 12 | 见总报告 | [perf_records_iem_opt_r2.jsonl](evidence/perf_records_iem_opt_r2.jsonl) |
| MLAVarlenFwdOp | 8 | [test_mla_varlen.py](source/tests/ops/test_mla_varlen.py) | [perf_records_mla_varlen_opt_r12.jsonl](evidence/perf_records_mla_varlen_opt_r12.jsonl), [perf_records_mla_varlen_opt_r15.jsonl](evidence/perf_records_mla_varlen_opt_r15.jsonl) |
| FusedMoESharedExpertFwdOp | 13 | [bench_fused_moe_shared_expert.py](source/benchmarks/ops/bench_fused_moe_shared_expert.py), [bench_moe_grouped_gemm.py](source/benchmarks/ops/bench_moe_grouped_gemm.py), [bench_shared_expert_mlp.py](source/benchmarks/ops/bench_shared_expert_mlp.py), [test_moe_grouped_gemm.py](source/tests/ops/test_moe_grouped_gemm.py), [test_shared_expert_mlp.py](source/tests/ops/test_shared_expert_mlp.py) | [perf_records_fused_moe_opt_r2.jsonl](evidence/perf_records_fused_moe_opt_r2.jsonl) |
| MoEPostPermuteFwdOp | 7 | [bench_moe_post_permute.py](source/benchmarks/ops/bench_moe_post_permute.py), [test_moe_post_permute.py](source/tests/ops/test_moe_post_permute.py) | [perf_records_moe_post_permute_opt_r5.jsonl](evidence/perf_records_moe_post_permute_opt_r5.jsonl) |
| FP8QuantPerTokenGroupFwdOp | 7 | [bench_fp8_quant.py](source/benchmarks/ops/bench_fp8_quant.py), [test_fp8_quant.py](source/tests/ops/test_fp8_quant.py) | [fp8_r2_contract_review.md](evidence/fp8_r2_contract_review.md), [perf_records_fp8_opt_r2.jsonl](evidence/perf_records_fp8_opt_r2.jsonl) |
| DeltaNetFwdOp | 28 | [bench_deltanet_fwd.py](source/benchmarks/ops/bench_deltanet_fwd.py), [test_deltanet_fwd.py](source/tests/ops/test_deltanet_fwd.py) | [perf_records_deltanet_fwd_opt_r8.jsonl](evidence/perf_records_deltanet_fwd_opt_r8.jsonl) |
| TopKMaskFwdOp | 8 | [bench_top_k_mask.py](source/benchmarks/ops/bench_top_k_mask.py), [test_top_k_mask.py](source/tests/ops/test_top_k_mask.py) | [top_k_mask_r6_closing.md](evidence/top_k_mask_r6_closing.md), [top_k_mask_r6_ns2.json](evidence/top_k_mask_r6_ns2.json), [perf_records_top_k_mask_opt_r5.jsonl](evidence/perf_records_top_k_mask_opt_r5.jsonl), [perf_records_top_k_mask_opt_r6.jsonl](evidence/perf_records_top_k_mask_opt_r6.jsonl) |
| GLAFwdOp | 10 | [bench_gla.py](source/benchmarks/ops/bench_gla.py), [test_gla.py](source/tests/ops/test_gla.py) | [gla_r6_personal_integration.md](evidence/gla_r6_personal_integration.md), [gla_r6_personal_ab.json](evidence/gla_r6_personal_ab.json), [perf_records_gla_fwd_opt_r6.jsonl](evidence/perf_records_gla_fwd_opt_r6.jsonl) |
| SSDRecurrentFwdOp | 9 | [bench_ssd_recurrent.py](source/benchmarks/ops/bench_ssd_recurrent.py), [test_ssd_recurrent.py](source/tests/ops/test_ssd_recurrent.py) | [perf_records_ssd_recurrent_opt_r2.jsonl](evidence/perf_records_ssd_recurrent_opt_r2.jsonl) |
| TopKTopPMaskFwdOp | 8 | [bench_top_k_top_p_mask.py](source/benchmarks/ops/bench_top_k_top_p_mask.py), [test_top_k_top_p_mask.py](source/tests/ops/test_top_k_top_p_mask.py) | [top_k_top_p_r3_closing.md](evidence/top_k_top_p_r3_closing.md), [top_k_top_p_r3_op_review.json](evidence/top_k_top_p_r3_op_review.json), [top_k_top_p_r3_w3.json](evidence/top_k_top_p_r3_w3.json), [perf_records_top_k_top_p_mask_opt_r3.jsonl](evidence/perf_records_top_k_top_p_mask_opt_r3.jsonl) |

A/B 摘要和性能记录保留原有 workload、测量口径及指标值。容器绝对路径已在交付文档、数据与源码的注释、文档字符串或诊断文本中替换。索引同时记录原文件和交付文件的 SHA-256。
