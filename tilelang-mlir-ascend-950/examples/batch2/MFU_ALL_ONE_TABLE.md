# 950PR 全部 11 算子 · MFU/MBU 单表（64 case）

| # | 算子 | case | dtype | T_op (µs) | MFU | MBU | 适用指标 | 达标 | 备注 |
|--:|---|---|---|---:|---:|---:|---|---|---|
| 1 | MLADenseBwd | ds-v2-lite-3k | bfloat16 | 3,168.4 | 42.10% | 9.94% | MFU | — | 结构受限（AIC 地板 70 ms） |
| 2 | MLADenseBwd | ds-v3-4k | bfloat16 | 9,998.6 | 47.43% | 8.40% | MFU | — | 结构受限（AIC 地板 70 ms） |
| 3 | MLADenseBwd | ds-v3-4k | float16 | 9,998.6 | 47.43% | 8.40% | MFU | — | 结构受限（AIC 地板 70 ms） |
| 4 | MLADenseBwd | ds-v3-b2-8k | bfloat16 | 74,440.7 | 50.96% | 4.51% | MFU | — | 结构受限（AIC 地板 70 ms） |
| 5 | MLADenseBwd | kimi-k2-8k | bfloat16 | 18,214.1 | 52.07% | 4.61% | MFU | — | 结构受限（AIC 地板 70 ms） |
| 6 | MLAVarlenBwd | ds-v3-8x4k | bfloat16 | 132,052.5 | 28.73% | 5.09% | MFU | — | 结构受限（BN≤118.9 + 原子 58x） |
| 7 | MLAVarlenBwd | ds-v3-8x4k | float16 | 132,244.3 | 28.69% | 5.08% | MFU | — | 结构受限（BN≤118.9 + 原子 58x） |
| 8 | MLAVarlenBwd | ds-v3-mixed | bfloat16 | 384,707.4 | 26.29% | 1.72% | MFU | — | 结构受限（BN≤118.9 + 原子 58x） |
| 9 | MLAVarlenBwd | kimi-k2-4x8k | bfloat16 | 137,447.4 | 27.60% | 2.45% | MFU | — | 结构受限（BN≤118.9 + 原子 58x） |
| 10 | MoEPermuteAlign | ds-v3-t1 | int32 | 6.2 | — | 0.66% | T_op | — | launch/固定开销 |
| 11 | MoEPermuteAlign | ds-v3-t32 | int32 | 6.3 | — | 0.67% | T_op | — | launch/固定开销 |
| 12 | MoEPermuteAlign | ds-v3-t4096 | int32 | 18.1 | — | 1.14% | T_op | — | launch/固定开销 |
| 13 | MoEPermuteAlign | ds-v3-t512 | int32 | 12.2 | — | 0.51% | T_op | — | launch/固定开销 |
| 14 | MoEPermuteAlign | kimi-k2-t1 | int32 | 6.9 | — | 0.89% | T_op | — | launch/固定开销 |
| 15 | MoEPermuteAlign | kimi-k2-t32 | int32 | 6.6 | — | 0.95% | T_op | — | launch/固定开销 |
| 16 | MoEPermuteAlign | kimi-k2-t4096 | int32 | 18.3 | — | 1.24% | T_op | — | launch/固定开销 |
| 17 | MoEPermuteAlign | kimi-k2-t512 | int32 | 12.2 | — | 0.67% | T_op | — | launch/固定开销 |
| 18 | MoEPermuteAlign | qwen3-235b-t1 | int32 | 5.6 | — | 0.37% | T_op | — | launch/固定开销 |
| 19 | MoEPermuteAlign | qwen3-235b-t32 | int32 | 6.3 | — | 0.35% | T_op | — | launch/固定开销 |
| 20 | MoEPermuteAlign | qwen3-235b-t4096 | int32 | 17.2 | — | 1.08% | T_op | — | launch/固定开销 |
| 21 | MoEPermuteAlign | qwen3-235b-t512 | int32 | 11.8 | — | 0.35% | T_op | — | launch/固定开销 |
| 22 | SharedExpertMLP | 1x7168x18432 | bfloat16 | 530.1 | 0.40% | 93.47% | 按shape | ✅ MBU |  |
| 23 | SharedExpertMLP | 32x5120x1536 | bfloat16 | 38.3 | 10.44% | 78.14% | 按shape | — | 到实测地板（MBU 78–86%） |
| 24 | SharedExpertMLP | 32x7168x2048 | bfloat16 | 64.7 | 11.53% | 86.03% | 按shape | — | 到实测地板（MBU 78–86%） |
| 25 | SharedExpertMLP | 32x7168x2048 | float16 | 64.6 | 11.55% | 86.11% | 按shape | — | 到实测地板（MBU 78–86%） |
| 26 | SharedExpertMLP | 4096x7168x2048 | bfloat16 | 1,057.5 | 90.26% | 12.15% | 按shape | ✅ MFU |  |
| 27 | SharedExpertMLP | 512x7168x18432 | bfloat16 | 1,135.3 | 94.59% | 44.45% | 按shape | ✅ MFU |  |
| 28 | EngramConvFwd | train-s128 | bfloat16 | 5.6 | 0.36% | 3.71% | T_op | — | launch 地板 |
| 29 | EngramConvFwd | train-s32 | float16 | 9.2 | 0.05% | 0.58% | T_op | — | launch 地板 |
| 30 | EngramConvFwd | train-s64 | float16 | 6.6 | 0.61% | 6.29% | T_op | — | launch 地板 |
| 31 | EngramConvFwd | train-s96 | bfloat16 | 8.8 | 1.54% | 15.75% | T_op | — | launch 地板 |
| 32 | PagedKVWrite | gpt-oss-120b-bfloat16 | bfloat16 | 4.8 | — | 13.63% | MBU | — |  |
| 33 | PagedKVWrite | llama-8b-decode-bfloat16 | bfloat16 | 2.4 | — | 13.64% | MBU | — |  |
| 34 | PagedKVWrite | llama-8b-decode-float16 | float16 | 2.6 | — | 12.65% | MBU | — |  |
| 35 | PagedKVWrite | llama-8b-prefill-bfloat16 | bfloat16 | 43.0 | — | 97.73% | MBU | ✅ MBU |  |
| 36 | PagedKVWrite | odd-tokens-and-page-float16 | float16 | 2.2 | — | 0.21% | MBU | — |  |
| 37 | PagedKVWrite | qwen3-235b-fp8-bfloat16-float8\_e4m3fn | bfloat16 | 14.3 | 1.25% | 55.01% | MBU | — |  |
| 38 | PagedKVWrite | qwen3-235b-fp8-fp16-float16-float8\_e4m3fn | float16 | 5.4 | 0.82% | 36.27% | MBU | — |  |
| 39 | RoPE | gptj-6b-decode-b32 | float16 | 3.5 | 0.12% | 18.55% | MBU | — |  |
| 40 | RoPE | gptj-6b-prefill | float16 | 44.1 | 0.61% | 95.42% | MBU | ✅ MBU |  |
| 41 | RoPE | llama3-8b-b2-2k | float32 | 113.8 | 2.40% | 93.34% | MBU | ✅ MBU |  |
| 42 | RoPE | llama3-8b-decode-b64 | bfloat16 | 5.8 | 0.36% | 14.21% | MBU | — |  |
| 43 | RoPE | llama3-8b-prefill-4k | bfloat16 | 57.7 | 2.32% | 92.05% | MBU | ✅ MBU |  |
| 44 | RoPE | llama3-8b-prefill-4k | float16 | 58.5 | 2.29% | 90.82% | MBU | ✅ MBU |  |
| 45 | RoPE | phi-2-query-only | bfloat16 | 7.3 | 0.90% | 88.69% | MBU | — |  |
| 46 | EngramDecode | decode-partial-cache | float16 | 8.9 | 0.25% | 3.86% | T_op | — | launch 地板 |
| 47 | EngramDecode | decode-s1 | float16 | 6.1 | 0.09% | 2.83% | T_op | — | launch 地板 |
| 48 | EngramDecode | serving-b1 | float16 | 5.7 | 0.20% | 5.90% | T_op | — | launch 地板 |
| 49 | EngramDecode | serving-b4 | float16 | 8.2 | 2.20% | 17.48% | T_op | — | launch 地板 |
| 50 | EngramDecode | serving-b8 | bfloat16 | 6.1 | 1.48% | 7.09% | T_op | — | launch 地板 |
| 51 | EngramConvBwd | train-s128 | bfloat16 | 7.1 | 0.67% | 4.69% | T_op | — | 双 launch 地板 |
| 52 | EngramConvBwd | train-s32 | float16 | 7.2 | 0.16% | 1.22% | T_op | — | 双 launch 地板 |
| 53 | EngramConvBwd | train-s64 | float16 | 8.8 | 1.08% | 7.58% | T_op | — | 双 launch 地板 |
| 54 | EngramConvBwd | train-s96 | bfloat16 | 12.4 | 2.61% | 18.01% | T_op | — | 双 launch 地板 |
| 55 | SSDChunkCoupling | mamba2-2p7b | bfloat16 | 9.4 | 7.57% | 55.86% | MBU | — | 到装箱下确界（8.8 µs 邻近） |
| 56 | SSDChunkCoupling | mamba2-780m | float16 | 6.1 | 5.83% | 43.04% | MBU | — | 到装箱下确界（8.8 µs 邻近） |
| 57 | SSDChunkCoupling | mamba2-grouped-prefill | float16 | 41.2 | 15.51% | 114.50% | MBU | ✅ MBU | 超名义 HBM（实测 ~1.75 TB/s） |
| 58 | ChainSpecSampling | ds-v3-mtp-n1-float32 | float32 | 141.2 | 0.76% | 14.65% | T_op | — | 串行 locate 前缀 46.6 µs |
| 59 | ChainSpecSampling | ds-v3-mtp-n3-float32 | float32 | 149.5 | 0.72% | 13.84% | T_op | — | 串行 locate 前缀 46.6 µs |
| 60 | ChainSpecSampling | llama-8b-b16-n4-float32 | float32 | 88.1 | 0.30% | 5.82% | T_op | — | 串行 locate 前缀 46.6 µs |
| 61 | ChainSpecSampling | llama-8b-b17-n8-float32 | float32 | 83.9 | 0.34% | 6.50% | T_op | — | 串行 locate 前缀 46.6 µs |
| 62 | ChainSpecSampling | llama-8b-b64-n4-float32 | float32 | 170.4 | 0.63% | 12.05% | T_op | — | 串行 locate 前缀 46.6 µs |
| 63 | ChainSpecSampling | llama2-7b-b256-n1-float32 | float32 | 208.4 | 0.51% | 9.83% | T_op | — | 串行 locate 前缀 46.6 µs |
| 64 | ChainSpecSampling | qwen3-235b-eagle-n5-float32 | float32 | 116.9 | 0.54% | 10.40% | T_op | — | 串行 locate 前缀 46.6 µs |
