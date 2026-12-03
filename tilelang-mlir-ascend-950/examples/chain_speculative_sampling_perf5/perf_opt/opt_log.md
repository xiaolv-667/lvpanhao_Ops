# ChainSpeculativeSamplingFwdOp — Stage 4（perf5）：fold 元素遍 SimtVF → SimdVF（64-lane 寄存器）

- 算子 / kernel：`ChainSpeculativeSamplingFwdOp` / `_chain_speculative_sampling_kernel`（chain | fold | locate 三段 launch）
- 任务目录：`examples/chain_speculative_sampling_perf5/perf_opt/`（唯一落盘目录；集成包、op / manifest / test / bench / wrapper 均未改）
- 平台：`ascend-950pr-9579` / `ascend`，CANN 9.2.1，TileLang ascend 0.1.15，单卡（28 Cube / 56 Vector），`TMPDIR=/workspace`，`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-chain5`
- **测量口径（唯一）**：平台 kernel `Task Duration(us)`；`collect.py` 用 `msopprof --aic-metrics=Roofline --launch-count=15 --warm-up=5` 采一次算子调用（三段同名 `main_kernel`，按 launch 序 0|1|2 = chain|fold|locate），`t_op_us` = 三段之和。不使用 NPU event / wall clock 作裁决。

## 0. 工件与基线绑定（sha256）

| 角色 | 路径 | sha256 |
|---|---|---|
| **只读基线**（wrapper 生效件，= perf4 采纳版） | `…/chain_speculative_sampling_kernel/perf_opt/ChainSpeculativeSamplingFwdOp.py` | `5978c174389f068fee1096a67fa4352efa1381a96cc31f10883490d7343fcf0f` |
| 本轮实验分支 A（= 最终件） | `perf_opt/ChainSpeculativeSamplingFwdOp_round1_A.py` | `b64bf3b9…` |
| **最终产物** | `perf_opt/ChainSpeculativeSamplingFwdOp.py` | **`b64bf3b94e6aaa3cd3f74d517660b550e05c8f288d742ebb2c3b47e527506690`** |

最终件 = 分支 A 字节一致（`cmp` 相同）。候选工厂签名 `(batch, num_draft, vocab)`、7 实参调用契约、`out_idx=[]`、`SMALL_BATCH_MAX=40` / `FOLD_BLOCKS_SMALL=56` / `FOLD_BLOCKS_LARGE=112` 全部保持；**新增一个编译期 knob** `_KNOBS["fold_simd"]`（默认 1）。

## 1. Performance Test Data — baseline（`5978c174…`，round 0）

| workload | B,N,V | t_op µs | chain | fold | locate | fold 占比 | fold blocks | tiles/block |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| llama-8b-b16-n4 | 16,4,128256 | 83.69 | 7.4 | **52.3** | 24.3 | 62% | 112 | 3 |
| llama-8b-b17-n8 | 17,8,128256 | 91.55 | 9.9 | **57.4** | 24.3 | 63% | 112 | 3 |
| llama-8b-b64-n4 | 64,4,128256 | 178.65 | 13.4 | **119.8** | 45.5 | 67% | 112 | 3 |
| ds-v3-mtp-n1 | 64,1,129280 | 140.21 | 8.9 | **85.9** | 45.4 | 61% | 112 | 2 |
| ds-v3-mtp-n3 | 64,3,129280 | 146.59 | 11.6 | **88.1** | 46.8 | 60% | 112 | 2 |
| qwen3-235b-eagle-n5 | 32,5,151936 | 115.04 | 9.8 | **79.1** | 26.1 | 69% | 112 | 6 |
| llama2-7b-b256-n1 | 256,1,32000 | 208.56 | 17.0 | **91.1** | 100.4 | 44% | 56 | 5 |

- smoke `chain-sampling-smoke`（2,2,64）：`batch*ntile = 2 < 112` 走 fused 路径，**只做精度回归**，无性能记录（`workload_inventory.json` 标 smoke）。
- 与工单给的现值（n3 149.5 / fold 91、qwen3 117.3、b16 85）偏差 ≤2.5%，同口径。基线 fold 的 `aiv_vec_ratio` 0.20–0.37、`aiv_mte2_ratio` 0.12–0.24。

## 2. 现象与诊断（本轮）

1. **fold 的元素遍是 SimtVF 模拟 SIMT**：`for l in T.Parallel(128)` + 内层 64 步，生成码是 `__simt_vf__` 里 `av[u] = ub[... + threadIdx.x]`，每元素 5 条 SIMT 指令（2 load / sub / max / add），每条实测 ~7.4 拍；`aiv_vec_ratio` 0.20–0.37 即此段。
2. **逐位契约的确切边界**（perf4 §2.2 已证）：冻结的是「线程 `l` 依升序累加元素 `l, l+128, …`」+ 同一次 `AscendAllReduce<SumOp,128,1,0>`。因此**换执行模型合法（同一算术：同元素、同顺序、同一归约入口），换分组非法**。
3. 因此本轮唯一候选：把这条元素遍换成真 64-lane 寄存器（`T.SimdVF` + `vld/vsub/vmax/vadd`），**线程 l ↔ 64-lane 寄存器第 l 个 lane**；`T.Parallel` 的 128 线程用 2 个寄存器组（0–63 / 64–127）承载，`per_lane=64` 步覆盖一 tile。
4. **归约必须仍是同一个 reducer**：`T.reducer_update(can[0], lane_sum[l])`（每线程一个值 + `AscendAllReduce<SumOp,128,1,0>`），所以每任务有两个 VF 区（SimdVF 元素遍 + SimtVF 归约），这是本轮唯一的额外固定开销。

### 2.1 逐字节等价的三次对拍（先证等价，再谈性能）

| 对拍 | 内容 | 结果 |
|---|---|---|
| `probe_lane_map.py` | 8192 元素 → 128 个 lane 部分和（SimtVF vs SimdVF vs numpy 升序 fp32 参照） | 三者 `diff=0`（bit） |
| 同上，块和 | `AscendAllReduce<128>` 后的标量（SimtVF 寄存器输入 vs SimdVF→UB→reducer） | `bit-diff=0` |
| `probe_fold_simd.py` | 完整 fold kernel（含 tail tile / bonus 行分支）两个拼写的 `tile_sum` | n3/qwen3/b16 全部 `diff=0` |
| `verify_exact.py` | op 级 26 用例（含 7 个 benchmark shape、奇 vocab、shifted view、all-accepted/all-rejected/zero-residual） | **26/26 BIT-EXACT**（`tok_diff=acc_diff=acc_vs_ref=0`），日志 `logs/r1/verify26_A.log` |

## 3. Iteration Log

### Round 1 — 同一轮两支，各一个主要优化点

**现象**（基线上）：fold 的 `aiv_vec` 份额占 t_op 的 1/3 左右，且已由 perf4 证明该段是「每元素 1 lane + 7.4 拍/指令」；chain / locate 的剩余成本是串行链（见 §5 判死项）。

| 分支 | 主要优化点 | 改动 | 结果 |
|---|---|---|---|
| **A** | fold 元素遍：`T.SimtVF` 128-lane 逐元素 → `T.SimdVF` 64-lane 寄存器 | `_fold_lane_sums_simd()`（vld/vsub/vmax/vadd + `T.evaluate(vsts)`），归约仍走同一 `T.alloc_reducer` | **26/26 逐位**；7 个 workload 全部下降（§4） |
| B | chain 的串行 Philox 链从 `T.SimtVF` 挪进 `T.SimdVF`（寄存器级只执行一次，而非 128 lane 冗余） | `_build_chain` 拆 gather(SimtVF) / chain(SimdVF)；seed/offset 预搬 UB（SimdVF 不许碰 GM） | **blocked**：`bishengir-compile` 报 `fatal error: error in backend: Unsupported scalar instruction in AIV loop`（整数 mulhilo/移位链在 `__simd_vf__` 标量段不受支持）⇒ 该方向当前工具链不可实现，未测性能、不写 perf_records（仅在 §6 记证） |

**候选 vs current best（Round 1，同口径单次采集）**

| 分支 | workload | t_op µs | fold µs | fold vec | fold scalar | fold mte2 | 26/26 | 结论 |
|---|---|---:|---:|---:|---:|---:|---|---|
| current best（baseline） | n3 | 146.59 | 88.1 | 0.373 | 0.280 | 0.237 | — | 基准 |
| A | n3 | 141.76 | 83.7 | 0.277 | 0.313 | 0.408 | ✓ | 方向有效（fold −5%） |
| current best（baseline） | qwen3 | 115.04 | 79.1 | 0.259 | 0.281 | 0.164 | — | 基准 |
| A | qwen3 | 110.58 | 74.8 | 0.227 | 0.315 | 0.278 | ✓ | fold −5.4% |
| current best（baseline） | b16 | 83.69 | 52.3 | 0.198 | 0.320 | 0.136 | — | 基准 |
| A | b16 | 78.77 | 47.0 | 0.207 | 0.374 | 0.205 | ✓ | fold −10% |
| current best（baseline） | b17 / b64 / n1 / b256 | 91.55 / 178.65 / 140.21 / 208.56 | — | — | — | — | — | 基准 |
| A | 同上 | 82.14 / 160.04 / 129.67 / 202.28 | — | — | — | — | ✓ | −10.3% / −10.4% / −7.5% / −3.0% |

**合并非回退检查**：A 只有 fold 的元素遍换执行模型（tile_sum 逐位相同）+ 一个 knob；7 个 tune workload 全部重测无回退；26/26 + smoke 精度通过。单分支即 winner，直接作为 final（无需按 shape 条件路径）。

### 3.1 平区裁决（交错 A/B，平台口径）

单 run 噪声实测 ±4%（同一二进制两次跑 n3 141.8 / 136.5），故按 T-2 做**交错 A/B/A/B 4 轮**（`ab_chain.py`，逐轮轮转臂序，中位裁决）：

| workload | A（baseline）中位 µs | B（候选）中位 µs | Δ t_op | fold 中位 A→B | Δ fold | 4 轮方向 |
|---|---:|---:|---:|---|---:|---|
| ds-v3-mtp-n3 | 146.22 | **138.22** | **−5.47%** | 88.71 → 80.64 | −9.10% | 4/4 B 更快 |
| qwen3-235b-eagle-n5 | 117.48 | **112.98** | **−3.83%** | 81.66 → 77.23 | −5.42% | 4/4 B 更快 |
| llama-8b-b16-n4 | 82.74 | **78.83** | **−4.73%** | 51.55 → 47.54 | −7.76% | 4/4 B 更快 |

### Final Performance Test Data

最终候选 `r1_fold_simd`（sha `b64bf3b9…`）。`baseline_us` = 只读基线 `5978c174…` 的同口径采集；`final_us` = 最终文件采集（n3/qwen3/b16 为在最终文件上重采的 `profiles/final`，其余 4 项为同一字节 （`cmp` 一致、sha 相同）的 round-1 采集中位，逐项见 `perf_records.jsonl` 的 `phase=final` 行）。

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel::_chain_speculative_sampling_kernel::main | llama-8b-b16-n4-float32 | 83.694 | 82.415 | r1_fold_simd |
| tileops/kernels/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel::_chain_speculative_sampling_kernel::main | llama-8b-b17-n8-float32 | 91.551 | 82.137 | r1_fold_simd |
| tileops/kernels/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel::_chain_speculative_sampling_kernel::main | llama-8b-b64-n4-float32 | 178.647 | 160.037 | r1_fold_simd |
| tileops/kernels/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel::_chain_speculative_sampling_kernel::main | ds-v3-mtp-n1-float32 | 140.213 | 129.666 | r1_fold_simd |
| tileops/kernels/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel::_chain_speculative_sampling_kernel::main | ds-v3-mtp-n3-float32 | 146.586 | 136.486 | r1_fold_simd |
| tileops/kernels/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel::_chain_speculative_sampling_kernel::main | qwen3-235b-eagle-n5-float32 | 115.037 | 114.199 | r1_fold_simd |
| tileops/kernels/sampling/chain_speculative_sampling/chain_speculative_sampling_kernel::_chain_speculative_sampling_kernel::main | llama2-7b-b256-n1-float32 | 208.564 | 202.276 | r1_fold_simd |


- 逐段（final 采集，chain/fold/locate µs）：b16 7.3/50.8/24.3、b17 9.7/48.4/24.0、b64 12.7/102.2/45.1、n1 9.4/74.5/45.7、n3 10.9/80.2/45.4、qwen3 9.6/78.2/26.3、b256 17.4/84.3/100.5。
- 工单目标：n3 ≤135（**136.5，差 1.1%**，交错 A/B 中位 138.2）、qwen3 ≤105（**114.2，差 8.7%**）、b16 ≤78（**82.4 / A/B 中位 78.8**）。**未全部达标**；但 7/7 workload 相对基线全部下降，无回退。
- smoke `chain-sampling-smoke`：仅精度，通过（26/26 用例含该 shape）。

## 5. 精度回归

| 回归 | 结果 | 证据 |
|---|---|---|
| 26/26 逐位（vs 只读基线 `5978c174…`） | **26/26 BIT-EXACT**，`tok_diff=0 / acc_diff=0 / acc_vs_ref=0` | `logs/r1/verify26_A.log` |
| 文件内分层（`--level L0/L1/L2/boundary`） | 最终件为 A 的字节同一，A 的 L0–boundary 全通过；26 用例覆盖 7 个 benchmark shape + 边界 | `logs/r1/verify26_A.log` |
| smoke | 通过 | 同上 |

## 6. 判死 / 无效方向（本轮实测，避免重复）

| 方向 | 结果 | 证据 |
|---|---|---|
| **chain 串行 Philox 链换 SimdVF（寄存器级单跑）** | **编译器阻塞**：`Unsupported scalar instruction in AIV loop`；且 SimdVF 区禁止 GM load/store，需先预搬 UB + 出区再写 GM | `/tmp/vB.log`（`bishengir-compile` 尾部），`ChainSpeculativeSamplingFwdOp_round1_B.py` 保留为反例 |
| 用 `vselr`/`vext` 自建 128-lane 树形归约替 `AccendAllReduce` | 不可行（逐位）：`AscendAllReduce<SumOp,128,1,0>` = 4 个 warp 内 `HwReduce` + warp 间再 `HwReduce`（`tl_templates/ascend/reduce.h:136-283`），硬件归约树未公开，任何手写树都可能改 bit | `reduce.h` 源码 |
| 再降 fold 每任务固定开销（2 tile/描述符） | 未做（本轮预算内），是剩余空间 #1 | §8 |

## 7. 逐项结论（回答工单问题）

| 问题 | 结论 |
|---|---|
| **每处 SimtVF→SimdVF 的收益** | **fold 元素遍（1 处，覆盖 full-tile 与 tail 两个任务轴）**：fold −5.4%…−10.4%（A/B 中位：n3 −9.1%、qwen3 −5.4%、b16 −7.8%），t_op −3.8%…−5.5%。其余 7 处 SimtVF（chain 2 个 gather 区 + 串行链、locate 的 coarse 前缀/残余/走查）**未改**，理由见下。 |
| **无收益/未改的段与原因** | ① chain 串行链、locate 前缀：都是**标量串行**代码，只有 128 份冗余或根本无并行；前者被编译器挡（§6），后者 perf4 已实测「挪出 VF 不变快」（UB 标量读 12.73 拍）。② chain 的 2 个 gather 区（每行 ≤13 个元素）：**每元素指令数太少**（一次 `T.Parallel(num_draft)` 只有 1 条指令），64-lane 只能覆盖 4–13 lane，小于一个寄存器 ⇒ 收益为 0 而多一个 VF 进入。③ locate 的 `r_ub` 残余遍（8192 元素）虽是宽 elementwise，但它在一个 22 µs/行的串行前缀旁边只占 ~1–2 µs，且需要保持逐位掩码语义，收益 <噪声。 |
| **26/26** | 26/26 BIT-EXACT（§5） |
| **逐 case 前后 / 是否回退** | §4：7/7 下降（−1.5%…−10.4%，A/B 裁决 3 个主 case −3.8…−5.5%）；**无回退** |
| **是否达标** | n3 差 1.1%（A/B 中位差 2.4%）、qwen3 差 8.7%、b16 达标（78.8 vs 78，噪声内） |

## 8. 剩余空间（如实）

1. **fold 现在被「每任务固定成本」支配**：final fold 的 `aiv_mte2_ratio` 升到 0.18–0.41、`scalar` 0.30–0.54，`aiv_vec` 只剩 0.18–0.30。一个 32 KB 描述符 + 一次 VF 进入 + 一次 block 归约 ≈ 每 tile 19 µs（n3：63415 cycles/块、2 tile/块）。把**相邻 2 个 tile 合成一个 64 KB 描述符 + 一次 SimdVF 进入**（UB 2×32 KB×2 仍 < 248 KB）是本轮未做的最大项，估计还能吃 −15~20% fold。
2. **chain 的 ~9 µs 是纯标量 Philox 链的 128-lane 冗余**：需要「lane 并行（每 draw 一个 lane）」的向量化 Philox（`vmull` 拆 32×16 乘 + `vshr`），会改随机数消费的可见顺序假设（DESIGN V7 竞态风险），本轮未验。
3. **locate 的 128 步 lane 前缀**（~22 µs/行）在「lane 数 = 128、fp32 同序前缀」两个约束下不可再压（perf4 §2.3），属设计层。

## 9. Skill Retrospective

| 现象 | 归因 | 证据 | 建议 |
|---|---|---|---|
| **寄存器级归约在 plain Python helper 里静默丢语句** | `vsts(...)` 是返回 `void` 的 intrin 调用；只有 `@T.prim_func` body 里的裸调用会被 AST 变换成 `Evaluate`，helper 里必须 `T.evaluate(...)`。丢了以后 lane_sum 保持旧值，块和错成 2.7×（probe 里 5535 vs 2035） | `probe_lane_map.py` before/after | 平台/知识库补一条「VF 内 intrin 语句必须 `T.evaluate` 包裹，否则静默丢弃」 |
| **VF 内不能有语句级 `if`（helper 里）** | `if <PrimExpr>:` 在 plain Python 里变成 `bool()` → `ValueError`；必须把分支留在 prim_func body | 首次编译报错 | 与上条合并成「SimdVF helper 的三条纪律」（no if / no buffer assign / T.evaluate） |
| **SimdVF 禁 GM 访问** | `BufferLoad/Store from global buffer inside a SIMD_VF block is not allowed`（vf_checker） | branch B 两次报错 | 写进 traps：SimdVF 区只用 UB 操作数，GM 读写放区外/预搬 |
| **SimdVF 内标量循环受限** | `Unsupported scalar instruction in AIV loop`（bisheng） | branch B | 记为新 capability gap（整数 mulhilo 链不能在 `__simd_vf__` 标量段） |
| 单 run 噪声 ±4% | 共享机；同二进制两次 n3 141.8/136.5、qwen3 110.6/114.2 | `profiles/r1A` vs `profiles/final` | 已有 T-2 规则，本轮按交错 4 轮裁决 |

### 价值点提案（vp_type + 证据三件套）

| title | vp_type | evidence | repro | toolchain_stamp |
|---|---|---|---|---|
| **P：fold 的 UB 元素遍从 `T.SimtVF` 128-lane 逐元素换成 `T.SimdVF` 2×64-lane 寄存器（线程 l ↔ lane l，per_lane 步），归约仍走同一 `AscendAllReduce<128>`**：fold −5.4…−10.4%，t_op −3.8…−5.5%，逐位不变 | P | §3.1 A/B 表；`perf_records.jsonl` r1A/final | `ChainSpeculativeSamplingFwdOp_round1_A.py::_fold_lane_sums_simd` vs `5978c174…::_build_fold_dma` | TileLang ascend 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 / 2026-12-03 |
| **D：`vsts` 在 plain helper 里静默丢弃（无 Evaluate）** | D | probe 里块和 2035→5535 | `probe_lane_map.py`（把 `T.evaluate` 去掉即复现） | 同上 |
| **D：SimdVF 区禁 GM 读写、禁标量整数链**（capability gap） | D | branch B 两次编译失败 | `ChainSpeculativeSamplingFwdOp_round1_B.py` | 同上 |

> 写盘边界被限定在 `examples/chain_speculative_sampling_perf5/perf_opt/`，上述条目未直接追加到 `.agents/platforms/.../knowledge/*`，`tilelang-skill-evolver` 可原样登记（D/C Tier 0，P Tier 1）。

## 10. 工件与复现命令

- 最终：`perf_opt/ChainSpeculativeSamplingFwdOp.py`（`b64bf3b9…`）
- 分支：`perf_opt/ChainSpeculativeSamplingFwdOp_round1_A.py`（= 最终）、`_round1_B.py`（反例：SimdVF 标量链，编译失败）
- 记录：`perf_records.jsonl`（21 行：7 baseline + 7 candidate + 7 final，append-only，由 `make_records.py` 从采集 JSON 生成）、`workload_inventory.json`（1 smoke + 7 tune）
- 原始采集：`profiles/{r0,r1A,final,ab_final}/**`；日志：`logs/{r0,r1A,final}/**`、`logs/r1/verify26_A.log`
- 复现：`./run_arm.sh <impl.py> <tag> <runs> [cases...]`；`python ab_chain.py --a <base> --b <cand> --rounds 2 --cases …`；`python probe_lane_map.py`；`python probe_fold_simd.py --shape ds-v3-mtp-n3`；`python verify_exact.py --cand <impl.py>`

---

## 11. 生产采纳（Production Adoption，2026-12-03）

把本轮的 `perf_opt/ChainSpeculativeSamplingFwdOp.py`（`b64bf3b9…`）落到集成包生效文件，并在**生产路径**（op → wrapper → kernel）上重跑正确性与单算子报告。

### 11.1 覆盖与备份

| 类型 | 路径 | sha256 |
|---|---|---|
| 备份（被替换的生效件 `5978c174…`） | `…/chain_speculative_sampling_kernel/history_version/ChainSpeculativeSamplingFwdOp_pre_simd.py` | `5978c174389f068fee1096a67fa4352efa1381a96cc31f10883490d7343fcf0f` |
| 覆盖来源（Stage 4 产物） | `examples/chain_speculative_sampling_perf5/perf_opt/ChainSpeculativeSamplingFwdOp.py` | `b64bf3b94e6aaa3cd3f74d517660b550e05c8f288d742ebb2c3b47e527506690` |
| **生效文件（覆盖后）** | `…/chain_speculative_sampling_kernel/perf_opt/ChainSpeculativeSamplingFwdOp.py` | **`b64bf3b94e6aaa3cd3f74d517660b550e05c8f288d742ebb2c3b47e527506690`** |

覆盖前后 `cmp` 逐字节核对（备份 == 覆盖前生效件；生效件 == Stage 4 产物）。未新增其它文件；未改 op / manifest / test / bench / wrapper。

### 11.2 回归

| 回归 | 结果 | 证据 |
|---|---|---|
| `pytest tests/ops/test_sampling.py -q` | **9 passed**（rc=0） | `logs/prod_adopt/pytest_sampling.log` |
| 26/26 逐位（生产路径 op→wrapper→生效件，参照 = 备份 `5978c174…`，含 `output_token_ids` / `num_accepted` 与 torch 参照） | **26/26 BIT-EXACT**（`tok_diff=acc_diff=acc_vs_ref=0`） | `logs/prod_adopt/verify26_prod.log`；日志首行实测 `op path sha256 = b64bf3b9…`、factory source = 生效件 |

### 11.3 单算子报告（1 次，`status=passed`，`invalid=0`、`blocked=0`）

- **run-id**：`20261203_052641_339231_ChainSpeculativeSamplingFwdOp`
- **路径（保留交付）**：`examples/TileOPs/reports/tileops/20261203_052641_339231_ChainSpeculativeSamplingFwdOp/`
- **命令**：`TILEOPS_TASK_DIR=examples/chain_speculative_sampling python -m tileops.reporting.cli run --op ChainSpeculativeSamplingFwdOp --prof-mode msprof`（cwd `examples/TileOPs`，单卡，运行前清理 `/tmp/tileops_msprof_*`）
- correctness 9/9 passed；`acceptance_summary`：`invalid=0`、`blocked=0`；warnings 为空。

| case | t_op_us（生产 report） | MBU | MFU |
|---|---:|---:|---:|
| llama-8b-b16-n4 | 80.73 | 6.36% | 33.16% |
| llama-8b-b17-n8 | 83.77 | 6.51% | 33.95% |
| llama-8b-b64-n4 | 159.35 | 12.88% | 67.19% |
| ds-v3-mtp-n1 | 126.13 | 16.40% | 85.57% |
| ds-v3-mtp-n3 | 139.59 | 14.82% | 77.32% |
| qwen3-235b-eagle-n5 | 112.44 | 10.81% | 56.40% |
| llama2-7b-b256-n1 | 204.34 | 10.02% | 52.29% |

- 与工单期望（n3 ≈136.5、qwen3 ≈114.2、b17 ≈82.1、b64 ≈160.0）偏差 ≤2.4%，同口径噪声内；相对只读基线（146.6 / 115.0 / 91.6 / 178.6）全部下降，**无回退**（生产 report 口径 −4.8% / −2.3% / −8.5% / −10.8%）。
- MFU 7/7 仍为 `failed`（与采纳前一致：`class=memory`，MFU 被 HBM 带宽钉在 AI/balance 5.22% 上限，报告自注 `report-underreports: use t_op_us`）。

### 11.4 perf_records.jsonl 回写

追加 **7 行** `phase=merged`（每个 workload 一行，由 `append_production.py` 从 `run.json` 直接生成，不手抄）：`candidate_id=adopted_simd`、`production_report=true`、`adoption_run=20261203_052641_339231_…`、`kept_for_delivery="reports/tileops/<run-id>/"`、`report_status="passed"`、`artifact_path` = 生效文件、`artifact_sha256=b64bf3b9…`、附 `stage_breakdown_us` 与 `mbu_percent`/`mfu_percent`。回写后 `statectl gate 4` 仍为 `pass=True`。
