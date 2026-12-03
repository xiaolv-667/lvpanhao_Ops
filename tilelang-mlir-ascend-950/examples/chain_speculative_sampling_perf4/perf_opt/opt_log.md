# ChainSpeculativeSamplingFwdOp — Stage 4 Round 4 诊断 + 指令级优化日志

- 算子 / kernel：`ChainSpeculativeSamplingFwdOp` / `_chain_speculative_sampling_kernel`（分三段 launch：chain | fold | locate）
- kernel_id：`examples/chain_speculative_sampling_perf4/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main`
- **本任务目录**：`examples/chain_speculative_sampling_perf4/perf_opt/`（唯一工件落盘目录；集成包与 `/workspace/TileOPs-ascend950` 未改动）
- 平台：`ascend-950pr-9579` / `ascend`，CANN 9.2.1，TileLang ascend 0.1.15，单卡（28 Cube / **56 Vector** core），`TMPDIR=/workspace`，`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-chain4`
- 测量口径：**平台 kernel Task Duration(us)**。一次调用 3 段 launch 同名 `main_kernel`，`t_op_us` = 三段之和（一次调用一个算子）。两套采集互相核对：
  1. **生产 report**：`tileops-report run --op ChainSpeculativeSamplingFwdOp --prof-mode msprof`（op → wrapper → kernel → msprof），逐 case `t_op_us`；
  2. **kernel 直采**：`perf_opt/collect.py`（`msopprof --aic-metrics=Roofline --launch-count=15 --warm-up=5`，按 launch 顺序 0|1|2 = chain|fold|locate 分段），用于逐 kernel 分解与逐段指标。

## 0. 基线绑定（生效文件 sha）

| 角色 | 路径 | sha256 |
|---|---|---|
| **A/B 基线（wrapper 实际 import）** | `…/chain_speculative_sampling_kernel/perf_opt/ChainSpeculativeSamplingFwdOp.py` | `46fdd3f76b2a76d231544c25f0fbd91a763f7197092d338e8bca59a7c27c38bd` |
| 别名（wrapper 实际 import 的模块名） | `…/perf_opt/_chain_speculative_sampling_kernel.py` | `bbec83143c4596dd5e27a53843fd581df160df13e0f4139e41e0e8b202eb3d6f`（纯 re-export） |
| `perf_opt/__init__.py` | `…/perf_opt/__init__.py` | `98353c06ef446ffc261d140ae21ab2f717dcda779fb7fde7fc460fef9830e854` |
| wrapper | `…/chain_speculative_sampling.py` | `4616d38cb0c22433b52bc8f677390cf930c166fcad3a146cd001bf8872107ebc` |
| **本轮产物** | `examples/chain_speculative_sampling_perf4/perf_opt/ChainSpeculativeSamplingFwdOp.py` | `5978c174389f068fee1096a67fa4352efa1381a96cc31f10883490d7343fcf0f` |

`inspect.getsourcefile(wrapper._chain_speculative_sampling_kernel.__wrapped__)` 实测指向 `ChainSpeculativeSamplingFwdOp.py`（54 位 sha 见上，`perf_opt/inspect_deploy.py` 输出），
故 baseline = `46fdd3f7…`。**更正**：调度说明里把 `98353c06…` 记作 `_chain_speculative_sampling_kernel.py` 的 sha，实测那是 `__init__.py`；别名文件是 `bbec8314…`，两者都不含 kernel 代码，A/B 对象只有 `46fdd3f7…`。

工厂签名 `(batch, num_draft, vocab) -> callable`、7 实参调用契约、`out_idx=[]`、`SMALL_BATCH_MAX=40` 全部保持；新增/变更的编译期常量在 §7 列出。

---

## 1. Performance Test Data — baseline（round 0，`46fdd3f7…`）

逐 kernel 分解（s = 同一次调用内三段严格相加 = 该次 `t_op`；`fold_cycl` = fold 每 block 的 `aiv_total_cycles` 均值）：

| workload | B,N,V | T_op µs | chain µs | fold µs | locate µs | fold 占比 | fold blocks | tiles/block |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| llama-8b-b16-n4 | 16,4,128256 | 134.2 | 9.4 | **80.2** | 44.7 | 60% | 56 | 5 |
| llama-8b-b17-n8 | 17,8,128256 | 140.1 | 15.0 | **80.7** | 44.4 | 58% | 56 | 5 |
| qwen3-235b-eagle-n5 | 32,5,151936 | 353.3 | 12.5 | **293.9** | 46.9 | 83% | 56 | 11 |
| ds-v3-mtp-n3 | 64,3,129280 | 358.4 | 14.1 | **258.4** | 85.9 | 72% | 512 | 2 |
| ds-v3-mtp-n1 | 64,1,129280 | 309.4 | 9.1 | **218.6** | 81.8 | 71% | 512 | 2 |
| llama-8b-b64-n4 | 64,4,128256 | 390.8 | 16.8 | **289.5** | 84.5 | 74% | 512 | 2 |
| llama2-7b-b256-n1 | 256,1,32000 | 406.1 | 16.8 | **195.8** | 193.5 | 48% | 512 | 2 |

- 与生产 report 基线（b16 132.7 / b64 394.5 / n1 314.8 / n3 345.4 / qwen3 355.8 / b17 139.2 / b256 401.5）偏差 ≤3.9%，同口径。
- smoke `chain-sampling-smoke`（2,2,64）：`batch*ntile = 2 < 112` 走 fused 路径，**只做精度回归**，无性能记录（`workload_inventory.json` 标记 smoke）。
- 调优顺序（按实测负担）：qwen3（fold 293.9 且 1 波不足）→ n3 → b64 → n1 → b256 → b16 → b17。排序只影响先后，7 个 tune 全部有结论。
- **设计估算 vs 实测偏差（D-2 回填）**：`DESIGN.md` §1.6.0 设计期 roofline 下界 1.5–26.3 µs（假设聚合 1.26 TB/s），实测基线 134–406 µs，**偏差 5–15x**，失准项为**流量项**——基线 fold 每核逐元素有效读 2.4–6.1 GB/s（56 核聚合 136–343 GB/s，仅 8.5%–21% 的 1.6 TB/s，qwen3 最低）。§2 给出该偏差的机理。

---

## 2. 诊断（先回答 5 个问题）

### 2.1 fold 的指令账：**指令发射 / 逐元素延迟受限，不是带宽受限**

基线 `fold` 的段指标（qwen3，`profiles/r0/qwen3_r1.json`）：`aiv_vec_ratio = 0.9981`、`aiv_mte2_ratio = 1.8e-5`、`aiv_vec_simt_vf_ratio = 0.9981`、`aiv_ub_read_bw_vector = 4.58 GB/s`。

生成码（`profiles/codegen/qwen3/fold.asc`，baseline `46fdd3f7…`）每个元素、每个 lane 的实际动作：

```
for i in 0..63:                                  # 64 步 = 8192 元素 / 128 lanes
  if ((t*64 + i) < 1187)                         # ① 行内谓词（tail 守卫）
    if (0 <= idx_t && idx_t < 29171712)  load t   # ② target 的 bounds select（2 cmp + and + select）
    if (0 <= idx_d && idx_d < 24309760)  load d   # ③ draft  的 bounds select（同上）
    can += max(t - d, 0)                         # ④ sub / max / add
```

- **每元素 ≈ 14 个发射槽**（1 谓词 + 2×(2 cmp + and + select + load) + sub + max + add），每 tile 64 步 → **896 槽/tile**，每 block 11 tile → **9.9k 槽**。
- 实测 fold 每 block 11 tile 用 **464,242 cycles**（= 281 µs @1.65 GHz）→ 每 tile 44.1k cycles、每 128 元素步 **690 cycles**、每元素 5.4 cycles；即 ≈ **47 cycles/发射槽**。**这不是发射受限**（发射受限应接近 14 cycles/元素），而是：**两条 GM 标量 lane-load 每次都被逐元素分支挡住、延迟不能重叠**，两条 load 各 ~330 cycles，串起来正好 ≈690。
- 交叉核对：每核有效读 = 11 tile×64 KB / 281 µs = **2.4 GB/s**，56 核 = 136 GB/s（**8.5% HBM**）。**带宽利用率低 11.8 倍，却跑在 0.998 的 vec 占空**——`aiv_vec` 把「lane 级 GM load 的等待」也计成 vec 忙。所以 `aiv_vec 0.99` 的正确读法是：**每指令只处理 1 个元素（每 lane 一个 4 B 元素），而且每条这样的 load 后面都挂着一次完整 GM 往返**。
- 结论：fold 的杠杆不是「更宽向量」（元素→lane 映射被逐位冻结，见 §2.2），而是**把元素搬出逐元素 GM 访问**：一个描述符搬 32 KB，再由 UB 归约。

### 2.2 逐位约束的确切边界（决定了哪些手法合法）

冻结的是**每个 tile_sum 的 fp32 分组**：lane `l` 依次累加元素 `l, l+128, l+256, …`（升序），再做同一次 `AscendAllReduce<SumOp,128,1,0>`。
因此：换向量宽度、换线程数、换 lane 划分、换归约顺序都非法；**移动数据（DMA）与改写谓词形式合法**（元素值不变、加法顺序不变）。

> 实测陷阱（本轮亲历）：把 fold 改成「DMA 搬到 UB + `T.Parallel(tile)` 归约」后，编译器**把 lane 拓宽成 `float2` 并重排了元素→lane 映射**（生成码 `(i>>1)*256 + tid*2 + (i&1)`，`profiles/codegen/r1A/qwen3/fold.asc`）。这改变了 fp32 分组。修法：归约写成**显式 lane 索引** `r[l + j*threads]`（`T.Parallel(threads)` + 内层串行 j），向量化器无法再拓宽，映射被钉死 → 26/26 逐位通过。

### 2.3 locate 的 26 µs/行：**串行前缀本身，且不能同序两路化**

- 归因（perf3 探针 + 本轮复测）：baseline locate 46.9 µs/行 = 交叉 tile 重算 ≈19 µs（同样是逐元素 GM 谓词读）+ 串行 UB 前缀/走查 ≈26 µs。
- **能不能 128 步降到 64/32 且保持同一加法顺序？不能。** 证据是加法链本身：lane 级判据用的是**排他前缀** `cum_l = fp(…fp(fp(0+s0)+s1)…+s_{l-1})`，两路拆分（各自前缀再按原顺序合并）得到的是 `fp(fp(0+s0…+s63) + fp(0+s64…))` 一类不同结合，`cum_l` 的数值会变；而 `rem = left - cum_lpick` 与 `tok` 的元素走查直接消费该值，所以 `pick / rem / tok` 都可能变。**任何 2 路/树形前缀都破坏逐位**（这不是实现难度问题，是语义问题）。
- 可以做的两件事（都做了）：① 把**交叉 tile 重算**改成描述符搬运 + UB 逐元素（运行时基址对描述符合法；`TRAP-950-dynamic-base-tile-pass` 只针对「运行时基址的 `T.Parallel` 元素读」）；② 把 tile 级 3 趟合成 2 趟；③ 判据写成**无分支 select**（利用 `p_l = fp(p_{l-1}+s_l)` 单调 ⇒ 「第一个 p_l > left」是单调谓词，逐 lane select 与原早退循环给出同一 `lpick/rem/tok`）。实测 locate 46.9 → 24–26 µs/行，其中重算 ≈19 µs 被吃掉，**剩下的 ~22 µs 是 128 步前缀的 ~896 个 128-lane 发射槽**（每槽 ~23–30 cycles），不是访存。
- 还试过「把前缀挪到 block 标量单元」（`r1H`）：locate 26.1 → 26.3/28.4 µs，**没有变快**，且该改写本身在 9/26 用例上算错 → 整支丢弃（§6）。

### 2.4 大 B：fold 并行度确实受 rows×tiles 与 block 启动成本双重限制

baseline 大 B 走 `parts`：b64/n3/n1 各 **512 blocks（9.1 波）**、b256 512 blocks。实测 fold **每 block 固定启动 ≈8–10 µs**（由 56/112/224/512 四档 `fold_blocks` 的扫描反解：n3 在 112 块时 10 tile/块、每 tile 4.6 µs；512 块时 2 tile/块、每 tile 9.5 µs）。
所以大 B 也需要 persistent 扁平 (row,tile) 轴，但**块数要按行内 tile 数选**（§4/§5 扫描）：`ntile ≥ 8` → 112 块（2 波），`ntile < 8` → 56 块（1 波）。

### 2.5 fp32 中间量：没有可省的除法，只有一处可省的读

- 三段里**不存在** `1/vocab` 除法或可提公因子的重复乘加（fold 只有 `max(t-d,0)`，locate 只有加法与比较，chain 是整数 Philox）。`fma` 路线不可用：`TRAP-950-fma-contract-simt-ref` 指出标量参照与 SIMT 重写的 `a*b±c` 会被 fma 收缩，逐位契约下只有当原式就是 fma 才合法，这里没有乘加可并。
- 唯一合法的算术/访存削减：**bonus 行（`nl == num_draft`）根本不读 draft 行**（原实现也只在 `nl<num_draft` 时读），把这份读从 1/(2N+1) 降到 0（n1 省 33% 流量）；尾部 tile 的逐元素行内谓词被 peel 到独立任务轴，18/19 的 tile 不再带谓词。

---

## 3. Iteration Log

每轮都从 current best 派生多支，每支只改一个主要点；**逐位 26 用例先过再测性能**（探索支先粗筛时延，采纳支必须 26/26）。

### Round 1 — fold：把逐元素 GM 读换成描述符搬运（分支 A、B）

- **现象**（§2.1）：fold 0.99 vec 占空 + 2.5 GB/s/核 ⇒ 逐元素 lane-load 的延迟被分支串行化。候选：用 `T.copy`（GM→UB 描述符）把 tile 窗口搬进来，再在 UB 上做同一映射的归约；尾部 tile peel 到独立任务轴并补 0（补 0 正是原谓词在相同位置的语义）。
- **分支**：A = 描述符搬运 + `T.Parallel(tile)` 归约；B = A + 任务索引 int32 表内联（去掉 copy 参数里的 64-bit `/`、`%`）+ `ns_in` 预搬 UB + 归约展开。

**候选 vs current best（Round 1）**

| 分支 | workload | 主要改动 | T_op µs | fold µs | fold vec 占空 | fold 每核有效读 | 26/26 | 结论 |
|---|---|---|---:|---:|---:|---:|---|---|
| current best（b0） | qwen3 | — | 353.3 | 293.9 | 0.998 | 2.4 GB/s | — | 基准 |
| A | qwen3 | 描述符搬运 | 165.8 | 105.9 | 0.40 | 6.6 GB/s | 26/26 ✓ | 有效，但 20% 时间耗在 copy 参数里的 64 位除法（scalar 0.21） |
| B | qwen3 | A + int32 索引 + ns 预搬 + 展开 | **150.7** | **90.5** | 0.27 | 7.7 GB/s | 26/26 ✓ | **采纳**（fold −69%） |
| current best（b0） | b16 | — | 134.2 | 80.2 | 0.992 | 3.7 GB/s | — | 基准 |
| A | b16 | 描述符搬运 | 114.0 | 60.4 | 0.37 | 5.0 GB/s | 26/26 ✓ | 有效 |
| B | b16 | +索引/展开 | **112.5** | **58.6** | 0.22 | 5.1 GB/s | 26/26 ✓ | **采纳**（−27%） |
| current best（b0） | n3 | — | 358.4 | 258.4 | 0.994 | 4.6 GB/s | — | 基准 |
| B | n3 | 同上（仍走 parts 512 块） | 317.0 | 217.4 | 0.23 | 5.5 GB/s | 26/26 ✓ | 只 −16%：**块太多**，每 block 启动 8–10 µs 吃掉收益（→ Round 2） |
| current best（b0） | b256 | — | 406.1 | 195.8 | 0.990 | 6.1 GB/s | — | 基准 |
| B | b256 | 同上 | 335.8 | 127.1 | 0.33 | 9.4 GB/s | 26/26 ✓ | 有效（−35%） |

**合并非回退检查**：B 对 batch>40 的 n1/n3/b64/b256 只改 fold 的读形态与索引算术，逐 tile 加法顺序不变；26/26 全过；smoke 精度过。

### Round 2 — locate：交叉 tile 描述符重算 + 无分支同序判据（E、F）；fold 块数扫描

- **现象**：Round 1 后 locate 变成第二大项（b256 193 µs）。段指标 `aiv_vec_ratio 0.982` → locate 也是「128-lane 发射槽」受限，而交叉 tile 重算与 fold 同构（逐元素 GM 谓词读）。
- **分支**：E = locate 重算改描述符搬运 + 判据无分支（同序）；F = E + 归约/lane 求和 4 路预取（同序）；另做 fold `fold_blocks` 扫描（56/112/168/224/84/64）。

**候选 vs current best（Round 2）**

| 分支 | workload | T_op µs | locate µs | locate vec 占空 | fold µs | fold 块数 | 26/26 | 结论 |
|---|---|---:|---:|---:|---:|---:|---|---|
| current best（B） | qwen3 | 150.7 | 47.9 | 0.982 | 90.5 | 56 | ✓ | 基准 |
| E | qwen3 | **128.0** | **26.1** | 0.916 | 89.4 | 56 | 26/26 ✓ | **采纳**（locate −45%） |
| F | qwen3 | 126.4 | 26.4 | 0.916 | 87.4 | 56 | 26/26 ✓ | 有效（−2%） |
| current best（B） | b256 | 335.8 | 191.5 | 0.98 | 127.1 | 512 | ✓ | 基准 |
| E | b256 | **245.3** | **100.5** | 0.93 | 127.7 | 512 | 26/26 ✓ | **采纳**（locate −48%） |
| F | b256 | 245.1 | 100.8 | 0.93 | 127.5 | 512 | 26/26 ✓ | 平价 |
| current best（B） | n3 | 317.0 | 85.5 | 0.98 | 217.4 | 512 | ✓ | 基准 |
| E | n3 | 277.7 | **45.4** | 0.92 | 218.0 | 512 | 26/26 ✓ | locate −47%，fold 未动 |
| F + `fold_blocks=112` | n3 | **156.0** | 47.1 | — | **94.8** | 112 | ✓（网格量） | **fold 块数拐点** |
| F + `fold_blocks=56` | n3 | 223.5 | 46.7 | — | 163.5 | 56 | ✓ | 1 波不够，拷贝延迟外露 |
| F + `fold_blocks=168` | n3 | 167.7 | 47.0 | — | 106.6 | 168 | ✓ | 3 波，启动成本回来 |
| F + `fold_blocks=112` | b64 | 177.4 | 47.2 | — | 113.7 | 112 | ✓ | 采纳网格 |
| F + `fold_blocks=112` | n1 | 148.1 | 45.2 | — | 94.0 | 112 | ✓ | 采纳网格 |
| F + `fold_blocks=112` | b256 | 231.7 | 99.8 | — | 115.0 | 112 | ✓ | **比 56 差**（ntile=4 时 112 块跨 28 行） |
| F + `fold_blocks=56` | b256 | 220.6 | 101.3 | — | **102.3** | 56 | ✓ | b256 取 56 |
| F + `fold_blocks=84` | b256 | 265.3 | 99.4 | — | 148.8 | 84 | ✓ | 更差 |
| F + `fold_blocks=112` | qwen3 | 152.4 | 26.4 | — | 113.5 | 112 | ✓ | 小 B 取 56 更好 |
| F + `fold_blocks=112` | b16 / b17 | 111.8 / 118.9 | 24.4 / 24.3 | — | 77.8 / 79.4 | 112 | ✓ | 同上 |

- **平区裁决**：E vs F 在 qwen3 差 1.3%（126.4 vs 128.0）、b16 差 4.9%（88.0 vs 92.5），均在噪声内；F 的 4 路预取对 fold 稳定 −2%（fold 89.4→87.4，逐段可比），故 fold 取 F 的写法。locate 的 E/F 差 <1%，取 F。
- **合并非回退检查**：E/F 对 7 个 tune 全部重测（表内），无回退；26/26 + L0 13/13 + L1 7/7 通过；smoke 精度过。

### Round 3 — fold 任务表 + chain gather 预取（G、I）；locate 标量前缀（H，丢弃）

- **现象**（G 前，F@112/56）：fold 的时间已不在归约（vec 仅 0.25），而在**每任务的标量/同步/描述符开销**（scalar 0.27、mte2 0.16、idle 0.32）；chain 的 `draft_probs[…ids[j]]` / `target_probs[…ids[j]]` 是 2N 次**串行化的 GM gather**（数据相关地址）。
- **分支**：G = fold 每 block 预解一张任务表（bt/bd/nl/tile_sum 槽）+ bonus 行不搬 draft + lane 部分和直接进 reducer（去掉 `lane_sum` 往返）；I = G + chain 把 2N 个概率一次性并行预取；H = locate 前缀挪到 block 标量单元（对照，失败）。

**候选 vs current best（Round 3）**

| 分支 | workload | T_op µs | chain µs | fold µs | locate µs | 26/26 | 结论 |
|---|---|---:|---:|---:|---:|---|---|
| current best（F） | qwen3 | 126.4 | 12.6 | 87.4 | 26.4 | ✓ | 基准 |
| G | qwen3 | 121.5 | 12.9 | **82.3** | 26.2 | 26/26 ✓ | fold −6% |
| I | qwen3 | **113.5** | **9.9** | 77.7 | 25.9 | 26/26 ✓ | **采纳**（chain −22%，T_op −8%） |
| current best（F） | b17 | 118.9 | 15.2 | 79.4 | 24.3 | ✓ | 基准（F@112，非最优网格） |
| I | b17 | **82.5** | **9.9** | 48.2 | 24.5 | 26/26 ✓ | chain −34% |
| H（丢弃） | qwen3 / b16 / b256 | 124.5 / 83.5 / 250.7 | 12.2 / 9.3 / 16.6 | 83.9 / 47.9 / 126.0 | 28.4 / 26.3 / 108.0 | **否（9/26 失败）** | locate 26.1→28.4（不快），且改写算错 → 整支丢弃，不作候选记录外的补救 |

- H 的失败与不快一并记录：把 128 步前缀移出 `T.SimtVF` 后它是标量代码，但 UB 标量读的延迟把收益吃光（28.4 µs vs 26.1），并且在 `ctl` 槽位上我的改写把 `pick`/`rem` 弄错（b17 17 行、b256 256 行 token 错，acc 全对）。**该方向未证明可行，不再尝试**。

### Round 4 — 收束：网格规则写死 + 生产 report 复核

- 采纳 `FOLD_BLOCKS_SMALL=56` / `FOLD_BLOCKS_LARGE=112` / `FOLD_LARGE_MIN_NTILE=8`（§4 的扫描证据）。
- 最终文件上：26/26 逐位 + L0 13/13 + L1 7/7 + L2 5/5 + boundary 7/7；7 个 tune 各 2 次独立进程（kernel 直采）+ 2 次**生产 report**。

---

## Final Performance Test Data

最终候选 `round4_final`（= `perf_opt/ChainSpeculativeSamplingFwdOp.py`，sha256 `5978c174389f068f…`）。
`final_us` 为**生产 report**（op → wrapper → kernel → msprof，`t_op_us`）在本文件上的实测值（第 3 次运行 r3；第一次运行 r2 列在下面的对照表，两次差 ≤2.7%）；`baseline_us` = 同口径 round 0（§1）。

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| examples/chain_speculative_sampling_perf4/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main | llama-8b-b16-n4-float32 | 134.23 | 81.35 | round4_final |
| examples/chain_speculative_sampling_perf4/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main | llama-8b-b17-n8-float32 | 140.09 | 85.01 | round4_final |
| examples/chain_speculative_sampling_perf4/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main | qwen3-235b-eagle-n5-float32 | 353.32 | 117.00 | round4_final |
| examples/chain_speculative_sampling_perf4/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main | ds-v3-mtp-n3-float32 | 358.37 | 148.22 | round4_final |
| examples/chain_speculative_sampling_perf4/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main | ds-v3-mtp-n1-float32 | 309.43 | 139.97 | round4_final |
| examples/chain_speculative_sampling_perf4/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main | llama-8b-b64-n4-float32 | 390.78 | 171.66 | round4_final |
| examples/chain_speculative_sampling_perf4/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main | llama2-7b-b256-n1-float32 | 406.14 | 207.71 | round4_final |

### Final 逐项对比（利用率 / 逐段 / 两套口径）

`eff/MBU` 用 §1 的 roofline bytes / final T_op，MBU% = eff ÷ 1600 GB/s（与 Round 2/3 同参照）；`r2` 是生产 report 的第一次运行；`kernel 直采` 是同文件独立进程（`profiles/final`，launch-count=15）。

| workload | baseline µs | final µs | r2 | speedup | 降幅 | eff GB/s | MBU% | MBU% 基线→final | kernel 直采 µs | final chain/fold/locate µs |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| llama-8b-b16-n4 | 134.2 | 81.35 | 83.51 | **1.65x** | −39.4% | 102.1 | 6.38 | 3.87 → 6.38 | 86.7 | 7.2 / 51.3 / 24.4 |
| llama-8b-b17-n8 | 140.1 | 85.01 | 84.62 | **1.65x** | −39.3% | 103.3 | 6.46 | 3.92 → 6.46 | 84.7 | 9.8 / 55.6 / 24.2 |
| qwen3-235b-eagle-n5 | 353.3 | 117.00 | 115.10 | **3.02x** | −66.9% | 165.2 | 10.32 | 3.42 → 10.32 | 120.7 | 9.7 / 84.9 / 26.1 |
| ds-v3-mtp-n3 | 358.4 | 148.22 | 147.41 | **2.42x** | −58.6% | 224.1 | 14.01 | 5.99 → 14.01 | 145.7 | 10.5 / 88.6 / 46.5 |
| ds-v3-mtp-n1 | 309.4 | 139.97 | 143.77 | **2.21x** | −54.8% | 235.2 | 14.70 | 6.57 → 14.70 | 144.3 | 8.8 / 88.6 / 46.9 |
| llama-8b-b64-n4 | 390.8 | 171.66 | 171.15 | **2.28x** | −56.1% | 192.6 | 12.04 | 5.20 → 12.04 | 175.5 | 12.9 / 115.2 / 47.4 |
| llama2-7b-b256-n1 | 406.1 | 207.71 | 210.33 | **1.96x** | −48.9% | 157.4 | 9.84 | 5.10 → 9.84 | 207.6 | 17.5 / 90.6 / 99.5 |

- 调度目标：**n3 ≤310 µs → 148.2 ✓**；**qwen3 ≤330 µs → 117.0 ✓**；b16/b17「不回退」→ 均 −39%。b64/b256/n1 也全部下降。
- 逐段 final 值为 kernel 直采（`profiles/final`，第一次运行）的逐段值，同一次运行内三段相加 = 该次 T_op；生产 report 的 max/med/min 对应 fold/locate/chain，见 `perf_records.jsonl` 的 `stage_breakdown_us`。
- **两套口径一致性**（生产 report r3 vs 同文件 kernel 直采）：b16 −6.2%、b64 −2.2%、n1 −3.0%、n3 +1.7%、qwen3 −3.1%、b17 +0.4%、b256 +0.1%，全部 ≤6.2%（差额来自生产 report 的 `launch-count=10` 与直采 15、小 shape 噪声）。

### Final 精度回归

| 回归 | 结果 | 证据 |
|---|---|---|
| 26/26 逐位对拍（vs `46fdd3f7…`，含 `output_token_ids` 与 `num_accepted`） | **26/26 BIT-EXACT** | `logs/r1/verify26_final2.log` |
| L0 / L1 / L2 / boundary（最终文件自带分层测试） | **13/13 · 7/7 · 5/5 · 7/7**，`num_accepted_max_diff=0`、`drawn_token_mismatches=0` | `logs/r1/L_all_final2.log` |
| smoke `chain-sampling-smoke` | 通过（只做精度） | 同上 + 生产 report `correctness passed` |
| 生产路径正确性（op→wrapper→kernel，候选注入） | `pytest tests/ops/test_sampling.py` **9 passed** | 生产 report r2/r3 `run.json` `status=passed` |

---

## 5. 逐项结论（回答调度问题，含“是否回退”）

1. **逐 kernel 分解**：见 §1（baseline）与 §4（final）。fold 从 60–84% 降到 final 的 49–67%，locate 从 10–48% 降到 21–48%，chain 从 6–11% 降到 8–10%。
2. **fold 的指令账**：每元素 ≈14 发射槽、每 128 元素步实测 690 cycles（≈47 cycles/槽）；`aiv_vec 0.99` 是「每 lane 一个元素 + 每条 lane-load 后面挂一次完整 GM 往返」，不是发射吞吐也不是带宽（聚合 132 GB/s = 8.8% HBM）。见 §2.1。
3. **locate 的可压缩性**：128 步串行前缀**不能**降到 64/32 而保持逐位（同序 = 唯一合法结合，2 路拆分改值）；本轮可压缩的是交叉 tile 重算（−19 µs/行）与判据无分支；剩余 ~22 µs/行是 896 个 128-lane 发射槽，属该算法（lane 数 = 128）的结构成本。见 §2.3。
4. **大 B 并行度**：确实受限。persistent 扁平 (row,tile) 轴**已经覆盖并且是**大 B 的主要收益：块数 56/112 由行内 tile 数决定，b64 fold 289.5→115.2、n3 258.4→88.6、n1 218.6→88.6、b256 195.8→90.6。见 §2.4 与 Round 2 扫描。
5. **fp32 中间量**：无 `1/vocab` 除法、无可提公因子；fma 契约不允许重组；只省了「bonus 行不读 draft」这份访存与尾部谓词。见 §2.5。
6. **是否回退**：无。7 个 tune 全部下降（−39.3% … −66.9%），smoke 只做精度且通过。
7. **26/26 逐位**：最终文件 26/26 BIT-EXACT（历次采纳支 A/B/E/F/G/I 全部先过 26/26 再测性能；H 未过即丢弃）。

## 6. 已判死 / 无效方向（本轮实测，避免重复）

| 方向 | 结果 | 证据 |
|---|---|---|
| fold 用 `T.Pipelined(num_stages=2)` 做双缓冲 | **无效**：编译出了双版本 buffer，但同步序列仍是 `notify→wait→vf_call` 紧邻，没有流水（`asc_sync_wait(MTE2→V)` 仍在 copy 后立刻发生） | `profiles/codegen/r1C/qwen3/fold.asc` |
| fold 手写「两块 tile 在飞」（两次 copy 后再两次 reduce） | **无效**：调度 pass 把第二批 copy **下沉到第一次 reduce 之后**，重叠没有发生（未测性能，codegen 已证伪） | `profiles/codegen/r1D/qwen3/fold.asc` |
| fold 直接 `T.Parallel(tile)` 归约（不钉 lane 索引） | **破坏逐位**：向量化器把 lane 拓宽成 `float2` 并重排元素→lane | `profiles/codegen/r1A/qwen3/fold.asc`，b16 tok_diff=11 |
| locate 前缀/走查挪到 block 标量单元 | **不快且算错**（26.1→28.4 µs；9/26 失败） | `logs/r1/verify26_H.log`、`profiles/r1H/` |
| locate 继续压缩串行前缀（2 路/树形） | **语义不允许**（§2.3 的结合顺序论证） | 本文 §2.3 |
| fold 加 `parts`/更多 block 提并行 | 已被 Round 3 的块数扫描取代：超过 112 块每 block 启动 8–10 µs 反噬 | Round 2 表 |

## 7. 部署常量（供 wrapper 切换块成对引用）

最终文件模块级常量（与 kernel 内部实际取值一致）：

```
SMALL_BATCH_MAX = 40          # batch ≤ 40 走 persistent fold 网格
FOLD_GRID_MODE = "persistent"
FOLD_BLOCKS_SMALL = 56        # 1 波：小 batch 与 ntile < 8
FOLD_BLOCKS_LARGE = 112       # 2 波：ntile ≥ 8
FOLD_LARGE_MIN_NTILE = 8
```

`_KNOBS` 新增 `fold_dma=1`（描述符搬运 fold）、`fold_blocks=0`（0 = 用上面的网格规则），其余 knob 与 Stage 3 相同；wrapper 的 `default_config={}` 无需新增键。

## 8. Skill Retrospective

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| 诊断 | 「`aiv_vec_ratio≈1` ⇒ 计算密集」是错的：SIMT-VF 把 **lane 级 GM load 的等待**计进 vec 忙，且每指令只处理 1 元素/ lane。判据应加：**每核有效读带宽**（本例 2.5 GB/s = 8.8% HBM）与 **cycles/128-lane 步**（本例 690） | §2.1、`profiles/r0/qwen3_r1.json` | `iteration-diagnosis.md` 增「vec_ratio≈1 但 eff BW ≪ HBM ⇒ 逐元素 lane-load 延迟受限，改描述符搬运」判据 | P |
| 编译器行为 | UB 上做 `T.Parallel(tile)` 归约会被向量化器**拓宽成 float2 并重排元素→lane**，改变 fp32 分组 | `profiles/codegen/r1A/qwen3/fold.asc`；b16 tok_diff=11 | `traps-*.md` 增「UB 操作数使归约被拓宽到 8 B/lane 并换映射；逐位契约须写显式 lane 索引」 | D |
| 编译器行为 | `T.Pipelined(num_stages=2)` 在 ascend 后端只复制 buffer，不重排 wait（无软流水）；手写「先两次 copy 再两次 reduce」也被 pass 下沉成 copy→reduce→copy→reduce | `r1C`/`r1D` 的 `fold.asc` | `traps-*.md`/`patterns-*.md` 增「ascend 上 T.Pipelined 不给 MTE2/V 重叠；块内多 tile 在飞需显式 prologue+ping-pong 且未验证」 | D |
| 方法 | 描述符搬运后，**每 block 固定成本（启动+同步+vf_call+任务表）≈8–10 µs**，块数必须按 `ntile` 选（56/112），单一「填满 56 核」规则在大 B 上不是最优 | Round 2 扫描表；n3 56/112/168/224 = 163.5/94.8/106.6/127.7 µs | `iteration-diagnosis.md` 增「DMA 化之后瓶颈转为每任务固定成本，块数与 tiles/block 的拐点要重扫」 | P |
| 方法 | 均匀标量链（前缀/走查）留在 SimtVF 里是 128 份冗余向量指令，但**挪到标量单元并不更快**（UB 标量读延迟）；不要凭直觉假定标量单元更快 | `r1H` 26.1→28.4 µs | `iteration-diagnosis.md` 增反向条目 | D |

### 价值点提案（vp_type + 证据三件套）

| title | vp_type | evidence | repro | toolchain_stamp |
|---|---|---|---|---|
| **P：逐元素 GM 读（带编译器逐元素 bounds select）的归约，改成「一个描述符搬 32 KB 到 UB + 显式 lane 索引归约」**：fold 每 tile 26.7→7.6 µs（qwen3 fold 293.9→84.9，b16 80.2→51.3，b256 195.8→90.6），且归约加法顺序不变 | P | §3 Round 1/3 表；`perf_records.jsonl` r1_A/r1_B/final | `ChainSpeculativeSamplingFwdOp_round1_A.py::_build_fold_dma` vs `46fdd3f7…::_build_fold_persistent` | TileLang ascend 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 / 2026-12-01 |
| **D：SIMT-VF 下每 128-lane 指令 ≈23–47 cycles，且 lane 级 GM load 的延迟由逐元素分支串行化**（基线 fold 2.5 GB/s/核、0.998 vec 占空） | D | §2.1 派生 + `PipeUtilization` 原始 CSV（`profiles/r0/qwen3_r1/…/fold`） | `ChainSpeculativeSamplingFwdOp_round1_B.py` 的 before/after 两份 `fold.asc`（`profiles/codegen/{qwen3,r1B/qwen3}`） | 同上 |
| **D：UB 操作数会让归约被拓宽为 8 B/lane 并重排元素→lane（改变 fp32 分组）**，逐位契约必须写显式 lane 索引 | D | `r1A` codegen `(i>>1)*256+tid*2+(i&1)`；`verify26_A` 前 b16 tok_diff=11 | `ChainSpeculativeSamplingFwdOp_round1_A.py`（反例）+ `_round1_B.py`（修法） | 同上 |
| **P：locate 的交叉 tile 重算用描述符（运行时基址）+ UB 逐元素；判据用单调无分支 select**：locate 46.9→24–26 µs/行（qwen3 locate −44%，b256 −48%），逐位不变 | P | §3 Round 2 表；`perf_records.jsonl` r1_E | `ChainSpeculativeSamplingFwdOp_round1_E.py::_build_locate` | 同上 |
| **P：chain 的 2N 个数据相关概率 gather 一次性并行预取**：chain 12.6→9.9（qwen3 −22%）、15.0→9.9（b17 −34%） | P | §3 Round 3 表；`perf_records.jsonl` r2_I | `ChainSpeculativeSamplingFwdOp_round2_I.py::_build_chain` | 同上 |
| **D：ascend 后端 `T.Pipelined(num_stages=2)` 不产生 MTE2/Vector 重叠；显式「两 tile 在飞」会被调度 pass 下沉 copy** | D | `r1C`/`r1D` 的 `fold.asc` 同步序列 | `ChainSpeculativeSamplingFwdOp_round1_C.py` / `_round1_D.py` | 同上 |

复现入口（本任务内）：`perf_opt/dump_codegen.py --impl <arm>.py --shape qwen3-235b-eagle-n5` 可重出上述 `.asc`；
`perf_opt/verify_exact.py --cand <arm>.py` 复跑 26 用例；`perf_opt/collect.py` 复采逐段时延。

> **pattern-library 回写**：本任务的写盘边界被限定在 `examples/chain_speculative_sampling_perf4/perf_opt/`（用户硬约束），
> 故上述 6 条（D/P）未直接追加到 `.agents/platforms/toolchains/ascend/knowledge/*`；每条已带 title / vp_type /
> evidence / repro 文件与 toolchain_stamp，`tilelang-skill-evolver` 可按上表原样登记（D/C 类 Tier 0，P 类 Tier 1
> 需二次独立证据）。repro 的最小代码形态：fold 侧 `round1_B` vs 基线 `_build_fold_persistent`；locate 侧
> `round1_E` 的 `_build_locate`；chain 侧 `round2_I` 的 `_build_chain`；反例 `round1_A`（lane 重排）、`round1_C/D`（流水）。


---

## 9. 工件与可复现命令

- 最终：`perf_opt/ChainSpeculativeSamplingFwdOp.py`（`5978c174…`）
- 实验支：`_round1_A/B/C/D/E/F/G/H.py`、`_round2_I.py`（保留为证据，A/B/D/H 为反例）
- 记录：`perf_records.jsonl`（87 行，append-only，逐测量一行）、`workload_inventory.json`（1 smoke + 7 tune）
- 原始采集：`profiles/{r0,r1A,r1B,r1E,r1F,r1G,r1H,r2I,final,prod_report}/**`、生成码 `profiles/codegen/**`
- 过程日志：`logs/r0/**`、`logs/r1/**`（含各轮 verify26 / L0-L1 / dump）、`logs/prod_r{1,2,3}.log`、`logs/bench_harness/**`
- 生产 report 复现（不改集成包）：`PYTHONPATH=<perf_opt>/ab CHAIN_CAND=<perf_opt>/ChainSpeculativeSamplingFwdOp.py tileops-report run --op ChainSpeculativeSamplingFwdOp --prof-mode msprof --reports-dir <perf_opt>/profiles/prod_report/rN`
  （`ab/sitecustomize.py` 在 op 模块导入完成后把 wrapper 的 kernel 工厂重绑到候选；集成包 wrapper/`perf_opt` 的 sha 全程未变）

## 10. 剩余空间（如实）

1. **fold 现在受「每任务固定成本」限制**（scalar 0.27 / mte2 0.16 / idle 0.32，vec 只有 0.25）。把 2 个相邻 tile 合成一个 64 KB 描述符 + 一次 VF 进入可再摊薄一半固定成本；受 UB 容量限制最多 2 tile（2×64 KB + 归约 scratch < 248 KB）。本轮未做。
2. **locate 的 ~22 µs/行是 128 步 lane 前缀的 896 个发射槽**，在「lane 数=128、fp32 同序前缀」两个约束下不可再压；只有改算法（lane 分区或前缀语义）才能动，属设计层，不在本轮。
3. **chain 仍有 7–17 µs**（b256 因为 4.57 行/核最贵）；Philox 的 10 轮是整数标量链，可用 lane 并行（每 draw 一个 lane）但会改随机数消费的可见顺序假设，本轮未验证（DESIGN V7 竞态风险）。


---

# 生产采纳（Production Adoption，2026-12-01）

把本轮的 `perf_opt/ChainSpeculativeSamplingFwdOp.py`（`5978c174…`）落到集成包生效文件，并在**生产路径**（op → wrapper → kernel）上重跑正确性与单算子报告。

## 采纳动作与 sha

| 类型 | 路径 | sha256 |
|---|---|---|
| 备份（被替换的生效件，`46fdd3f7…`） | `…/chain_speculative_sampling_kernel/history_version/ChainSpeculativeSamplingFwdOp_pre_desc.py` | `46fdd3f76b2a76d231544c25f0fbd91a763f7197092d338e8bca59a7c27c38bd` |
| 覆盖来源（Stage 4 产物） | `examples/chain_speculative_sampling_perf4/perf_opt/ChainSpeculativeSamplingFwdOp.py` | `5978c174389f068fee1096a67fa4352efa1381a96cc31f10883490d7343fcf0f` |
| **生效文件（覆盖后）** | `…/chain_speculative_sampling_kernel/perf_opt/ChainSpeculativeSamplingFwdOp.py` | **`5978c174389f068fee1096a67fa4352efa1381a96cc31f10883490d7343fcf0f`** |

- 备份与覆盖前的生效件 `cmp` 逐字节一致；覆盖后与 Stage 4 产物 `cmp` 逐字节一致（1864 行 → 2065 行，+201 行 = 描述符 fold / locate 重算 / chain 预取）。
- 未新增其它文件；未改 op / manifest / test / bench；wrapper（`4616d38c…`）、别名 `_chain_speculative_sampling_kernel.py`（`bbec8314…`）、`perf_opt/__init__.py`（`98353c06…`）未动。

## 契约核对

`inspect.getsourcefile(wrapper._chain_speculative_sampling_kernel.__wrapped__)` → `…/perf_opt/ChainSpeculativeSamplingFwdOp.py`，文件 sha = `5978c174…`；
`inspect.signature` → `(batch, num_draft, vocab)`；`wrapper._chain_speculative_sampling_kernel is perf_opt._chain_speculative_sampling_kernel` → True；
模块级 tuned 常量可见：`SMALL_BATCH_MAX=40`、`FOLD_GRID_MODE="persistent"`、`FOLD_BLOCKS_SMALL=56`、`FOLD_BLOCKS_LARGE=112`、`FOLD_LARGE_MIN_NTILE=8`；`_KNOBS` 默认 `fold_dma=1, fold_blocks=0`；
`ChainSpeculativeSamplingFwdKernel(64,3,129280)` 的 `describe()` = `parts=8, chunk=2, fold_blocks=112, ntile=16`（网格规则按 `ntile≥8` 选 112，符合设计）。
wrapper `default_config={}` 未变，无需透传新 config 键。

## 回归（生产路径）

| 回归 | 结果 | 证据 |
|---|---|---|
| `pytest tests/ops/test_sampling.py -q` | **9 passed**（rc=0） | `logs/prod_adopt/pytest.log` |
| 26/26 逐位（op→wrapper→生效件 vs 备份 `46fdd3f7…`，含 `output_token_ids` 与 `num_accepted`，并核 `num_accepted` vs torch 参照） | **26/26 BIT-EXACT**（tok_diff=0, acc_diff=0, acc_vs_ref=0，无 skipped） | `logs/prod_adopt/verify26_prod.log` |

## 单算子报告（2 次，均 `status=passed`，`invalid=0`、`blocked=0`）

| run-id | 保留路径（未删除，供交付对账） |
|---|---|
| `20261201_103941_976532_ChainSpeculativeSamplingFwdOp` | `examples/TileOPs/reports/tileops/20261201_103941_976532_ChainSpeculativeSamplingFwdOp/` |
| `20261201_104402_889979_ChainSpeculativeSamplingFwdOp` | `examples/TileOPs/reports/tileops/20261201_104402_889979_ChainSpeculativeSamplingFwdOp/` |

命令（与调度一致，`cwd=examples/TileOPs`）：
`TILEOPS_TASK_DIR=…/examples/chain_speculative_sampling TMPDIR=/workspace /workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op ChainSpeculativeSamplingFwdOp --prof-mode msprof`
日志：`logs/prod_adopt/report_r1.log`、`report_r2.log`。两次运行前均清理 `/tmp/tileops_msprof_*`，单卡串行。

### 逐 case（run1 / run2）

| workload | t_op run1 | t_op run2 | 中位 | MBU(MU)% | MFU% | chain | locate | fold | 基线 t_op | 相对基线 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama-8b-b16-n4 | 82.01 | 88.10 | 85.06 | 6.26 / 5.82 | 32.6 / 30.4 | 7.19 | 23.94 | 50.88 | 132.7 | −35.9% |
| llama-8b-b17-n8 | 83.50 | 83.87 | 83.69 | 6.53 / 6.50 | 34.1 / 33.9 | 9.88 | 23.62 | 49.99 | 139.2 | −39.9% |
| qwen3-235b-eagle-n5 | 117.67 | 116.92 | 117.30 | 10.33 / 10.40 | 53.9 / 54.2 | 9.92 | 26.53 | 81.22 | 355.8 | **−67.0%** |
| ds-v3-mtp-n3 | 149.32 | 149.51 | 149.42 | 13.85 / 13.84 | 72.3 / 72.2 | 11.71 | 46.59 | 91.02 | 345.4 | **−56.7%** |
| ds-v3-mtp-n1 | 141.35 | 141.16 | 141.26 | 14.63 / 14.65 | 76.4 / 76.5 | 8.67 | 46.11 | 86.57 | 314.8 | −55.1% |
| llama-8b-b64-n4 | 170.01 | 170.35 | 170.18 | 12.07 / 12.05 | 63.0 / 62.9 | 13.50 | 45.82 | 110.69 | 394.5 | −56.9% |
| llama2-7b-b256-n1 | 207.85 | 208.38 | 208.12 | 9.86 / 9.83 | 51.4 / 51.3 | 17.79 | 90.09 | 99.97 | 401.5 | −48.2% |

- `chain / locate / fold` 列为 run1 的 `min / median / max` per-launch（三段同名 `main_kernel`），三者相加 = 该次 `t_op_us`。
- 与调度期望一致：n3 149.3/149.5（≈148）、qwen3 117.7/116.9（≈117）、n1 141.4/141.2（≈140）、b64 170.0/170.4（≈172）、b256 207.9/208.4（≈208）、b16 82.0/88.1（≈81，小 shape ±5% 噪声）、b17 83.5/83.9（≈85）。
- MFU 验收 7/7 仍为 `failed`（与采纳前相同：`class=memory`，MFU 被 HBM 带宽钉在 AI/balance ≈ 5.2% 上限，报告自身标注 `report-underreports: use t_op_us`）；**`invalid`/`blocked` 均为 0**，`profiler_valid=true` 7/7。
- **回退判定：无回退**。相对采纳前生产基线（132.7/139.2/355.8/345.4/314.8/394.5/401.5）全部下降；相对 Stage 4 final（81.35/85.01/117.00/148.22/139.97/171.66/207.71，同一 sha 的注入式生产 report）偏差 +4.6%/−1.6%/+0.3%/+0.8%/+0.9%/−0.9%/+0.2%，均在噪声内。

## perf_records.jsonl 回写

`perf_records.jsonl` 追加 **14 行**（7 case × 2 次采纳运行），每行由对应 `run.json` 直接生成（不手抄）：

- `round=5`、`candidate_id="round4_final"`、`phase="merged"`（每个 workload 的 `final` 槽位按 gate 契约只允许一条，已由同一 sha `5978c174…` 的采纳前生产测量占用 ⇒ 采纳运行记在 `merged`）
- `production_report=true`、`adoption_run=<run-id>`、`kept_for_delivery="reports/tileops/<run-id>/"`、`report_status="passed"`、`invalid_cases=0`
- `artifact_path` = 生效文件路径，`artifact_sha256` = `5978c174…`；附 `stage_breakdown_us` 与 `mbu_percent` / `mfu_percent`

回写后 `statectl gate 4` 仍为 `pass=True`（84 → 98 行，append-only，未改写既有行）。

## 环境

`TMPDIR=/workspace`、`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-chain4`、单卡；运行前后清理 `/tmp/tileops_msprof_*`；`/workspace/TileOPs-ascend950` 未触碰。
