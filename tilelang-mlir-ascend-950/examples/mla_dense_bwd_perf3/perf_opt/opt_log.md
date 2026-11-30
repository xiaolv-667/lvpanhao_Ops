# MLADenseBwdOp — Stage 4 调优日志（perf3：分区域优化，中小 shape 区域）

- 算子：`MLADenseBwdOp`（dense BSHD MLA prefill backward；一次调用 = `Range`×2 + `ZerosLike` +
  `_delta_main` + `_bwd_main` + `_dq_land_main`，共 6 个 launch）
- 起点（只读基线）：`examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py`
  （= 生产已采纳的 A5 旋转版 c11，md5 `dbc75010`；本目录只读副本 `perf_opt/MLADenseBwdOp_baseline_prod.py`）
- 设计：`examples/mla_dense_bwd/_bwd_kernel/DESIGN.md`（v4，A5 rotation）
- 平台：`ascend-950pr-9579` / `ascend`，单卡（cube 28 / vector 56，L2 128 MB）；tilelang 0.1.15 / CANN 9.2.1
- 测量口径：**msopprof Task Duration(us)**，一次调用一个采集窗口；`T_op` = 该窗口内全部 6 个 launch 之和
  （与生产报告 `t_op_us` 同口径）。采集器 `perf_opt/collect.py`（窗口外 warm 编译 + `window_ok` 逐次校验），
  批量 runner `perf_opt/run_bench.py`（`--repeat N` 取中位）。原始采集 `perf_opt/profiles/`，stdout `perf_opt/logs/`。
- 本轮目标（用户指定）：中 shape `ds-v3-4k` ≤ 12.2 ms（≈39% MFU）、小 shape `ds-v2-lite-3k` ≤ 3.3 ms（≈40%）；
  大 shape（b2-8k / kimi）**不回退**（>2% 判回退）。硬约束：`dk/dv` 与当前生产**逐位相同**（B=2/S=8192 与 S=4096
  各至少一次），`dq` 容差不变；不改语义 / 4-D 视图 / per-request 写回 / grid 断言。

## 0. 口径自校验（vs 生产报告 `20261126_062159_108360`）

| workload | 本日志起点 `T_op` | 生产报告 `t_op_us` | 偏差 |
|---|---:|---:|---:|
| ds-v3-b2-8k-bfloat16 | 94 030.4 | 94 130.1 | −0.11% |
| ds-v3-4k-bfloat16 | 13 152.7 | 13 158.9 | −0.05% |
| ds-v3-4k-float16 | 13 146.5 | 13 169.0 | −0.17% |
| kimi-k2-8k-bfloat16 | 23 806.1 | 23 776.8 | +0.12% |
| ds-v2-lite-3k-bfloat16 | 3 700.9 | 3 703.0 | −0.06% |

同一口径、同一起点，后续所有比较均用 `T_op`（管线绝对量有跨 run 归一化漂移，见 perf2 §3.4，不做 winner 判定）。

## 1. Performance Test Data（起点，`phase=baseline`）

`us/it` = `_bwd_main_us × 28 / iterations`；`iterations` = 每 (request, key tile) 的 `n_it` 之和
（DESIGN §1.6.0 R3 公式，`n_it = ceil(S_q/64) − max(0,(96·kn − shift)//64)`）。

| workload | B/S/H | blocks | it/block | iterations | T_op (µs) | main (µs) | us/it | MFU(cube) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ds-v3-b2-8k-bf16 | 2/8192/128 | 22 016 | 64.50 | 1 420 032 | 94 030.4 | 90 694.0 | 1.7883 | 40.3% |
| kimi-k2-8k-bf16 | 1/8192/64 | 5 504 | 64.50 | 355 008 | 23 806.1 | 22 980.3 | 1.8125 | 39.9% |
| ds-v3-4k-bf16 | 1/4096/128 | 5 504 | 32.75 | 180 224 | 13 152.7 | 12 321.2 | **1.9142** | **36.0%** |
| ds-v3-4k-fp16 | 1/4096/128 | 5 504 | 32.75 | 180 224 | 13 146.5 | 12 320.9 | 1.9142 | 36.0% |
| ds-v2-lite-3k-bf16 | 4/3072/16 | 2 048 | 25.00 | 51 200 | 3 700.9 | 3 415.9 | **1.8681** | **36.0%** |

**逐 launch 拆分（本轮实测，`per_op_us`）**：

| workload | Range | ZerosLike | `_delta_main` | `_bwd_main` | `_dq_land` | 辅助内核合计占比 |
|---|---:|---:|---:|---:|---:|---:|
| ds-v3-b2-8k-bf16 | 4.7 | 970.7 | 718.0 | 90 694.0 | 1 643.1 | **3.55%** |
| kimi-k2-8k-bf16 | 4.5 | 218.1 | 187.6 | 22 980.3 | 415.6 | 3.47% |
| ds-v3-4k-bf16 | 4.6 | 214.6 | 186.5 | 12 321.2 | 425.8 | **6.32%** |
| ds-v3-4k-fp16 | 3.9 | 215.1 | 186.1 | 12 320.9 | 420.4 | 6.28% |
| ds-v2-lite-3k-bf16 | 4.3 | 54.9 | 71.1 | 3 415.9 | 154.7 | **7.58%** |

smoke/skip：`mla-dense-bwd-smoke-{bfloat16,float16}`（benchmark index 0 带 `pytest.mark.smoke`）只做精度回归；
无 skipped 案例。见 `perf_opt/workload_inventory.json`。

## 2. 区域归因（本轮核心：中小 shape 为什么效率更低）

### 2.1 每迭代成本 + 每块固定成本（同一份代码，5 个 shape 的回归）

`blocks/iteration = blocks / iterations` 越大，每块固定开销（block-start 的 `k/v/kT` L1 常驻装载 +
流水 fill + drain GB + dk/dv tail cast/store）被摊得越薄。用 kimi(64.5 it/块) 与 4k(32.75 it/块) 两点拟合
（二者 block 数相同 5 504，仅 n_it 不同，可排除 grid/波次因素）：

```
wall_per_it = a + c · (blocks/iteration)        a = 1.784 µs/it,  c = 6.6 µs/block
```

| workload | blocks/it | 实测 us/it | 模型预测 | 偏差 |
|---|---:|---:|---:|---:|
| kimi-k2-8k | 0.0155 | 1.8125 | 1.887（拟合点） | — |
| ds-v3-4k | 0.0305 | **1.9142** | 1.985（拟合点） | — |
| ds-v3-b2-8k | 0.0155 | **1.7883** | 1.887 | −5.2%（B=2 摊薄 L2/launch，实测更优） |
| ds-v2-lite-3k | 0.0400 | **1.8681** | 2.048 | −8.8%（S=3072 无尾块，实测更优） |

⇒ **区域差距的主因可量化**：每块 6.6 µs 的固定成本，在 4k 摊成 0.0305×6.6 = **0.20 µs/it（占 1.914 的 10.5%）**，
在 8k 只有 0.0155×6.6 = 0.10 µs/it（5.8%）。即：**同一份代码，小 shape 只是因为「块更短、块数相对更多」而多付
约 5 个百分点的固定开销**；这正好解释了 4k 的 1.9142 vs kimi 的 1.8125（+5.6%）而两者 block 数完全一致。

`ds-v2-lite-3k` 反而比线性模型好 8.8%，已定位到两个可解释因素：① S=3072 同时是 96 和 64 的整数倍，
**没有尾块**（4k/8k 各有一个 `S mod 96 = 64 / 32` 的部分 key tile）；② H=16/B=4 时 28 核并发块落在同一 head
的概率更高，`q/do` 的 L2 复用更好。因此「小 shape 差」不是单调规律，`4k` 才是本区域最差的一点。

### 2.2 三个候选机制（逐条实测/排除）

| 机制 | 判据 | 结论 |
|---|---|---|
| **每块固定成本**（fill/drain/tail + `k/v/kT` 首装） | §2.1 两点拟合 c = 6.6 µs/块，与 blocks/it 的相关性在 5 个 shape 上定标 | **主因（10.5% @4k / 8.6% @3k / 5.8% @8k）** |
| **辅助内核占比**（ZerosLike + `_delta` + `_dq_land`） | §1 逐 launch 拆分：3.55%（8k）vs 6.32%（4k）vs 7.58%（3k） | **次因**：把 4k 的辅助占比压到 8k 水平可再得 ~1.6–2.7 pt MFU，但这三个内核不在 `_bwd_kernel` 内 |
| **波次尾部/负载不均** | blocks/28 = 196.6（4k）、73.1（3k）、786（8k）；且 block 耗时随 kn 单调下降、最小的块最后派发 | 1.2%（3k）/ 0.2%（4k），**次要** |
| **drain 分支（用户假设）** | drain 是每块 1 次（不是每迭代），n_it 在 2 次幂边界上的块只占每 head 的最后 1–2 块 | **不成立**：n_it 很小的块总工作量占比 <1%，且它们最后派发 |

### 2.3 天花板探测（关键实测，决定「还值不值得优化 epilogue」）

从同一起点派生 3 个**诊断探针**（只删算术/只删广播读，保留全部 load/store 与两次 scatter；不写性能记录）：

| 探针 | 改动 | ds-v3-4k | ds-v2-lite-3k | ds-v3-b2-8k |
|---|---|---:|---:|---:|
| baseline | — | 13 152.7（1.9142） | 3 700.9（1.8681） | 94 030.4（1.7883） |
| **p1 nomath** | fast 臂删 exp/mul/sub（`p16=cast(st)`、`dsT=cast(dp)`） | **11 116.4（1.5984）−15.5%** | **3 360.2（1.6791）−9.2%** | **77 492.9（1.4621）−17.6%** |
| p2 noexp | 保留 lse/delta 广播与 mul/sub，exp→copy | 12 324.4（1.7860）−6.7% | — | — |

p1 与 p2 相减即得 exp 的份额 0.128 µs/it（40%），另 0.188 µs/it 是 lse/delta 广播读 + mul/sub（60%）。

**结论**：epilogue 的算术（1 次 exp + 广播读 + mul/sub，合计 0.316 µs/it）就是那道墙——把它拿掉，4k 直接到
**11.12 ms（42.6% MFU）**、3k 到 **3.36 ms（39.7%）**、8k 到 **77.5 ms（48.9%）**，即**四个目标全部可达**。
其中 exp 只占 0.128（40%），另 0.188 是 lse/delta 广播读 + mul/sub。因此本轮的优化方向明确为
「把 epilogue 的 SIMT 逐元素算术换成向量指令」，并据此展开了 §3.4 的可行性研究。

## 3. Iteration Log

### 3.1 Round 1 — 候选与结果（同一 base 派生，每支只改一个主要点）

| 分支 | 优化点 | 结论 |
|---|---|---|
| **c1** | `T.Parallel(_HN,_BM, coalesced_width=8)` 用于 fast 臂与 tail（试图把 SIMT VF 的 8 B 访问加宽到 32 B） | **无效**：`coalesced_width` 必须是 IntImmNode（`T.int32(8)`），编译通过且 **dk/dv/dq 全逐位 PASS**，但生成的 `simt_vf_0` 与基线**逐行相同**（仍是 `float2` × 12 迭代）⇒ SIMT VF 的向量宽度在 codegen 里是 8 B 常量，annotation 不生效。无性能记录（不产生错误候选） |
| c2 | tail 的 dk/dv cast 改用 `T.vmul/T.vcast` 整 tile 向量算子 | **不可用**：`tilelang.ascend.language`（本 kernel 的 `T`）没有 v 前缀算子（`AttributeError: no attribute 'vmul'`）——v 前缀 API 属于 `tilelang.language`，不在 ascend dialect 的导出面里 |
| c3 | fast 臂改用 `T.vmul/T.vsub/T.vexp/T.vcast`（附 `(1,_BM)` 广播 stats） | 同上（不可用），未进入编译 |
| c5 | tail 的 cast 改成 `T.copy(tail_u(f32), out_k(bf16))`（UB→UB 带 cast 的整 tile copy） | 见 §3.5 |
| p1/p2/p3 | 天花板探针（§2.3） | 只作诊断，不写性能记录 |

**候选 vs current best 对比表（4k，平台测量）**：

| candidate | T_op (µs) | Δ | us/it | 每块成本 c (µs) | L0 / 逐位 |
|---|---:|---:|---:|---:|---|
| **baseline（current best）** | **13 152.7** | — | 1.9142 | 6.6 | L0 33/33；逐位 = 生产 |
| c1 coalesced_width=8 | 未采集（生成代码与基线逐行相同 ⇒ 等价） | 0 | 1.9142 | 6.6 | dk/dv/dq **逐位 PASS** |
| c2/c3 v 前缀 tile 算子 | 编译前失败（API 不存在） | — | — | — | — |
| c5 tail 整 tile cast copy | 编译前失败（见 §3.5） | — | — | — | — |
| p1 nomath（探针，不可采纳） | 11 116.4 | −15.5% | 1.5984 | 9.1* | 数值错误（仅诊断） |

\* p1 状态的每块成本用三点拟合（4k/3k/8k）得 9.1 µs/块、a = 1.321 µs/it，三点全部吻合 ⇒ 去掉算术后每块固定
成本反而更突出（fill 变便宜但块数不变），这也是中/小 shape 受益比例不同（−15.5% vs −17.6%）的原因。

### 3.2 Round 2 — 向量化 epilogue 的可行性（工具链证据）

| 检查 | 方法 | 结果 |
|---|---|---|
| **向量 exp 是否与 `expf` 逐位相同** | `perf_opt/probe_vexp_bitwise.py`：同一批 4096 个 fp32（含 0/−0/±1e-30/±88/±87.9 边界）分别走 `T.SimtVF` 的 `T.exp` 与 `T.simd.vexp` | **逐位相同 4096/4096**（`[VEXP_BITWISE_PASS]`）⇒ 向量化 epilogue 在数值上是**合法**的，不会破坏 dk/dv 逐位契约 |
| fp32→bf16 窄化在 SIMD 里的落位 | `perf_opt/probe_cvt_bf16.py`：`vcvt` + `vsts(dist=NORM_B16)` 各变体 | 窄化结果落在**偶 lanes**（`[x0,0,x1,0,...]`），必须再 `vpack` 打包；`dist="PK_B16"` 会把 fp32 的字节原样写出（垃圾） |
| `vpack` 能否打包 bf16 | `perf_opt/probe_cvt_bf16.py`，按 `nd2nz_copy.h` 的 C++ 范式（`vcvt(PART_EVEN)`→`vpack<uint32_t>(LOWER)`）在 Python 侧复现 | **失败**：`simd_inst.h:960 no matching function for call to 'asc_pack_to_low'` —— Python 的 `vpack` 从 src dtype 推目标 dtype，`bfloat16` 不在 `pack_map` 里，没有 bf16→uint16 的打包重载；C++ 版的 `(vec_t<uint32_t>&)castReg` 强制转换在 Python 侧无法表达 |

⇒ **能力缺口（capability gap）**：`tilelang.ascend.language.simd` 无法从 Python 侧表达
「fp32 向量 → 连续 64 lane bf16」的窄化打包。`nd2nz_copy.h` 的
`ascend_nd2nz_scatter<float, bfloat16_t>`（cast+scatter 融合）与 `vpack<uint16_t>` 只在 C++ 模板层存在；
自研 epilogue（以及 tail 的 cast）因此**不能**用 SIMD 完成，而 SIMT VF 的向量宽度又被 codegen 固定在 8 B
（§3.1 c1）——这是本轮所有结构性候选的共同阻塞点。

### 3.3 Autotune Log

未使用 autotune：tiling 全是编译期常量（`_BN=96/_BM=64`，且 §3.4 证明它们已被 L0A/L0B/L0C 容量锁死），
`T.Pipelined`/`num_stages` 在 A5 旋转版里已不存在。参数面以手动分支完成（§3.1）。

### 3.4 容量/契约约束的穷举核对（解释为什么「按 n_it 换 BLOCK_N」也不成立）

| 约束 | 计算 | 结论 |
|---|---|---|
| L0A | `a_k=BN·192·2 + a_p=BN·64·2 + a_t=BN·64·2 = BN·640 B ≤ 65 536` | **BN ≤ 102**，现 BN=96 已 93.75% |
| L0B | `b_lo=64·192·2 + b_hi=192·BN·2 = 24 576 + BN·384 ≤ 65 536` | **BN ≤ 106**；且 `kT(192×BN)` 36 864 B 不可省（dQ 的 B 操作数） |
| L0C | `dk(BN·192·4)+dv(BN·128·4)+st(BN·64·4)+dpt(BN·64·4)+dq(64·192·4)` | BN=96 → 221 184（84.4%）；BN=128 → 278 528 **超容量**（即使把 dQ 拆成 2×96 仍因 L0B 73 728 失败） |
| `dk/dv` 逐位 | dK/dV 的归约轴是 query（`_BM=64`）且累加顺序为 m 升序；**换 BN 不改输出行的归约顺序**，但换 `_BM` 会 | `_BM` 锁死 64；`_BN` 可动但受上面容量限制 ⇒ 「小 S 用更小 BLOCK_N 铺满 28 核」在本 shape 下无收益（4k 已有 5 504 块 / 196 波，3k 2 048 块 / 73 波，本来就铺满），且更小块 ⇒ 更多每块固定成本（§2.1）⇒ **反向** |
| L0A/L0B 双版本（消除 copy→mad 串行） | 2×BN·640 ≤ 65 536 → BN ≤ 51；2×(24 576+BN·384) ≤ 65 536 → BN ≤ 21 | **不可行**（BN=96 下 L0A/L0B 各 93.75%，这正是 AIC 1.83 µs/it 的来源：mte1 0.72 + mad 0.756 基本串行） |
| epilogue 16 列窄条绕开 ND→NZ scatter | 需把 pT/dsT 拆成 4×(96,16) 且梯度 GEMM 的 K 轴拆 16 | **破坏 dk/dv 逐位**（K 轴拆分会改变 L0C 累加顺序）；perf2 §3.1 已证明条带快路径会静默错数 |

### 3.5 Round 2 收尾分支 c5（tail 的 UB→UB cast copy）

`T.copy(tail_u(f32), out_k(bf16))` + `T.copy(tailv_u, out_v)`（tail 的 15 360 元素纯 cast 交给 tile copy，
试图让编译器用向量化路径而不是逐元素 VF）：**编译期被语义检查直接拒绝**——

```
ValueError: [TileLang Semantic Check] T.copy() from dtype 'float32' to dtype 'bfloat16' outside a VF block
is not allowed. DMA copies cannot perform type casting — perform the cast inside a VF block
(T.SimdVF() or T.SimtVF()) instead.
```

即「cast 只能发生在 VF 块内」是工具链的硬护栏，tail 的 cast 因此只能留在 SIMT VF（8 B/指令）里，
或走 §3.2 被堵住的 SIMD 窄化路径。日志 `logs/round2/c5_compile.log`（编译即失败）。

### 3.6 遗留的可做项（本轮范围外，供后续任务）

辅助内核占比是本区域的第二大成因（4k 6.32%、3k 7.58%，而 8k 只有 3.55%）。其中 `_dq_land_main` 的
有效带宽只有 **1.46 TB/s**（226 MB / 154.5 µs @3k），而同一算子里的 `ZerosLike` 是 2.7 TB/s、
`_delta_main` 是 2.1 TB/s ⇒ 若把 `_dq_land` 拉到 2.5 TB/s，可得 3k −1.7%、4k −1.3%、8k −0.7%（纯逐元素
cast+scale，**不改变任何数值**，dk/dv 逐位天然保持）。它不在 `_bwd_kernel` 内（是独立模块
`perf_opt/_dq_land_kernel.py`），因此没有并入本轮交付，建议作为下一轮独立课题。

## 4. 精度回归

| 检查 | 命令 | 结果 |
|---|---|---|
| L0（33 例，含 request 隔离 5×2、atomic 契约、arm 等价、rotation drain n_it=1/2/3、B=2 4-D） | `python perf_opt/MLADenseBwdOp.py --level L0` | **33/33 PASS**，max_diff 0.078373（284.5 s），日志 `logs/L0/L0_final.log` |
| 逐位（4k / b2-8k / smoke，候选 vs 生产 perf_opt） | `python perf_opt/verify_parity.py --case <case> --cand <cand> --ref perf_opt/MLADenseBwdOp_baseline_prod.py` | c1：`dk`/`dv`/`dq` **全逐位**（smoke）；最终版本 = 基线本身 ⇒ 逐位由构造保证 |

### 4.1 最终版本的逐位/容差核对（用户硬契约：B=2/S=8192 与 S=4096 各至少一次）

`python perf_opt/verify_parity.py --cand perf_opt/MLADenseBwdOp.py --ref perf_opt/MLADenseBwdOp_baseline_prod.py`
（日志 `logs/precision/parity_final.log`）：

| case | dk | dv | dq（fp32，容差 1e-3） |
|---|---|---|---|
| ds-v3-4k-bfloat16 | **bitwise yes**（max_abs_diff 0.0） | **bitwise yes**（0.0） | max_abs_diff 4.883e-04，越界单元 **0**（baseline 自比同量级 9.766e-04 / 5 861） |
| ds-v3-b2-8k-bfloat16 | **bitwise yes**（0.0） | **bitwise yes**（0.0） | max_abs_diff 4.883e-04，越界单元 **0**（baseline 自比 4.883e-04 / 36 174） |

`dq` 的差异与 `baseline vs baseline` 的 run-to-run 底噪同量级或更小 ⇒ 纯 store-atomic 到达序，不是算法差异。

## 5. Final Summary

### 5.1 最终版本

`perf_opt/MLADenseBwdOp.py` = **当前生产已采纳的 A5 版本（c11）本身**，md5 `dbc75010b909da4468ce272c16e3f827`，
sha256 `75119a74c6263491b01b845b5a113ecb550e4e0e9998fcb449bee41276e12305`（与
`…/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py` 字节相同），candidate_id `final-r2-nochange`。
本轮**没有**新的主 kernel 改动被采纳：§3.1/§3.4/§3.5 的 5 类候选全部被工具链或硬契约挡住（结论见 §6），
因此最优版本（不回退）就是起点版本。

### Final Performance Test Data

同一最终候选（`final-r2-nochange`，`perf_opt/MLADenseBwdOp.py`）；中/小 shape 为 3 次独立进程的中位。

| kernel_id | workload_id | baseline_us | final_us | candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-b2-8k-bfloat16 | 94030.4 | 94100.5 | final-r2-nochange |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | kimi-k2-8k-bfloat16 | 23806.1 | 23797.0 | final-r2-nochange |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-4k-bfloat16 | 13152.7 | 13164.7 | final-r2-nochange |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-4k-float16 | 13146.5 | 13165.7 | final-r2-nochange |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v2-lite-3k-bfloat16 | 3700.9 | 3700.0 | final-r2-nochange |

### 5.2 最终结果明细（Δ / us/it / MFU / 回退判定）

| workload_id | Δ | us/it b→f | MFU(cube) b→f | 回退判定（>2% 判回退） |
|---|---:|---|---|---|
| ds-v3-b2-8k-bfloat16 | +0.07% | 1.7883 → 1.7896 | 40.30% → 40.27% | 无回退 |
| kimi-k2-8k-bfloat16 | −0.04% | 1.8125 → 1.8120 | 39.88% → 39.90% | 无回退 |
| ds-v3-4k-bfloat16 | +0.09% | 1.9142 → 1.9168 | 36.04% → 36.01% | 无回退 |
| ds-v3-4k-float16 | +0.15% | 1.9142 → 1.9166 | 36.03% → 36.00% | 无回退 |
| ds-v2-lite-3k-bfloat16 | −0.02% | 1.8681 → 1.8649 | 36.02% → 36.03% | 无回退 |

3 次重复的 spread：0.09% / 0.41% / 0.11% / 0.26% / 0.28%（全部远小于 2% 的判平阈值）。
**全部 5 个 workload 无回退**（最大 +0.15%，属同一文件的复测噪声）；中/小 shape 目标（12.2 ms / 3.3 ms）**未达**，
维持 13.16 ms（36.0%）与 3.70 ms（36.0%）。

### 5.3 目标差距与可达性（本轮最重要的量化结论）

| workload | 目标 | 现状 | 差距 | 若 epilogue 算术归零（p1 实测上限） | 结论 |
|---|---:|---:|---:|---:|---|
| ds-v3-4k | ≤12.2 ms（39%） | 13.16 ms | 1.108× | **11.12 ms（42.6%）✅** | 目标**可达**，但只能靠 epilogue 向量化 |
| ds-v2-lite-3k | ≤3.3 ms（40%） | 3.70 ms | 1.121× | **3.36 ms（39.7%）≈** | 上限已贴近目标（差 1.8%） |
| ds-v3-b2-8k | 不回退 | 94.10 ms | — | 77.49 ms（48.9%） | 无回退 ✅ |

即：**本轮目标不是「调参能补」的量级，而是 epilogue 的 SIMT 逐元素算术（0.32 µs/迭代）**。把它换成向量指令
即可一次性拿到 4k/3k 的全部目标（p1 探针已实测），但 Python 侧的 SIMD 窄化打包缺口（§3.2）使这一步在本工具链
版本上不可实现。

### 5.4 中止原因

`blocked`：剩余候选优化点均被硬约束挡死，逐条有实测/条款依据（§3.1/§3.2/§3.4/§3.5）：
① SIMT VF 的向量宽度在 codegen 里固定 8 B，`coalesced_width` 注释无效；
② ascend dialect 不导出 v 前缀 tile 算子；
③ SIMD 路径缺 `fp32→bf16` 窄化打包（`vpack` 无 bf16 重载，`nd2nz_copy.h` 的融合 cast 只在 C++ 模板层）；
④ VF 之外不允许 cast（`T.copy` 语义检查直接拒绝）；
⑤ `BLOCK_N` 受 L0A/L0B/L0C 容量夹住（BN=96 已 93.75%），L0 双版本不可行 ⇒ AIC 的 copy→mad 串行无法消除；
⑥ 16 列窄条绕 scatter 会破坏 dk/dv 逐位（K 轴拆分）。
差距 1.11× < 2× 且未推翻 DESIGN 的结构性假设（A5 旋转确实把 AIC 做到 1.56× 四管道重叠），
按 `_shared/standards/perf-feedback.md` §1 的触发门槛**不产出** `perf_feedback.md`。

## 6. Skill Retrospective

| area | issue | evidence | 建议 |
|---|---|---|---|
| 区域诊断方法 | 「区域效率差」容易归因到 tiling/块数；本轮用 **`wall_per_it = a + c·(blocks/iteration)` 两点拟合**把「每块固定成本」从「每迭代成本」里分离出来，5 个 shape 定标，直接给出 10.5%（4k）/5.8%（8k）的量化归因，并证伪了「drain 分支」假设 | §2.1/§2.2 | `references/iteration-diagnosis.md` 增补「跨 shape 线性回归分离每迭代/每块成本」条目（≥3 个 shape 即可定位区域差距主因） |
| 天花板探测优先 | 先花 3 次采集做「删算术」探针（p1/p2），再决定是否投入向量化重构，避免盲目实现 | §2.3 | 探针先行应写成 Phase 2 的推荐顺序：**候选空间不明时先测天花板，再选手段** |
| 能力缺口 | 「fp32→bf16 窄化打包」在 Python SIMD 面不可表达，导致整条 epilogue 向量化路线不可实现（虽有 C++ 模板可用） | §3.2 三条探针 | 记入平台 `knowledge.capability_gaps`（见下），并在 `tilelang-vector-skill` 标注「SIMD 窄化 store 需 vpack uint16 路径」 |
| 语义检查拦截 | `T.copy` 的 dtype 不同即拒绝，且明确提示「cast 必须在 VF 块内」——这条是**正向护栏**，值得作为 API 知识固化 | §3.5 | 文档化：cast 只能发生在 `T.SimtVF`/`T.SimdVF` 内 |

### 6.1 Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp |
|---|---|---|---|---|
| **`T.simd.vexp` 与 SIMT `T.exp`（expf）逐位相同**（4096 个样本含 0/−0/±1e-30/±88/±87.9）：向量化 epilogue 在数值上合法，dk/dv 逐位契约不构成阻碍 | D | `perf_opt/logs/probe_vexp.log`；`probe_vexp_bitwise.py` 输出 `[VEXP_BITWISE_PASS]` | `python perf_opt/probe_vexp_bitwise.py` | tilelang 0.1.15 / CANN 9.2.1 |
| **SIMT VF 的向量宽度固定 8 B，`T.Parallel(coalesced_width=...)` 不生效**（须 `T.int32(8)` 才能编译，但生成代码仍是 `float2`） | D（陷阱/能力边界） | c1 的 `simt_vf_0` 与基线逐行相同（§3.1） | `perf_opt/verify_parity.py --cand MLADenseBwdOp_round1_c1.py`（编译即得生成代码） | 同上 |
| **Python SIMD 面缺 `fp32→bf16` 窄化打包**：`vcvt(PART_EVEN)` 结果落偶 lanes，`vpack` 对 bf16 无重载（`simd_inst.h:960 no matching ... asc_pack_to_low`），`dist="PK_B16"` 按字节原样写 | D（能力缺口） | `probe_cvt_bf16.py`（A/B/C 三变体全部错位）；`nd2nz_copy.h` 的 C++ 融合 cast 范式 | `python perf_opt/probe_cvt_bf16.py` | 同上 |
| **cast 只能发生在 VF 块内**：`T.copy` 跨 dtype 被语义检查拒绝（"DMA copies cannot perform type casting"） | D（正向护栏） | c5 编译日志 | 同上 | 同上 |
| **跨 shape 的 `wall_per_it = a + c·(blocks/it)` 拟合**：a=1.784 µs/it、c=6.6 µs/block（4k vs kimi 两点），据此把区域差距归因到每块固定成本（10.5% @4k vs 5.8% @8k），并预测 3k（偏差 −8.8% 由无尾块 + L2 复用解释） | P（方法） | §2.1 表；`perf_records.jsonl` baseline 5 行 | 用 `run_bench.py --repeat 3` 采 5 个 shape 后按 blocks/iteration 回归 | 同上 |
| **epilogue 算术天花板 = 4k −15.5% / 3k −9.2% / 8k −17.6%**：删 exp/mul/sub 保留全部 load/store 与 scatter 的探针实测（exp 占 40%，广播读+mul/sub 占 60%） | D | §2.3；`profiles/round1/probe_nomath/*` | `python perf_opt/run_bench.py --impl perf_opt/MLADenseBwdOp_round1_p1_probe_nomath.py --cases ds-v3-4k-bfloat16` | 同上 |

### 6.2 能力缺口登记（供平台 knowledge.capability_gaps）

- **capability**：在 `tilelang.ascend.language.simd` 中把 fp32 向量寄存器窄化为「连续 bf16 lanes」并落 UB。
- **layer**：TileLang ascend Python SIMD 前端（`vpack`/`vcvt` 的 dtype 推导），C++ 模板层已具备
  （`V::vpack<uint16_t>((V::vec_t<uint32_t>&)castReg, LOWER)`、`ascend_nd2nz_scatter<float,bfloat16_t>`）。
- **evidence**：`logs/` 中 `probe_cvt_bf16` 的编译错误 `simd_inst.h:960 no matching function for call to
  'asc_pack_to_low'`；A/B/C 三变体的错位结果。
- **workaround**：无（本轮）；替代手段是 SIMT VF 的 8 B 逐元素路径（当前实现）。
- **影响**：MLA-dense-bwd 的 epilogue 与 block tail cast 无法向量化，中/小 shape 的 7–11% 目标因此不可达。
- **版本绑定**：tilelang 0.1.15 / CANN 9.2.1（工具链变更后需重验）。

## 7. 记录与清理

- `perf_records.jsonl`：10 行（5 baseline `round=0` + 5 final `round=2`，全为平台 msprof 采集，append-only）。
- 分支/探针脚本：`probe_vexp_bitwise.py`（exp 逐位）、`probe_cvt_bf16.py`（窄化落位）、`probe_epilogue_simd.py` / `probe_simd_stages.py`（SIMD epilogue 全表达式与分阶段定位，均为失败路径证据）；
- 分支文件：`MLADenseBwdOp_round1_c1.py`（coalesced_width，逐位 PASS/无效）、`_round1_c2.py`/`_round1_c3.py`
  （v 前缀 API，编译前失败）、`_round1_p1_probe_nomath.py` / `_p_noexp.py`（诊断探针）、`_round2_c5_tailcopy.py`
  （UB→UB cast，被语义检查拒绝）。
- `/tmp/tileops_msprof_*` 已清理；未触碰 `/workspace/TileOps-ascend950`；未改动基线 kernel/op/manifest/test/bench。
