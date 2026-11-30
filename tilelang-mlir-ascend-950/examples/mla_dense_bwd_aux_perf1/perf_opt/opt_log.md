# MLADenseBwdOp — Stage 4 调优日志（aux：辅助 launch 区 / 消 ZerosLike）

- 算子：`MLADenseBwdOp`（dense BSHD MLA prefill backward）。一次调用 = `Range`×2 + `ZerosLike` +
  `_delta_main` + `_bwd_main` + `_dq_land_main`，共 6 个 launch。
- 起点（只读基线）：`examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/`
  （`_bwd_kernel.py` sha256 `cc5e7db1…`＝生产已采纳的 SIMD-epilogue 版；`_delta_kernel.py` sha256
  `c5d68c5b…`；`_dq_land_kernel.py` sha256 `cfa2cd35…`）。本目录只读副本
  `perf_opt/MLADenseBwdOp_baseline_prod.py`（同 sha）。
- 设计：`examples/mla_dense_bwd/_bwd_kernel/DESIGN.md`（v4 A5 rotation）＋ 三个辅助 launch 各自的 DESIGN。
- 平台：`ascend-950pr-9579` / `ascend`，单卡（cube 28 / vector 56，UB 248 KB，L1 512 KB，L2 128 MB，
  HBM 标称 1.6 TB/s、实测 1.424 TB/s 读+写）；tilelang 0.1.15 / CANN 9.2.1。
- 测量口径：**msopprof `Task Duration(us)`**，一次调用一个采集窗口；`T_op` = 该窗口内**全部 launch 之和**
  （与生产报告 `t_op_us` 同口径）。采集器 `perf_opt/collect.py`（窗口外 warm 编译 + `window_ok` 逐次校验），
  批量 runner `perf_opt/run_bench.py --repeat N`（中位），批量脚本 `perf_opt/run_batch.sh`。原始采集
  `perf_opt/profiles/`，stdout `perf_opt/logs/`。
- 本轮任务（用户给定）：**只动辅助 launch 区**——(1) 消掉 `ZerosLike`（让 `_bwd_main` 对每行块的
  首个 KV 块写非原子、其余原子加）；(2) 尽量把 `_delta` 合进 `_bwd_main`；(3) `_dq_land` 不动。
- 硬契约：`dk/dv` 与当前生产**逐位相同**（B=2/S=8192 与 S=4096 各一次）；`dq` 与"先清零再全原子加"
  **逐位等价**；L0 33/33、L1 8/8；4-D 视图 / per-request 写回 / grid 断言不变。

## 0. 结论先行（一句话）

**三项全部不可采纳，最终交付与生产逐字节相同（无改动）。** 核心事实：用户方案里"首个写回的块写非原子、
其余原子加"在**跨 CTA** 意义下不成立——dq 的每个 (行块, head) 不是由一个 CTA 写一次，而是被
**1–86 个 CTA（8k 平均 43.3 个）**各写一次，且"首个写回"的 CTA 在 wall-clock 上**不是第一个到达**的
（8k 实测时序模型：晚 4.6–85.6 µs），于是它的普通 store 会**把先到的原子加结果整块覆盖**：
8k（B=2/S=8192，硬契约主 shape）dq 有 **85.43% 的 cell 越界（max_abs 1.352，ref |max| 3.594）**，
4k 有 **77.26%（max_abs 2.156，ref |max| 6.438）**；同时该方案**必然破坏**冻结的
P5 store-atomic 契约用例（L0-14 `store-atomic-prefilled` 12288/12288 不符）——这一条与时序无关，
**整族方案（任何让 kernel 自己初始化 `dq_acc` 的写法）在冻结测试集下都不可能通过**。
`_delta` 合并被数据流阻塞（delta 是全 key 轴归约，`_bwd_main` 的 CTA 只看到自己 96 个 key；
内联重算需多读 `o` 22.7 GB ≈ 12–15 ms，去换 0.715 ms）。`_dq_land` 已 1.506 TB/s（同口径地板 1.512），
按要求不动。辅助区三项实测有效带宽 **1.39–2.32 TB/s**，`ZerosLike` 1.67–1.88 TB/s 已在写-only 地板
（标称峰值 1.6 的 104–118%），**无法靠 tile/参数再快，只能靠语义消除，而语义消除需要跨 CTA 顺序或改契约**。

## 1. 现状：辅助区三项都已在地板，`ZerosLike` 是纯冗余写

### 1.1 逐 launch 字节账（`phase=baseline`，本任务复测；3 次独立进程中位，spread ≤0.28%）

| case | T_op µs | `_bwd_main` | `_delta` | `_dq_land` | `ZerosLike` | `Range`×1 | 辅助合计 | 占比 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ds-v3-b2-8k-bf16 | 77 308.9 | 73 971.7 | 720.4 | 1 645.3 | **967.0** | 4.6 | 3 332.6 | 4.31% |
| kimi-k2-8k-bf16 | 19 465.7 | 18 638.5 | 187.4 | 415.8 | **217.1** | 4.3 | 820.2 | 4.21% |
| ds-v3-4k-bf16 | 11 076.5 | 10 245.4 | 186.1 | 421.6 | **219.0** | 4.9 | 826.7 | 7.46% |
| ds-v3-4k-fp16 | 11 074.6 | 10 245.0 | 185.6 | 422.7 | **213.3** | 4.2 | 821.6 | 7.42% |
| ds-v2-lite-3k-bf16 | 3 342.6 | 3 054.2 | 71.0 | 154.8 | **57.9** | 4.7 | 283.7 | 8.49% |

与用户给出的生产报告（`20261126_182101`）逐项对比：T_op 差 +0.06%（8k）/ +0.2%（4k）/ +0.05%（kimi）/
−0.2%（3k），`ZerosLike` 差 +0.3%/+0.5%/+1.3%/−11%，`_dq_land` 差 +2.6%/+5.1%/+3.6%/+2.2%
（同文件同口径的批次间漂移，不影响任何结论）。

按"必须搬多少字节"折成有效带宽（`dq_acc = B·S_q·H·D_qk·4`，`delta` 读 `o`+`do`，`_dq_land` 读
`dq_acc` + 写 `dq`）：

| case | `ZerosLike` 字节 / 带宽 | `_delta` 字节 / 带宽 | `_dq_land` 字节 / 带宽 |
|---|---|---|---|
| ds-v3-b2-8k | 1 610.6 MB / **1.67 TB/s** | 1 073.7 MB / 1.49 TB/s | 2 415.9 MB / 1.47 TB/s |
| kimi-k2-8k | 402.7 MB / **1.85 TB/s** | 268.4 MB / 1.43 TB/s | 604.0 MB / 1.45 TB/s |
| ds-v3-4k | 402.7 MB / **1.84 / 1.89 TB/s** | 268.4 MB / 1.44 / 1.45 TB/s | 604.0 MB / 1.43 TB/s |
| ds-v2-lite-3k | 151.0 MB / **2.61 TB/s** | 100.7 MB / 1.42 TB/s | 226.5 MB / 1.46 TB/s |

同口径地板（本机已核验常数）：纯读 **1.528 TB/s**，"4 B 读 + 2 B 写" **1.512 TB/s**，写-only 标称峰值
**1.6 TB/s**。⇒ `_dq_land` 已贴地板（1.43–1.47，差 ≤5%，且必须看到全部累加完成 ⇒ 按要求不动）；
`_delta` 1.42–1.49 同在地板；`ZerosLike` **1.67–1.89 TB/s 已在写-only 地板（标称峰值的 104–118%）**，
只有 3k 的 2.61（151 MB 仅 1.18×L2，写命中 L2）例外——**它已无法再快，只剩"不做这次写"一条路**。
（本次实测也顺带更正了知识库里"ZerosLike 2.7 TB/s"的引用值，见 `CONST-950-zeroslike-write-bw`。）

### 1.2 dq 的归约结构：每个 (行块, head) 有 1–86 个写者

`_bwd_main` 的 grid 是 `(h, b, key-tile)`，`_BN=96`、`_BM=64`；causal 下第 `t` 个 key tile 的查询循环从
`loop_st(t)=floor(96t/64)` 开始、到 `loop_ed-1` 结束，因此行块 `m` 的 dq 由**所有 `loop_st(t) ≤ m` 的
CTA** 各原子加一次：

| case | key tiles | row blocks | 写者数 min…max | 平均 | 行块中写者>1 的比例 |
|---|---:|---:|---|---:|---|
| ds-v3-b2-8k / kimi-k2-8k | 86 | 128 | 1 … 86 | **43.3** | 127/128 |
| ds-v3-4k | 43 | 64 | 1 … 43 | 22.0 | 63/64 |
| ds-v2-lite-3k | 32 | 48 | 1 … 32 | 16.7 | 47/48 |

（只有行块 0 是单写者。）这张表就是本轮判定的根据：**"每行块的第一个 KV 块"不是一个 CTA 的第一次写回，
而是 43 个并发 CTA 中某个的第一次写回**，而并发 CTA 之间**没有任何顺序保证**。

## 2. Round 1 — 用户方案 c1：「首个写回块写非原子，其余原子加」

### 2.1 实现（`perf_opt/MLADenseBwdOp_r1_c1_firstwrite.py`，diff 共 4 行有效代码）

设备码/源码确认的谓词正是宏参数 `clear_prev`：写回发生在滞后半体的 `GB(k-1)`，写回行偏移
`(kq-1)*_BM`，而写回块的顺序是 `loop_st, loop_st+1, …, loop_ed-1`（半体 B 先写 `loop_st`，之后 A/B 交替
递增，drain 写 `loop_ed-1`），所以**"该 CTA 的第一次写回" ⟺ 写回块 == `loop_st` ⟺ `clear_prev`**。
（用户提示的"第一个写回的块是 `kq = loop_st+1`"指的是**循环计数器** `kq`，其写回索引为 `loop_st`；
两者一致，无需额外谓词。）c1 据此把写回拆成两条路径：

```python
if clear_prev:          # 本 CTA 对该 (b,h) 的第一次 dq 写回
    T.set_atomic_none()
    T.copy(dq_c, dq_acc[b, m0_p : m0_p + _BM, h, :])
else:
    T.set_atomic("add", "float32")
    T.copy(dq_c, dq_acc[b, m0_p : m0_p + _BM, h, :])
    T.set_atomic_none()
```

并把 `dq_acc` 的分配从 `torch.zeros` 改为 `torch.empty`（模块常量 `WRITES_FULL_DQ_ACC = True`，
harness 与集成切换块据此判断；launch 数 6 → 5）。

### 2.2 逐位结果：dq 结构性错误（4k 已判死）

`perf_opt/verify_parity.py --case ds-v3-4k-bfloat16`（同一进程、同一输入，log `logs/round1/parity_4k_c1.log`）：

| 比较 | 结果 |
|---|---|
| baseline vs baseline（run-to-run 地板）dk / dv | **逐位相同**（max_abs 0） |
| baseline vs baseline dq | 非逐位：6 485 cell 差、max_abs **4.883e-04**（原子到达顺序抖动，基线本身不可复现） |
| **c1 vs baseline** dk / dv | **逐位相同**（max_abs 0）⇒ 改动没有碰到 dk/dv |
| **c1 vs baseline** dq | **max_abs 2.156（ref \|max\| 6.438）、77 772 627 / 100 663 296 cell 越界 = 77.26%** |

同口径在**硬契约的另一个 case**（B=2 / S=8192，`logs/round1/parity_8k_c1.log`）：

| 比较 | 结果 |
|---|---|
| baseline vs baseline dq | 非逐位：38 561 cell 差、max_abs 9.766e-04 |
| **c1 vs baseline** dk / dv | **逐位相同**（max_abs 0） |
| **c1 vs baseline** dq | **max_abs 1.352（ref \|max\| 3.594）、343 975 320 / 402 653 184 cell 越界 = 85.43%** |

⇒ 不是"容差内漂移"，是**整块贡献被覆盖丢失**（比原子顺序抖动大 3–4 个数量级）。用户要求"先逐位再测
性能"，故该分支按规则**不进入性能竞争**。

### 2.3 契约结果：整族方案被冻结用例硬阻塞（与时序无关）

`L0-14 store-atomic-prefilled`（P5：**对调用方预填的缓冲做加，而不是覆盖**）在 c1 上直接失败：

```
[probe][FAIL] L0-14 store-atomic-prefilled -- Mismatched elements: 12288 / 12288 (100.0%)
              greatest absolute difference: 0.1445 ; greatest relative difference: inf
[probe][PASS] L0-14 store-atomic-zeroed
```

也就是说：**只要 kernel 自己"拥有"某个 dq 元素的初始化，就必然违反 P5 契约**（该用例预填 2.0 并期望
结果再 +2.0）。而 wrapper 的 `torch.zeros`（＝ `ZerosLike`）正是这条契约的另一半。
⇒ "消掉 ZerosLike"与"保持 P5 契约"**互斥**；要改只能改契约（测试 + wrapper + DESIGN），那是设计层改动，
不在 Stage 4 授权内（见 §3.4 的路由建议）。

### 2.4 机理：为什么"首个写回"的 CTA 在 wall-clock 上不是第一个

28 个核按 bid 顺序取 CTA。第 `t` 个 key tile 的 CTA 起始时间 ≈ `(Σ_{u<t} iters_u)/28`（单位＝一次
CTA 迭代，8k 的 1 it-unit ≈ **1.524 µs**），它在自己的第 `m − loop_st(t)` 次迭代写行块 `m`。
于是"首个写回"的 CTA（`t*`，`loop_st(t*) = m`）与最先进到达的竞争者（几乎总是 tile 0，它在第 `m` 次迭代写）：

| 行块 m | 首个写回的 tile | 该 store 时刻 | 最早竞争者 | 竞争者时刻 | 裕度（正＝store 更晚，会覆盖） |
|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 1.00 | — | — | 单写者，安全 |
| 1 | 1 | 5.57 | 0 | 1.00 | **+4.6 µs** |
| 3 | 2 | 10.11 | 0 | 3.00 | **+7.1 µs** |
| 7 | 5 | 23.36 | 0 | 7.00 | **+16.4 µs** |
| 63 | 42 | 147.25 | 0 | 63.00 | **+84.2 µs** |
| 64 | 43 | 149.57 | 0 | 64.00 | **+85.6 µs** |
| 127 | 85 | 199.07 | 0 | 127.00 | **+72.1 µs** |

⇒ 每一个多写者行块上，plain store 都落在**竞争者之后**（4.6–85.6 µs），它把先到的原子加结果整块覆盖。
4k 的裕度只有 +1.4…+4.9 µs、且 m=63 处为 −0.9 µs（方向随 shape 翻转），所以 4k 表现为**大面积丢失**
（77.26% cell），这与实测一致。"`x + 0 == x` 的舍入一致"这一步本身没错，错的是"谁是第一个"。

### 2.5 性能（信息性，不参与裁决）

`ZerosLike` 确实消失（launch 6 → 5），8k 的 T_op 与 launch 明细见 §5.3——它证明用户预估的 −964 µs
在"语义成立"的前提下是能拿到的；否定它的原因只有正确性。

## 3. Round 2 — 同族形态与 item 2/3 的收束（本轮的"候选 vs current best"决策表）

### 3.1 同族形态 c2「tile 0 做 seeder」：不测，同一契约阻塞

另一种写法是让**每个 (b,h) 的 key tile 0**（bid 最小、最先被派发）对所有行块写非原子、其余 CTA 原子加。
它的时序裕度在 8k 上更宽（tile 0 在每个行块都比别人早 `3.07t − 0.027t²` 个 it-unit），但在 4k/3k 上会翻转
（tile 0 的循环最长，行块越靠后越可能被后来的短循环 CTA 抢先）。更关键的是：它同样让 kernel 拥有初始化
⇒ **同样 100% 违反 L0-14-prefilled**（§2.3）。既然契约阻塞与时序无关且对整族成立，再编译一个变体不会
改变结论，故不测（省一次编译 + 采集）。

### 3.2 item 2：把 `_delta` 合进 `_bwd_main` —— 数据流阻塞，量化否决

`delta = rowsum(o ⊙ do)`，是**整条 key 轴**的归约（等价于 `Σ_n P[j,n]·dP[j,n]`）。而 `_bwd_main` 的每个
CTA 只拥有 96 个 key、且**看不到 `o`**（`_bwd_main` 的入参是 q/k/v/dout/lse/delta，没有 o）。两条可能的
合并方式都被量级否决：

1. **"首个 tile 算 delta 给别人用"**：`delta` 是 `_epilogue` 的输入，所有写同一行块的 CTA 在**自己的
   epilogue 之前**就需要它 ⇒ 跨 CTA 生产者-消费者边。本工具链 `ascend.batch_schedule` 的跨 block barrier
   **未认证**，没有可用的 grid 级同步 ⇒ 只能再起一个 pass，那就是现有的 `_delta`。
2. **每个 CTA 就地重算**：需要把 `o` 加进入参，每个 (行块, CTA) 迭代读 64×128×2 B = 16 KB。
   8k 有 **1 420 032** 次迭代 ⇒ **22.7 GB** 额外读（即使全部命中 L2，按 2.7 TB/s 的 L2→L1 填充带宽也要
   **≈8.4 ms**），去换 `_delta` 的 **0.715 ms**；且 `_bwd_main` 是 cube 主导（MFU 49%），额外 22.7 GB 会直接
   抢 MTE2 与 L2。收益符号确定。
   ⇒ 按任务书"若会引入额外同步或改变 dk/dv 的舍入，放弃并如实说明"：**放弃**，且这里连"额外同步"都不需要
   讨论——量级上就负 12–21 倍。

`_delta` 的 715 µs（8k）＝ 一次读 `o`+`do`（1 073.7 MB @ 1.50 TB/s）的地板，**它已经是最小搬运**。

### 3.3 item 3：`_dq_land` 不动

实测 1.506 TB/s（读 fp32 1 610.6 MB + 写 bf16 805.3 MB = 2 415.9 MB / 1 604 µs），同流量形态地板 1.512
⇒ **差 0.4%**，且它必须看到全部累加完成。按要求不动。

### 3.4 其余"让 ZerosLike 消失"的路线（逐条量化否决，证伪协议第 1 条）

| 路线 | 否决理由（实测/文档） |
|---|---|
| **跨 block barrier + 持久 kernel**：先全员清零、barrier、再原子加 | 本工具链 `ascend.batch_schedule` 跨 block barrier **未认证**（平台 ruleset 明示），无可用 grid 级同步原语；且需要持久 kernel 结构（tile 不变的前提下 grid 仍是 22 016 个 CTA） |
| **query-stationary 重算 dq**（每行块由一个 CTA 求和，故天然单写者） | 会改 tile/GEMM 归属（用户明令不动），且 dq 的 `dS^T·kT` 要在查询侧重算 ⇒ 计算量翻倍以上 |
| **把清零挪进 `_delta`**（fused delta+zeros） | 纯字节账：`_delta` 1 073.7 MB 读 + 1 610.6 MB 写 = 2 684 MB，按混合地板 1.51 TB/s = **1.78 ms**，对比现状 0.715+0.964 = **1.68 ms** ⇒ 慢 6% |
| **把清零挪进 `_dq_land`**（读完就地写 0，去掉独立 launch） | 同样 4 022 MB（1.61 读 + 2.42 写）@ 1.51–1.55 = **2.59–2.66 ms** vs 现状 1.604+0.964 = **2.57 ms** ⇒ 打平到慢 3.5%；并且要求把 `dq_acc` 变成跨调用持久缓冲（可重入性/线程安全/显存驻留全部变差） |
| **要求调用方继续 `torch.zeros`，kernel 只做"x+0"** | 这就是现状，`ZerosLike` 不会消失 |
| **`dq_acc` 降精度（bf16 原子加）** | 改变 dq 的累加舍入，违反硬契约 |

### 3.5 候选 vs current best 对比表（Round 2 / 本轮唯一实测分支）

| 候选 | 主要优化点 | 平台时延（T_op, 8k） | 利用率 / 访存指标 | 逐位结果 | L0 | 结论 |
|---|---|---|---|---|---|---|
| current best（= 生产，sha `cc5e7db1…`） | — | 见 §5（baseline/final 同文件） | MFU 49.1%、cube share 0.537、`ZerosLike` 1.67 TB/s | 基线 | **33/33** | 保留 |
| c1 `firstwrite` | 首个写回块 plain store（消 `ZerosLike`） | 见 §5.3（信息性，少 1 个 launch） | `ZerosLike` 消失，`_bwd_main` 不变 | **dq 77.26% cell 越界（4k）** | **L0-14-prefilled FAIL** | **rollback / 放弃** |
| c2 `tile0-seeder` | 同上，换 seeder 谓词 | 未采集（正确性先行否决） | — | 未测（同族契约阻塞） | 预期 FAIL | 放弃（未实现） |
| item 2 `_delta` inline | delta 就地算 | 未采集（`o` 22.7 GB 冗余读，量级否决） | — | 会引入跨 CTA 依赖 | — | 放弃 |
| item 3 `_dq_land` | — | — | 1.506 TB/s（地板 1.512） | — | — | 不动（用户要求） |

## 4. 精度回归（最终交付文件 `perf_opt/MLADenseBwdOp.py`，sha256 `cc5e7db1…`）

- **L0 33/33 PASS**（`logs/L0_final.log`，含 L0-14 store-atomic-prefilled / zeroed、L0-15 双臂等价、
  L0-17..20 旋转/drain 用例，`[PRECISION_PASS] max_diff=0.078373`）。
- **L1 8/8 PASS**（`logs/L1_final.log`）。
- `dk/dv/dq` 与生产逐字节相同（交付文件与生产 `perf_opt/_bwd_kernel.py` **同 sha256**，不涉及数值路径改动）。
- 4-D 视图 / per-request 写回 / grid>65535 断言（L0-13 契约用例、L0-20 per-request）全部保持通过。

## 5. Final Summary

### Final Performance Test Data

`kernel_id` 全串见下表（与 `perf_records.jsonl` 同一字符串）。

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-b2-8k-bfloat16 | 77308.884 | 77310.457 | prod-baseline-unchanged |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-4k-bfloat16 | 11076.496 | 11078.154 | prod-baseline-unchanged |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-4k-float16 | 11074.618 | 11073.740 | prod-baseline-unchanged |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | kimi-k2-8k-bfloat16 | 19465.694 | 19464.643 | prod-baseline-unchanged |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v2-lite-3k-bfloat16 | 3342.608 | 3344.782 | prod-baseline-unchanged |

### 5.2 说明

- `baseline` 与 `final` 是**两个独立批**（各 3 次独立进程、间隔 12 分钟）对**同一个文件**（`MLADenseBwdOp.py`
  ≡ 生产 `perf_opt/_bwd_kernel.py`，sha256 `cc5e7db1…`）的测量：逐 case 差 **−0.008% … +0.065%**，
  即本平台的批次间可重复性优于 0.1%，远小于 1.5% 的平局阈值，也说明"最终交付 = 基线"不是拼接结果。
- 因此 `improvement = 0`（无采纳改动）。**没有把 c1 的 −1.27% 写进本表**：它逐位/契约不过（§2.2/§2.3），
  按"精度不过不参与性能竞争"的规则淘汰；其测量只作"用户预估成立"的信息性证据（§5.3）。
- smoke（`mla-dense-bwd-smoke-{bfloat16,float16}`）只做精度回归：L0-1/L0-2 + L1-1/L1-2 通过；
  交付文件与生产同 sha ⇒ 三个梯度与生产逐字节相同。无 `skipped` 案例。
- 中止原因：**blocked**——剩余候选（消 `ZerosLike`、合并 `_delta`）分别被"跨 CTA 顺序 + 冻结 P5 契约"与
  "全 key 轴归约的数据流"阻塞，第三条（`_dq_land`）按要求不动且已在地板。非 budget 中断：
  1 轮实验 + 1 轮收束即穷尽。

### 5.3 「ZerosLike 是否消失」的 launch 明细前后对照（信息性；c1 已淘汰）

8k（`ds-v3-b2-8k-bfloat16`，msopprof Task Duration(us)，单次调用求和）：

| 版本 | T_op | `Range`×1 | `ZerosLike` | `_delta_main` | `_bwd_main` | `_dq_land_main` | launch 数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline（＝final，生产） | 77 308.9 | 4.63 | **966.96** | 720.36 | 73 971.67 | 1 645.26 | 6 |
| c1（`torch.empty` + 首写非原子） | **76 325.8** | 5.25 | **不存在** | 718.18 | 73 963.83 | 1 638.50 | **5** |

⇒ `ZerosLike` 确实消失，T_op **−983.1 µs（−1.27%）**，与用户预估的 −964 µs 一致（其余 launch 在噪声内）。
`_delta` 未被合并（§3.2），`_dq_land` 未动。原始采集：`profiles/round1/c1_nolz/`。

### 5.4 回退方法

无需回退：交付文件与生产逐字节相同。若要另行实验，删除 `perf_opt/MLADenseBwdOp_r1_c1_firstwrite.py`
与该分支的 `profiles/round1/` 即可，生产路径不受影响。

## 6. Skill Retrospective

### 6.1 本轮暴露的流程问题

1. **"输出元素的并发写者数"没有被任何阶段检查。** 用户（和上一轮的口头结论）把"每行块的第一个 KV 块
   写非原子"当成显然正确；实际每个 dq 元素有 1–86 个并发写者，且"第一个写回"不是"第一个到达"。
   Stage 1/2 的原子累加设计、Stage 4 的候选生成都缺少这一步静态普查。**建议**：任何"原子累加 + 预先清零"
   的优化提案，先输出"每输出元素的并发写者数"表（本例 5 分钟可算，省掉一次完整实验）。
2. **冻结契约用例本应是第一道、零成本的否决信号。** `L0-14 store-atomic-prefilled` 在改动之前就已经
   判死整族方案；实际却是先实现、编译（~20 s/几何）、跑完逐位才发现。**建议**：候选生成后先做一次
   "冻结用例 grep"（prefill / contract / determinism 关键字），命中即先做静态推演。
3. **launch 计划类优化在 TileOPs 工程布局下"可测但不可采纳"。** 消 `ZerosLike` 必须让 wrapper 的
   `_run` 从 `torch.zeros` 改成 `torch.empty`，而 Stage 4 的采纳开关只覆盖三个 kernel 模块
   （`perf_opt/{_bwd,_delta,_dq_land}_kernel.py`），wrapper 不由 optimizer 修改。本轮只能在 harness 里
   用模块常量 `WRITES_FULL_DQ_ACC` 模拟该切换。**建议**：在 kernel 模块侧定义可选协议
   （如 `WRITES_FULL_DQ_ACC`），wrapper `_run` 用一行 `getattr(module, "WRITES_FULL_DQ_ACC", False)`
   决定 `zeros`/`empty`，使"launch 计划"类候选既可测又可被 Stage 5 采纳。
4. **测量口径把"并发/重叠"排除在外。** `T_op` = 同一次调用内全部 launch 之和，因此"用第二条流把
   `ZerosLike` 与 `_delta` 重叠"这类真实 wall-clock 收益在本口径下不可见（本轮据此明确不投入该方向）。

### 6.2 价值点（按 vp_type 标注，含证据三件套）

| 编号 | vp_type | 内容 | evidence | repro | toolchain_stamp |
|---|---|---|---|---|---|
| VP-AUX-1 | **D**（实测数据） | `torch.zeros`（`ZerosLike`）写-only 带宽 **1.67–1.89 TB/s**（≥400 MB），2.61 TB/s 仅当 <1.2×L2；更正知识库"2.7 TB/s"引用值 | 本任务 §1.1（5 case，3 次独立进程中位） | repro-missing（度量脚本 `perf_opt/collect.py`） | tilelang 0.1.15 / CANN 9.2.1 / 950PR / `7a52f2f1…` / 2026-11-27 |
| VP-AUX-2 | **D**（陷阱实证） | "首个写回块写非原子 + 其余原子加"在跨 CTA 归约上不成立：并发写者 1–86（8k 均值 43.3），plain store 晚到 4.6–85.6 µs；4k dq **77.26%** cell 越界（max 2.156）；且必然破坏 P5 契约（L0-14-prefilled 12288/12288 不符） | 本任务 §2.2–§2.4 + `logs/round1/parity_4k_c1.log` | repro-missing（任务内复现：c1 的 4 行 diff + `verify_parity.py`） | 同上 |
| VP-AUX-3 | **P**（模式方法） | 辅助 launch 区三分诊断法：①把每个辅助 launch 折成"必须搬的字节/实测时延"→ 是否已在地板（本机 1.42–1.89 TB/s）；②只有"语义消除"才能省掉地板上的一次访存；③语义消除先数并发写者数 + grep 冻结契约用例 | 本任务 §1.1/§3.4/§6.1 | 已在 `constants.md` / `traps-950pr-store-copy.md` 回写对应条目 | 同上 |
| VP-AUX-4 | **R**（流程规则） | 候选生成后先做"冻结契约用例 grep"（prefill/contract/determinism）与"并发写者数普查"，命中即静态否决，不进入编译 | 本任务 §6.1 第 1/2 条（先实现再否决，浪费 1 次编译 + 1 次逐位采集） | — | 同上 |
| VP-AUX-5 | **R**（流程规则） | TileOPs 采纳开关只覆盖 kernel 模块 ⇒ launch 计划类候选需要 `WRITES_FULL_DQ_ACC` 式模块协议 + wrapper 一行 `getattr`，否则"可测不可采纳" | 本任务 §6.1 第 3 条（本轮只能在 harness 内模拟切换） | — | 同上 |

已回写知识库：`constants.md` → `CONST-950-zeroslike-write-bw`；`traps-950pr-store-copy.md` →
`TRAP-950-cross-cta-first-write-owns`（并登记 `INDEX.md`，`kb_lint` 0 failure）。

### 6.3 未做的事与理由

- 未测 c2（tile 0 seeder）：同一族、同一契约阻塞，且 4k/3k 的时序裕度方向会翻转（§3.1），
  编译一次不改变结论。
- 未产出 `perf_feedback.md`：`[DESIGN_LIMIT]` 触发条件要求"设计层归因"**且**"结构性加速 >2x 或实测与
  DESIGN 假设矛盾"。本轮天花板是 **1.25%**（辅助区 4.31% 里的 `ZerosLike` 一项），既不满足 2x，也不与
  DESIGN 的任何假设矛盾（DESIGN 的 store-atomic + 调用方清零正是当前形态）⇒ 按标准**禁止产出**。
  若后续要让这 1.25% 落地，需要设计层改动（改 P5 契约 + 跨 block barrier 或 query-stationary dq），
  由 conductor 决定是否走设计修订路径。
