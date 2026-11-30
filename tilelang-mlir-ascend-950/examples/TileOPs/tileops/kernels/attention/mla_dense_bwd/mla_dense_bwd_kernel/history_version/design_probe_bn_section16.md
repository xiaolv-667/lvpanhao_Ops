
---

## 16. Stage-1 探针（v5-bn）：L0B 双缓冲 × BLOCK_N —— **判定：不修订**

> **触发假设**（交给本轮的 brief）：L0B 已用 61 440 B（93.75%），其中主导 B 操作数 `(96,192)` bf16 = 36 864 B
> 是单版本；`Nk` 缩到 80 后主导 B = 80·192·2 = 30 720 B，两版本 61 440 B「正好装得下」，从而让
> 118 784 B/迭代 的 B 搬运藏到 mad 下面，把 AIC 地板从 1.317 压到 ~1.0 µs/迭代（8k ≈ 70 ms → 更少）。
>
> **结论**：假设的**算术前提**（漏了 `b_lo` 的 24 576 B）与**合法性前提**（`Nk=80` 在本平台无法编译）都不成立；
> 实测 11 个变体后，**没有任何方向达到 ≥5% 收益**，故 **不修订**，DESIGN 保持 v5（生产 sha `83f4be75…`）不变，
> 本节只登记结论、证据与两处必须知道的事实更正/缺陷。

### 16.1 L0B 缓冲普查（取证自编译器码生成，不是手算）

`perf_opt/_bwd_kernel.py`（sha `83f4be757e01…`）在 L0B 上只有 **2 个物理缓冲**，承载 5 个张量：

| 物理缓冲 | 形状 | 字节 | 分时复用的角色（同一半体内的语句序） | 消费者 GEMM | 生产者 |
|---|---|---:|---|---|---|
| `b_hi` @ elem 0 | `(dim_qk=192, Nk=96)` | **36 864** | ① `kT (192,96)` ② `qT (192,64)` ③ `doT (128,64)` | ① dQ（`transpose_A/B=True`）② dK ③ dV（均 `transpose_B=True`） | `kT_s`（**循环不变量，每迭代重灌**）/ `qT_s{0,1}` / `doT_s{0,1}` |
| `b_lo` @ elem 18432 | `(64, dim_qk=192)` | **24 576** | ① `q (64,192)` ② `do (64,128)` | ① s ② dP（均 `transpose_B=True`） | `q_s{0,1}` / `do_s{0,1}` |
| **合计** | | **61 440** | 5 个张量 / 5 个 B 侧 GEMM | 93.75% of 65 536 | |

码生成原文（`history_version/design_probe_bn_static_src.cce`，tiny 几何 `B=H=1, S=128`）：

```
asc_copy_l12l0b(buf_dyn_l0b,       l1+18432,  0,0,12,6,12,12)   # 192x96 = kT  @ b_hi + 0
asc_copy_l12l0b(buf_dyn_l0b,       l1+61440,  0,0,12,4,12,12)   # 192x64 = qT  @ b_hi + 0
asc_copy_l12l0b(buf_dyn_l0b,       l1+106496, 0,0, 8,4, 8, 8)   # 128x64 = doT @ b_hi + 0
asc_copy_l12l0b(buf_dyn_l0b+18432, l1+49152,  0,0, 4,12, 4, 4)  #  64x192 = q   @ b_lo + 18432
asc_copy_l12l0b(buf_dyn_l0b+18432, l1+98304,  0,0, 4, 8, 4, 4)  #  64x128 = do  @ b_lo + 18432
```

两个物理起点 `0` / `18432`（bf16 elem，= 0 B / 36 864 B），覆盖 30 720 elem = 61 440 B；
`b_hi` 的三个角色共用同一个 `+0` 起点，`b_lo` 的两个角色共用同一个 `+18432`。

**生命周期**：`b_hi` 的三个角色在**同一半体体内串行**（`kT → dQ mad`、`qT → dK mad`、`doT → dV mad`），
`b_lo` 的两个角色在 `_scores` 内串行（`q → s mad`、`do → dP mad`）；跨半体的边由 v4 旋转的
`_s0/_s1` 数据版本承担，与 L0 无关。
⇒ **「分时复用」已经做到每个形状族的上限**（5 张量 → 2 块），这就是本算子 L0B 的最小可达占用；
它也正是 brief 里 61 440 的构成：`36 864（b_hi）+ 24 576（b_lo）`，**不是**「主导 B 36 864 + 4 096 余量」。

**事实更正（§4.6）**：L0A 实际是 `a_k (96,192) 36 864 @0 + a_p (96,64) 12 288 @18432 + a_t (96,64) 12 288 @24576`
= **61 440 B（93.75%）**，不是 §4.6 表中的 49 152 B（75%，漏掉了 `a_p`）。⇒ **L0A 与 L0B 顶在同一个 93.75%**，
A 侧同样没有第二版本余量（`2×36 864 + 24 576 = 98 304 > 65 536`）。L0C 的 221 184 B（84.4%）与码生成一致。

### 16.2 两条结构性墙（把「缩 BN 换双缓冲」夹死）

| 墙 | 算式 | 后果 |
|---|---|---|
| **W1 容量** | `2·(384·Nk) + 24 576 ≤ 65 536` ⇒ `Nk ≤ 53.33` | 双版本 `b_hi` + `b_lo` 只在 `Nk ≤ 53` 成立 |
| **W2 合法性（本轮新发现）** | `_HN = Nk/2` 是 AIV 半块的**行数**，直接进 `nd2nz` 的 `ROWS`，模板静态断言 `ROWS % 16 == 0` ⇒ **`Nk` 必须是 32 的倍数** | `Nk ∈ {48,72,80,88}` **编译期被拒** |
| 反方向 | `Nk ≥ 128` 需要 `384·128 + 24 576 = 73 728 > 65 536` | 当前结构下 `Nk=96` 已是**上界**（`Nk ≤ 106.6`，而 112 已越界） |

编译期实测（`history_version/design_probe_bn_capacity_run.log`）：

| 变体 | BN | 结果原话 |
|---|---:|---|
| b32 / b64 / b96 | 32/64/96 | 通过（`_HN` = 16/32/48） |
| b48 | 48 | `nd2nz_copy.h:59: error: static assertion failed ... '24 % 16 == 0': ROWS must be a multiple of 16` |
| b72 | 72 | 同上 `'36 % 16 == 0'` |
| b80 | 80 | 同上 `'40 % 16 == 0'` |
| b88 | 88 | 同上 `'44 % 16 == 0'` |
| b96d | 96 | `Z3 loop scheduling failed: scope "shared.l0b" capacity 28672 is insufficient for minimum buffer usage 61440` |
| b80d | 80 | 同上 `capacity 34816 ... 55296` |
| b64d | 64 | 同上 `capacity 40960 ... 49152` |
| b48d | 48 | 先撞 W2 |

⇒ 合法 `Nk ≤ 96` 只有 **{32, 64, 96}**；其中满足 W1 的只有 **`Nk=32`**（`2×12 288 + 24 576 = 49 152`，75%）。
**「给最大的 B 加第二版本」在本平台只存在一个构造点：`Nk=32`**——而它在生产几何上**连启动都不合法**：
`grid = H·B·ceil(S_kv/32)`，8k（B=2,H=128）= **65 536 > 65 535**（`TRAP-950-grid-over-65535`，factory 静态 `ValueError`）。
即 **B 双缓冲对 8k/kimi/3k 三个生产几何全部不可达**，4k 也要 H ≤ 64 才可能（`32 768` 块）。

### 16.3 探针矩阵与设备实测

全部变体都是 `83f4be75` 的**逐字节副本**，只改一个旋钮；`--stage prep` 落盘 sha（`design_probe_bn_results.json`）。
双版本变体的改法与 brief 的 P1 完全一致：给 `b_hi` 第二个**静态名**，v4 旋转的两个半体各用一个版本
（`b_hi0`/`b_hi1`），`_gradients` 的四个调用点按所属半体绑定，其余一字未动。

| # | 变体 | BN | 双版本 | 可构造性 | 8k 迭代数 | msprof Task Duration (µs) | µs/迭代 | cube | mte1 | **相对基线** |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| 0 | `base`（生产） | 96 | 否 | — | 1 420 032 | **69 521 / 69 697** | **1.372** | **0.5343** | 0.5083 | — |
| 1 | `b64` | 64 | 否 | 编译通过 | 2 113 536 | 86 182 / 86 468 | 1.144 | 0.4452 | 0.5475 | **+24.0%** |
| 2 | `b32`（H=64） | 32 | 否 | 编译通过；8k/H=128 grid 越界 | 2 113 536 | — | 0.956† | — | — | **+96.8%†** |
| 3 | `b32d`（H=64） | 32 | **是** | 通过（75%，L0B 49 152） | 2 113 536 | — | 0.978† | — | — | **+101.3%†**（vs `b32` 仅 +2.3%，噪声内） |
| 4 | `b80`/`b88`/`b72`/`b48` | — | 否 | **不可构造（W2）** | — | — | — | — | — | — |
| 5 | `b96d`/`b80d`/`b64d` | — | 是 | **不可构造（W1）** | — | — | — | — | — | — |
| 6 | `b48d` | 48 | 是 | **不可构造（W2）** | — | — | — | — | — | — |

（† `b32`/`b32d` 因 grid 上限只能在 H=64 上测，`µs/迭代` 与 `相对基线` 都取**同一 H=64 会话**的 `base` 作分母；
该会话 harness 中位数：`base` 36 667（min 34 218）/ `b32` 72 155（63 600）/ `b32d` 73 816（65 508）µs，
四个样本为 warm-up 后交替 A/B/B/A。同一会话里 `b64` 另有 46 603（+27.1%）。
`b32`/`b32d` **未做 msopprof**：两者在 8k 生产几何上 grid 越界，且已落后 2 倍，share 不可能翻转判决。）

**每迭代单价的另一种读法**（同一 msprof 会话，两两成对）：`b64` 的**单价其实更低**（1.142 vs 1.371），
但迭代数 ×1.488，净 **+24.0%**：cube 总量 **不变**（0.5618×69 521 = 39 058 µs vs 0.4543×86 182 = 39 153 µs，差 0.2%），
而 MTE1 总量从 37.0 ms 涨到 47.9 ms（+29%），其中约 6–7 pt 来自**可达带宽下降**（`aic_mte1_active_bw`
282.4 → 259.6 GB/s：块变小、拷贝变碎）。

### 16.4 新地板的推导（同一套字节账）

实测标定（8k 生产几何，`base`）：`aic_mte1_active_bw = 282.4 GB/s`（假设值 284 成立），
`aic_cube_ratio = 0.5343`，`aic_mte1_ratio = 0.5083`；时间加权 `cube 0.5618 + mte1 0.5324 = 1.0941`
⇒ **MTE1 与 mad 只有 ~9% 重叠**（`b64` 上更差：`0.4543 + 0.5554 = 1.0097`）。

| 量 | 算式 | 值 |
|---|---|---:|
| 每迭代 A 字节 | `640·Nk + 6·Nk·Mq` | 98 304 B |
| 每迭代 B 字节 | `1280·Mq + 384·Nk` | 118 784 B（= brief 的数，确认它是 **B-only**） |
| 每迭代合计 | | 217 088 B → **0.769 µs @282.4 GB/s** |
| cube/迭代 | `0.1252·Nk·Mq` ns | **0.769 µs** |
| 实测 AIC/迭代 | | **1.371 µs**（= 0.769 + 0.769 − 0.167 重叠） |

**假设 B 真的能双缓冲（B 搬运全部藏进 mad）**：

| 口径 | 每迭代 | 8k `_bwd_main` | `T_op` | cube 份额 |
|---|---:|---:|---:|---:|
| F1：A 也几乎全藏（只留 DESIGN 的「不可隐藏 A」36 864 B = 0.131 µs） | 0.900 | **45.7 ms** | 48.4 ms | 0.855 |
| F2：A 仍全暴露（乐观—保守的中点） | 1.118 | 56.7 ms | 59.4 ms | 0.689 |

**A 侧暴露是否随双缓冲改变：不改变。** A 的暴露由 **L0A 自己的容量**决定，而 L0A 已经顶在 93.75%（16.1）；
`k` 的 36 864 B 之所以能被掩盖，靠的是 v4 旋转把 `k` 的拷贝放进上一半体的 `GB` mad 窗口，不是靠版本。
要在 A 侧再要一个版本：`Nk=96` 需 98 304 B、`Nk=64` 恰好 65 536 B（100%）= 均不可行。

**但 F1/F2 都不可达**：`Nk=32` 是唯一构造点且被 grid 上限排除在生产几何外（16.2）。

### 16.5 `dk`/`dv` 的累加边界、`dq` 的 atomics 与 `_dq_land`

brief 的「BN 变了必然改累加边界」**对 `dk/dv` 不成立**，实测逐位相同：

| 几何 | 对比 | `dk` | `dv` | `dq` |
|---|---|---|---|---|
| B=2,S=1024,H=4 causal | base(96) vs b64(64) | **0 ulp，0/1 572 864 cell 不同** | **0 ulp** | 见下 |
| B=1,S_q=1024,S_kv=1536,H=4 非因果 | base vs b64/b32 | **0 ulp，0/1 179 648** | **0 ulp** | |
| B=3,S=192,H=2 causal | base vs b64/b32 | **0 ulp，0/221 184** | **0 ulp** | |
| B=2,S=992,H=4 causal（**每档都留非零尾块**：96→32、64→32、32→0） | base vs b64 / b32 | **0 ulp，0/1 523 712，gt1=0** | **0 ulp** | max_abs 1.431e-6 |

原因（也是设计依据）：每个 key 行 `n` 只属于**一个** key 块，`dk[n]` 的求和对象是 query 块、
顺序是 `clear_accum=clear_prev` 起的第一块往后递增——**换 `Nk` 不动这两件事**。真正会变的是
「哪一块落在对角线上」，而两条 epilogue 臂（SIMD `vaxpy` 融合乘加 / SIMT 收缩乘加）在可见 cell 上
**逐位等价**（`_bwd_kernel.py` 注释里的 probe_arg_vs_exp 记录），所以也没有 1 ulp 抖动。
`dv` 同理（`pT` 与 `dS` 无乘关系）。

`dq` 确实会动：`dq_acc` 是 fp32 **store-atomic** 累加，`Nk` 改变了每个 query 行被加多少个块
（8k：86 → 128 → 256 次），即**分组**变了 ⇒ 只有 fp32 加法重排误差（实测 max_abs 1.4e-6，
容差 `_ATOL/scale = 6.92e-2`，差 4 个数量级）。`_dq_land_kernel` 是独立 launch、独立 tiling，
只吃 `dq_acc` 的 fp32 结果，**与 `Nk` 无关**；atomics 契约（in-out add）也不受影响
（`run_case(special="atom_prefill")` 与 §8.3 L0 用例照旧）。

### 16.6 为什么不修订（定量）

| 判据 | 要求 | 实测 |
|---|---|---|
| 8k 同 session 交替 A/B | **≥5%** | `b64` **−24.0%**、`b32` **−89%**（负收益） |
| 唯一 B 双缓冲构造点 | 可构造 | `Nk=32` 在 8k grid 越界（65 536 > 65 535） |
| 其余双缓冲点 | 可构造 | `Nk ∈ {64,80,96}` 撞 W1；`Nk ∈ {48,72,80,88}` 撞 W2 |

**`b32d` ≈ `b32`（+2.3%，落在噪声内；去掉冷启动样本后中位数甚至 −0.2%）** ⇒ 即使把唯一可构造的双缓冲点
真的做出来，**第二版本本身不产生任何重叠收益**——与 §1.6.5 探针 2 的负结论（chunk 池 `MTE1_M` 高水位
17 > 8，调度器仍按「copy → 等 → mad」逐对发射）完全一致。于是假设的因果链
「双缓冲 ⇒ B 搬运隐藏 ⇒ 地板 1.317 → ~1.0 µs」被**两端同时证伪**：前提不可构造，且构造了也不重叠。

⇒ **门槛不触发，DESIGN 不修订**。同时本轮把「`Nk` 的方向」也关掉了：
cube 总量与 `Nk` 无关（实测 39.06 vs 39.15 ms），MTE1 总量 `∝ 1280·Mq/Nk + 384` 随 `Nk` 下降单调上升，
**`Nk=96` 已经是合法 `Nk` 的最大值**（W1 的上界 106.6 与 32 的倍数约束的交集）。
此后想再动 AIC 地板，只能动**结构**（`k` 常驻 / chunk 槽 / `Nk=128` 结构），不是动 tile 尺寸。

### 16.7 顺带发现的 P0 正确性回归（**不属于本轮目标，但必须先登记**）

`prepare --stage small` 的 `tail-1k` 用例（B=1,S_q=S_kv=1000,H=2,causal,bf16）上，**当前生产件
`83f4be75` 的 `dk` 输出 NaN**（15 360 cell = 最后 40 个 key 行 × 192 × 2 head），而
`history_version/_bwd_kernel_pre_simdtail.py`（今天 SIMD 尾处理之前的镜像，其余部分逐字节相同）
与 `_bwd_kernel_pre_simd_epilogue.py` **均 0 NaN**。

界定（`history_version/design_probe_bn_nan_diag.log`、`design_probe_bn_nan_diag.py`）：

| 事实 | 观测 |
|---|---|
| 位置 | 只有 `dk`（`dv`/`dq` 干净），只在**最后一个不完整 key 块的有效行**，`row ≥ 960 = (ntiles−1)·96` |
| 尾块规模扫描（`S_kv = 960+t`, H=1） | t=8/16/24/32 **干净**；t=**36/40/48/56 全 NaN**；t=64 **干净**；t=**72/80/88 全 NaN**；t=65（S=1025）干净 |
| 生产几何 | 3k(3072, tail 0)、4k(4096, tail 64)、8k(8192, tail 32) **均 0 NaN**（故 msprof/正确性门禁没抓到） |
| 臂无关 | `a2_fast=False`（强制全掩码臂）同样 NaN ⇒ 不是 epilogue 快臂，是**块尾** |
| 非因果 | `causal=False` 同 shape **0 NaN** |
| 决定性 | 4 次连续 launch 的 `dk_nan` 恒为 7680，但**彼此不全 bitwise 相等** ⇒ 存在**非确定性**（竞争或未初始化读），违反 §8.3 的 determinism 门槛 |
| 已被 `Nk` 绕过 | 同 shape 下 `b64`/`b32` **0 NaN** |

**未定位根因**（时间盒内只做到界定）：嫌疑是块尾 SIMD cast（`history_version` 里唯一差异）
在 `dual_copy(dk_c → tail_u)` 与 `vld(tail_u)` 之间的自动同步/icache 交互，使向量侧在
fixpipe 落地前读到 `tail_u`；`dv` 因为读 `tailv_u` 排在后面而侥幸躲过。
**这是生产件级 P0：任意 `S_kv` 可能触发，且非确定。建议先于任何性能改动修掉**
（最小判据：`S_kv = 1008`、B=1/H=1、causal、bf16 ⇒ `dk` 最后 48 行必须有限；
回退动作 = `git checkout` 到 `_bwd_kernel_pre_simdtail.py` 的块尾 SIMT 写法）。

### 16.8 工件与复现

| 工件 | 路径 |
|---|---|
| 探针驱动（变体生成 + 三阶段） | `history_version/design_probe_bn.py` |
| 变体副本（各自 sha 已落盘） | `history_version/design_probe_bn_{base,b32,b32d,b64,b48,b48d,b80,b80d,b88,b96,b96d,b64d,b72}.py` |
| 静态 L0 普查 + 设备源码 | `history_version/design_probe_bn_static.py` / `design_probe_bn_static_src.cce` |
| msopprof 应用入口 | `history_version/design_probe_bn_bench.py` |
| 剖析汇总 | `history_version/design_probe_bn_analyze.py` |
| 运行日志 | `design_probe_bn_{capacity,time8k,time8k_h64,small}_run.log`、`design_probe_bn_ulp992.log`、`design_probe_bn_nan_diag.log` |
| 结果（含 sha 与全部样本） | `history_version/design_probe_bn_results.json` |

```bash
source .agents/platforms/toolchains/ascend/env-950pr.sh
cd examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/history_version
TMPDIR=/workspace /workspace/venv-ascend950/bin/python design_probe_bn.py --stage prep
TMPDIR=/workspace /workspace/venv-ascend950/bin/python design_probe_bn.py --stage capacity \
    --cap-variants base,b64,b32,b96d,b64d,b80d,b80,b88,b72,b48,b48d
TMPDIR=/workspace /workspace/venv-ascend950/bin/python design_probe_bn.py --stage time8k \
    --geom "128:base,b64;64:base,b64,b32;64:base,b32,b32d"
TMPDIR=/workspace /workspace/venv-ascend950/bin/python design_probe_bn.py --stage small --variants base,b64,b32
msopprof --output=/workspace/probe_prof_base --launch-count=2 --warm-up=1 \
    --aic-metrics=BasicInfo,PipeUtilization,ArithmeticUtilization --kernel-name=_bwd_main \
    /workspace/venv-ascend950/bin/python design_probe_bn_bench.py --variant base --H 128
TMPDIR=/workspace /workspace/venv-ascend950/bin/python design_probe_bn_nan_diag.py
```
