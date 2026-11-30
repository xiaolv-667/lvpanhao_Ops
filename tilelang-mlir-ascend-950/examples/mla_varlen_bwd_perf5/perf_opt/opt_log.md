# MLAVarlenBwdOp — Stage 4（task perf5：把 dense 已验证的 SIMD epilogue 移植到 varlen）

- 任务目录 `examples/mla_varlen_bwd_perf5`；起点（只读生产）`examples/TileOPs/…/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py`
  （sha256 **`f031f95a`**，md5 `872d62b4`：A5 v5 + Stage 4 `r3-v3hoist`），本目录只读副本
  `perf_opt/MLAVarlenBwdOp_baseline_prod.py`（字节相同）。
  `_delta_kernel` / `_dq_land_kernel` 用生产 `perf_opt` 包内的版本（`_dq_land` 已是多 head SIMD 版），**本轮不改**。
- 设计 `examples/mla_varlen_bwd/_bwd_kernel/DESIGN.md`（v5）；平台 `ascend-950pr-9579` / `ascend`，单卡
  （cube 28 / vector 56，UB 248 KB，L1 512 KB，L0C 256 KB，L0A 64 KB，L0B 64 KB）。
  tilelang 0.1.15 / CANN 9.2.1（stamp `7a52f2f1…`）。
- 测量口径：任务平台 `msopprof` **kernel `Task Duration(us)`**，`T_op` = 一次调用全部 launch 求和
  （`_delta_main` + N×`_bwd_main` + `_dq_land_main` + `ZerosLike`，与生产报告 `t_op_us` 同口径）。
  采集器 `perf_opt/collect.py`（窗口外 warm + `window_ok` 逐次校验），批量 `run_bench.py --repeat 3`
  （3 个独立进程取中位）。原始采集 `perf_opt/profiles/`，stdout `perf_opt/logs/`。
  工作目录 `examples/TileOPs`，环境 `source examples/mla_varlen_bwd_perf5/perf_opt/env.sh`。
- 本轮任务（用户给定）：**把 MLADenseBwdOp perf4 已验证的 SIMD epilogue 逐字移植到 varlen**，
  不重新发明配方；硬契约：`dk/dv` 与当前生产**逐位相同**（6 组小几何 + mixed + 8x4k + 1×16384），
  `dq` 容差不变；B=8/4k 逐 request 非静默、H=126/127、grid 断言不变。
- 目标：mixed ≤380 ms（最好 ≤370）、8x4k ≤120 ms、kimi ≤130 ms；cube ≥40%。

## 0. 结论先行

**移植成功，逐位成立，采纳。** varlen `_epilogue` 的 **fast 臂**从 SIMT 逐元素 `expf` 换成 dense 的
`vaxpy(fma) → vexp → vcvt(PART_EVEN) → vsts(PK_B32)` 链（§1），masked 臂/对角带/`dual_copy`/
per-request 守卫**一行未改**。

| workload | baseline T_op (µs) | final T_op (µs) | Δ | 目标 | 判定 |
|---|---:|---:|---:|---|---|
| ds-v3-mixed bf16 | 402 419.2 | **384 251.7** | **−4.51%** | ≤380 000 | ❌ 差 1.1% |
| ds-v3-8x4k bf16 | 135 283.7 | **133 134.9** | −1.59% | ≤120 000 | ❌ 差 10.9% |
| ds-v3-8x4k fp16 | 135 262.5 | **133 167.0** | −1.55% | ≤120 000 | ❌ |
| kimi-k2-4x8k bf16 | 138 608.4 | **136 641.9** | −1.42% | ≤130 000 | ❌ 差 5.1% |

- **`aiv_vec_share` 83.3% → 17.0%（mixed）**、80.1%→20.6%（8x4k）、80.7%→15.6%（kimi）——epilogue 不再占 AIV。
- **新墙 = AIC 的 MTE2 填充**：`aic_mte2_share` 0.895→**0.941**（mixed）、0.882→**0.907**（8x4k）、
  0.948→**0.961**（kimi），而 `aic_cube_share` 只有 0.358/0.329/0.300。即 dense 的 “copy→mad 串行” 在
  varlen 上表现为**copy 本身就是第一忙管道**（§3）。这不是参数可解：填充字节由 qT/doT 的第二次 GM 读
  决定，去它的两条路（自然操作数 / 单 GEMM 自然形态）在 perf3 已分别实测更慢与编译失败，且本轮约束
  明确不许动 GEMM 操作数形态（L0B 只剩 4 KiB）。
- **为什么没有 dense 的 −16%**：dense baseline 的 `aic_mte2_share` 只有 ~0.43、`aiv_vec` 0.85；varlen
  baseline 的 `aic_mte2` 已经 0.88–0.95，A5 旋转早已把 AIC 放到临界路径上——把 AIV epilogue 削掉只
  释放了非临界的一侧。mixed 收益最大（4.5%）正因为它 baseline 的 `aiv_vec` 最高（0.834）、`mte2` 最低
  （0.895）。§3 给出逐管道分解。
- **不回退**：四个 workload 全部严格改善，`dk/dv` 逐位不变，资源占用零增长（SIMD 只用 2 个标量寄存器，
  不加 UB/L1/L0 缓冲），L0 29/29、L1 8/8。

## 1. 移植配方（逐字复用 dense perf4，唯一改动是快速臂）

### 1.1 FMA 契约先跑通

按用户要求**先跑自带断言的复现**再写代码：

```
$ python knowledge/repro/TRAP-950-fma-contract-simt-ref.py
[393216 elements] A argument: mulsub diff 2060, fma diff 0
exp: vexp(same argument) vs expf diff 0
[TRAP-950-fma-contract-simt-ref] OK
```

⇒ `vmuls`+`vsub` 在 393 216 元素上差 2 060 个 1 ulp；`vaxpy(acc=-lse, st, scale)` 逐位；`vexp`≡`expf`。
因此 varlen fast 臂的参数必须写成**一条融合乘加**，与 SCALAR 参考 `T.exp(st*scale - lse)` 的 fma 收缩对齐。

### 1.2 最终的 fast 臂（`_BM = 64` = 一个 2048-bit fp32 寄存器）

```python
with T.SimdVF():
    _m32 = T.simd.pset(32, "PAT_ALL")
    _m16 = T.simd.pset(16, "PAT_ALL")
    _p32 = T.simd.alloc_local((1,), "float32")
    _nl  = T.simd.alloc_local((1,), "float32")
    _nl[0] = T.simd.vneg(T.simd.vld(lse_u[0]))          # −lse，循环外一次
    for _i in T.serial(_HN):                            # 48 个 key 行 / AIV
        _p32[0] = _nl[0]
        T.simd.vaxpy(_p32[0], T.simd.vld(st_u[_i, 0]), scale)   # 融合：st*scale − lse
        _p32[0] = T.simd.vexp(_p32[0], _m32)
        T.simd.vsts(p16_u[_i, 0],
                    T.simd.vcvt(_p32[0], dt, part=0, sat=False, mask=_m16),
                    _m32, "PK_B32", extent=_BM)
        T.simd.vsts(dsT_u[_i, 0],
                    T.simd.vcvt(T.simd.vmul(_p32[0],
                        T.simd.vsub(T.simd.vld(dp_u[_i, 0]), T.simd.vld(dlt_u[0]), _m32),
                        _m32), dt, part=0, sat=False, mask=_m16),
                    _m32, "PK_B32", extent=_BM)
```

- 只用 32 位 lane 掩码 `pset(32, "PAT_ALL")`；`vcvt(part=0, sat=False)` 每个 32 位字留低半，
  `vsts(dist="PK_B32")` 稠密打包（16 位掩码只写一半，`_dq_land_kernel` 的
  `CONST-950-vcvt-narrow-store-pack-b32` 已用 sentinel 断言）。
- 窄化打包**没有用 `vpack`**（无 bf16 重载那条已被 dense perf4 撤销，本轮沿用 `vcvt+PK_B32`）。
- **只动 fast 臂**：masked 臂（对角带）/ `a2_fast=False` 臂 / `T.dual_copy(p16_u,pT_dst)` /
  `dual_copy(dsT_u,dsT_dst)` / per-request store 守卫 / `h_off` slab / 尾块 clamp **全未改**，
  所以 `dk/dv` 的写回路径与生产完全一致。

### 1.3 生成码闸门（防 SIMD 体被静默丢弃）

新增 `_simd_body_gate`：编译后设备源码必须同时含 `vexp` / `vcvt<` / `vsts_pack_b32`，否则**编译期报错**；
`a2_fast=False` 的构建（L0-12 arm-equivalence）跳过闸门。设备码实测（`logs/round1/src_{base,simd}.txt`）：

| 模块 | vaxpy | vexp | vcvt< | vsts_pack_b32 | expf | `__float22bfloat162_rn` |
|---|---:|---:|---:|---:|---:|---:|
| baseline `f031f95a` | 0 | 0 | 0 | 0 | 9 | 8 |
| **final `53967036`** | **3** | **3** | **6** | **6** | 3 | 2 |

（`vaxpy/vexp` 各 3 = 三个静态半体 A/B/C 各内联一次；残留的 3 个 `expf`/2 个窄化是 **masked 臂 + block tail cast**，
按设计保留 SIMT。）设备码文本：`simd_inst::vaxpy(&_p32, vlds_norm(st), scale, v, MODE_ZEROING)`,
`simd_inst::vexp(_p32,_m32,…)`, `vsts_pack_b32(vcvt<bfloat16_t>(…, ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING), …)`。

## 2. Performance Test Data（baseline，`phase=baseline`，3 次独立进程中位）

| workload | T_op (µs) | main (µs) | iterations | us/it | cube | mte1 | **mte2** | fixpipe | **aiv_vec** | aiv_mte2 | raw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ds-v3-mixed bf16 | 402 419.2 | 395 935.6 | 3 770 496 | 2.9402 | 0.348 | 0.292 | **0.895** | 0.417 | **0.834** | 0.447 | `profiles/round0/base/ds-v3-mixed-bfloat16` |
| ds-v3-8x4k bf16 | 135 283.7 | 128 696.1 | 1 441 792 | 2.4993 | 0.322 | 0.272 | 0.882 | 0.361 | 0.801 | 0.437 | `…/ds-v3-8x4k-bfloat16` |
| ds-v3-8x4k fp16 | 135 262.5 | 128 668.7 | 1 441 792 | 2.4988 | 0.323 | 0.272 | 0.881 | 0.358 | 0.802 | 0.437 | `…/ds-v3-8x4k-float16` |
| kimi-k2-4x8k bf16 | 138 608.4 | 134 953.1 | 1 420 032 | 2.6610 | 0.298 | 0.251 | 0.948 | 0.436 | 0.807 | 0.532 | `…/kimi-k2-4x8k-bfloat16` |

与用户给的生产基线（402.62 / 134.23 / 134.09 / 139.95 ms）在 0.1–0.8% 内一致（同口径自校验）。
**排序依据**：mixed 是最大 shape、也是 baseline `aiv_vec` 最高（0.834）的 case，收益上限最大；先做 mixed，
再做两个 8x4k（同几何不同 dtype），最后 kimi。3 次重复 spread：0.20% / 0.07% / 0.07% / 0.74%。
smoke（`mla-varlen-bwd-smoke-{bf16,fp16}`）只做精度回归（§4），无 skipped 案例。
逐 launch：`_bwd_main` 占 T_op 98.4%（mixed）/95.1%（8x4k）/97.4%（kimi）；`_dq_land`/`ZerosLike`/`_delta` 合计 1.6–4.9%。

## 3. Iteration Log

### 3.1 Round 1 — 单分支（只改一个主要点：epilogue fast 臂 SIMD 化）

| 分支 | 优化点 | 逐位 | 性能 | 结论 |
|---|---|---|---|---|
| `r1-simd-fma` | fast 臂：`vaxpy`+`vexp`+`vcvt(PART_EVEN)`+`vsts(PK_B32)` + 生成码闸门 | **PASS**（6 小几何 + mixed/8x4k/1×16384 全 H=128，dk/dv 逐位；§4.3） | mixed −4.52% / 8x4k −1.59% / kimi −1.42% | **采纳（winner）** |

**候选 vs current best 对比表（Round 1，平台测量，3 次独立进程中位）**

| candidate | workload | T_op (µs) | Δ | us/it | aiv_vec_share | **aic_mte2_share** | aic_cube_share | L0 / 逐位 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| baseline（current best） | ds-v3-mixed bf16 | 402 419.2 | — | 2.9402 | 0.834 | 0.895 | 0.348 | L0 29/29；逐位=生产 |
| **r1-simd-fma** | ds-v3-mixed bf16 | **384 218.0** | **−4.52%** | **2.8045** | **0.170** | **0.941** | **0.358** | dk/dv **逐位 PASS** |
| baseline | ds-v3-8x4k bf16 | 135 283.7 | — | 2.4993 | 0.801 | 0.882 | 0.322 | — |
| **r1-simd-fma** | ds-v3-8x4k bf16 | **132 982.3** | **−1.59%** | 2.4543 | 0.206 | 0.907 | 0.329 | dk/dv **逐位 PASS** |
| baseline | ds-v3-8x4k fp16 | 135 262.5 | — | 2.4988 | 0.802 | 0.881 | 0.323 | — |
| **r1-simd-fma** | ds-v3-8x4k fp16 | **133 035.1** | **−1.55%** | 2.4562 | 0.205 | 0.907 | 0.328 | dk/dv **逐位 PASS** |
| baseline | kimi-k2-4x8k bf16 | 138 608.4 | — | 2.6610 | 0.807 | 0.948 | 0.298 | — |
| **r1-simd-fma** | kimi-k2-4x8k bf16 | **136 616.7** | **−1.42%** | 2.6314 | 0.156 | 0.961 | 0.300 | dk/dv **逐位 PASS** |

**四个含义**：

1. **epilogue 已离开 AIV 临界路径**：`aiv_vec_share` 0.83→0.17、`aiv_vec_time` 158.7→31.4 µs/块（mixed）。
   与 dense perf4 相同的量级（84.9→31.6%）。
2. **新墙是 AIC 的 MTE2 填充**：`aic_mte2_share` 0.895→**0.941**（mixed），同时 `aic_fixpipe` 0.417→0.460、
   `aic_cube` 0.348→0.358、`aic_mte1` 0.292→0.303。AIC 五管道忙时之和 ≈ 2.06（>2 → 已重叠），
   但**第一忙管道是 copy（MTE2）而不是 mad**：varlen 的填充字节（q/qT/do/doT 四份 + k/v/kT 摊销）
   在 A5 旋转下已成为临界路径。dense 是 “copy→mad 串行”，varlen 是 “copy 本身最忙”。
3. **收益上限 = baseline 中 AIV 在临界路径上的份额**：mixed 的 aiv_vec 最高（0.834）且 mte2 最低（0.895），
   所以拿到 4.5%；8x4k/kimi 的 mte2 已 0.88/0.95，只拿到 1.4–1.6%。
4. **资源零增长**：SIMD 体只用 2 个 `alloc_local` 标量寄存器，不加任何 UB/L1/L0 缓冲；L0B 4 KiB 余量、
   L0C 84%、L1 均不变，所以本改动不触碰三条容量墙。

### 3.2 Round 2 — 不再迭代（判定为平台期 + 设计墙）

- 上一轮已把 AIV epilogue 从临界路径移除；剩余 `aiv_vec` 仅 0.16–0.21，再削 epilogue 指令对 T_op
  无影响（dense perf4 round2 已实测：各削 9% 向量指令 → T_op ±0.08%）。
- masked 臂占比实测（按几何精确复算）：mixed **2.3%**、8x4k **6.0%**、kimi **3.1%** 的迭代走 masked 臂；
  即使把它也向量化，全量收益上限 <0.3%，且要引入逐 lane 谓词（风险 > 收益），**不做**。
- 减少 AIC 填充字节的两条路（自然操作数 / 单 GEMM 自然形态）已被 perf3 实测封锁且本轮约束禁止；
  L0B 只剩 4 KiB。⇒ 剩余差距是设计层资源分配（perf3 §3 已记录），不是本轮参数可解。
- 参照结构 diff（morph ladder 轻量版）：同族最近参照 dense perf4 —— 同一 5-GEMM 显式 L0 结构、同一
  epilogue、同一 SIMD 配方；结构差异只在 packed 的 request 切分与 head slab，本 kernel 已采用。无新结构候选。

### 3.3 未采纳 / 未尝试（含理由）

| 方向 | 判断 |
|---|---|
| masked 臂向量化 | 迭代占比 2.3–6.0%，且 AIV 已非墙 ⇒ 收益 <0.3%；需 `vcmps`+`vsel` 逐 lane 谓词，风险 > 收益 |
| `dk/dv` tail cast 向量化 | 固定成本，动 `dk/dv` 写回路径（硬契约），且 AIV 非墙 |
| 降低 AIC 填充（去 qT/doT 第二遍 GM 读） | `nt` 实测 GEMM 更慢（perf3：cube 32.5→31.3%、fixpipe 42.0→26.4%，净 −4%）；只给 dV 换自然形态编译失败（`Get different layout for b_hi`，L0B 4 KiB）；本轮约束禁止动 GEMM 操作数形态 |
| V=4 更深预取 | L1 79.7%（V=3）→ V=4 正好占满 512 KB，无空间；且瓶颈是 MTE2 带宽/字节而非在飞深度 |
| `p16_u/dsT_u` 双版本（UB +12 KB） | perf3 实测与 ubv2 打平（<0.1%）；且 AIV 已非墙 |

### 3.4 A/B 交错确认（排除批次漂移）

成对交错 A/B/B/A（`profiles/ab/`），同 case 同输入、各自独立进程：

| workload | 顺序 | T_op (µs) | main (µs) |
|---|---|---:|---:|
| ds-v3-mixed | A baseline | 401 760.7 | 395 283.2 |
| ds-v3-mixed | **B candidate** | **384 435.9** | 377 955.8 |
| ds-v3-mixed | **B candidate** | **384 194.9** | 377 712.7 |
| ds-v3-mixed | A baseline | 402 832.8 | 396 346.3 |
| ds-v3-8x4k | A baseline | 135 274.9 | 128 695.1 |
| ds-v3-8x4k | **B candidate** | **133 071.3** | 126 483.8 |
| ds-v3-8x4k | **B candidate** | **133 078.7** | 126 493.6 |
| ds-v3-8x4k | A baseline | 135 231.0 | 128 649.3 |

mixed：每个 baseline 都高于每个 candidate，配对差 17 325–18 638 µs（同向），candidate 的顺序效应 0.06%；
8x4k：配对差 2 152–2 204 µs，candidate 顺序效应 0.006%。⇒ 收益不是批次漂移。此确认只作噪声校验，不额外写记录。

### 3.5 Autotune Log

未使用 autotune：tiling（`_BN=96/_BM=64`）、版本数（V=3）、head slab 都是编译期常量且被
L0A/L0B/L0C/L1 容量锁死；本轮只改 epilogue 表达式形态，无需参数搜索。

## 4. 精度回归（先逐位再测性能）

### 4.1 L0 / L1（在**交付文件字节**上；`MLAVarlenBwdOp.py` 与 `MLAVarlenBwdOp_r1_simd.py` sha256 相同 `53967036`）

| 检查 | 命令 | 结果 |
|---|---|---|
| L0（29 例：request 隔离、atomic 契约、`a2_fast=False` arm 等价、rotation drain n_it=1..5、tail-slab、len_q=0、manifest H=32/128） | `python perf_opt/MLAVarlenBwdOp_r1_simd.py --level L0` | **29/29 PASS**，max_diff 0.127985（1047 s），`logs/L0/L0_r1_simd.log` |
| L1（8 例） | `--level L1` | **8/8 PASS**，max_diff 0.113342（130 s），`logs/L1/L1_r1_simd.log` |

### 4.2 非静默 / grid 断言

| 检查 | 命令 | 结果 |
|---|---|---|
| ds-v3-8x4k H=128 逐 request 非静默 | `check_nonsilent_impl.py --impl perf_opt/MLAVarlenBwdOp.py` | **NONSILENT_PASS**：request 0..7 的 dk/dv 全 524 288/524 288 cell 非零、dq 每 request 仅 ≤79 行（<H=128）为单 key 行；尾 slab head 96/112/126/127 全非零；plan idle=0 |
| grid 断言 | `plan_launch(8, 32768, 128)` | `tiles=349 slab=32 launches=4 max_grid=11168 blocks=44672 useful=44672 idle=0`（**与生产逐字段相同**） |

### 4.3 dk/dv 逐位（vs 当前生产 `f031f95a`）

`verify_parity.py` 同进程跑 baseline→candidate→baseline；`dk/dv` 用 `torch.equal` 判逐位，
`dq_acc` 用 DESIGN 8.2 相对容差 1e-3（并给出 baseline-vs-baseline 底噪）。

| 几何 | dk | dv | dq（candidate / baseline 自比越界 cell） |
|---|---|---|---|
| small-2key q=kv=[192,192] H=2 | **逐位** | **逐位** | 逐位（自比 逐位） |
| small-ragged q=kv=[128,320] H=2 | **逐位** | **逐位** | 逐位 |
| small-shiftneg q=[320,128] kv=[128,320] H=2 | **逐位** | **逐位** | 0 / 1 |
| small-headslab q=kv=[192,320] H=3（slab 3/2） | **逐位** | **逐位** | 逐位 |
| small-tailzero q=[300,512,0,65] kv=[700,96,64,65] H=3（len_q=0、双向 shift、尾块） | **逐位** | **逐位** | 0 / 3 |
| small-fp16 q=[500,96] kv=[96,500] H=5（fp16） | **逐位** | **逐位** | 0 / 7 |
| **ds-v3-mixed** q_lens=[512..16384] **H=128** | **逐位** | **逐位** | 0 / 1307 |
| **ds-v3-8x4k** q=kv=[4096]×8 **H=128** | **逐位** | **逐位** | **逐位**（0） |
| **probe-1x16384** q=kv=[16384] **H=128** | **逐位** | **逐位** | 0 / 8270 |
| smoke bf16 / fp16 | **逐位** | **逐位** | 逐位 / 逐位 |

日志：`logs/precision/parity_r1_*.log`。`dq` 的残差全部 ≤ 容差且**越界 cell = 0**（baseline 自比反而有
1307/8270 个，说明那是 store-atomic 到达序的 run-to-run 抖动，不是本轮差异）。

## 5. Final Summary

### 5.1 最终版本

`perf_opt/MLAVarlenBwdOp.py`（= `r1-simd-fma`），sha256
**`539670365a2081ee1f50ab37a907e344fae95dbd2701753e68efcb3a7417a6b9`**，candidate_id `final-simd-fma`。
与生产 `f031f95a` 的唯一差别：`_epilogue` **fast 臂**改为 `T.SimdVF` 的 `vaxpy/vexp/vcvt/vsts(PK_B32)` 链 +
`_simd_body_gate`；masked 臂、tiling、调度、走线、`_delta_kernel`/`_dq_land_kernel` 一律未动。

### Final Performance Test Data

同一最终候选（`final-simd-fma` = `perf_opt/MLAVarlenBwdOp.py`，sha256 `53967036…`），3 次独立进程中位：

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-mixed-bfloat16 | 402419.172 | 384251.656 | final-simd-fma |
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-8x4k-bfloat16 | 135283.745 | 133134.924 | final-simd-fma |
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-8x4k-float16 | 135262.528 | 133166.964 | final-simd-fma |
| tileops/kernels/attention/mla_varlen_bwd/mla_varlen_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | kimi-k2-4x8k-bfloat16 | 138608.423 | 136641.945 | final-simd-fma |

### 5.1b 最终明细（Δ / us/it / 管道 / 目标）

| workload_id | Δ | us/it b→f | aiv_vec b→f | aic_mte2 b→f | aic_cube b→f | 目标 | 达成 |
|---|---:|---|---|---|---|---|---|
| ds-v3-mixed-bfloat16 | **−4.51%** | 2.9402→2.8054 | 0.834→0.170 | 0.895→0.943 | 0.348→0.358 | ≤380 ms / cube≥40% | ❌（384.3；35.8%） |
| ds-v3-8x4k-bfloat16 | −1.59% | 2.4993→2.4559 | 0.801→0.205 | 0.882→0.907 | 0.322→0.329 | ≤120 ms / cube≥40% | ❌ |
| ds-v3-8x4k-float16 | −1.55% | 2.4988→2.4584 | 0.802→0.205 | 0.881→0.908 | 0.323→0.328 | ≤120 ms | ❌ |
| kimi-k2-4x8k-bfloat16 | −1.42% | 2.6610→2.6272 | 0.807→0.155 | 0.948→0.961 | 0.298→0.300 | ≤130 ms | ❌ |

3 次重复 spread：0.03% / 0.12% / 0.10% / 0.19%（全部远小于 2%）。
**四个 workload 全部改善、无回退**；但目标均未达成（原因见 §3.1/§3.2，AIC 填充墙，设计层）。
`dk/dv` 逐位、`dq` 容差内、L0 29/29、L1 8/8、非静默 PASS、grid 断言不变。

### 5.2 是否回退

| 项 | 结论 |
|---|---|
| 性能 | **不回退**：四个 case 全部严格改善（−1.4%…−4.5%），交错 A/B 每个 baseline 都高于每个 candidate |
| 逐位 | `dk/dv` 9 组几何（含全 H=128）逐位相同 |
| 资源 | 零增长（SIMD 只用寄存器） |
| 采纳 | **采纳为 perf_opt winner**；生产 wrapper 的切换块由 conductor 在回归通过后翻转（本阶段不改） |

### 5.3 设计层天花板判定（[DESIGN_LIMIT]）

逐条对照 `_shared/standards/perf-feedback.md` §1：

- **设计层归因**：满足——剩余差距归因到 DESIGN 的**每迭代填充字节**（qT/doT 第二遍 GM 读），
  受 L0B 4 KiB 余量与本轮“不动 GEMM 操作数形态”约束封锁。
- **结构性加速 >2× 或实测与设计假设直接矛盾**：**不满足**——唯一的结构杠杆是把填充减半，但 packed
  长请求 + A5 旋转下 AIC 忙时中 copy 与 mad 已重叠（五管道忙时之和 ≈2.0），减半填充的实际上界 <1.5×；
  且没有任何实测与 DESIGN 假设直接矛盾（A5 旋转的并行假设在 mixed 上已被 4.5% 的收益证实）。
- ⇒ **两项未同时满足，按标准禁止产出 `perf_feedback.md`**；本差距沿用 perf3 §3 已记录的设计层资源分配结论，
  `design_limit_signal = none`。

## 6. Skill Retrospective

| area | issue | evidence | 建议 |
|---|---|---|---|
| 移植配方可复用性 | dense perf4 的 SIMD 配方（`vaxpy` fma + `vexp` + `vcvt(PART_EVEN)` + `vsts(PK_B32)` + 生成码闸门）在 varlen 上**逐字复用即可**，包括 `_HN=48`/`_BM=64` 的行循环；唯一的适配是 varlen 的 `fast` 是**运行期**条件（`if fast:` 里放 `SimdVF` 合法且不丢 SIMD 体） | §1.2/§1.3；`src_simd.txt` 的 3 份内联 | 把“SIMD epilogue 配方 + 运行期 fast 臂可放 SimdVF”写进 pattern-library 的 attention 条目（ED-C repro：最小 before/after diff + `_simd_body_gate`） |
| 收益预估必须看 baseline 的管道占比 | “同一模式”不等于“同一收益”：dense −16% vs varlen −4.5%。差别完全在 baseline 的 `aic_mte2_share`（0.43 vs 0.895）。若照搬 dense 的收益预期会误判目标可达 | §3.1 结论 3；§0 表 | 移植类任务的预估动作：**先读 baseline profile 的 `aiv_vec_share` 与第一忙 AIC 管道**，收益上界 ≈ `aiv_vec_share` 中真正位于临界路径的部分 |
| 生产基线的口径对齐 | 任务目录 harness 默认 `baseline` 指向 Stage 3 包，但生产 wrapper 已切到 perf_opt（且 `_dq_land` 是新的 SIMD 版）。若照搬 perf3 的 harness，baseline T_op 会混入旧 `_dq_land`，与用户给的 402.62 对不上 | `mla_bwd_case.py` 的 `BASELINE_PACKAGE` 改为 perf_opt；baseline 402 419 vs 用户 402 620 | harness 模板增加 `--baseline-module` 参数并默认读 wrapper 的切换块，避免“基线口径漂移” |
| 先逐位再测性能 | 本轮先跑 TRAP repro 与 9 组逐位再测性能，没有白跑采集 | §1.1/§4.3 | 保持 |

### 6.1 Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp |
|---|---|---|---|---|
| **MLA-varlen-bwd 的 epilogue SIMD 化收益是 −4.52%（mixed）/ −1.59%（8x4k）/ −1.42%（kimi），`aiv_vec_share` 0.83→0.17；新墙是 `aic_mte2_share` 0.90→0.94** | D | `perf_records.jsonl` 12 行；§3.1 表；`profiles/final/*` | `run_bench.py --impl perf_opt/MLAVarlenBwdOp.py --cases all --repeat 3` | tilelang 0.1.15 / CANN 9.2.1 / 950PR |
| **同一 SIMD epilogue 在 packed A5 kernel 上只值 1.4–1.6%（非 dense 的 −16%）：收益上界 ≈ baseline 中 AIV 位于临界路径的份额；baseline `aic_mte2≥0.88` 时预期 <2%** | P（判据） | §0/§3.1 结论 3；dense perf4 §3.1 vs 本文件 §3.1 | 同上（对比 dense perf4 run_bench） | 同上 |
| **运行期 `if fast:` 内放 `T.SimdVF` 合法且不被消除**（varlen `fast` 依赖 `len_q/len_kv/shift` 运行时标量；设备码含 vaxpy/vexp/vcvt/vsts 各 3 份） | D | §1.3 设备码计数；`logs/round1/src_simd.txt` | `dump_src.py`（编译即得，无设备运行） | 同上 |
| **varlen fast 臂走 masked 的迭代占比（按几何精确复算）：mixed 2.3% / 8x4k 6.0% / kimi 3.1%** —— masked 臂向量化的全量收益上限 <0.3%，不必做 | D | §3.2；上面脚本复算 | `--custom` 几何扫描 | 同上 |

### 6.2 能力缺口 / 知识回写

- 本轮**没有**新增/撤销能力缺口（`vcvt+PK_B32` 与 `vaxpy` fma 契约均已在 dense perf4 登记，
  `TRAP-950-fma-contract-simt-ref` 复现已跑通 2060/0/0）。
- 建议（未自动改流程文档）：把“移植类任务先读 baseline 管道占比再估收益”加入 `iteration-diagnosis.md` 的
  参照对照小节；harness 的 baseline 模块显式参数化。

## 7. 记录与清理

- `perf_records.jsonl`：**12 行**（4 baseline `round=0` + 4 candidate `round=1` + 4 final `round=3`），
  全部为平台 msopprof 采集，append-only。
- 产物：`MLAVarlenBwdOp.py`（final）、`MLAVarlenBwdOp_r1_simd.py`（=final 字节）、
  `MLAVarlenBwdOp_baseline_prod.py`（生产只读副本 `f031f95a`）、`workload_inventory.json`、
  `collect.py`/`run_bench.py`/`mla_bwd_case.py`/`verify_parity.py`/`check_nonsilent_impl.py`/
  `dump_src.py`/`write_records.py`/`parity_suite.sh`/`env.sh`。
- 原始采集：`profiles/{round0/base,round1/simd,final,ab}/`；日志：`logs/{L0,L1,round0,round1,final,nonsilent,precision}/`。
  为控制体积，`profiles/` 只保留本日志实际引用的 **OpBasicInfo（`Task Duration(us)`）与 PipeUtilization**
  两类 CSV（原先 `--aic-metrics=full` 产生的 Arithmetic/Memory/MemoryUB/MemoryL0/L2Cache/Conflict
  以及 `dump/DeviceProf*.bin`、`visualize_data.bin` 已删除）；每 case 的 3 次重复值在
  `perf_records.jsonl` 的 `repeats_us` 中保留。
- 设备码：`logs/round1/src_base.txt`（SIMT，`expf`）、`src_simd.txt`（SIMD）。
- `/tmp/tileops_msprof_*` 已清理；未触碰 `/workspace/TileOps-ascend950`；未改基线 kernel/op/manifest/test/bench，
  未改 wrapper。

## 8. 生产采纳（production adoption + 验收，2026-11-26）

### 8.1 覆盖 / 备份清单

| 项 | 路径 | sha256 |
|---|---|---|
| 集成包（采纳前，备份） | `…/mla_varlen_bwd_kernel/history_version/_bwd_kernel_pre_simd_epilogue.py` | **`f031f95a353605cf2b89b50ba524b1329b33430fa9361624cbb7773d204e3ccf`**（md5 `872d62b4`） |
| 集成包（采纳后，生效） | `…/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py` | **`539670365a2081ee1f50ab37a907e344fae95dbd2701753e68efcb3a7417a6b9`** |
| 本轮交付源 | `examples/mla_varlen_bwd_perf5/perf_opt/MLAVarlenBwdOp.py` | `53967036…`（与生效文件**逐字节相同**，`cmp` 通过） |
| `_delta_kernel.py`（未改） | `…/perf_opt/_delta_kernel.py` | `a2e3982e…` |
| `_dq_land_kernel.py`（未改） | `…/perf_opt/_dq_land_kernel.py` | `1060c4e5…` |
| wrapper（未改） | `…/mla_varlen_bwd/mla_varlen_bwd.py` | `f7c57efe…`（与上一版生产报告的 wrapper sha 相同） |

只改了 `perf_opt/_bwd_kernel.py` 一处 + 备份；op / manifest / test / bench / wrapper 未动。
wrapper 本来就是 perf_opt 分支（三条 import 已生效），无需翻转。

### 8.2 工厂签名核对（`inspect.signature`，cwd `examples/TileOPs`）

```
active module : .../mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py
factory sig   : (batch, heads, dim_qk, dim_v, dense_seqlen_q, dense_seqlen_kv,
                 is_causal, scale, dtype, a2_fast=True, head_slab=32)
factory_config: {'block_n': 96, 'block_m': 64, 'num_stages': 2, 'head_slab': 32}   # num_stages==2 契约仍在
build_kernel  : (batch, heads, dim_qk, dim_v, is_causal, scale, dtype, total_kv, a2_fast=True, head_slab=None)
wrapper 9 positional bind -> OK
plan_launch(8,32768,128): tiles=349 slab=32 launches=4 max_grid=11168 blocks=44672 useful=44672 idle=0
```

派发落在 perf_opt 模块（`__file__` 指向 `perf_opt/_bwd_kernel.py`），签名与 wrapper 的 9 个位置参数一致。

### 8.3 回归

| 检查 | 命令（cwd `examples/TileOPs`） | 结果 |
|---|---|---|
| 单算子测试 | `pytest tests/ops/test_mla_varlen_bwd.py -q` | **12 passed**（250.51 s，0 failed），`logs/production/pytest_production.log` |

### 8.4 单算子报告

`TILEOPS_TASK_DIR=…/examples/mla_varlen_bwd TMPDIR=/workspace … -m tileops.reporting.cli run --op MLAVarlenBwdOp --prof-mode msprof`

- **run-id `20261126_202658_105653_MLAVarlenBwdOp`**，`status=passed`，正确性 12/12、Avg Max Abs Error 1.77e-02。
- `invalid_acceptance_count=0`、`invalid_profile_count=0`、`profiler_fallback_count=0`、
  `kernel_filter_fallback_count=0`、`benchmark_failed=0` ⇒ **invalid_\* 全 0**。
- 口径：`t_op_us` = 一次调用全部 launch 之和（报告自带 `blocked_notes: report-underreports: use t_op_us`；
  `Latency (us)` 列是单条 `ZerosLike` 样本，不是算子时延）。管道占比取自报告 artifacts 的 `PipeUtilization` CSV。

| case | T_op (µs) | `_bwd_main` | `_delta_main` | `_dq_land_main` | ZerosLike | MFU (cube, 实测) | achieved TFLOPS | aic_cube | **aic_mte2** | aic_mte1 | aic_fixpipe | **aiv_vec** |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| ds-v3-8x4k-bf16 | **132 052.5** | 125 453.8 | 1 412.2 | 3 214.9 | 1 971.6 | 28.73%（29.31%） | 108.6 | 0.332 | **0.906** | 0.279 | 0.395 | **0.207** |
| ds-v3-8x4k-fp16 | **132 244.3** | 125 654.5 | 1 405.3 | 3 211.6 | 1 973.0 | 28.69%（29.27%） | 108.4 | 0.332 | 0.907 | 0.279 | 0.399 | 0.207 |
| ds-v3-mixed-bf16 | **384 707.4** | 378 215.6 | 1 392.1 | 3 155.3 | 1 944.4 | 26.29%（26.82%） | 99.4 | 0.359 | **0.939** | 0.304 | 0.464 | **0.170** |
| kimi-k2-4x8k-bf16 | **137 447.4** | 134 145.3 | 728.3 | 1 603.2 | 970.5 | 27.60%（28.16%） | 104.3 | 0.300 | **0.960** | 0.251 | 0.507 | **0.155** |

与本轮 perf5 独立采集（132 052–132 053 / 132 244 / 384 707 / 137 447 对 133 135 / 133 167 / 384 252 / 136 642）
在 0.8% 内一致（报告为单进程采样；8x4k 报告略低、mixed/kimi 略高，均在 run-to-run 抖动内）。
**新墙仍是 AIC 的 MTE2 填充**：`aic_mte2` 0.906/0.907/0.939/0.960，`aic_cube` 仅 0.332/0.332/0.359/0.300，
`aiv_vec` 已降到 0.155–0.207（采纳前 0.804–0.830）——与 §3 的归因一致。

**关于 acceptance FAIL（0/4）**：报告的算子类别目标是 **MFU 90%**（`reporting/acceptance.py` 的 "others" 档），
本算子 0/4 未达；**采纳前那份报告同样是 0/4 FAIL**（best 28.23%），因此是**目标分类问题**
（MLA backward 不可能逼近 dense GEMM 峰值的 90%），不是本轮引入的回退。实际 MFU 从 25.12–28.23% 升到
26.29–28.73%。

### 8.5 与上一份生产报告（`20261126_075057_565912`，同管线同 shape）

| case | 采纳前 T_op (µs) | 采纳后 T_op (µs) | Δ | MFU b→a | aiv_vec b→a | aic_mte2 b→a |
|---|---:|---:|---:|---|---|---|
| ds-v3-8x4k-bf16 | 134 392.5 | **132 052.5** | **−1.74%** | 28.23→28.73% | 0.805→0.207 | 0.880→0.906 |
| ds-v3-8x4k-fp16 | 134 374.7 | **132 244.3** | **−1.59%** | 28.23→28.69% | 0.804→0.207 | 0.881→0.907 |
| ds-v3-mixed-bf16 | 402 647.7 | **384 707.4** | **−4.46%** | 25.12→**26.29%** | 0.830→0.170 | 0.896→0.939 |
| kimi-k2-4x8k-bf16 | 140 154.6 | **137 447.4** | **−1.93%** | 27.07→27.60% | 0.808→0.155 | 0.938→0.960 |

**无回退**：4 个 case T_op 全部下降（1.6–4.5%），MFU 全升；`invalid_*` 前后均为 0。

### 8.6 回退方法

```
cp …/mla_varlen_bwd_kernel/history_version/_bwd_kernel_pre_simd_epilogue.py \
   …/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py     # sha256 f031f95a… 即恢复 r3-v3hoist（SIMT epilogue）
```

### 8.7 记录

- `perf_records.jsonl` 追加 **4 行** `phase=merged` + `stage=production`
  （`candidate_id=prod-simd-epilogue`、`parent_id=final-simd-fma`，含 run-id / report 路径 /
  production+wrapper 的 sha256 / MFU / invalid 计数 / 报告 t_op_breakdown 与管道）→ 共 **16 行**。
- 本机 `/tmp/tileops_msprof_*` 已清理；未触碰 `/workspace/TileOps-ascend950`。
