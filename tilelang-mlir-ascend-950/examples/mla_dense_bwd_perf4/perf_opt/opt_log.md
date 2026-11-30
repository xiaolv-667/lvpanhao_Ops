# MLADenseBwdOp — Stage 4 调优日志（perf4：AIV epilogue 的 SIMD 化）

- 算子：`MLADenseBwdOp`（dense BSHD MLA prefill backward；一次调用 = `Range`×2 + `ZerosLike` +
  `_delta_main` + `_bwd_main` + `_dq_land_main`，共 6 个 launch）
- 起点（只读基线）：`examples/TileOPs/tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py`
  （= 生产已采纳的 A5 旋转版 c11，md5 `dbc75010`；本目录只读副本 `perf_opt/MLADenseBwdOp_baseline_prod.py`）
- 设计：`examples/mla_dense_bwd/_bwd_kernel/DESIGN.md`（v4，A5 rotation）
- 平台：`ascend-950pr-9579` / `ascend`，单卡（cube 28 / vector 56，UB 248 KB，L2 128 MB）；tilelang 0.1.15 / CANN 9.2.1
- 测量口径：**msopprof `Task Duration(us)`**，一次调用一个采集窗口；`T_op` = 该窗口内全部 6 个 launch 之和
  （与生产报告 `t_op_us` 同口径）。采集器 `perf_opt/collect.py`（窗口外 warm 编译 + `window_ok` 逐次校验），
  批量 runner `perf_opt/run_bench.py --repeat N`（中位）。原始采集 `perf_opt/profiles/`，stdout `perf_opt/logs/`。
- 本轮目标（用户指定）：4k ≤12.2 ms、3k ≤3.40 ms、8k ≤88 ms；硬契约：`dk/dv` 与当前生产**逐位相同**
  （B=2/S=8192 与 S=4096 各一次），`dq` 容差不变。
- 本轮任务（用户给定）：**证伪上一轮（perf3 §5.4）的「SIMD 路线堵死」判定**，并把 epilogue 算术段改为 SIMD。

## 0. 结论先行（一句话）

**证伪成立。** 上一轮的阻塞句「fp32→bf16 窄化打包在 Python SIMD 面不可表达」是**错的**：窄化打包不需要
`vpack`，用 `_dq_land_kernel` 的 `vcvt(part=0) + vsts(dist="PK_B32") + pset(32, "PAT_ALL")` 即可**稠密**写回
（§1.1 三条探针 + §1.2 逐位证据）。epilogue fast 臂改为 SIMD 后 **4k 13.17→11.07 ms（−15.9%，42.9% MFU）、
3k 3.70→3.34 ms（−9.7%，39.9%）、8k 94.21→77.30 ms（−18.0%，49.1%）、kimi 23.77→19.47（−18.1%）**，
**三个目标全部达到**，`dk/dv` 在 4k-bf16 / 4k-fp16 / b2-8k / kimi-8k / smoke 五个 case 上**逐位相同**、L0 33/33。

## 1. 证伪过程（证据链，全部可复跑）

### 1.1 「窄化打包不可表达」的反例复现（探针 `probe_simd_epilogue.py`）

把冻结 kernel 的 fast 臂表达式（`p=expf(st*scale-lse)`、`p16=cast(p)`、`dsT=cast(p*(dp-delta))`）与两种 SIMD
拼法放进**同一个 kernel**、同一份输入，SIMD 目标缓冲**先灌 sentinel**（未写槽无法冒充正确值），主机侧按位比较：

| 检查 | 结果 |
|---|---|
| `vcvt(part=0,sat=False)` + `vsts(dist="PK_B32", mask=pset(32,"PAT_ALL"), extent=64)` 稠密性 | **sentinel_left = 0/3072**（全写满） |
| `p16` / `dsT` 逐位 vs SIMT 臂（mul+sub 拼法） | **3072/3072、3072/3072** |
| `p16` / `dsT` 逐位 vs SIMT 臂（fma 拼法） | **3072/3072、3072/3072** |
| 设备码 | `vsts_pack_b32(vcvt<bfloat16_t>(..., ROUND_R, RS_DISABLE, PART_EVEN, MODE_ZEROING), ..., 0, m)` |

⇒ 上一轮的 `vpack` 路线（`simd_inst.h:960 no matching asc_pack_to_low`）确实不可用，但**它不是唯一路线**；
`PK_B32` 的 dist 本身就是「把每个 32 位字的低半拼成稠密 b16」，掩码必须用 **32 位 lane**（16 位掩码只写一半，
`_dq_land_kernel/repro/CONST-950-vcvt-narrow-store-pack-b32.py` 已用 sentinel 断言过）。fp16 / bf16 同一路径，只有
`vcvt<half>` 与 `vcvt<bfloat16_t>` 的差别。

### 1.2 真实形状上的逐位（探针 `probe_stage_isolation.py` / `probe_arg_vs_exp.py`）

第一次把 SIMD 臂放进真 kernel 后，4k 的 `dk/dv` **不是**逐位（44 654 / 36 561 cells 越界，max_abs 3.9e-3）。
按阶段隔离（786 432 个真实分布元素：`q·k*scale` 与其 logsumexp、真实 `dP`/`delta`，另加 exp 下溢/exp(0)/−88 角点）：

| 阶段 | 比较 | 结果 |
|---|---|---|
| ① 参数 `st*scale - lse` | SIMT `(a*s)-b` vs SIMD `vmuls+vsub` | **4 149/786 432 差 1 ulp** ⇒ 这就是分歧源 |
| ① 参数 | SIMT vs SIMD **`vaxpy`（fma）** | **786 432/786 432 逐位相同** |
| ② `exp` | `expf(x)` vs `vexp(x)`，**喂同一个 SIMT 参数** | **786 432/786 432 逐位相同** |
| ③ 窄化 | 同一 fp32 输入 `__float22bfloat162_rn` vs `vcvt(PART_EVEN,ROUND_R,RS_DISABLE)` | 一致（`dsT` 786 432/786 432；`p16` 侧 mul+sub 拼法只差 1 个 bf16 值，正是①的 1 ulp 传过去的） |

**根因**：冻结的 SIMT 臂 `T.exp(st*scale - lse)` 在 CCE 侧被**收缩成 fma**（`(a*s)-b` 的 C 表达式在 clang
`-ffp-contract=on` 下融合），所以 SIMD 必须用**一条融合的乘加**而不是 mul 再 sub。把参数改成
`vneg(lse)` 后 `vaxpy(acc, st, scale)`（`acc = -lse`，融合），4k 立即变为 `dk/dv` 逐位。
`vexp` 与 `expf` 在**同一参数**下逐位相同，与 perf3 的 4096/4096 结论一致，本轮在 786 k 真实分布元素上复核。

### 1.3 最终 SIMD 形态（fast 臂，`_BM=64` = 一个 2048-bit fp32 寄存器 = 一个 key 行的全部 query 列）

```
_nl  = vneg(vld(lse_u[0]))                       # 循环外一次
for _i in T.serial(_HN):                          # 48 个 key 行
    _p32 = _nl;  vaxpy(_p32, vld(st_u[_i,0]), scale)   # 融合：st*scale - lse
    _p32 = vexp(_p32)
    vsts(p16_u[_i,0], vcvt(_p32, dt, part=0, sat=False, mask=m16), m32, "PK_B32", extent=64)
    vsts(dsT_u[_i,0], vcvt(vmul(_p32, vsub(vld(dp_u[_i,0]), vld(dlt_u[0])), m32), dt,
                           part=0, sat=False, mask=m16), m32, "PK_B32", extent=64)
```

- **只向量化 fast 臂**；对角带的 masked 臂（`vis` 逐 lane 谓词）保留原 SIMT 形态，一行代码未改
  ⇒ 其数值路径与生产完全一致（L0 的 `a2_fast=False` arm-equivalence 用例覆盖）。
- 生成码闸门 `_simd_body_gate`：设备码必须同时含 `vexp` / `vcvt<` / `vsts_pack_b32`，否则**编译期报错**
  （防 `_dq_land` DESIGN E1 那类「SIMD 体被静默丢弃、输出旧值」的失败模式）。`a2_fast=False` 的构建跳过该闸门。

## 2. Performance Test Data（起点，`phase=baseline`，3 次独立进程取中位）

`us/it` = `_bwd_main_us × 28 / iterations`（DESIGN §1.6.0 R3 公式）。

| workload | B/S/H | blocks | iterations | T_op (µs) | main (µs) | us/it | MFU(cube) | aiv_vec_ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ds-v3-b2-8k-bf16 | 2/8192/128 | 22 016 | 1 420 032 | 94 206.2 | 90 871.0 | 1.7918 | 40.30% | 87.9% |
| kimi-k2-8k-bf16 | 1/8192/64 | 5 504 | 355 008 | 23 765.6 | 22 970.5 | 1.8117 | 39.88% | 88.3% |
| ds-v3-4k-bf16 | 1/4096/128 | 5 504 | 180 224 | 13 168.4 | 12 349.2 | 1.9173 | 36.04% | 84.9% |
| ds-v3-4k-fp16 | 1/4096/128 | 5 504 | 180 224 | 13 165.8 | 12 333.9 | 1.9162 | 36.03% | 85.0% |
| ds-v2-lite-3k-bf16 | 4/3072/16 | 2 048 | 51 200 | 3 702.1 | 3 415.0 | 1.8676 | 36.02% | 80.6% |

与生产报告 `20261126_165342`（94 080.3 / 13 152.7 / 13 146.5 / 23 806.1 / 3 700.9）一致，偏差 ≤0.3%（同口径自校验）。
**排序依据**：perf3 的天花板探针已给出 epilogue 算术在三个区域的份额（8k −17.6%、4k −15.5%、3k −9.2%），
故先做大的 shape（收益最大且是 B=2 的硬契约 case），再回到中/小 shape。

smoke（`mla-dense-bwd-smoke-{bfloat16,float16}`）只做精度回归，见 §5.1；无 skipped 案例。
逐 launch 拆分（起点）：`_bwd_main` 占 T_op 96.4%（8k）/ 93.8%（4k）/ 92.3%（3k）；`ZerosLike` + `_delta` +
`_dq_land` 是剩余部分（perf3 已把 `_dq_land` 拉到 1.51 TB/s 的读数带宽顶，本轮不动）。

## 3. Iteration Log

### 3.1 Round 1 — 同一个 base 派生两支（每支只改一个主要点）

| 分支 | 优化点 | 逐位 | 性能 | 结论 |
|---|---|---|---|---|
| **c1 `mulsub`** | fast 臂 SIMD：`vmuls`+`vsub` 拼参数 + `vexp` + `vcvt(part=0)` + `vsts(PK_B32)` | **FAIL**（dk 44 654 / dv 36 561 cells 越界） | 未采集（逐位不过不测性能） | 参数少了 fma 融合 ⇒ 弃用（§1.2） |
| **c2 `simd-fma`** | 同上，但参数用 `vaxpy` 融合（`-lse` 循环外提出） | **PASS**：4k dk/dv 逐位、dq 0 越界（baseline 自比 6 324）；b2-8k 逐位 | **采纳**（见下表） | winner |

**候选 vs current best 对比表（Round 1，平台测量，3 次独立进程中位）**

| candidate | workload | T_op (µs) | Δ | us/it | aiv_vec_ratio | aic_cube_share | L0 / 逐位 |
|---|---|---:|---:|---:|---:|---:|---|
| baseline（current best） | ds-v3-4k-bf16 | 13 168.4 | — | 1.9173 | 84.9% | 41.5% | L0 33/33；逐位=生产 |
| c1 mulsub | ds-v3-4k-bf16 | 未采集 | — | — | — | — | **dk/dv 逐位 FAIL**（1 ulp，根因 §1.2） |
| **c2 simd-fma** | ds-v3-4k-bf16 | **11 067.3** | **−15.96%** | **1.5909** | **31.6%** | **50.5%** | dk/dv **逐位 PASS** |
| baseline | ds-v2-lite-3k-bf16 | 3 702.1 | — | 1.8676 | 80.6% | 43.4% | — |
| c2 | ds-v2-lite-3k-bf16 | **3 342.3** | **−9.72%** | 1.6715 | 33.3% | 48.9% | PASS（L0） |
| baseline | ds-v3-b2-8k-bf16 | 94 206.2 | — | 1.7918 | 87.9% | 43.5% | — |
| c2 | ds-v3-b2-8k-bf16 | **77 275.0** | **−17.97%** | 1.4580 | 27.9% | 53.7% | dk/dv **逐位 PASS** |
| baseline | kimi-k2-8k-bf16 | 23 765.6 | — | 1.8117 | 88.3% | 42.9% | — |
| c2 | kimi-k2-8k-bf16 | **19 464.1** | **−18.10%** | 1.4702 | 27.8% | 53.1% | dk/dv **逐位 PASS** |
| baseline | ds-v3-4k-fp16 | 13 165.8 | — | 1.9162 | 85.0% | — | — |
| c2 | ds-v3-4k-fp16 | **11 069.6** | **−15.91%** | 1.5913 | — | — | dk/dv **逐位 PASS** |

**三个含义**（本轮最重要的机制结论）：

1. **AIV 不再是墙**：`aiv_vec_ratio` 84.9%→31.6%（4k）、87.9%→27.9%（8k），向量管道占用降到原来的 1/3；
   `aiv_vec_time` 54.7→14.6 µs/块（4k）。perf3 的「新墙 86%」被拆掉。
2. **epilogue 算术已「免费」**：c2 甚至比 perf3 的 p1「删掉全部算术」探针**更快**（8k 77 275 vs 77 493、
   4k 11 067 vs 11 116、3k 3 342 vs 3 360）——因为 SIMD 形态同时消掉了 SIMT 逐元素的 8 B 访存与地址计算，
   而 p1 保留了这些。
3. **新墙是 AIC 的 copy→mad 串行**：`aic_cube_share` 41.5%→50.5%（4k）/ 43.5%→53.7%（8k），同时
   `aic_mte1_share` 47.9%/50.0%、`aic_mte2_share` 43.2%/48.7%、`aic_fixpipe_share` 36.4%/40.1%；四个管道
   之和 ≈190%，即每条 GEMM 的 `copy→mad` 基本串行（L0A/L0B 各 93.75% 满，双版本不可行，perf3 §3.4 已定量）。
   用 `aic_time × ceil(blocks/28)` 预测 4k 主核 9 647 µs / 8k 71 393 µs，实测 10 241 / 73 958（+6%/+3.6%）
   ⇒ **主 kernel 现在就是 AIC 时长**。

### 3.2 Round 2 — AIV 已经不是墙的验证（两支，均从 c2 派生，各只改一点）

| 分支 | 优化点 | 4k T_op | 3k T_op | 逐位 | 结论 |
|---|---|---:|---:|---|---|
| c2（current best） | — | **11 067.3** | **3 342.3** | PASS | 基准 |
| c3 `dlt-hoist` | 把 `delta` 向量的 `vld` 提到行循环外（−1 vld/行，指令 −9%） | 11 073.1（+0.05%） | 3 342.7（+0.01%） | PASS | **无收益**，不合并 |
| c4 `unroll2` | 每次迭代两条独立的行链（手工 2 路展开，给调度器 ILP） | 11 076.2（+0.08%） | 3 342.1（−0.01%） | PASS | **无收益**，不合并 |

3 次重复的 spread ≤0.10%，两支相对 c2 的最大偏差 0.08% ⇒ **远小于 2% 的判平阈值**。这与 §3.1 结论 3 一致：
向量管道只占 AIV 时间的 31%，再削 epilogue 指令对整体时长没有影响 ⇒ 该方向已到平台期（plateau），
不必继续在 epilogue 上做组合优化。**Winner 保持 c2（结构最简单的一支）。**

**候选 vs current best 对比表（Round 2，平台测量）**

| candidate | workload | T_op (µs) | Δ vs c2 | us/it | aiv_vec_ratio | L0 / 逐位 |
|---|---|---:|---:|---:|---:|---|
| c2（best） | ds-v3-4k-bf16 | 11 067.3 | — | 1.5909 | 31.6% | L0 33/33；dk/dv 逐位 |
| c3 dlt-hoist | ds-v3-4k-bf16 | 11 073.1 | +0.05% | 1.5917 | ~31.6% | 逐位 PASS |
| c4 unroll2 | ds-v3-4k-bf16 | 11 076.2 | +0.08% | 1.5921 | ~31.6% | 逐位 PASS |
| c2（best） | ds-v2-lite-3k-bf16 | 3 342.3 | — | 1.6703 | 33.3% | 逐位 PASS |
| c3 dlt-hoist | ds-v2-lite-3k-bf16 | 3 342.7 | +0.01% | 1.6705 | — | 逐位 PASS |
| c4 unroll2 | ds-v2-lite-3k-bf16 | 3 342.1 | −0.01% | 1.6702 | — | 逐位 PASS |

### 3.3 未采纳 / 未尝试的方向（含理由，供后续任务）

| 方向 | 判断 |
|---|---|
| **masked 臂也向量化**（对角带，4k 占 ~3% 迭代、3k ~8%） | 收益上限 ≈0.3–0.8% 的 T_op，且要把 `gi<seq_kv & gj<seq_q & gi<=gj+shift` 做成逐 lane 谓词（`vcmps`+`vsel`），风险 > 收益；**AIV 已不是墙**，故不做 |
| **dk/dv tail cast 向量化**（每块固定成本的一部分） | 同上，AIV 只占 31%，tail 在 AIV 里更小；且它会动 `dk/dv` 的写回路径（硬契约），不做 |
| **AIC 的 L0 双缓冲**（唯一能再拿 ~2× 的结构性杠杆） | `L0A` 61 440/65 536（93.75%）、`L0B` 61 440/65 536（93.75%）；双版本需 `BN ≤ 21`（L0B），不可行。要改就得动 GEMM 的 operand 集合/累加顺序 ⇒ **会破坏 dk/dv 逐位**，本轮不做（属于设计层，见 §6） |
| 辅助内核 `_dq_land` / `ZerosLike` | 已在各自读数带宽顶（1.51 / 2.7 TB/s），perf3 §3.6 已定位；本轮不动 |
| `T.SimtVF(threads=)` / 每块 VF 数 | SIMD 臂已无线程概念（`T.SimdVF` 是寄存器级）；SIMT 只留 masked 臂，其 128 线程与 `dual_copy` 的 2:1 切分绑定，**不可调** |

### 3.4 A/B 交错确认（排除「批次间漂移」这一解释）

正式对比是「baseline 批（3 次）→ 候选批（3 次）→ final 批（3 次）」分批采集的。为排除时间漂移，
在目标 case `ds-v3-4k-bfloat16` 上补做**成对交错** A/B，顺序 A、B、B、A（`profiles/ab/p{0,1}{a,b}`）：

| 观测 | 顺序 | T_op (µs) | main (µs) |
|---|---|---:|---:|
| baseline | 第 1 次 | 13 175.9 | 12 348.0 |
| **candidate** | 第 2 次 | **11 066.7** | 10 240.4 |
| **candidate** | 第 3 次 | **11 072.7** | 10 246.0 |
| baseline | 第 4 次 | 13 141.9 | 12 311.4 |

4 次观测里**每个** baseline 都高于**每个**候选（配对差 2 069–2 109 µs，同向），顺序效应对候选只造成
0.05% 的差（11 066.7 vs 11 072.7）。交错中位：13 158.9 → 11 069.7（**−15.88%**），与分批结果
（−15.91%）一致 ⇒ 收益不是批次漂移。此确认只作噪声校验，不额外写 `perf_records.jsonl` 行。

### 3.5 Autotune Log

未使用 autotune：tiling 全是编译期常量（`_BN=96/_BM=64`），且已被 L0A/L0B/L0C 容量锁死（perf3 §3.4）；
本轮只动 epilogue 的表达式形态，参数面以手动分支完成（§3.1/§3.2）。

## 4. 精度回归

| 检查 | 命令 | 结果 |
|---|---|---|
| L0（33 例，含 request 隔离、atomic 契约、`a2_fast=False` arm 等价、rotation drain n_it=1/2/3、B=2 4-D） | `python perf_opt/MLADenseBwdOp.py --level L0` | **33/33 PASS**，max_diff 0.078373（99.8 s），日志 `logs/L0/L0_final.log` |
| 逐位 + 容差（4k-bf16） | `verify_parity.py --case ds-v3-4k-bfloat16 --cand perf_opt/MLADenseBwdOp.py` | dk/dv **bitwise yes**（0.0）；dq max_abs 4.883e-04，**0** 越界（baseline 自比 6 324） |
| 逐位 + 容差（4k-fp16） | 同上 `ds-v3-4k-float16` | dk/dv **bitwise yes**；dq 2.441e-04，0 越界（baseline 自比 28 646） |
| **逐位（B=2/S=8192，硬契约）** | 同上 `ds-v3-b2-8k-bfloat16` | dk/dv **bitwise yes**（0.0）；dq 4.883e-04，0 越界（baseline 自比 38 492） |
| 逐位（kimi 8k） | 同上 `kimi-k2-8k-bfloat16` | dk/dv **bitwise yes**；dq 9.766e-04，0 越界 |
| 逐位（smoke bf16 / fp16） | 同上两个 smoke case | bf16：dk/dv/dq **全逐位**；fp16：dk/dv 逐位、dq 3.052e-05 / 0 越界 |

日志：`logs/precision/parity_r1_fma_4k.log`、`parity_r1_fma_all.log`、`parity_r2_branches.log`。
`dq` 的残差与 `baseline vs baseline` 的 run-to-run 底噪同量级或更小（越界单元 0 vs 数千），是 store-atomic
到达序，不是算法差异。

## 5. Final Summary

### 5.1 最终版本

`perf_opt/MLADenseBwdOp.py`（= c2，round1 SIMD-fma），sha256
`cc5e7db19bc4b6f53b79326f80100bef43174c70802a455c1abfd789c73977f8`，candidate_id `r3-final-simd-fma`。
与基线唯一差别：`_epilogue` 的 **fast 臂**改为 `T.SimdVF` 的 `vaxpy/vexp/vcvt/vsts(PK_B32)` 链 + 生成码闸门
`_simd_body_gate`；masked 臂、tiling、调度、走线一律未动。

### Final Performance Test Data

同一最终候选（`r3-final-simd-fma` = `perf_opt/MLADenseBwdOp.py`，sha256 `cc5e7db1…`），3 次独立进程中位：

| kernel_id | workload_id | baseline_us | final_us | candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-b2-8k-bfloat16 | 94206.218 | 77295.391 | r3-final-simd-fma |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | kimi-k2-8k-bfloat16 | 23765.632 | 19467.08 | r3-final-simd-fma |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-4k-bfloat16 | 13168.41 | 11072.96 | r3-final-simd-fma |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v3-4k-float16 | 13165.781 | 11072.491 | r3-final-simd-fma |
| tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel::_bwd_kernel+_delta_kernel+_dq_land_kernel | ds-v2-lite-3k-bfloat16 | 3702.105 | 3342.6 | r3-final-simd-fma |

### 5.1b 最终结果明细（Δ / us/it / MFU / 回退判定）

| workload_id | Δ | us/it b→f | MFU(cube) b→f | aiv_vec_ratio b→f | 目标 | 达成 |
|---|---:|---|---|---|---|---|
| ds-v3-b2-8k-bfloat16 | −17.95% | 1.7918→1.4584 | 40.30%→49.12% | 87.9%→27.9% | ≤88 ms | ✓ 77.30 ms |
| kimi-k2-8k-bfloat16 | −18.09% | 1.8092→1.4706 | 39.88%→48.69% | 88.3%→27.8% | 不回退 | ✓ |
| ds-v3-4k-bfloat16 | −15.91% | 1.9173→1.5915 | 36.04%→42.86% | 84.9%→31.6% | ≤12.2 ms | ✓ 11.07 ms |
| ds-v3-4k-float16 | −15.90% | 1.9162→1.5916 | 36.03%→42.84% | 85.0%→31.5% | ≤12.2 ms | ✓ 11.07 ms |
| ds-v2-lite-3k-bfloat16 | −9.71% | 1.8676→1.6707 | 36.02%→39.89% | 80.6%→33.3% | ≤3.40 ms | ✓ 3.343 ms |

3 次重复 spread：0.02% / 0.05% / 0.04% / 0.07% / 0.10%（全部远小于 2%）。
**目标全部达成**：4k 11 073 µs ≤ 12 200 ✓、3k 3 342.6 µs ≤ 3 400 ✓、8k 77 295 µs ≤ 88 000 ✓；
kimi 同样 −18.09%，**无回退**（5 个 workload 全部改善）。

### 5.2 每轮改动与是否回退

| round | 改动 | 结果 | 是否进入最终版 |
|---|---|---|---|
| 0 | 无（起点 = 生产 A5 版） | — | — |
| 1 c1 | fast 臂 SIMD（mul+sub 拼参数） | dk/dv **非逐位**（1 ulp，根因=缺 fma 融合） | **弃用（回退）** |
| 1 c2 | fast 臂 SIMD（`vaxpy` 融合参数） | 逐位 PASS，4k −15.96% / 3k −9.72% / 8k −17.97% / kimi −18.10% | **采纳** |
| 1 收尾 | `_simd_body_gate` 加 `a2_fast` 跳过（`a2_fast=False` 构建不含 SIMD 臂，L0 arm-equivalence 用例会误触闸门） | 只影响编译期自检，**不改设备码** | 采纳（修正） |
| 2 c3 | 提出 `delta` 的 `vld` | +0.05%/+0.01%（噪声） | 否（无收益） |
| 2 c4 | 2 路行链展开 | +0.08%/−0.01%（噪声） | 否（无收益） |

### 5.3 与上一轮判定的对照

| perf3 §5.4 的阻塞项 | 本轮结论 |
|---|---|
| ①「SIMT VF 向量宽度固定 8 B，`coalesced_width` 无效」 | 成立，但**不再相关**：SIMD 面直接给出 256 B/指令 |
| ②「ascend dialect 不导出 v 前缀 tile 算子」 | 成立；本轮用的是 `T.simd.*`（寄存器级），不需要 v 前缀 tile 算子 |
| ③「SIMD 缺 fp32→bf16 窄化打包」 | **不成立（已证伪）**：`vcvt(part=0)+vsts(PK_B32)+pset(32)` 稠密且逐位，§1.1/§1.2 有实测 |
| ④「VF 之外不允许 cast」 | 成立；本轮 cast 全在 `T.SimdVF` 内 |
| ⑤「BN 被 L0 容量夹住 ⇒ AIC 串行无法消除」 | 成立，且**现在是唯一剩下的墙**（§3.1 结论 3） |
| ⑥「16 列窄条绕 scatter 破坏逐位」 | 未涉及 |

## 6. Skill Retrospective

| area | issue | evidence | 建议 |
|---|---|---|---|
| 上一轮结论的证据强度 | perf3 用一条**失败**的 API 路径（`vpack`）否证了整个方向（"SIMD 面不可表达"），没有在同一 API 面内枚举等价路线，也没有回到**仓内已采纳的反例**（`_dq_land_kernel` 的 `PK_B32`）。这直接把一个 −16% 的收益推迟了一轮 | 本文件 §1.1；`_dq_land_kernel` 的 `CONST-950-vcvt-narrow-store-pack-b32` repro 早已断言 ``PK_B32`` 稠密 | 负面结论（"某能力不可表达"）必须写成「**已枚举的路线 X、Y、Z 都失败**」并附每条路线的失败点；同时强制检索 pattern-library / 同仓已采纳实现里的等价用法。建议进 `_shared/standards` 的能力缺口条目 schema：`enumerated_routes` 字段必填 |
| 1 ulp 级别的逐位分歧定位 | 「exp 逐位」被验证过就以为整条链逐位；实际分歧在 `st*scale - lse` 的 **fma 收缩**（标量 C 代码被 clang `-ffp-contract=on` 融合）。定位方法是**把中间 fp32 值也写出来**（`NORM_B32` 稠密 store）再分段比较 | §1.2 表；`probe_stage_isolation.py`（4 025/786 432 差）、`probe_arg_vs_exp.py`（mul+sub 4 149 差 / fma 0 差、`vexp` 0 差） | 逐位契约的向量化改造，标准动作应是「**先把每个中间量落盘比较，再谈整链**」；标量参照的表达式必须假定可能被 fma 收缩，两种拼法都要试。`vt.cast`/`T.exp` 之类的"已验证逐位"结论不能外推到**参数表达式** |
| SIMT→SIMD 的收益来源 | 直觉会以为收益来自"指令数变少"；实测收益来自**访存粒度**（SIMT 固定 8 B/线程 vs SIMD 256 B/寄存器）与**逐元素地址/谓词开销**。指令条数两者接近（每 64 元素 ~10–11 条） | §3.1 结论 2：c2 比「删掉全部算术」的 p1 还快 | 在 SIMT 8 B 宽度被 codegen 固定的平台上，"向量化 = 减少指令"的估计会低估收益；应改用**每元素字节数**建模 |
| 收益上限与平台期的判断 | round 2 两支各削 ~9% 的向量指令量，整体 0%（AIV 只占 31%）⇒ 一旦 `aiv_vec_ratio` 落到 1/3 以下，epilogue 侧就没有剩余空间了 | §3.2 | 判定"epilogue 是否还值得优化"的量纲应直接看 `aiv_vec_ratio`/`aiv_vec_time`，而不是 T_op 的差值探针（差值含 AIC 的耦合） |
| 闸门（gate）的正向价值 | `_simd_body_gate` 在 L0 里抓到一次真实误用（`a2_fast=False` 构建不含 SIMD 臂），否则会静默跳过自检 | §5.2 round1 收尾 | `T.simd` 类原语必须配"生成码 token 闸门"，且闸门条件要跟着构建期开关走 |

### 6.1 Value Point Proposals

| title | vp_type | evidence | repro | toolchain_stamp |
|---|---|---|---|---|
| **「fp32→bf16/fp16 窄化在 Python SIMD 面不可表达」是错的**：`vcvt(part=0, sat=False)` + `vsts(dist="PK_B32", mask=pset(32,"PAT_ALL"), extent=lanes/2)` 稠密写回，逐位等于 `__float22bfloat162_rn` / `(bfloat16_t)` | D（推翻既有负面结论） | `probe_simd_epilogue.py`：sentinel_left 0/3072、p16/dsT 3072/3072 逐位；`probe_stage_isolation.py` dsT 786 432/786 432 | `$PY examples/mla_dense_bwd_perf4/perf_opt/probe_simd_epilogue.py --dtype bfloat16` | tilelang 0.1.15 / CANN 9.2.1 / 950PR |
| **标量参照的 SIMT VF 会被 fma 收缩**：`T.exp(st*scale - lse)` 编译成融合乘加，SIMD 侧必须 `vaxpy(acc=-lse, st, scale)` 才能逐位；`vmuls`+`vsub` 在 786 432 元素上差 4 149 个 1 ulp | D（陷阱，含实测数字） | `probe_arg_vs_exp.py` 输出：`A argument: fma vs SIMT 786432/786432`、`mulsub 4149 sqrt`；4k 整算 dk/dv 非逐位 44 654 cells | `$PY …/probe_arg_vs_exp.py --dtype bfloat16 --tiles 256` | 同上 |
| **`T.simd.vexp` 与 `expf` 在真实 epilogue 输入上逐位相同**（786 432 元素，含 exp 下溢至 0 / exp(0)=1 / −88 角点），比 perf3 的 4096 样本强得多 | D | `probe_arg_vs_exp.py`：`B exp: vexp(same arg) vs expf 786432/786432` | 同上 | 同上 |
| **MLA-dense-bwd epilogue 的 SIMD 化收益**：4k −15.9% / 3k −9.7% / 8k −18.0% / kimi −18.1%，`aiv_vec_ratio` 84.9→31.6%；且比「删掉全部 epilogue 算术」的探针更快 | D | `perf_records.jsonl`（19 行，baseline/r1/r2/final）；`profiles/final/r1_simdfma/*` | `run_bench.py --impl perf_opt/MLADenseBwdOp.py --cases all --repeat 3` | 同上 |
| **SIMD 化的收益量纲是访存粒度，不是指令条数**：SIMT 8 B/线程 vs SIMD 256 B/寄存器，指令数两者接近（~10/64 元素） | P（方法） | §3.1 结论 2（c2 比 p1 快） | 同上 | 同上 |
| **逐位分歧的定位法：把中间 fp32 量也落盘**（`vsts` + `NORM_B32` 稠密 store 到 fp32 暂存），分段比较参数 / exp / 窄化三段 | P（方法） | `probe_stage_isolation.py` / `probe_arg_vs_exp.py` | 同上 | 同上 |
| **`aiv_vec_ratio < 1/3` 即 epilogue 侧的收益上限已尽**：round2 两支各削 ~9% 向量指令，T_op ±0.08% | P（判据） | §3.2 表 | `run_bench.py --cases ds-v3-4k-bfloat16,ds-v2-lite-3k-bfloat16 --repeat 3` | 同上 |

### 6.2 能力缺口登记（已在本轮执行更正）

- **已撤销** `.agents/platforms/toolchains/ascend/knowledge/capability-gaps.md` 的
  `CG-950-simd-narrow-pack-bf16`（标题改为「已撤销（2026-11-26，task perf4 实测证伪）」，保留 provenance，
  写入正确配方 `vcvt(part=0)+vsts(PK_B32)+pset(32)`、逐位/sentinel 证据、复现路径与工具链戳）。
  `CG-950-simt-vf-width-fixed` 里「与 narrow-pack 共同阻塞」的表述一并更新。
- **新增** `numerical-boundaries.md` 的 `TRAP-950-fma-contract-simt-ref`（标量参照 `(a*s)-b` 被 fma 收缩；
  逐位改写必须用 `vaxpy` 复现；`vexp`≡`expf` 同参数逐位），配自包含复现
  `repro/TRAP-950-fma-contract-simt-ref.py`（99 行，自带三条断言，本机已跑通：393 216 元素上
  mulsub 差 2 060 / fma 差 0 / exp 差 0）。
- `INDEX.md` 的能力缺口与数值边界两条 bullet 已同步。
- `kb_lint --toolchain ascend --hardware ascend-950pr-9579`：本轮新增/修改的条目**无 failure、无 warning**
  （仓库内另有 1 条与本轮无关的既有 failure：`repro/PL-950-deterministic-slot-alloc.py` 引用了任务工作区路径）。
- 版本绑定：tilelang 0.1.15 / CANN 9.2.1 / Ascend950PR_9579
  （`7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa`）。

## 7. 记录与清理

- `perf_records.jsonl`：**19 行**（5 baseline `round=0` + 5 `r1-c2-simd-fma` candidate + 4 `r2` 分支 + 5 `final`），
  全部为平台 msopprof 采集，append-only，未改写任何既有行。
- 分支/探针脚本：`probe_simd_epilogue.py`（窄化可表达性 + 逐位 + sentinel）、`probe_stage_isolation.py`
  （fp32 阶段隔离）、`probe_arg_vs_exp.py`（参数/exp 分离）、`dump_src.py`（设备码检视）；
  分支文件 `MLADenseBwdOp_r1a_mulsub.py`（逐位 FAIL 的证据）、`_r2_dlthoist.py`、`_r2_unroll2.py`。
- 设备码证据：`logs/round0/src_base.txt`（基线 SIMT 臂，`float2` + `expf` + `__float22bfloat162_rn`）、
  `src_r1_simd.txt`（mul+sub 版 SIMD 体）、`src_r1_fma.txt`（最终版：`vaxpy`+`vexp`+`vsts_pack_b32`）。
- `/tmp/tileops_msprof_*` 已清理；未触碰 `/workspace/TileOps-ascend950`；未改动基线 kernel/op/manifest/test/bench。

## 8. 生产采纳（Stage 5 交接，2026-11-26）

### 8.1 覆盖与备份

| 项 | 路径 | sha256 |
|---|---|---|
| 集成包（采纳前，备份） | `…/mla_dense_bwd_kernel/history_version/_bwd_kernel_pre_simd_epilogue.py` | `75119a74c6263491b01b845b5a113ecb550e4e0e9998fcb449bee41276e12305` |
| 集成包（采纳后，生效） | `…/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py` | **`cc5e7db19bc4b6f53b79326f80100bef43174c70802a455c1abfd789c73977f8`**（md5 `c8979b1cc38ea17c83dc0b58328c4a47`） |
| 本轮交付源 | `examples/mla_dense_bwd_perf4/perf_opt/MLADenseBwdOp.py` | `cc5e7db1…`（与生效文件**逐字节相同**） |

只改了这一处 + 备份；op / manifest / test / bench / wrapper 未动（wrapper 的
`from .mla_dense_bwd_kernel.perf_opt._bwd_kernel import _bwd_kernel` 切换块本来就是 perf_opt 分支，无需翻转）。

### 8.2 工厂签名核对（`inspect.signature`，cwd `examples/TileOPs`）

```
active module : tileops.kernels.attention.mla_dense_bwd.mla_dense_bwd_kernel.perf_opt._bwd_kernel
factory sig   : (batch, heads, dim_qk, dim_v, dense_seqlen_q, dense_seqlen_kv,
                 is_causal, scale, dtype, a2_fast=True, n_versions=2)
wrapper call  : _bwd_kernel(batch, heads, dim_qk, dim_v, seqlen_q, seqlen_kv,
                            is_causal, self.scale, self.dtype_str)      # 9 个位置参数
sig.bind(9 positional) -> OK      defaults = {a2_fast: True, n_versions: 2}
```

签名与 wrapper 调用点一致；`a2_fast=True` 是生效路径（SIMD fast 臂）。派发确实落在 perf_opt 模块。

### 8.3 回归

| 检查 | 命令（cwd `examples/TileOPs`） | 结果 |
|---|---|---|
| 单算子测试 | `pytest tests/ops/test_mla_dense_bwd.py -q` | **10 passed**（192.9 s，0 failed） |

### 8.4 单算子报告

`TILEOPS_TASK_DIR=…/examples/mla_dense_bwd TMPDIR=/workspace python -m tileops.reporting.cli run --op
MLADenseBwdOp --prof-mode msprof`

- **run-id `20261126_182101_207362_MLADenseBwdOp`**，`status=passed`，正确性 10/10、Avg Max Abs Error 1.32e-02。
- `invalid_acceptance_count=0`、`invalid_profile_count=0`、`profiler_fallback_count=0`、
  `kernel_filter_fallback_count=0`、`benchmark_failed=0` ⇒ **invalid_\* 全 0**。
- 逐 case（`t_op_us` = 一次调用 6 个 launch 之和；管道占比取自报告自带的 `PipeUtilization` 原始 CSV）：

| case | T_op (µs) | `_bwd_main` | `_delta_main` | `_dq_land` | ZerosLike | MFU | aic_cube_share | aiv_vec_ratio |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| ds-v3-4k-bf16 | **11 053.1** | 10 242.5 | 187.1 | 401.0 | 218.0 | 42.9%（cube 43.8%） | 0.505 | 0.316 |
| ds-v3-4k-fp16 | **11 055.8** | 10 244.9 | 186.7 | 401.3 | 218.4 | 42.9%（cube 43.8%） | 0.505 | 0.316 |
| ds-v3-b2-8k-bf16 | **77 265.0** | 73 976.6 | 715.3 | 1 604.4 | 964.2 | **49.1%**（cube 50.1%） | 0.537 | 0.280 |
| kimi-k2-8k-bf16 | **19 455.4** | 18 645.8 | 188.1 | 402.8 | 214.3 | 48.7%（cube 49.7%） | 0.531 | 0.279 |
| ds-v2-lite-3k-bf16 | **3 349.0** | 3 055.9 | 72.4 | 151.5 | 65.1 | 39.8%（cube 40.6%） | 0.488 | 0.334 |

同 case 其余管道：8k `aic_mte1 0.500 / aic_mte2 0.490 / aic_fixpipe 0.402`；4k `0.479 / 0.432 / 0.364`；
kimi `0.505 / 0.437 / 0.378`；3k `0.464 / 0.420 / 0.356`；AIV 侧 8k `mte2 0.083 / mte3 0.108 / scalar 0.040`。

### 8.5 与上一份生产报告（`20261126_165342_701834`，同管线同 shape）

| case | 采纳前 T_op (µs) | 采纳后 T_op (µs) | Δ | MFU b→a |
|---|---:|---:|---:|---|
| ds-v3-4k-bfloat16 | 13 162.3 | **11 053.1** | **−16.0%** | 36.03→42.91% |
| ds-v3-4k-float16 | 13 149.9 | **11 055.8** | −15.9% | 36.06→42.90% |
| ds-v3-b2-8k-bfloat16 | 94 075.4 | **77 265.0** | **−17.9%** | 40.32→**49.10%** |
| kimi-k2-8k-bfloat16 | 23 800.3 | **19 455.4** | **−18.2%** | 39.85→48.74% |
| ds-v2-lite-3k-bfloat16 | 3 697.0 | **3 349.0** | −9.4% | 36.08→39.83% |

与 perf4 的独立采集（77 295.4 / 11 073.0 / 11 072.5 / 19 467.1 / 3 342.6）在 0.4% 内一致 ⇒ 生产安装行为与
调优环境等价。**无回退**：5 个 case 全部改善（最小 −9.4%，最大 −18.2%）。

**关于 acceptance 列**：报告的算子类别 acceptance 目标是 **MFU 90%**（`reporting/acceptance.py` 的
"others" 档），该算子 0/5 未达；采纳前那份报告同样是 **0/5 FAIL**（best 40.32%），因此这是**目标分类问题
（dense MLA backward 不可能逼近 dense GEMM 峰值的 90%），不是本轮引入的回退**；实际 MFU 从 40.3% 升到 49.1%。
同时报告 `blocked_notes` 提示 `report-underreports: use t_op_us`——表里的 `Latency (us)` 列取的是单条
`Range`/`ZerosLike` 样本，不是算子时延；本节的 T_op 一律用 `t_op_us`。

### 8.6 回退方法

```
cp …/mla_dense_bwd_kernel/history_version/_bwd_kernel_pre_simd_epilogue.py \
   …/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py     # sha256 75119a74… 即恢复 A5 版
```

遗留文档债（本轮约束不允许改）：`mla_dense_bwd_kernel/perf_opt/__init__.py` 的包 docstring 仍只描述
A5 版的三处改动（md5 `dbc75010`），建议后续由集成阶段补上 SIMD epilogue 这一段。
