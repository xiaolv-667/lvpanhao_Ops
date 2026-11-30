# 950PR 已实测可用形态（batch2）

本文件承载 ascend 工具链在 950PR 上实测**可用且语义已确认**的构造：AIV 子块号读取、UB 标量索引、
行标量广播、动态界流水多版本、K 尾掩蔽、多版本清零与多缓冲启用条件。条目按实测值记录适用条件，
复现脚本在 `repro/`（自包含，头部记录条目 id 与首验版本戳）。

---
id: CONST-950-aiv-sid-capture
kind: pattern
status: verified
origin_task: batch2-20261123 (mla_dense_bwd / _bwd_kernel Stage 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/CONST-950-aiv-sid-capture.py
provenance: 溯源见 origin_task；rows[0,32) 得 sid=0、rows[32,64) 得 sid=1000 与 L0-12 记录在 mla_dense_bwd/_bwd_kernel/RETROSPECTIVE.md Stage 3
apis: [T.call_extern, T.SimtVF, T.dual_copy]
dtype: [float16, bfloat16, float32]
---

# 混合 kernel 取 AIV 副块号的可用形态：kernel body 内 `asc_get_sub_block_id`

`T.call_extern("int64", "asc_get_sub_block_id")` 写在 kernel body（自动调度会把它落进
`if ASC_IS_AIV` 并作为 VF 实参传入）时，取到的值等于 `dual_copy` 的分片 id：单块 `[64]/[64]`
的 rows[0,32) 得 sid=0、rows[32,64) 得 sid=1000（行号编码进操作数），两个半区各自与 golden 一致。

不可用/受限的相邻形态：

- `with T.Vector(vector=2) as sid` 编译通过但运行值错且非确定（见 TRAP-950-aiv-sid-vector-frame）；
- `asc_get_sub_block_id()` 不能写在 `T.SimtVF` 内（`__simt_vf__` 无匹配重载）。

边界：结论限于「自动调度 `T.Kernel` + 显式 Vector 帧 + `dual_copy` 2:1」的混合结构；与
UB→L1 软件 dual_copy 混用会触发 SSA `dup sid`，不在本条覆盖范围。

---
id: CONST-950-ub-value-as-gm-row-index
kind: pattern
status: verified
origin_task: batch2-20261123 (rope / _rope_positions_kernel Stage 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/CONST-950-ub-value-as-gm-row-index.py
provenance: 溯源见 origin_task；`cs_ub[i,k] = COS[row_ub[i], k]`、块级 if/else 双分支与 out_idx 变体在一个 kernel 内断言，记录在 rope/_rope_positions_kernel/RETROSPECTIVE.md Stage 3
apis: [T.Parallel, T.macro, T.SimtVF, T.dynamic]
dtype: [float16, bfloat16, float32]
---

# UB 标量缓冲的值可直接作 GM 行下标（表驱动逐元素）

由更早的 `T.Parallel` pass 写入的 UB 标量缓冲可直接作 GM 行下标：
`cs[i,k] = TBL[row_ub[i], k]`，不需要退回 `T.alloc_local` + `T.serial` 展开。同一 kernel 内同时
验证可用：

- `@T.macro` 同时接收缓冲参数与 Python int 参数；
- 块级运行期 `if bx < nq:` / `else` 两支各开 `T.SimtVF`；
- `out_idx` + `T.dynamic` 的动态 extent 输出由 callee 正确分配（query-only `[4]`、key `[5,6]`、
  offsets `[6,7]` 三变体共存）。

真机 `atol=rtol=0` 逐位通过；22 个 16-bit 用例（含 `D=65`、`R=24`、`R<D`、±inf/NaN/65504）与
fp32 torch golden 的 `max_diff` 全为 0，仅 fp32 输出出现 ≤4.77e-07（1 ulp 级）。

边界：结论限于「小表按行载入 UB、块内所有 head 复用」的表驱动逐元素形态；不覆盖任意 stride 视图
或跨核表广播。

---
id: PL-950-simt-scalar-broadcast
kind: pattern
status: verified
origin_task: batch2-20261123 (engram_decode / _engram_step_kernel Stage 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-simt-scalar-broadcast.py
provenance: 溯源见 origin_task；`RESULT: scalar broadcast via T.Parallel(1) is per-lane and needs no barrier` 与 27 例 3 连跑逐位一致记录在 engram_decode/_engram_step_kernel/RETROSPECTIVE.md Stage 3
apis: [T.Parallel, T.SimtVF, T.alloc_reducer, T.copy]
dtype: [float16, bfloat16, float32]
---

# 行标量经 `T.Parallel(1)` 写入后可直接广播（无需 UB 暂存与 mem_bar）

行标量（`alpha`、`rv`、`rrms`）放在 `(1,)` fragment、由 `T.Parallel(1)` 写入时，在 `SimtVF` 内被
发射为每 lane 无守卫执行，因而对下一次逐元素 pass 天然广播：与内联 PrimExpr 形态逐位相同
（4×256 RMSNorm，2.38e-07 vs fp32 参考）。

同一实测族：4 个并发 reducer epoch 在同一 `T.Parallel` 内在 256 与 512 lane 上都数值可靠
（生成码 4 条独立 `AscendAllReduce<SumOp, T, 1, 0>`，scratch 偏移 2816/3328/3840/4352 float，
UB 峰值 24 576 B，与设计 §4.5 一致）；27 例 `max_y_diff = 7.6e-06`、
`max_state_diff = 1.95e-03`（= 2.0 处 fp16 1 ulp），每例 3 次发射逐位一致。

SIMT 侧不需要 `T.simd.mem_bar("VST_VLD")`：该规则只针对 SIMD `vsts → vld` 的同缓冲回读
（见 TRAP-950-simd-ub-store-load）。判据用「同一编译产物连跑 3 次位一致」，不凭直觉加屏障。

边界：结论限于 SIMT reducer / `T.Parallel` 写 UB 后经 `T.copy` 出栈的路径，覆盖 256/512 lane、
950PR 真机；不在 950DT 仿真与 64 lane 组合上作断言。

---
id: PL-950-dynamic-pipeline-2versions
kind: pattern
status: verified
origin_task: batch2-20261123 (mla_varlen_bwd / _delta_kernel Stage 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-dynamic-pipeline-2versions.py
provenance: 溯源见 origin_task；生成码 `(it − it0) & 1` 偏移与 T_q=65/200 数值断言记录在 mla_varlen_bwd/_delta_kernel/RETROSPECTIVE.md Stage 3
apis: [T.Pipelined, T.annotate_buffer_versions, T.copy]
dtype: [float16, bfloat16]
---

# 运行期界的 `T.Pipelined` 仍保留两版本缓冲

`T.Pipelined(it0, it1, num_stages=2)` 的界是运行期表达式时，`annotate_buffer_versions` 仍被兑现：
生成码里 `o_ub`/`do_ub` 的读写地址带 `(it − it0) & 1` 版本偏移（步长 8192 half = 一个 `(64,128)`
tile，第二操作数再 +16384 half），同步 event 也是 `(it − it0) & 1` 的成对
`asc_sync_notify/wait`；`D_v = 64/128/192` 三档几何均无 `did not enable multi-buffering` 告警。
同一循环体内的三条描述符可带运行期 count `min(64, total_q − t0)`。真机 `T_q = 65`（n=1）与
`T_q = 200`（n=8）残块逐位达容差。

对照边界：静态尾段若在 `T.Pipelined` **之外**写同一 UB 缓冲，AutoSchedule 会拒绝多版本
（见 CONST-950-tail-no-multibuffer）。两条现象一并说明「动态界」本身不损失第二版本，
「循环外写」才是失效源。

边界：结论为编译码 + 真机数值双证，限于上述几何与 dtype；不含 `num_stages > 2` 或 UB 侧显式
ping-pong 形态。

---
id: CONST-950-mmad-ktail-nonaligned
kind: pattern
status: verified
origin_task: batch2-20261123 (engram_decode / _engram_project_kernel Stage 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/CONST-950-mmad-ktail-nonaligned.py
provenance: 溯源见 origin_task；L0-ktail-519（max_diff 4.578e-05）与 Boundary-dmem17/1 记录在 engram_decode/_engram_project_kernel/RETROSPECTIVE.md Stage 3
apis: [T.gemm, T.copy]
dtype: [float16, bfloat16]
---

# `asc_mmad` 按有效 K 掩蔽尾 lane：K ∈ {1,7,16,17,263,519} 真机正确

收缩轴 `d_mem` 允许非 16 倍数、甚至小于 16：K ∈ {1, 7, 16, 17, 263, 519}（含「短于一个 K 块」
与「256 块 + 7 尾」）在真机上与 fp32 参考一致（`max_diff ≤ 3.1e-5`，atol/rtol 1e-3）；生成码
把长度写进 mmad 实参：`asc_mmad(..., M=(17-max(...)), K=(519-max(kt*256,263)), N=64, ...,
(kt==0))`。因此 `d_mem = 519` 不需要 host 补零到 16 的整数倍（补零会引入新张量并改变 kernel
参数）。

同族边界：`T.clear` 对 L1 区域要求 C0（16 元素）对齐，「K 尾块就地补零」不可表达，需改用
「有效 K 区间」进区域或 host 侧 pad；动态尾长的 `T.clear` 会直接编译失败。

边界：结论限于 950PR 的 Cube L1-操作数 GEMM 与其有效 K 掩蔽；不含 N/M 尾的非对齐结论。

---
id: CONST-950-clear-pad-all-versions
kind: constant
status: verified
origin_task: batch2-20261123 (mla_dense_bwd / _delta_kernel Stage 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/CONST-950-clear-pad-all-versions.py
provenance: 溯源见 origin_task；两段 4096 次标量存 + 两条 PIPE_S notify 的生成码与「有 clear vs 无 clear」对照记录在 mla_dense_bwd/_delta_kernel/RETROSPECTIVE.md Stage 3
apis: [T.clear, T.annotate_buffer_versions]
dtype: [bfloat16]
---

# 多版本 UB 缓冲上的 `T.clear` 覆盖全部版本与 pad lane（代价：标量循环）

`T.clear(buf)` 作用于 `annotate_buffer_versions` 给出两版本的 `alloc_shared` 缓冲时，lowering 为
PIPE_S 标量存循环（每次 8 B、`#pragma unroll`），清零**整个分配**，即两个版本都清、因此每个 pad
lane 都被写；没有 clear 时这些 lane 从不被写。实测生成码：两个 operand 各一段 4096 次 store 的
零填充循环（每段覆盖 2 版本 × 16384 B）+ 两条 PIPE_S notify；非 clear 变体无这些结构。带 padding
的几何上该展开还使编译时间约 15×。

含义：`D_v < DW`（如 `D_v = 64`、`DW = 128`）的 pad 分支可以依赖 clear 覆盖两版本，但这条依赖
属于编译器行为而非契约，工具链变更时应重跑该 repro。

边界：结论为编译码结构 + 真机数值（父任务 32 例，`max_diff ≤ 3.8e-6`），限于 UB 双版本场景；
不覆盖 `l0c`／`l1` 域的 clear（后者要求 C0 对齐）。

---
id: CONST-950-tail-no-multibuffer
kind: constant
status: verified
origin_task: batch2-20261123 (mla_dense_bwd / _delta_kernel Stage 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/CONST-950-tail-no-multibuffer.py
provenance: 溯源见 origin_task；`did not enable multi-buffering for buffer "o_ub"` 告警与 S=128/S=131 生成码对照记录在 mla_dense_bwd/_delta_kernel/RETROSPECTIVE.md Stage 3
apis: [T.Pipelined, T.annotate_buffer_versions, T.copy]
dtype: [bfloat16]
---

# 流水循环之外写同一 UB 缓冲会丢失多缓冲（性能项）

当 UB 缓冲既在 `T.Pipelined` 内被写、又在循环**之外**被写（静态 `nlast` 尾段）时，AutoSchedule
拒绝请求的 2 版本，流水装载保持单一 UB 基址并输出告警
`did not enable multi-buffering for buffer "o_ub"`。实测对照：

| 几何 | 流水内 GM→UB 目的地址 | 告警 |
|---|---|---|
| 无尾段 S=128（2 个流水迭代） | 随 tile 索引变化（双版本） | 无 |
| 有尾段 S=131 = 2×64+3 | 固定（单版本） | 有 |

该差异只影响性能：两种几何在真机上都与 golden 一致（`max_diff = 3.8e-06`）。行数动态、无静态
尾段的形态不受影响（见 PL-950-dynamic-pipeline-2versions）。

边界：结论来自编译码 + 父任务真机数值；不给出「尾段移出流水」的收益量化（Stage 4 事项）。

---
id: CONST-950-dma-vs-lane-gm
kind: constant
status: verified
origin_task: rope-RoPEFwdOp-20261124T171256Z (Stage 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-24
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/CONST-950-dma-vs-lane-gm.py
provenance: 溯源见 origin_task；逐变量口径与 169.9 MB RoPE 载荷的同比值观测记录在 perf_opt/opt_log.md §2（地板探针）
apis: [T.copy, T.SimtVF, T.Parallel, T.vectorized]
dtype: [float32, float16, bfloat16]
---

# 纯搬运算子：GM↔UB 走 `T.copy` 描述符比 per-lane 访问快 2–3 倍，per-lane 宽度 16 B 即饱和

被测算子：`Y = X`（1 读 1 写），`X` 为 4096×4096 fp32（134.2 MB），`T.Kernel(ceildiv(T, 4))`，
每块 4 行 × 4096 列，`T.SimtVF(threads=256)`。真机 `Task Duration(us)`（msopprof 单 launch）：

| 形态 | 时延 | 有效带宽 | 相对 DMA |
|---|---:|---:|---:|
| `T.copy` GM→UB→GM（MTE2/MTE3 描述符） | **89.8 µs** | 1.49 TB/s | 1.00 |
| per-lane `T.vectorized(4)`（16 B/lane，GM 直读直写） | 182.2 µs | 0.74 TB/s | 2.03 |
| per-lane 自动向量化（8 B/lane） | 286.8 µs | 0.47 TB/s | 3.19 |
| per-lane `T.vectorized(8)`（32 B/lane） | 291.4 µs | 0.46 TB/s | 3.24 |

同一比值在另一载荷（RoPE 的 query[4096,4096]+key[4096,1024]，167.8 MB）上复现：
124.5 / 245.3 / 322.2 / 352.5 µs，比值 1.00 / 1.97 / 2.59 / 2.83。

结论与适用条件：

- 纯访存 kernel 的 GM 侧优先写成 `T.copy`（block 级 2D region，行距与长度均为 32 B 倍数）；
  向量 pipe 只负责 UB 内的计算遍。
- per-lane GM 访问的有效带宽随宽度到 16 B 饱和，32 B 反而略差（后端拆成多次 8 B 访问）。
- 边界：结论是「1 读 1 写、无复用」的纯搬运；带 L2 复用或需逐元素索引（gather/scatter）的路径不在此列，
  后者必须 per-lane。时延含 block 级固定开销，换 tile 大小后比值应重测。

---
id: CONST-950-simt-lane-vec-8b
kind: constant
status: verified
origin_task: rope-RoPEFwdOp-20261124T171256Z (Stage 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-24
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/CONST-950-dma-vs-lane-gm.py
provenance: 溯源见 origin_task；被拒分支的生成码与实测记录在 perf_opt/opt_log.md §3 Round 2（H4）与 profiles/src/rope_round2_c2a_vec4_*.cce、profiles/experiments/c4_rot4_r0
apis: [T.SimtVF, T.Parallel, T.vectorized]
dtype: [float32, float16]
---

# SIMT VF 的 per-lane 向量访问上限是 8 B：`T.vectorized(4)` 仍降为两次 `float2`

在 `T.SimtVF` 内把逐元素遍写成显式 `for u in T.vectorized(4)`，生成码仍是
`*(__ubuf__ float2*)dst = *(__ubuf__ float2*)src`，并在内层再套一层 `for (u = 0; u < 2; ++u)`；
`float4`/`float8` 不出现。repro 断言该形态（`--time` 另测：16 B/lane 的显式形态 182.2 µs 仍优于自动 8 B 的
286.8 µs，差距来自每次迭代搬更多元素、循环开销更少，而不是更宽的向量指令）。

同一上限的实测后果（RoPE 原地旋转遍，`profiles/experiments/c4_rot4_r0`）：把旋转遍写成 `T.vectorized(4)`
后整体时延 150.4 → 214.7 µs **回退**；在被拒分支的生成码里该形态还在循环体内插入 `asc_syncthreads()`
（`profiles/src/rope_round2_c2a_vec4_*.cce`，in-place UB 读写触发保守依赖处理）。因此：
地址连续的逐元素遍交给自动向量化（8 B/lane），要更宽的搬运就走 `T.copy` 或 SIMD 路径。

边界：结论限于 `target="ascend"` + SIMT VF + fp32/fp16 的 UB/GM 逐 lane 访问；不改写 SIMD（`T.simd.vld/vsts`，
其寄存器宽度是 256 B）与 `T.copy` 描述符路径的结论。工具链升级后按 repro 重验。

同一上限的第二个独立证据（不同任务，2026-11-26，MLA-dense-bwd 的 epilogue 加宽尝试）：
`T.Parallel(_HN, _BM, coalesced_width=T.int32(8))` 可以编译（该参数须为 IntImm，写裸 `8` 报错），
dk/dv/dq 与基线逐位相同，但生成的 `simt_vf_0` 与不加注解的基线**逐行相同**（仍是 `float2` × 12 次迭代）
——`coalesced_width` 注解不改变 SIMT VF 的 codegen 向量宽度，8 B 是 codegen 常量
（origin_task: mla_dense_bwd-MLADenseBwdOp-20261126T113742Z，该任务 `perf_opt/opt_log.md` §3.1 c1；
登记为能力缺口 CG-950-simt-vf-width-fixed）。

---

id: PL-950-window-bulk-copy
kind: pattern
status: verified
origin_task: engram_gate_conv-engram_gate_conv-20261124T171256Z (Stage 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-24
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/TRAP-950-rowload-dma-chain.py
provenance: 溯源见 origin_task；`engram_gate_conv_perf/perf_opt/opt_log.md` §3 Round 2（r2_c5）
apis: [T.copy, T.annotate_buffer_versions, T.simd.vsts]
dtype: [bfloat16, float16]
---

# 整窗 2-D `T.copy` 取代逐行装载 + 行循环零 DMA（-19.9%）

**慢 → 快的关键改动**（`_engram_gate_conv_fwd_kernel`，行循环带 3 行因果 halo）：

```python
# before: 每行 3 条单行 copy，用完即等
for i in T.serial(rc + 3):
    r = t0 - 3 + i
    if r >= 0:
        T.copy(H[b, r, :], h_ub[:d]); T.copy(K[b, r, :], k_ub[:d]); T.copy(V[b, r, :], v_ub[:d])
    with T.SimdVF(): ...            # 计算里读 h_ub/k_ub/v_ub

# after: 每块 3 条 owned 整窗 + 3 条 halo 整窗，行循环内不再有 DMA
h_ub = T.alloc_shared((rc + 3, dw), dtype)          # 窗口按行索引
T.copy(H[b, t0 : t0 + rc, :], h_ub[3 : 3 + rc, :d])  # owned 行，静态度、动态度原点
if t0 >= 3:
    T.copy(H[b, t0 - 3 : t0, :], h_ub[0:3, :d])      # halo，块级标量守卫
for i in T.serial(rc + 3):
    with T.SimdVF(): ...            # 只读 h_ub[i, ch*VL]
```

**优化见解**：瓶颈不是字节也不是带宽（`aiv_mte2_ratio` 只有 0.31），而是每行一条描述符带来的
`asc_sync_wait(PIPE_MTE2, PIPE_V)`；把它从 27 次/块降到 1 次/块，同时 `aiv_vec_wait_ratio`
0.88 → 0.12。因果边界靠**块级标量守卫 + 头部零填充**表达，零填充行经同一确定性表达式得到
`g = fl(0.5·0)·r_v = 0`，因此行循环连 `if r >= 0` 都可以去掉。
配套：输出侧用 `(rc+3, d)` 暂存 + 1 条 2-D 落盘替代逐行落盘（见 TRAP-950-rowstore-mte3-drain）。

实测（`train-s96`，msopprof Task Duration，3 次独立采集中位）：11.084 → 8.875 µs；三个 tune
workload 全面下降 16–25%。**反向边界**：不要叠加行级预取（+16.5%，见 TRAP-950-rowload-dma-chain）。

边界：结论限于 1-D grid、单波、行内向量化轴 = 行内连续维、行宽 ≥ 512 B 的 16-bit 行；
窗口 3 行 halo 的因果守卫形态可直接复用，跨 `m` 的窗口需要额外的边界处理。

---

id: PL-950-serial-copy-chain-hoist
kind: pattern
status: verified
origin_task: engram_decode-engram_decode-20261124T171256Z (Stage 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-24
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/CONST-950-launch-floor-grid-sweep.py
provenance: 溯源见 origin_task；`engram_decode_perf/perf_opt/opt_log.md` §2.3/§3 Round 1；
  慢→快改动 = `perf_opt/experiments/mkvariant.py` 的 `SHIFT_BODY_OLD` → `SHIFT_BODY_NEW_C4`
apis: [T.copy, T.Kernel, T.alloc_shared]
dtype: [bfloat16, float16]
---

# 按 batch 串行化的 GM↔UB 搬运链 → 每个 batch 行一个块的整行窗口 copy

**慢 → 快的关键改动**（`_engram_project_kernel` 的 cache 左移，mix kernel 内）：

```python
# before: n_tiles 个块里，每块对全部 batch 串行（每次 = 2 条依赖 DMA + 1 次 sync）
if which == 0:
    if m0 == 0:
        shift_ub = T.alloc_shared((mcl - 1, block_n), dtype_str)     # 128 B 窄行
        for b in T.serial(batch):
            T.copy(conv_state[b, 1:mcl, n0:n0 + an], shift_ub)       # gm2ub
            T.copy(shift_ub, new_conv_state[b, 0:mcl - 1, n0:n0 + an])# ub2gm

# after: 只有在「每块串行 >1 条」时才切换（batch > n_tiles）；每个 batch 行一个块，
#        一条整行（连续）窗口 copy 对，与 Cube 投影并行
shift_wide_form = nshift > 0 and batch > n_tiles
if shift_wide_form:
    if bx < nb_shift:                                  # nb_shift = min(batch, grid)
        shift_ub = T.alloc_shared((nshift, d_pad), dtype_str)
        for r in T.serial(shift_reps):                 # batch <= grid 时 reps = 1
            b = bx + r * nb_shift
            if b < batch:
                T.copy(conv_state[b, 1:mcl, :], shift_ub)              # 整行窗口
                T.copy(shift_ub, new_conv_state[b, 0:nshift, :])
# else: 保留基线的窄切片形态（bash <= n_tiles 时它已天然并行）
```

**优化见解**：成本按**每块串行往返条数**计，不按字节计。serving-b8（batch=8、n_tiles=4）上
基线是 4 个块 × 8 条依赖往返 = **3.67 µs**；改写后每块 1 条 = **0.42 µs**，project launch
6.672 → 3.31 µs（−50%），T_op 9.466 → 6.385 µs（**−32.5%**）。反向边界（同任务实测）：
① `batch ≤ n_tiles` 时改写无收益（serving-b4：8 个块 × 4 条，0.68 µs，改写 0.71 µs）——
ND 生成的 device 代码在这些 shape 上与该改写**逐字节相同**，可用编译产物 sha 判定；
② 再把同一份搬运**按列切细到 16 个块**也无收益（serving-b4 4.835 vs 4.848 µs），
进一步证明是「往返条数 + 依赖 sync」而不是带宽；
③ 不要与行级预取叠加（`TRAP-950-rowload-dma-chain` 的反向结论）。

边界：结论限于「整块内单条串行搬运链 + 该搬运是纯 dtype copy（连续窗口）」；
若窗口跨 stride（非连续）则只能拿到部分收益。已在 `engram_decode` 的 `batch=8/17` 复现。

---
id: CONST-950-simd-vs-simt-elementwise
kind: constant
status: verified
origin_task: rope-RoPEFwdOp-20261125T120600Z (Stage 4 round 2)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-25
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/CONST-950-simd-vs-simt-elementwise.py
provenance: 溯源见 origin_task；逐块 PipeUtilization 与生成码（`__simd_vf__` vs `__simt_vf__`）记录在 perf_opt/opt_log.md
  §2/§3（round 2）；同形状 rotate 探针的时延对照见 repro
apis: [T.SimdVF, T.SimtVF, T.simd.vld, T.simd.vsts, T.simd.vmul, T.simd.vsub, T.simd.pset, T.copy]
dtype: [float32, float16, bfloat16]
---

# 逐元素旋转遍：`T.SimdVF` 向量寄存器比 `T.SimtVF` per-lane 快约 15–20%（同一 256 B 数据段）

被测算子：RoPE 旋转（`y_lo = x_lo·cs − x_hi·sn`、`y_hi = x_hi·cs + x_lo·sn`），tile 4 行 × 1024 列 fp32、
8 个 head × 128 列（`half = 64`），cos/sin 每行一次载入 UB；GM 两侧都是 `T.copy` 描述符搬运，
差别只在 UB 内的这一遍执行方式：

| 执行方式 | 每块向量忙时 | `aiv_vec_ratio` | 整 kernel（169.9 MB 载荷） |
|---|---:|---:|---:|
| `T.SimtVF` per-lane（8 B/lane，自动向量化） | 9.33 µs | 0.78 | 145.3 µs |
| `T.SimdVF` + 256 B 寄存器（`vld/vmul/vsub/vsts`） | **5.22 µs** | **0.53** | **121.4 µs** |
| 同形状自包含探针（repro，`--time`） | — | — | simt 130.8 µs → simd 113.9 µs |

说明与边界：

- 一个 SIMT per-lane 机器步只搬 8 B/lane，且实测约 10 cycle/64-lane 步（≈25.6 B/cycle）；SIMD 一条
  `vlds_norm/vsts_norm` 覆盖整个 256 B 向量寄存器，因此同样的访存次数下指令代价低一个量级。
  两者**访存次数相同**（每 pair 4 读 2 写），收益来自执行模型，不来自减少遍数。
- 适用前提：一次搬运的连续段 ≥ 向量寄存器宽度（fp32 64 元素 / 16-bit 128 元素，即 256 B）；
  `half·itemsize` 为 128 B 时 16-bit 数据必须经 `UNPK_B16` 解到 fp32 lane、落盘经 `PK_B32` + 32-bit
  掩码（见 CONST-950-vcvt-narrow-store-pack-b32），此时每 head 多两次 `vcvt`，收益被摊薄
  （本任务 16-bit prefill 段 67% MBU vs fp32 段 86%）。
- 数值：fp32 域运算、落盘一次舍入，与 per-lane 形态逐位等价（本任务 L1/L2 全部 `max_diff = 0`）。
- 几何不满足时（如 GPT-J 相邻对、`half % 64 != 0`）在**构建期**回落 per-lane 形态，不做运行期分派。
- 边界：结论限于纯访存/逐元素 UB 遍 + 已用 `T.copy` 搬 GM 的形态；含归约或 Cube 的混合 kernel、
  以及需要 `T.simd` 掩码序列的尾块形态不在本条范围。

---
id: PL-950-quantised-scatter-staging
kind: pattern
status: verified
origin_task: paged_cache_write-PagedKVCacheWriteFwdOp-20261126T122450Z (Stage 4 round 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-26
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-quantised-scatter-staging.py
provenance: 溯源见 origin_task；逐分支实测、PipeUtilization 分解与交错 A/B 记录在
  `paged_cache_write_perf3/perf_opt/opt_log.md` §3/§4
apis: [T.copy, T.SimtVF, T.Parallel, T.unroll, T.ascend_set_flag, T.ascend_wait_flag, T.ascend_pipe_barrier]
dtype: [bfloat16, float16, fp8_e4m3]
---

# 量化 scatter 的三件事：两池 load 提前、slot 一个描述符、lane 数与整波 tile

被测算子：paged KV cache 写（fp8 池，行 512 B，slot 随机，8192 次行级 UB→GM 描述符）。同一个
`tl.enable_auto_schedule=False` 的手动同步骨架上逐项加（每项单独分支、逐字节等价）：

| 改动 | 机制 | 4096x512 实测 |
|---|---|---:|
| 基线（round 2 结构：loadK→convK→storeK→loadV→convV→storeV） | — | 19.4 µs |
| 两池 load 都先发，再各自转换 | V 的 MTE2 藏在 K 的转换下 | **15.8 µs** |
| 转换 lane 数 1024 → 2048 | 转换遍是发射受限、不是带宽受限（每块向量时间 3.46→1.55 µs） | 11.4 µs（无 clamp 时；有 clamp 时两者打平） |
| 每块 slot 用一条 DMA 预取（替代逐行 GM 标量读） | store 循环不再等标量 GM 读 | **−16.5%**（交错 A/B：14.42→12.04） |
| tile 48x512x86 块 → 40x512x103 块 | 填满 56 核整波；行数 = 16k+8 的族避开 SIMT 分区退化 | 15.8→15.1（t=1024 时） |

关键边界（三条都是实测，不是推理）：

- **两池 load 提前**只要求两份行 tile 同时驻留 UB（`2 x rows x cols x (2+1) B`），且是纯重排，
  无新 buffer、无新 flag；适用前提是两池的目的行互不相同（本算子契约）。
- **slot DMA 的收益取决于瓶颈位置**：在 round 1（转换仍占 44% 每块时间）它是**打平**，round 2
  把转换压下去之后才变成 −16.5%。同一改动在两个瓶颈下结论相反，必须按当前 profile 复测。
- **lane 数 2048 的收益也绑定「无 clamp」形态**：一旦把逐元素 clamp（见 TRAP-950-fp8-clamp-semantics）
  加回来，1024 与 2048 打平（14.75 vs 14.86）—— lane 数买到的是发射吞吐，不是算术吞吐。
- **每行一条 512 B 描述符的代价是 ~1.7 µs/4096 行（56 核）**：把 80 条描述符砍到 2 条只省这么多，
  所以「多行合并成一个描述符」只在目的行连续时才有意义（随机 slot 下相邻概率 ~6%）。
- tile 行数若不是 `threads*4` 的整数倍会掉进部分分组路径：37x512（18944 元素 @1024 线程）
  实测 39.3 µs，是相邻 tile 的 2.6 倍。

边界：结论限于单卡 950PR、fp8 scatter、手动同步骨架（`tl.enable_auto_schedule=False`）的
单缓冲形态；未覆盖 2 版本 ping-pong（该结构在本任务出现不确定的 store-in-flight 误差，见
`paged_cache_write_perf3/perf_opt/opt_log.md` §4.3）。

---
id: PL-950-simd-rope-pair-rotate
kind: pattern
status: verified
origin_task: rope-RoPEFwdOp-20261126T203314Z
toolchain: TileLang ascend 0.1.15; CANN 9.2.1; 2026-11-26
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-simd-rope-pair-rotate.py
apis: [T.SimdVF, T.simd.vld, T.simd.vselr, T.simd.vmula, T.simd.vsts, T.simd.update_mask]
dtype: [float16, bfloat16]
---

# 用 `vselr` 做 RoPE 的相邻对 / 小 half 旋转（每 head 7 条指令）

**慢（before，SIMT 回落）**：GPT-J（相邻对）与 `half < 64` 的 NeoX 只能走 per-lane 遍 —— 每 pair
2 次表标量读 + 2 次数据标量读 + 2 次标量写，且 in-place 读写 hazard 使编译器在循环体内插
**两次 `asc_syncthreads()`**；实测 vec 占比 0.83（gptj）/ 0.75（phi-2），是两区域唯一的主瓶颈。

**快（after，寄存器形态）**：一个 64-lane fp32 寄存器装下一个 head 的整个旋转块（`2*half ≤ 64` 列），
`vselr` 提供「配对 lane」——GPT-J 是 `idx[j] = j^1`（相邻交换），NeoX 小 half 是
`idx[j] = j+half / j-half`（移位 half）——于是两种约定都塌缩成同一条三指令旋转：

```python
idx = T.simd.vld(idx_ub[0])                    # 每块一次，行不变
cs2 = T.simd.vcvt(T.simd.vld(cs2[i,0], dist="UNPK_B16"), "float32", part=0)  # [c0,c0,c1,c1,...]
sn2 = T.simd.vcvt(T.simd.vld(sn2[i,0], dist="UNPK_B16"), "float32", part=0)  # [-s0,+s0,...]
xv  = T.simd.vcvt(T.simd.vld(x_ub[i,h*dim], dist="UNPK_B16"), "float32", part=0)
xs  = T.simd.vselr(xv, idx)
acc[0] = T.simd.vmul(xv, cs2)
T.simd.vmula(acc[0], xs, sn2)                  # acc = x*cs2 + swap(x)*sn2
T.simd.vsts(x_ub[i,h*dim], T.simd.vcvt(acc[0], dt, part=0, sat=False),
            T.simd.update_mask(2*half, 32), "PK_B32")
```

- 两个旋转式（`x*c - y*s` 与 `y*c + x*s`）由**同一条乘加**覆盖：`cs2` 复制余弦，`sn2` 带符号复制正弦，
  所以比「教科书写法」少两次乘一次减。
- `vcvt(part=0)` 每个 32 位字只留低半 → `vsts(dist="PK_B32")` 稠密打包 → 掩码必须用 **32 位 lane**
  且限定 `2*half`（尾列保持装载值），见 `CONST-950-vcvt-narrow-store-pack-b32`。
- **`vselr` 便宜**：微基准里它只加 0.2–0.3 ns/head-row（相对 8.1 ns 的整链），不是慢操作。
- **前置条件（否则设备 507035，无编译诊断）**：`(dim*itemsize) % 32 == 0`（head 基址 32 B 对齐）、
  `dim >= 64`（64 列窗口不越出 chunk）、`2*half <= 64`。
- **负向边界**：单独的寄存器化在**小 tile 上可能是负收益**（phi-2 +14%），因为 `SimdVF` 调用有
  0.3–0.6 µs 固定开销（`CONST-950-simdvf-call-floor`）；必须先合并子块（减少调用次数）再比算术。
- `vcvt(part=0/1)` **不能**把一次 16-bit 整寄存器装载拆成低/高半区（part 选的是 even/odd 16-bit lane），
  所以 16-bit 的 lo/hi 仍需两次 `vld(UNPK)+vcvt`——本轮实测否证了这条捷径。

实测（生产 report 口径，950PR，任务 `rope_perf5`）：GPT-J 6b prefill **78.58 → 60.44 µs**、
phi-2 query-only **12.65 → 10.52 µs**、llama prefill-4k bf16 **75.70 → 62.02 µs**；34/34 精度通过。

---
id: PL-950-rope-whole-row-chunk
kind: pattern
status: verified
origin_task: rope-RoPEFwdOp-20261127T032454Z (Stage 4 round 6)
toolchain: TileLang ascend 0.1.15; CANN 9.2.1; 2026-11-27
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/PL-950-rope-whole-row-chunk.py
apis: [T.copy, T.Pipelined, T.SimdVF, T.SimtVF, T.Parallel]
dtype: [float32, float16, bfloat16]
---

# 列 chunk = 整行 ⇒ tile 成为连续 GM 段 + 表 gather 减份（RoPE 三路径 +5%~9%）

**慢（before）**：按「若干 head 一个列 chunk」切分（b2-2k fp32：8 head = 1024 元素 = 4 KB），于是
① 同一张 cos/sin 表被每个列 chunk 各 gather 一遍（q 4 份 + k 1 份 = 5 份/行）；
② 每个 q tile 的 DMA 是 `nrows × 4 KB`、行跨度 16 KB 的多条小 burst。

**快（after）**：让列 chunk 等于该张量的**整个行宽**（`hpc = heads`），并把行步长同比例缩小以保持块数：

```python
# 只改一个常量：每列 chunk 的元素数 = 该侧整行
_HPC_ELEMS_WIDE = 4096     # fp32: 32 head × 128 = 整行 q（16 KB/行）
_HPC_ELEMS_PRE  = 4096     # 16-bit NeoX 同上（8 KB/行）
_HPC_ELEMS_ILV  = 4096     # gptj: 16 head × 256 = 整行（8 KB/行）
# 行步长/子块同步调整（保持块数、UB 与流水）
_BT_WIDE, _STEP_WIDE = 4, 32      # blocks 640 → 256
_BT_ROT,  _STEP_PRE  = 8, 16      # blocks 384 → 512（step 16 保 decode 的 8 块）
_BT_ILV,  _STEP_ILV  = 2, 4       # blocks 1024 → 1024（保 decode b32 的 16 块）
```

- **机制 1（连续 tile）**：chunk 宽度 == 行跨度 ⇒ 相邻行在 GM 上首尾相接，`T.copy` 退化为
  单条 `nrows × chunk` 连续 burst（生成码里 `asc_copy_gm2ub_align(..., 1, n*chunk, ...)`）。
- **机制 2（表 gather 减份，主导项）**：表读字节 ∝ 列 chunk 数（`CONST-950-rope-table-gather-share-r6`）。
  b2-2k 从 10.1 MB/launch 降到 4.1 MB，去表 ablation 与纯拷贝地板重合（112.6 ≈ 112.4 µs）⇒ 该项就是全部差距。
- **纯拷贝下 run 4 KB→16 KB 几乎不提速**（1.492→1.494 TB/s，`CONST-950-rope-stream-floor`），
  所以「整行」的收益不是 burst 长度本身，而是**少 gather 几遍表**；别把它当成通用 DMA 结论。
- **动态 tokens 的取舍（必读）**：tokens 是动态符号，一个二进制要同时服务 prefill（4096）与 decode（32–64）。
  整行后每行 block 只剩 `2 × ceildiv(tokens, step)` 个，decode 会掉到 4 块：
  gptj b32 4.42 µs（8 块）/ 3.49 µs（16 块，step 4）；llama decode-b64 7.88 µs（step 32，4 块）/
  5.76 µs（step 16，8 块）。**块步长必须按最小 tokens 用例定**，prefill 侧的损失是这笔账的代价。
- 前置条件：整行 ⇒ `cols_pad` 变大（fp32 4096 元素 = 16 KB/行），UB 预算按 `bt × cols × itemsize × stages` 复核
  （b2-2k: 4×4096×4×3 = 192 KB + 表 16 KB < 248 KB；16-bit: 8×4096×2×3 = 192 KB + 8 KB）。
- 负向边界：`_TAB_VEC` 4→8（每 lane 32 B）**更慢**（+10%）；`bt` 加倍（8 行/子块）在 fp32 上更慢（117.3 vs 114.2）。

实测（生产 report 口径，950PR，任务 `rope_perf6`，同 session 与 round-5 内核对比）：
b2-2k fp32 **119.81/119.22 → 114.60/114.66 µs（MBU 87.8% → 91.5%）**、
prefill-4k bf16 **66.23/66.14 → 62.64/62.67**、fp16 **65.60/63.64 → 61.78/60.84**、
gptj-6b-prefill **60.88/60.10 → 57.13/57.09**、decode-b64 **6.23/6.04 → 5.83/5.82**；
phi-2 与 gptj decode-b32 设备码未变（b32 交错 A/B tie −1.7%）。精度 34/34。

---
id: PL-950-pipeline-nsub-equals-stages
kind: pattern
status: verified
origin_task: rope-RoPEFwdOp-20261127T062711Z (Stage 4 round 7)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-27
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro-missing
apis: [T.Pipelined, T.copy, T.SimdVF, T.SimdVF]
dtype: [bfloat16, float16]
---

# `T.Pipelined` 的每块子块数必须等于 `num_stages`（npnir 后端只做多缓冲）

`T.Pipelined(nsub, num_stages=N)` 在 ascend 后端**不做软件流水**（生成码是
`sync_wait(MTE3→MTE2) → copy_gm2ub → sync_wait(MTE2→V) → compute → sync_wait(V→MTE3) → copy_ub2gm`，
load 的发射排在上一子块 compute 之后，只有多缓冲版本）。等效的流水深度就是 `nsub`：
**`nsub == N` 时 DMA 才能在块内与计算重叠**，`nsub < N` 无重叠，`nsub > N` 多一轮同步。

RoPE（16-bit，vec 主导、块内 load→rotate→store 串行）在 950PR 上的实测：

| 形态 | 每块行数 = bt·nsub | 块数 | 平台时延 | 块内 mte2 占空 | vec 占比 |
|---|---|---:|---:|---:|---:|
| prefill-4k（bt8, nsub=**2**）| 16 | 512 | 61.86 µs | 45.1% | 86.0% |
| prefill-4k（bt8, nsub=**3**）| 24 | **342** | **57.70 µs（−6.7%）** | **53.5%** | 78.5% |
| prefill-4k（bt10, nsub=3）| 30 | 274 | 58.49 | — | —（波量化 4.9→5 波抵消）|
| prefill-4k（bt12, nsub=2, stages=2）| 24 | 342 | 59.43 | — | —（nsub≠stages）|
| gptj-prefill（bt2, nsub=2）| 4 | 1024 | 57.89 | 46.0% | 76.6% |
| gptj-prefill（bt2, nsub=**3**）| 6 | **684** | **51.37（−9.3%）** | 55.1% | 78.5% |
| gptj-prefill（bt2, nsub=4/5）| 8 / 10 | 512 / 410 | 53.32 / 57.07 | — | —（偏离即回退）|

用法：把 `_STEP_*`（= bt·nsub）当**派生量**，先定 bt（UB 包络/对齐），再取 `nsub = _NUM_STAGES`。
配套：块数下降会同时改善波量化，但块数掉到 `< 核数` 或落入「k 波 + 小尾巴」区间会反噬（见 PL-950-small-shape-one-wave）。

---
id: PL-950-rope-register-lane-pattern
kind: pattern
status: verified
origin_task: rope-RoPEFwdOp-20261127T062711Z (Stage 4 round 7)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-27
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro-missing
apis: [T.SimdVF, T.simd.vselr, T.simd.vmul, T.simd.vcvt, T.simd.vld, T.simd.vsts]
dtype: [bfloat16, float16]
---

# 按 lane 的 cos/sin 形态在寄存器里拼（`vselr` + 符号向量）取代标量 staging pass

RoPE 的 GPT-J（相邻对）/ small-half NeoX（lo|hi 半区）两条寄存器旋转路径，需要「每个 lane 一条
(c,s) 对」的形态：`cs2[j] = cos[j//2]`、`sn2[j] = ±sin[j//2]`（GPT-J）或 `cs2[j] = cos[j%half]`、
`sn2[j] = -sin[j%half] (j<half) / +sin[j%half]`。常见写法是**每块用标量 SIMT 一次 (step×64) 的
UB→UB 重排**（`if/else` + `%`/`//`），把这些形态物化到 `cs2_ub/sn2_ub`。

改成寄存器现场拼（每块只在 preamble 建两个行不变的索引/符号向量，64 lane）：

```python
# preamble（每块一次，64 lane）
idx_ub[j] = j ^ 1                     # 旋转伙伴（vselr）
pat_ub[j] = j // 2                    # 表广播索引（GPT-J）
sgn_ub[j] = -1.0 if j % 2 == 0 else 1.0     # float32
# SimdVF 内每行（行级摊销到 16~32 个 head）
c2 = vselr(vcvt(vld(cs_ub[row], dist="UNPK_B16"), "float32", part=0), pat)
s2 = vmul(vselr(vcvt(vld(sn_ub[row], dist="UNPK_B16"), "float32", part=0), pat), sgn)
```

实测（950PR，生产 report，同 session 两臂）：

| case | 物化到 UB（标量 pass）| 寄存器拼 | Δ | 标量占比/块 |
|---|---:|---:|---:|---:|
| phi-2 q-only bf16（rotary 32/80，32 head）| 10.19 µs | **8.21 µs** | **−19.5%**（含块数一波，见 PL-950-small-shape-one-wave）| 0.237 → 0.187 |
| gptj-6b-prefill fp16（rotary 64/256，16 head）| 57.95 | **51.49** | **−11.2%**（含 nsub=3）| — |

机制：省掉的是 (step×64) 个**标量** UB 读写 + 整除/分支，而新增的 3 条/行向量指令被「一行 16~32 个
head」摊薄；`aiv_scalar_time` 与 `aiv_vec_time` 在 AIV 上**串行相加**（≈aiv_time），所以省标量直接省块时间。
约束：`vselr` 的索引向量必须 64 lane 且与数据同 lane 宽度；符号向量用 float32（与算术同为 f32），
不要把 ±1 塞进 16-bit（会多一次 vcvt）。

---
id: PL-950-runtime-variant-dispatch
kind: pattern
status: verified
origin_task: rope-RoPEFwdOp-20261127T062711Z (Stage 4 round 7b)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-27
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro-missing
apis: [T.dynamic, T.Pipelined, tilelang.compile]
dtype: [bfloat16, float16]
---

# 「编译期常量 × 运行期符号」冲突 ⇒ 双编译 + 调用期分派（不要接受回退）

当 tiling 的一个参数必须是编译期常量（`nsub` 静态 → 行步长 `step = bt·nsub` 静态），而 `tokens` 是
`T.dynamic` 符号时，**大 shape 与小 shape 的最优常量相反**。此时不必二选一：

```python
def _program(units_per_block, staged, step_pre=_STEP_PRE):   # 同一 prim_func，参数化常量
    ...
if not uses_that_knob:                  # 其它几何仍只编译 1 份（零额外编译/内存）
    return _program
return _StepVariantProgram(small=_program(..., 16), large=_program(..., 24), threshold=384)

class _StepVariantProgram:              # 交给上层的 callable 位置参数不变
    def __call__(self, *a, **kw):
        n = a[0].numel()                # host 事实，不进 kernel、不进采集窗口
        return (self._large if n >= self._threshold else self._small)(*a, **kw)
    def __getattr__(self, name):         # get_kernel_source 等自省转发
        ...
```

RoPE 实测（生产 report，4 次中位）：decode-b64（64 token）**6.54 → 5.80 µs**，prefill-4k（4096）**57.39 µs（91.4% MBU）**，
两者同时最优。阈值必须**实测**：64/128/256 处 16 行步长赢 3–9%，384 打平，512 起 24 行步长赢 5–34%（512 处 −34%）。

适用条件与边界：
- 冲突只来自**一个**编译期常量（可参数化的工厂参数），而不是 grid/shape 分派；
- 分派只看 host 侧事实（张量 shape/元素数），**不改变 wrapper / op / 调用签名**；
- 每份变体都要单独跑过精度套件（本例两份各 34/34），并保留分块不变量（`step = bt·nsub`）；
- 编译开销：只在该几何真的用到这个旋钮时才翻倍（本例 16-bit NeoX 路径；fp32/交错/small-half 仍单份）。
