# 950PR GM↔UB 存储与搬运陷阱（batch2 实测）

本文件承载 ascend 工具链（`target="ascend"`）在 950PR 真机上实测的 GM↔UB / L0C↔UB 存储与
region 搬运陷阱。条目只陈述实测现象与可用形态；数字与适用条件内嵌，复现脚本在
`repro/`（脚本自包含，头部记录条目 id 与首验版本戳）。工具链变更后按 front-matter
`status` 与 `kb_stale_check` 触发重验。

---
id: TRAP-950-fp8-scalar-store
kind: trap
status: verified
origin_task: batch2-20261123 (paged_cache_write / _paged_cache_write_kernel Stage 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/TRAP-950-fp8-scalar-store.py
provenance: 溯源见 origin_task；设备码 dump（`*(__gm__ fp8_e4_4_t*)` vs `KPages[...] = tl::float_e4m3_t`）与 L0/L1/L2/boundary 逐字节比对记录在 paged_cache_write/_paged_cache_write_kernel/RETROSPECTIVE.md Stage 3
apis: [T.SimtVF, T.Parallel, T.copy]
dtype: [fp8_e4m3, float16, bfloat16]
---

# 标量 e4m3 GM store 静默写 0（向量化退化的判定）

在 950PR（dav-3510）+ CANN 9.2.1 上，fp8_e4m3 的 GM 直写只有向量化形态正确；两条强制标量化的
写法都写 0，而编译、运行、退出码全部正常：

1. 单个 store 的并行域恰好每线程 1 元素（`block_rows * cols == threads`）；
2. 同一 `T.Parallel` 循环体内出现两个 fp8 store（K/V 双池合并写）：向量化放弃，两个 store 均
   退化为标量 e4m3 store。

同结构的 16-bit（fp16/bf16）双 store 单循环不受影响（L0-1/L1-2 通过），因此该退化只由**目标
dtype** 决定，不能由「同结构 16-bit 已验证」外推。判定依据是生成码宽度：
`*(__gm__ fp8_e4_4_t*)`（向量，可信）vs `KPages[...] = tl::float_e4m3_t(...)`（标量，本后端写 0）。

可用形态：把两个池拆成同一 `T.SimtVF` 块内的两个 `T.Parallel` 循环（每体内一个 fp8 store），
并加编译期 guard `block_rows*cols/threads >= 2`（`threads=128` 时 `block_rows*cols >= 256`）。
该形态下 L0 10/10、L1 2/2、L2 3/3、boundary 10/10，逐字节 `max_diff = 0`。

边界：结论限于 fp8_e4m3 的 GM 直写路径与所列两种标量化触发条件；不包含 e5m2、UB 内 fp8 暂存或
经 L0C 的 fp8 落盘。

---
id: CONST-950-vcvt-narrow-store-pack-b32
kind: trap
status: verified
origin_task: batch2-20261123 (mla_dense_bwd / _dq_land_kernel Stage 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/CONST-950-vcvt-narrow-store-pack-b32.py
provenance: 溯源见 origin_task；探针 history_version/stage3_probe_sentinel.py 与 stage3_probe_map2.py 的逐槽映射记录在 mla_dense_bwd/_dq_land_kernel/RETROSPECTIVE.md Stage 3
apis: [T.simd.vcvt, T.simd.vsts, T.simd.pset]
dtype: [float32, float16, bfloat16]
---

# vcvt 窄化落盘：PK_B32 + 32 位 lane 掩码是唯一稠密形态

`T.simd.vcvt(src_f32x64, "float16"|"bfloat16", part=0, sat=False)` 的结果寄存器有 128 lane，
64 个结果落在**偶 lane**（每个 32 位字一个值）。因此稠密写回必须 `dist="PK_B32"`，且掩码宽度
必须是 **32 位 lane**（`T.simd.pset(32, ...)`）。

实测（int32/fp16 落盘分布，内核内 sentinel 预填后计数）：

| 形态 | 正确槽位 | 未写（sentinel 残留） |
|---|---|---|
| `PK_B32` + mask=32 | 256/256 | 0 |
| `PK_B32` + mask=16 | 128/256 | 128 |
| `NORM_B16` + mask=16 | 4/256 | — |

逐槽映射为 `[0..31 正确, 32..63 未写, 64..95 正确, 96..127 未写, …]` —— 即 16 位掩码只启用 64 个
32 位 lane 中的 32 个。`NORM_B16` / `PK_B16` 均能编译、在写到的槽上数值也正确，只是漏写一半，
所以「同进程复跑读到上次残留的正确值」会掩盖缺陷（UB 内容跨 launch 保留）。

本现象在 `_dq_land_kernel` 上表现为 192 列中 96 列从未被写；设计期把 `vsts` 的分布取成
`NORM_B16` 的依据只是「编译通过」，实现期耗 6 个探针才定位。

边界：结论限于 f32→16 位窄化后的 **UB 落盘分布**；不覆盖 vcvt 的数值语义（见
CONST-950-vcvt-rs-disable-ieee / CONST-950-vcvt-sat-false-overflow-inf）。

---
id: TRAP-950-shared-shift-copy
kind: trap
status: verified
origin_task: batch2-20261123 (moe_permute_align / _make_align_kernel Stage 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/TRAP-950-shared-shift-copy.py
provenance: 溯源见 origin_task；真机 `(8,384,64)` 首跑 cumsum/npost 失配与双 buffer 修复后的 29 例 max|diff|=0 记录在 moe_permute_align/_make_align_kernel/RETROSPECTIVE.md Stage 3
apis: [T.copy, T.fill, T.SimtVF]
dtype: [int32]
---

# UB→UB 非对齐目标偏移的 T.copy 产出 lane-wrong 数据

`T.copy(src[0:N-k], dst[k:N])` 在 950PR 真机上对 k = 1, 2, 4, 8, 16, 32 全部与参考移位逐元素
不等。把移位项交给这种 copy 承载的双调（Hillis–Steele）前缀扫描**照常跑完并给出看似合理的整数**，
但第 0 步即错：`(8,384,64)` 的 `cumsum` 全错、`npost` 得 384（应为 448）。

误差形态不保证是干净的 k 位移：相邻几何里观察到提前一个 lane，因此不能按「错位 k」去补。

可用形态：**双 buffer 交替 + 零 halo，全程不发生 shared→shared copy**。数据放 `[N,2N)`、
`[0,N)` 预置 0；每步 `dst[N+e] = src[N+e] + src[N+e-k]`，奇偶步用 python 级分支选 buffer；
末态左移一位写 `s_pref[0..N]`（补位 lane 得 total）。`E_pad=384`（9 步）与 `E_pad=64`（6 步）
的 inclusive/exclusive 结果均精确。

边界：结论限于 UB→UB（`shared` 域内）带非对齐目标偏移的 region copy；原址原地扫描
（`s[e] += s[e-k]`，无 copy）不在本条覆盖范围。

---
id: TRAP-950-l0c2ub-single-aiv
kind: trap
status: verified
origin_task: batch2-20261123 (mla_dense_bwd / _bwd_kernel Stage 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/TRAP-950-l0c2ub-single-aiv.py
provenance: 溯源见 origin_task；P1 最小运行期探针与 L0 13/13 记录在 mla_dense_bwd/_bwd_kernel/RETROSPECTIVE.md Stage 3
apis: [T.copy, T.dual_copy]
dtype: [float32, float16, bfloat16]
---

# 整 tile `T.copy`(L0C→UB) 只落一个 AIV 的 UB（dual_dst_mode=0）

混合 kernel（`__mix__(1,2)`）里 `T.copy(c0, ub)` 编译为
`asc_copy_l0c2ub(..., dual_dst_mode=0, ...)`，只写一个 AIV 的 UB；随后两个 AIV 都执行整 tile
向量段，其中一个读到脏数据。实测：plain copy 3839/4096 元素错、1024 个元素从未被写；
换成 `T.dual_copy` 2:1 半区分片后 0/4096 错。

可用形态：L0C→UB 一律 `dual_copy` 2:1（M 分片 `[M,N]↔[M/2,N]` 与 N 分片
`[M,N]↔[M,N/2]` 均实测可用），L1/GM 目的侧仍可保持整 tile 由两个半区拼回。该形态要求同 dtype
（fp32 中转），跨 dtype 由前端硬拒绝。

边界：结论限于 AIC 写 L0C、两个 AIV 读 UB 的混合结构；纯 Vector kernel（无 AIC 生产 L0C）
不涉及该路径。

---
id: TRAP-950-l0c-region-store-stride
kind: trap
status: verified
origin_task: batch2-20261123 (shared_expert_mlp / _gemm_basic_kernel Stage 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/TRAP-950-l0c-region-store-stride.py
provenance: 溯源见 origin_task；L0-7/L0-11/L0-12/L1-t1-down 改前全错（766 元素超差、max_err 5.5e1）改后 0 超差，记录在 shared_expert_mlp/_gemm_basic_kernel/RETROSPECTIVE.md Stage 3
apis: [T.copy]
dtype: [float32, bfloat16, float16]
---

# L0C→GM 源 region 截断在非整 16 行时用 ceil16(am) 当行距

`T.copy(c0[:am, :an], C[m0:m0+am, n0:n0+an])` 在 `am` 不是 16 行组整数倍时，lowering 以
`compact_src_region.outer1->extent * row_frac`（= `ceil16(am)`）作为**源行距**而非 tile 行数，
尾块从第 16 列起全部错：`m=48, bm=32` 时 766 个元素超差、`max_err = 5.5e1`，且编译器不报错。

可用形态：**源 region 取整块、目的 region 截断** —— `T.copy(c0, C[m0:m0+am, n0:n0+an])`，改后
0 超差。`block_m = 16` 时两种写法都对，因为此时 `ceil16(am) == block_m`，所以「小 tile 上验证过」
不构成安全性证据。

UB→GM 方向的区段截断不存在该行距问题（`L0-8b-k0-tails` 在 `am=16/an=44` 双尾块下 strict equal）。

边界：结论限于 L0C 出数（`T.copy` 与 `dual_copy` 的 L0C 源）在 16 行组不齐时的源侧截断；
目的侧截断在 L0C→UB 与 UB→GM 均安全。

---
id: TRAP-950-partial-gm2ub-load
kind: trap
status: verified
origin_task: batch2-20261123 (moe_permute_align / _make_small_batch_kernel Stage 3)；第二证 mla_dense_bwd + mla_varlen_bwd 的 `dk` NaN 轮（2026-12-01，消费侧视角）
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23 / 2026-12-01
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/TRAP-950-partial-gm2ub-load.py
provenance: 溯源见 origin_task；首轮 L0 15/17 与修复后 31 例全过记录在 moe_permute_align/_make_small_batch_kernel/RETROSPECTIVE.md Stage 3；第二证记录在 mla_dense_bwd / mla_varlen_bwd 的 RETROSPECTIVE.md「`dk` NaN 修复」轮（工作区归档，允许失效）
apis: [T.copy, T.fill, T.if_then_else]
dtype: [int32, float32, bfloat16]
---

# GM→UB 部分块 T.copy 按 32 B 上取整并覆盖相邻槽

`asc_copy_gm2ub_align` 把长度上取整到 32 B（8 个 int32）写入 UB：`n % 8 != 0` 时
`n .. ceil8(n)-1` 被 GM 越界读到的垃圾覆盖。canary 探针实测（写入值 `0x07070707`）：

| n | 被覆盖槽数 |
|---|---|
| 1 | 7 |
| 7 | 1 |
| 8 | 0 |
| 9 | 7 |
| 23 | 1 |

**UB→GM 方向不越界写**（同探针 P=1/23/18 尾块无溢出），两个方向不可互推。

后果形态：以「常量 padding + 固定热循环上界」替代边界守卫时，padding 落在 `[n, chunk)`，而
copy 与 fill 写域不相交 ⇒ 两者无依赖边，编译器不保证 fill 在后，padding 被 GM 垃圾覆盖、热循环
把垃圾计入直方图（本算子实测 `total` 15→20、1→8 的静默错算）。

可用形态：热循环上界取精确元素数（构建期 `tail = m*UNROLL + r` 拆分），UB 缓冲尾部留至少 8 元素
guard band（本 kernel 用 32）。

边界：结论限于 GM→UB 的部分块搬运粒度；不含 UB→GM 写回路径。

**补充（MLA bwd 2026-12-01，消费侧视角）**：一维 GM→UB 部分长度拷贝对「有效长度之后」的 lane
**在任何情形下都不写 0**——32 B 上取整时被越界读到的垃圾覆盖（上表），长度恰为对齐值时则**完全不触及**、
保留上一轮残留；两种情况尾 lane 都是「未定义」而非零填充（2-D / L1 拷贝才有 `asc_fill_l1`）。
配套反例：**`T.fill(0)` + copy 的「先清零再拷」不可靠**——copy 的写回域超出有效长度，会把清零覆盖掉
（MLA 轮实测 fill 未能消除症状），所以零填充只能发生在**消费侧**。

后果形态（本次 NaN 的真因之一）：masked epilogue 在补齐的 query lane 上算 `pv*(dp − delta)`，`pv` 已被
掩成 0，而 `delta` 的补齐 lane 正来自这种 1D 拷贝 ⇒ `0 × 未定义 = NaN`。只有 `dK` 中招（它沿补齐轴收缩，
一列 NaN 污染整块 `dk`：dense `S=97,H=127` → 18 624 cell，varlen `[96,97],H=128` 同量级）；
`dV` 用 `cast(pv)` 不与 `delta` 相乘 ⇒ 免疫；`dQ` 的 NaN 只落在不落盘的补齐行 ⇒ 免疫。
判据是「污染张量是否沿补齐轴收缩」——沿补齐轴收缩的那一路才会炸。

可用形态（消费侧）：在**算术结果**上做选择 `dsv = if_then_else(vis, pv*(dp − delta), 0)`，而不是只把概率
置 0 再相乘；可见 lane 的计算式逐位不变（同一 fma、同一 cast）。溯源：mla_dense_bwd / mla_varlen_bwd 各
1 处、共 4 行语义改动，两个 kernel 的 masked epilogue arm 均覆盖。

---
id: TRAP-950-simd-strip-pitch
kind: trap
status: verified
origin_task: batch2-20261123 (engram_gate_conv_bwd / _engram_gate_conv_bwd_kernel Stage 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/TRAP-950-simd-strip-pitch.py
provenance: 溯源见 origin_task；同代码不同几何二分（seq∈{1,2,4}/8/401/408）与修复后 25 例全过记录在 engram_gate_conv_bwd/_engram_gate_conv_bwd_kernel/RETROSPECTIVE.md Stage 3
apis: [T.copy, T.simd.vsts]
dtype: [float32, bfloat16]
---

# 2D UB 目的缓冲的行距必须 32 B 对齐（否则 507035）

`T.copy` 写入 2D UB 缓冲时，目的缓冲每行起始必须 32 B 对齐：fp32 行距需 ≥ 8 元素且为 8 的倍数。
违反时**编译无告警**，真机直接 `device error type 3, error code is 507035`。

实测（同一 kernel）：`sc = (4, seq_len)` 时 `seq ∈ {1,2,4}` 与 `seq = 401` 全部 507035，`seq = 8`
通过；改为 `(4, max(8, ceil(seq/8)*8))` 后全部通过。最小复现：pitch=1 必错、pitch=8 正确、
pitch=408 正确。每行拷贝的元素数不受此限（每行 1 个 fp32 也合法，只要行距 32 B）。

诊断形态：无编译诊断的 507035 + 「同代码不同几何」二分（`seq_len*4 B` 是否为 32 B 倍数）比读 IR
更快定位；该文件的对齐契约也是 `T.simd.vsts(PAT_VL1, extent=1)` 的 32 B 行距要求。

**补充（rope Stage 4 复现）**：同一约束也作用于 `T.copy` 的 **GM→UB 目的侧**，且行距来自算子几何而非调用方：
`head_size`/`rotary_dim` 推出的 `cols = hpc·head_size`、`half = rotary_dim/2` 在 `D=65`、`R=24` 时
（fp16: 130 B / 24 B）不是 32 B 倍数，编译无诊断、真机 507035（boundary 11 例中 9 例连锁失败）。
可用形态：staging 缓冲按 32 B sector 补齐行距（`cols_pad = ceil32(cols·itemsize)/itemsize`，
`half_pad` 同理），`T.copy` 的目的 region 仍截断到逻辑 `cols`/`half`，因此 UB 里多出的 pad 槽只吸收
`asc_copy_gm2ub_align` 的 32 B 上取整写入，不改变结果；补后 boundary 11/11、L0/L1/L2 全过。
溯源见 origin_task（rope / RoPEFwdOp Stage 4，repro 见 repro/CONST-950-dma-vs-lane-gm.py 同族的
perf_opt/opt_log.md §3 R3-fix）。

边界：结论限于 2D UB 目的缓冲（按行条带暂存）的行距；一维 UB 缓冲与 GM 目的缓冲不涉及。

---
id: TRAP-950-simd-ub-store-load
kind: trap
status: verified
origin_task: batch2-20261123 (engram_gate_conv / _engram_gate_conv_fwd_kernel Stage 3)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-23
toolchain_stamp: a010a95909e4e752d0d0b602885eca4b6fab233edca2d3e540248ed71c2135dc
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/TRAP-950-simd-ub-store-load.py
provenance: 溯源见 origin_task；同一二进制同输入 Y 的 max_diff 在 0.0/1.5e-1/6.98 间变化与加 mem_bar 后 3 连跑一致，记录在 engram_gate_conv/_engram_gate_conv_fwd_kernel/RETROSPECTIVE.md Stage 3
apis: [T.simd.vsts, T.simd.vld, T.simd.mem_bar, T.copy]
dtype: [float32, float16, bfloat16]
---

# SIMD UB 写→读必须显式 `mem_bar("VST_VLD")`（非确定性）

同一 kernel 内先用向量存写 UB、再用向量 load 读同一缓冲，若无
`T.simd.mem_bar("VST_VLD")`，结果是**非确定的**（同一编译产物、同一输入、逐次不同）：

- `vsts(dist="PK_B32")` 写的 16-bit 行经 `vld(dist="UNPK_B16")` 读出 0 / 部分 / 正确；
- 单 lane `vsts(PAT_VL1, extent=1)` 后的 `vld(..., dist="BRC_B32")` 读到陈旧标量，把整行 `g`
  均匀放大 1.38×；
- fp32 窗口写后读给出逐 lane 错值。

生成代码里 V→V 依赖没有任何 `asc_sync_*`（只有 MTE2/V/MTE3/S 之间有），所以编译期不可见。
加 barrier 后上述三种情形逐位正确，`--level all` 连跑 3 次结果一致。

边界与互补：`vsts(dist="PK_B32")` 之后**直接** `T.copy` 到 GM 不需要该 barrier（不是 V→V 回读，
编译器插 `PIPE_V→PIPE_MTE3`）；`T.alloc_reducer`/`T.Parallel` 的 UB 写→`T.copy` 出栈路径同样
不需要（见 PL-950-simt-scalar-broadcast 与 PL-950-dynamic-pipeline-2versions 的正向证据）。
判据是「同一 buffer 是否既是 `vsts*` 目标又是 `vld*` 参数」。

---
id: TRAP-950-rowstore-mte3-drain
kind: trap
status: verified
origin_task: paged_cache_write-paged_cache_write-20261124T171256Z (Stage 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-24
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/TRAP-950-rowstore-mte3-drain.py
provenance: 溯源见 origin_task；实测与生成码记录在 paged_cache_write_perf/perf_opt/opt_log.md Round 1
（r1_c1 78.3 us vs r1_c2 60.9 us，prefill 8192×1024 bf16）与 profiles/src/*.cce
apis: [T.copy, T.SimtVF, T.Parallel, T.unroll]
dtype: [bfloat16, float16, fp8_e4m3]
---

# 逐行 UB→GM `T.copy` 每次落盘都排空一次 MTE3 管道（散写行的粒度代价）

散写类算子（目标行号来自数据，如 paged KV cache 的 `slot_mapping`）只能一行一个
`T.copy` 落盘。`insert_sync.cc` 对**同管道**的生产者/消费者不插 flag 而对插入
`asc_sync_pipe(PIPE_MTE3)`（`MaterializeInsertions` / `InsertSyncPoints` 的
`producer_pipe == consumer_pipe` 分支），于是每行落盘前都等前面的 store 排空：**成本按行数计，
不按字节数计**。

实测（950PR，`T.Kernel(ceildiv(8192,32))`、32 行/块、`T.SimtVF(threads=512)`、2 KB 行、
两池散写，payload 67.1 MB）：

| 落盘形态 | Task Duration | 有效带宽 | 生成码 |
|---|---:|---:|---|
| 每行一个 `T.copy`（散写目标） | **80.4 µs** | 0.83 TB/s | 每行 `asc_sync_pipe(PIPE_MTE3)` + `asc_copy_ub2gm_align` |
| `T.Parallel(rows, cols)` 逐 lane 向量散写（16 B/lane） | **48.2 µs** | 1.39 TB/s | 无 sync、无 `asc_copy_ub2gm` |
| 整块 2-D `T.copy`（连续目标，对照） | **44.3 µs** | 1.51 TB/s | 2 条 `asc_copy_ub2gm_align` |

可用形态：**装载走 `T.copy`（行连续，一块一条 DMA），散写按元素宽度选落盘路径**——16-bit
（≥ 2 B/元素）用 `T.Parallel` 逐 lane 向量写、`slot >= 0` 作 lane 谓词；fp8（1 B/元素）逐 lane
无法加宽（同 workload 实测 157 µs），仍用逐行 DMA。判据：行落盘字节 ≳ 4 KB 时逐行 DMA 的排空
代价可被摊薄，否则逐 lane 更快；`asc_sync_pipe(PIPE_MTE3)` 是否出现可直接在 `.cce` 里计数。

边界：结论限于 `target="ascend"` + SIMT VF + 数据相关行号的 UB→GM 落盘；不覆盖 L0C→GM、
连续目标的整块 DMA（对照项已实测最快）与 SIMD `vsts` 路径。另有一条测量纪律：repro 的输入必须在
host 生成后只做搬运，否则 capture 窗口首个 kernel 可能是设备侧 `randperm/randn`，把 Task Duration
抬高（本次探针首版即因此把 44 µs 读成 105 µs）。

---

id: TRAP-950-rowload-dma-chain
kind: trap
status: verified
origin_task: engram_gate_conv-engram_gate_conv-20261124T171256Z (Stage 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-24
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/TRAP-950-rowload-dma-chain.py
provenance: 溯源见 origin_task；实测与生成码记录在
  engram_gate_conv_perf/perf_opt/opt_log.md §2（floor_probe）与 Round 2，原始采集在
  perf_opt/profiles/{floor,round2,round3}/*
apis: [T.copy, T.serial, T.Pipelined, T.annotate_buffer_versions]
dtype: [bfloat16, float16]
---

# 逐行 GM→UB `T.copy` 链的成本按描述符数计，不按字节计

`TRAP-950-rowstore-mte3-drain` 的装载侧对偶。行循环里每行发 1–3 条单行 `T.copy` 并在使用前
`asc_sync_wait(PIPE_MTE2, PIPE_V)`，于是每次使用都要等它那一条描述符完成：**成本按描述符数计**。
同一 41.5 KB 窗口、同一 launch 几何（grid=48、d=768、bf16，`Task Duration(us)`，各 2–3 次独立采集）：

| 装载形态 | 每块描述符数 | Task Duration | 相对地板 |
|---|---:|---:|---:|
| 1 条行装载 + 2 条行落盘（地板，见 CONST-950-kernel-launch-floor-48blk） | 3 | **2.72–2.83 µs** | — |
| 27 条单行装载（基线逐行链）+ 2 条落盘 | 29 | **5.97–6.07 µs** | +3.2 µs |
| 3 条 `(rc+3, d)` 整窗装载 + 2 条落盘 | 5 | **2.92–3.38 µs** | +0.1–0.5 µs |
| 6 条整窗装载（owned `rc` 行 + 3 行 halo 分开，可带 `if t0 >= 3` 守卫）+ 2 条落盘 | 8 | **3.15–3.59 µs** | +0.3–0.8 µs |

在同一算子上落地（`EngramGateConvFwdOp`，`train-s96`）：27→6 条描述符使 kernel
**11.084 → 8.875 µs（-19.9%）**，`aiv_vec_wait_ratio` 0.88 → 0.12、`aiv_mte2_ratio` 0.31 → 0.13。

**反向边界（同样重要）**：不要在这个结构上再叠加「行级预取」。把 27 条单行描述符改成无等待压入
MTE2 队列（build-time 展开的行循环 + 2 套显式行缓冲）实测 **MTE2 忙比 0.31 → 0.72、块时 9.31 → 10.1 µs、
kernel 11.08 → 12.92 µs（+16.5%）**：逐描述符开销与 UB 端口争用一并放大。
`T.Pipelined(rc+3, num_stages=2)` + 行缓冲 2 版本在该循环里**不生效**（产物与基线逐字节相同，
无 `(i - i0) & 1` 版本偏移），确认方法就是数 `.asc` 里的版本偏移与成对 `asc_sync_notify/wait`。

边界：结论限于 `target="ascend"` + SIMD(`T.simd`) 行循环、行宽 1.5 KB 级、单波 1-D grid；
与落盘侧不同，装载侧**没有**「行字节 ≳ 4 KB 才值得合并」的下限 —— 整窗 copy 在 1.5 KB 行宽下已全胜。
工具链升级后按 repro 重验（repro 断言 `row_chain ≥ 1.4 × bulk` 与 `guarded_bulk ≤ 1.25 × bulk`）。

### 反制：目的行互不相同的散写可以改用手动同步（2026-11-25 补记）

上条的代价源是**同管道**（MTE3→MTE3）依赖被保守插入了整管道排空。若算子的契约保证目的行互不相同
（如 paged KV 写的「非负 slot 互不相同」），则两次行落盘之间不存在真实依赖，可用
`pass_configs={"tl.enable_auto_schedule": False}` + 显式 flag 对替代：

```python
T.copy(X[row0:row0+nr, c0:c0+cols], x_ub[0:nr, 0:cols])   # MTE2 装载
T.ascend_set_flag("MTE2_V", eid);  T.ascend_wait_flag("MTE2_V", eid)
with T.SimtVF(threads=threads):                            # 转换读 UB
    for i, c in T.Parallel(rows, cols): x8_ub[i, c] = ...
T.ascend_set_flag("V_MTE3", eid);  T.ascend_wait_flag("V_MTE3", eid)
for i in T.unroll(rows):                                   # 散写，行间无 sync
    if row0 + i < tokens and slot >= 0:
        T.copy(x8_ub[i:i+1, 0:cols], XPages[slot:slot+one, c0:c0+cols])
T.ascend_pipe_barrier("PIPE_MTE3")                         # 每块一次出口排空
```

同一 fp8 形状（4096×512、16 行/块、512 lane、真机）：自动调度 **37.56 µs** → 手动同步
**19.99 µs**（1.88×），两者对 host 参考逐字节一致；把 tile 放大到 48 行再降到 19.5 µs
（见 `examples/paged_cache_write_perf2/perf_opt/opt_log.md`）。repro：
`repro/PL-950-scatter-manual-sync.py`（`--variant both` 同时给出两种构建的正确性与时延）。

边界：`eid` 必须按张量区分（K=0 / V=1），否则第二次 `wait_flag` 可能被上一次的 set 满足；
关闭自动调度后新增缓冲/相位必须自己补 flag 对，任何改动都要重跑 L0/L1/L2/boundary 与
重复发射一致性检查（本例 3 次连发逐字节一致）；结论限于 SIMT VF + 数据相关行号的 UB→GM 散写。

---
id: TRAP-950-cross-cta-first-write-owns
kind: trap
status: verified
origin_task: mla_dense_bwd-MLADenseBwdOp-20261127T081604Z (Stage 4, aux launch region)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-27
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro-missing
provenance: examples/mla_dense_bwd_aux_perf1/perf_opt/opt_log.md §2.2–§2.4（逐位 + L0-14 + 28 核派发时序模型）
apis: [T.set_atomic, T.set_atomic_none, T.copy]
dtype: [float32]
---

# "首个写回块写非原子、其余原子加"（消 ZerosLike）在跨 CTA 归约上不成立

repro 待补说明：最小 repro 尚未独立化；任务内复现 = `perf_opt/MLADenseBwdOp_r1_c1_firstwrite.py`（相对生产 kernel 的
4 行 diff）+ `perf_opt/verify_parity.py --case ds-v3-4k-bfloat16`，日志 `logs/round1/parity_4k_c1.log`、
`L0-14` 契约日志见同目录 `opt_log.md` §2.3。

**场景**：key-stationary 反传 kernel 用 fp32 GM 累加器 + store-atomic 累加 `dq`，调用方先
`torch.zeros` 清零。想省掉这次清零，让每个 CTA 对"自己的第一次 dq 写回"用普通 store、其余原子加，
期望 `x + 0 == x` 使结果逐位不变。

**两个独立的阻塞，任一都足以否决整族写法**：

1. **无跨 CTA 顺序（时序）**。`dq` 的每个 (行块, head) 不是单写者：`grid=(h,b,key_tile)`、`_BN=96/_BM=64`
   的 causal 循环下，行块 `m` 由所有 `loop_st(t)=floor(96t/64) ≤ m` 的 CTA 各写一次 ⇒
   **1…86 个并发写者（8k 平均 43.3，4k 22.0，3k 16.7；只有行块 0 是单写者）**。
   "首个写回"的 CTA（`loop_st(t*) == m`）在 wall-clock 上**不是第一个到达**：28 核按 bid 顺序取 CTA，
   t 的起始 ≈ `(Σ_{u<t} iters_u)/28`（8k 的 1 CTA 迭代 ≈ 1.524 µs），于是它的 plain store 落在竞争者之后
   **4.6 µs（m=1）… 85.6 µs（m=64）** ⇒ 把先到的原子加结果整块覆盖。
   实测（ds-v3-4k，同进程同输入）：`dq` **77 772 627 / 100 663 296 cell 越界（77.26%）、max_abs 2.156
   （ref |max| 6.438）**；`dk/dv` 逐位不变（改动没碰它们）。注意 baseline 自身 dq 也不逐位可复现
   （run-to-run 6 485 cell 差、max 4.883e-04 的原子顺序抖动），所以判据不能用"逐位"而必须用
   "整块丢失"量级（本处相差 4 个数量级）。
2. **契约（与时序无关，更硬）**：冻结套件 `L0-14 store-atomic-prefilled` 要求 kernel 对**调用方预填**
   的缓冲做加（P5 契约）。任何"kernel 自己拥有某个 dq 元素的初始化"的写法都必然违反它——实测
   `12288/12288` cell 不符（`Mismatched ... greatest absolute difference: 0.1445`）。
   ⇒ "消掉调用方清零"与"保持 store-atomic 契约"**互斥**；要改只能改契约（测试+wrapper+DESIGN，设计层）。

**可用形态**：(a) 保持调用方清零 + 全原子加（现状）；(b) 跨 block barrier 后分相位（本工具链
`ascend.batch_schedule` 的跨 block barrier **未认证**）；(c) query-stationary 重算 dq 使每行块单写者
（改 tile/GEMM 归属且算力翻倍）。判据：先数"每个目标元素的并发写者数"，>1 就必须有 grid 级顺序，
否则 plain store 只能作为**已知不安全**的实验分支存在。

---
id: TRAP-950-dualcopy-no-cast
kind: trap
status: verified
origin_task: shared_expert_mlp-SharedExpertMLPFwdOp-20261130T060342Z (Stage 4 round 4)
toolchain: TileLang ascend 0.1.15 + CANN 9.2.1, 2026-11-30
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa
toolchain_id: ascend
hardware_id: ascend-950pr-9579
repro: repro/TRAP-950-dualcopy-no-cast.py
apis: [T.dual_copy, T.copy, T.alloc_l0c, T.alloc_shared, T.SimdVF]
dtype: [float32, bfloat16]
---

# L0C fp32 累加器「暂存到 UB 再窄化落盘」在本工具链不存在

想把 L0C fp32 累加器提前释放（让 GM 写回与下一个 tile 的 K 循环重叠），两条路都被编译期拒绝：

| 路线 | 报错 | 出处 |
|---|---|---|
| `dual_copy(L0C fp32 → UB bf16)` | `src dtype (float32) != dst dtype (bfloat16). Type conversion during cc->ub dual-destination copy is NOT supported on dav-950` | `dual_copy` 校验 |
| `dual_copy(L0C fp32 → UB fp32)` + `T.copy(UB fp32 → GM bf16)` | `T.copy() from dtype 'float32' to dtype 'bfloat16' outside a VF block is not allowed. DMA copies cannot perform type casting` | `vf_checker._check_copy`（语义检查） |

fp32 中间态本身也装不下：256×256 fp32 = 256 KiB > UB 248 KiB。

**可用形态**（repro 里两种都构建成功并逐位正确）：
- 直接 `T.copy(L0C fp32 → GM bf16)`（fixpipe 自带窄化）—— 本平台所有生产 GEMM 的输出落盘；
- UB 内 `T.SimdVF()` + `simd.vcvt` 窄化后 `dual_copy` 出（门控 epilogue 付的向量开销）。

**边界**：同 dtype 的 `dual_copy`（fp32 L0C→fp32 UB）**不受影响**（`PL-950-mixed-epilogue` 与
`gate_up` 的 gated epilogue 都在用）。此结论绑定工具链戳，CANN/TileLang 变更后按 `kb_stale_check` 重验。
