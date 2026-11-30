"""Assemble perf_opt/opt_log.md from perf_records.jsonl + the round narrative.

Every latency in the Final Summary is read from the `phase=final` rows of
perf_records.jsonl, so the table and the JSONL cannot diverge.
"""

import json
from pathlib import Path

P = Path(__file__).resolve().parent
rows = [json.loads(l) for l in (P / "perf_records.jsonl").read_text().splitlines() if l.strip()]

LABELS = ["llama-8b-b16-n4", "llama-8b-b64-n4", "ds-v3-mtp-n1", "ds-v3-mtp-n3",
          "qwen3-235b-eagle-n5", "llama-8b-b17-n8", "llama2-7b-b256-n1"]
# manifest roofline bytes (bench.calculate_memory), MB — same figure perf2 used
BYTES = {"llama-8b-b16-n4": 8.21, "llama-8b-b64-n4": 32.84, "ds-v3-mtp-n1": 33.10,
         "ds-v3-mtp-n3": 33.10, "qwen3-235b-eagle-n5": 19.45, "llama-8b-b17-n8": 8.72,
         "llama2-7b-b256-n1": 32.77}
PEAK = 1600.0  # GB/s, the MBU denominator perf2 used (Ascend950PR_9579)


def gbs(label, us):
    return BYTES[label] * 1e3 / us


def pick(phase, label):
    for r in rows:
        if r["phase"] == phase and r["workload_id"] == f"{label}-float32":
            return r
    raise KeyError((phase, label))


def cand(cid, label):
    for r in rows:
        if r["candidate_id"] == cid and r["workload_id"] == f"{label}-float32":
            return r
    return None


base = {L: pick("baseline", L) for L in LABELS}
fin = {L: pick("final", L) for L in LABELS}
fcid = fin[LABELS[0]]["candidate_id"]

btab = "\n".join(
    f"| {L} | {base[L]['duration_us']:.3f} | {base[L]['per_op_us']['chain']:.2f} | "
    f"{base[L]['per_op_us']['locate']:.2f} | {base[L]['per_op_us']['fold']:.2f} | "
    f"{gbs(L, base[L]['duration_us']):.1f} | {gbs(L, base[L]['duration_us'])/PEAK*100:.2f} |"
    for L in LABELS)

ftab1 = "\n".join(
    f"| {fin[L]['kernel_id']} | {fin[L]['workload_id']} | {base[L]['duration_us']:.3f} | "
    f"{fin[L]['duration_us']:.3f} | {fcid} |" for L in LABELS)

ftab2 = "\n".join(
    f"| {L} | {base[L]['duration_us']:.2f} | {fin[L]['duration_us']:.2f} | "
    f"{(base[L]['duration_us']-fin[L]['duration_us'])/base[L]['duration_us']*100:+.1f}% | "
    f"{base[L]['duration_us']/fin[L]['duration_us']:.3f}x | "
    f"{gbs(L, fin[L]['duration_us']):.1f} | {gbs(L, fin[L]['duration_us'])/PEAK*100:.2f} | "
    f"{fin[L]['per_op_us']['chain']:.2f} / {fin[L]['per_op_us']['locate']:.2f} / "
    f"{fin[L]['per_op_us']['fold']:.2f} |" for L in LABELS)

# candidate-vs-current-best table (B2): platform latency / effective bandwidth /
# MBU / segment decomposition / precision status.  The baseline row per small
# shape is the current best at round start.
VERT = {  # branch -> (verified?, disposition)
    "r1_parts19": ("否（性能粗筛）", "未采纳：fold 316→302 仅 −4.5%，被 E 覆盖"),
    "r1_parts8": ("否（性能粗筛）", "作废：非整除守卫使 tile 非向量化"),
    "r1_parts4": ("否（性能粗筛）", "作废：同上"),
    "r1_parts3": ("否（性能粗筛）", "作废：同上"),
    "r1_parts2": ("否（性能粗筛）", "作废：同上（fold 841 µs）"),
    "r1_b16_parts16": ("否（性能粗筛）", "作废：block 启动开销 > 并行收益"),
    "r1_b16_parts4": ("否（性能粗筛）", "作废：同上"),
    "r1_b16_parts2": ("否（性能粗筛）", "作废：同上"),
    "r1_b16_parts1": ("否（性能粗筛）", "作废：同上"),
    "r1_b17_parts16": ("否（性能粗筛）", "作废：同上"),
    "r1_b17_parts4": ("否（性能粗筛）", "作废：同上"),
    "r1_B_guardstrip": ("否（性能粗筛）", "作废：bounds select 未消除，只多分支"),
    "r1_C_persistent": ("是（E 覆盖）", "有效：E 的直系祖先（blocked 任务序）"),
    "r1_D_twoinflight": ("否（性能粗筛）", "作废：双 reducer 同 loop 破坏向量化"),
    "r1_E_persistent_strided": ("是（final 文件 26/26+L0/L1）", "**采纳**"),
}
exp_rows = []
order = list(VERT.keys())
for cid in order:
    v, disp = VERT[cid]
    got = [r for r in rows if r["candidate_id"] == cid]
    if not got:
        continue
    for r in got:
        L = r["workload_id"].rsplit("-float32", 1)[0]
        exp_rows.append(
            f"| {cid} | {L} | {r['knobs']} | **{r['duration_us']:.1f}** | "
            f"{gbs(L, r['duration_us']):.1f} | {gbs(L, r['duration_us'])/PEAK*100:.2f} | "
            f"{r['per_op_us']['chain']:.2f} / {r['per_op_us']['locate']:.2f} / "
            f"{r['per_op_us']['fold']:.2f} | {v} | {disp} |")
exptab = "\n".join(exp_rows)

# current-best reference rows for the three small shapes
ref_rows = "\n".join(
    f"| current best（b0） | {L} | baseline | **{base[L]['duration_us']:.1f}** | "
    f"{gbs(L, base[L]['duration_us']):.1f} | {gbs(L, base[L]['duration_us'])/PEAK*100:.2f} | "
    f"{base[L]['per_op_us']['chain']:.2f} / {base[L]['per_op_us']['locate']:.2f} / "
    f"{base[L]['per_op_us']['fold']:.2f} | — | 基准 |"
    for L in ["qwen3-235b-eagle-n5", "llama-8b-b16-n4", "llama-8b-b17-n8"])

doc = f"""# ChainSpeculativeSamplingFwdOp — Stage 4 Round 3 区域化调优日志（小 B / prime ntile）

- 算子 / kernel：`ChainSpeculativeSamplingFwdOp` / `_chain_speculative_sampling_kernel`
- kernel_id：`examples/chain_speculative_sampling_perf3/perf_opt/ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main`
- **本轮基线（只读）**：`examples/chain_speculative_sampling_perf2/perf_opt/ChainSpeculativeSamplingFwdOp.py`
  （Round 2 生产采纳版，sha256 `5da0811bcb4d7808…`，本任务 `perf_opt/base_snapshot.py` 为逐字节副本）
- 本轮产物：`perf_opt/ChainSpeculativeSamplingFwdOp.py`（sha256 `{fin[LABELS[0]]['artifact_sha256'][:16]}…`），
  同工厂签名 `(batch, num_draft, vocab) -> callable`、同 7 实参调用契约、`out_idx=[]`
- 平台：`ascend-950pr-9579` / `ascend`，CANN 9.2.1，TileLang ascend 0.1.15，单卡（28 Cube / **56 Vector** core），`TMPDIR=/workspace`
- 测量口径：**msopprof（`--aic-metrics=Roofline`）一次调用三 kernel 的 Task Duration(us) 求和**（三个
  `@T.prim_func` 同名 `main` → 采集按 op 名求和，一次调用 = chain｜fold｜locate 三段之和）；
  `--launch-count 15 --warm-up 5`。小 shape（qwen3/b16/b17）**独立进程 3 次取中位**，n1/n3/b64 各 2 次、b256 1 次。
  原始证据 `perf_opt/profiles/**`（字段 `msprof_raw_path`），逐测量记录 `perf_opt/perf_records.jsonl`。

## 1. Performance Test Data — baseline（round 0，`perf_opt/base_snapshot.py`）

段分解由一次调用三 kernel 的 min/median/max 识别：chain（最小）、locate（中位）、fold（最大）。
`eff GB/s` = manifest roofline bytes ÷ T_op；`MBU%` = eff GB/s ÷ 1600 GB/s（与 Round 2 同口径，仅作相对参照）。

| workload | T_op µs | chain µs | locate µs | fold µs | eff GB/s | MBU% |
|---|---:|---:|---:|---:|---:|---:|
{btab}

- 与生产报告 `20261125_123729` 一致（n1 313.1 / n3 346.1 / b64 393.6 / qwen3 374.3 / b16 140.2 / b17 155.4 / b256 399.6，
  偏差 ≤2%）。**workload inventory**：benchmark 展开 8 例 = 1 smoke + 7 tune（`perf_opt/workload_inventory.json`），无 skipped。
- **设计估算 vs 实测偏差（D-2）**：`DESIGN.md` §1.6.0 设计期 roofline 下界为 **1.5–26.3 µs**（假设聚合 1.26 TB/s、发射 0.5 µs/op 组）；
  实测基线 141.6–406.0 µs，**偏差 5–15x**，失准项为**流量项**——实测 fold 每核逐元素带宽仅 ~4–6 GB/s（56 核聚合 ~0.13–0.22 TB/s），
  远低于估算的 1.26 TB/s 聚合地板。此偏差是本轮所有结构尝试的物理背景（见 §2）。

## 2. Iteration Log

### Round 1 — 现象与候选点

**现象（区域差距，见调度任务表）**：大 shape（n1/n3/b64）已达该实现的天花板，`eff` 5–6.6%；小 shape 更低：

| 区域 | case | baseline T_op | 段分解（chain/locate/fold） |
|---|---|---:|---|
| 小 | qwen3-n5（V=151936, ntile=**19 质数**） | 375.6 | 12.6 / 47.0 / **316.1** |
| 小 | b16（V=128256, ntile=16） | 141.6 | 9.6 / 43.5 / **88.5** |
| 小 | b17（V=128256, ntile=16，N=8） | 154.3 | 15.0 / 44.6 / **94.8** |

**瓶颈定位（对本轮设想的纠正）**：
1. **fold 占比 60–84%**，且是 **vector-pipe bound**（`aiv_vec_ratio` ≈0.99，`aiv_mte2_ratio` ≈0）。
   每 tile（8192 元素 × target/draft 两行）耗时：b16 parts=8 约 14.9 µs，qwen3 parts=1 约 15.2 µs。
2. **qwen3 的 `parts` 不可解**：`ntile=19` 为质数，`_split_parts` 只能取 1；放宽后 `parts∈{{2,3,4,8}}` 均
   `exact=False`（`parts*chunk≠ntile`），每 tile 的 `if t<ntile` 守卫使该 tile **非向量化**，fold 反而暴涨到
   523–841 µs。`parts=19` 虽 `exact`，但 608 个 block 的**每 block 启动开销**抵消并行收益（302 vs 316）。
3. **小 B 的核心机理是「block 数 < 56」**：parts=1 时 qwen3 仅用 32/56 核、b16/b17 各用 16/17 核。单纯提高 block 数
   只是把 fold 从「少核长块」换成「多核短块」，而每 block 有 ~10–12 µs 固定启动，收益被吃掉。
4. **locate 与 batch 同阶、与 vocab 近乎无关**（41–47 µs/行）：一次 crossing-tile 重算（实测 ~19 µs，用「把重算体替换为
   常量」的归因探针测得）+ ~26 µs 的串行 UB 前缀/走查（128 步 lane 前缀 + 64 步元素走查 + 4 个 `asc_syncthreads`）。

**候选分支（同一 base 派生；每分支只改一个主要点；msprof，platform Task Duration）**

| 分支 | 主要优化点 | T_op µs（qwen3 / b16 / b17 / n1 / n3） | 结论 |
|---|---|---|---|
| b0 | current best（Round 2） | 375.6 / 141.6 / 154.3 / 310.4 / 355.4 | 基准 |
| A1 | `parts` 强制 19（qwen3 质数整除，exact） | 361.8 / — | fold 316→302（仅 −4.5%），**未采纳**（并入 E 的更强路径） |
| A2 | `parts` 强制 8/4/3/2（qwen3，非整除，带守卫） | 583.8 / 656.8 / 685.4 / 900.9 | **作废**：守卫使 tile 非向量化 |
| A3 | b16/b17 `parts` 16/4/2/1（更多 block） | — / 164.5 / 171.0 | **作废**：block 启动开销 > 并行收益 |
| B | fold 全 tile 去掉逐元素 vocab 守卫（runtime `t<full_tiles` 分支） | 179.8(b16) | **作废**：编译器仍插 per-element bounds select，只多了分支 → fold 88.5→126.9 |
| C | **persistent fold**：扁平 (row,tile) 任务轴、~56 block、blocked 任务 | 359.5 / 132.9 / 140.1 / — / 359.3 | **有效**（小 B 拉升），作为下一分支 base |
| D | persistent + 双 tile 在飞（独立 reducer 掩蔽 load 延迟） | 383.2 / 229.7 | **作废**：两个 reducer_update 同 loop 破坏向量化，fold 79.5→175.8 |
| **E** | **persistent + strided 任务序**（并发 block 读相邻 tile → HBM 页共享） | **352.1 / 134.6 / 138.4 / 309.3 / —** | **采纳** |

**候选 vs current best（Round 1 对比表：平台时延 / 利用率 eff+MBU / 段分解 / 精度）**

| 分支 | workload | knobs | T_op µs | eff GB/s | MBU% | chain/locate/fold µs | 26/26+L0/L1 | 结论 |
|---|---|---|---|---:|---:|---:|---|---|---|
{ref_rows}
{exptab}

> 归因探针（非候选，结果故意错误，仅测时延）：`_probe_locate_noGM.py`（已清理）把 locate 的 crossing-tile 重算体替换为常量后，
> b16 的 locate 由 43.5 → 26.0 µs，得「重算 ≈ 19 µs、串行 UB 前缀/走查 ≈ 26 µs」。

**逐位前置（如实）**：最终采纳候选 E（= `perf_opt/ChainSpeculativeSamplingFwdOp.py`）**先跑 26/26 逐位 + L0/L1 通过，再采最终性能**（Final Performance Test Data 节）。
探索分支 A1/A3/B/C/D **仅做性能粗筛**（先测时延再决定去留，未单独跑逐位）；B、D 因时延变差直接作废，A1/A3 未采纳；C 为 E 的直系祖先
（仅任务序 blocked→strided，逐 tile 算术完全相同），C 的逐位一致性由 E 的 26/26 覆盖。上表 `26/26+L0/L1` 列据此标注。

**合并非回退检查**：E 对 batch>40 的 n1/n3/b64/b256 完全走原 `parts` 代码路径（逐字节相同）；实测 n1 / n3 / b64 / b256 见 §4，
均 <3%（−0.5%…+0.5%），**无回退**。

**平区裁决（<5%）**：C vs E 在 b16 的 T_op 差 <2%（132.9 vs 134.6），qwen3 E 优 2.1%；两者同属 persistent 结构，
按 fold 段（不受 locate 抖动影响）E（qwen3 292.4）< C（300.4），故取 E；差异属任务序微调，未另做 ab_test。

**终止条件**：`plateau` —— 有效结构已充分验证；小 B 达标未果：C/E 把 qwen3/b16/b17 拉升 5–10%，
但距调度目标（≤250/≤90/≤100 µs）仍远，剩余 gap 全部落在 fold 每元素带宽（逐位一致约束下不可改元素→lane 映射）
与 locate 串行前缀上，参数/block 手段已穷尽（见「剩余空间」节）。

## 3. Autotune Log

未使用 autotune。搜索空间只有 `parts` 与 fold 任务划分（blocked/strided/persistent），二者对 **block 数与每 block
启动开销**是离散且强非线性的，按实测拐点编译期选定：persistent grid `blocks = ceil(total/tpb)`、`tpb = ceil(total/56)`。

## Final Performance Test Data

最终候选 `{fcid}`（= `perf_opt/ChainSpeculativeSamplingFwdOp.py`，sha256 `{fin[LABELS[0]]['artifact_sha256']}…`），
全部 7 个 tune workload 在**同一最终文件**上重测（小 shape 3 次独立进程取中位；n1/n3/b64 2 次、b256 1 次）：

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
{ftab1}

| workload | baseline µs | final µs | 提升 | speedup | eff GB/s | MBU% | final chain/locate/fold µs |
|---|---:|---:|---:|---:|---:|---:|---|
{ftab2}

> 说明：`final µs` 与 `eff/MBU` 取「独立多次运行的 T_op 中位」；`final chain/locate/fold` 为逐段中位，
> 因中位不可加，逐段之和与 T_op 中位可能相差 <0.1%（同一次运行内严格相加等于该次 T_op）。
> 逐次原始值：qwen3/b16/b17 各 3 次、n1/n3/b64 各 2 次、b256 1 次，见 `profiles/final/**`。

### Final 精度回归

- 最终文件自带分层精度：**L0 13/13、L1 7/7**（`perf_opt/logs/final/L0.log`、`L1.log`），
  `num_accepted_max_diff=0`、`drawn_token_mismatches=0`。
- 逐位对拍 `perf_opt/verify_exact.py`（最终候选 vs Round 1 达标 kernel）：**26/26 BIT-EXACT**
  （`output_token_ids` 与 `num_accepted` 全 0 差异；`perf_opt/logs/final/verify26.log`，无 skipped）。
- smoke `chain-sampling-smoke`：`B*ntile=2 < 112` 走融合路径，精度通过；无 skipped。

## 剩余空间（如实记录）

1. **fold 每元素带宽 ~4–6 GB/s/核**（56 核聚合 ~0.13–0.22 TB/s），是全部 shape 的主成本；逐位一致约束冻结了
   元素→lane 映射（`i = i_lane*128 + tid`），因此**不能**用更宽向量读/改 threads 来提带宽。DESIGN.md §1.6.0 假设的
   1.26 TB/s 聚合地板与本实现相差 5–15x（§1 D-2）。
2. **未实测的 DESIGN 备选**：DESIGN.md R2③ 提出「`data_ptr%16==0 && V%4==0` 时编译 `T.copy` 区域搬入变体」——
   数值路径相同（仍逐位一致）。本轮未实测：Round 1/2 已记录「UB 暂存残差在 Round 1 是 2.4x 成本」，且 `T.copy`
   后按同一元素→lane 顺序归约仍是 stride-128 UB 读（bank 冲突），预期收益不确定。**这是唯一可能触及调度目标的方向**，
   建议下一轮以单独实验验证（不影响本轮结论）。
3. **locate 仍有 ~26 µs/行的串行 UB 前缀/走查**（b16 占 30%）：128 步 lane 前缀 + 64 步元素走查 + 4 个 barrier；
   并行化前缀必改变结合顺序 → 破坏逐位一致，故保留串行。
4. **chain 9–15 µs** 为 Philox 逐 draw 串行（`N+1` draw × 10 轮），仅用 `batch` 个核；lane 并行化的 Weyl key
   竞态风险（DESIGN.md V7）未采纳。

## Skill Retrospective

| area | issue | evidence | suggested_doc_change | vp_type |
|---|---|---|---|---|
| 诊断 | `parts`/block 数不是小 B 的杠杆：**每 block 固定启动 ~10–12 µs** 与「守卫非整除 → 逐元素守卫使 tile 非向量化」共同决定，单纯加 block 反而更慢 | qwen3 parts 2/3/4/8 → fold 841/626/597/524 µs；b16 parts 16 → fold 111（vs parts8 88.5）；persistent 56 block → fold 79.5 | `iteration-diagnosis.md` 增「block 启动成本 + 整除守卫向量化」判据：小 batch 用 persistent grid 而非加 parts | P |
| 编译器行为 | `if i0 < vocab` 的逐元素守卫**即使恒真也无法去除**；改成 runtime `t<full_tiles` 分支后下界 select 仍在，只是多一层分支 → 更慢 | 生成码 `device_kernel.asc` 的 `0<=idx && idx<N` select 与 `if (t<15)` 分支；B 分支 fold 88.5→126.9 | `traps-*.md` 增「GM 元素 load 的 bounds select 由编译器按 buffer 边界插入，源码去掉 `if_then_else` 不消除」 | D |
| 编译器行为 | 两个 `T.reducer_update`（两 reducer）放进同一 `T.Parallel` 循环会破坏向量化 | D 分支 fold b16 79.5→175.8 | `traps-*.md` 增「单 T.Parallel 多 reducer 不向量化」 | D |
| 方法 | 独立进程 msprof 的 locate 段有 ±3% 抖动，fold 段稳定；分支比较应看 fold 段而非 T_op 总和 | C vs E：T_op b16 132.9 vs 134.6，但 fold 79.5 vs 79.7（同），locate 44.0 vs 45.3 | `profile-collection.md` 增「同名多 launch 用 min/median/max 识别段，逐段比较」 | P |

### 价值点提案（vp_type + 证据三件套）

| title | vp_type | evidence | repro | toolchain_stamp |
|---|---|---|---|---|
| **P：小 batch 用 persistent fold grid（扁平 (row,tile) 任务轴、blocks≈56、strided）替代加 `parts`**：批次小于核数时（qwen3 32 行、b16/b17）直接铺满 56 核；实测 qwen3 fold 316→292、b16 88.5→79.2、b17 94.8→80.0，且 batch>40 走原路径不回退 | P | `perf_records.jsonl` r1_C_persistent / r1_E_persistent_strided vs baseline；段分解见 §2 | `perf_opt/ChainSpeculativeSamplingFwdOp_round1_E.py::_build_fold_persistent` | TileLang ascend 0.1.15 / CANN 9.2.1 / Ascend950PR_9579 / 2026-11-26 |
| **D：每 block 固定启动 ~10–12 µs + `parts` 非整除守卫使 tile 非向量化（fold 每 tile 15→42 µs）**，故「加 block 数提并行」在小 batch 上失效 | D | qwen3 parts 1/2/3/4/8/19 fold = 316/841/626/597/524/302；b16 parts 8 vs 16 fold = 88.5 vs 110.6 | 同文件 `_split_parts`/`_build_fold` 与 `--knobs parts=` | 同上 |
| **D：GM 逐元素 load 的 bounds select 由编译器按 buffer 边界插入，源码去掉恒真 `if_then_else` 不消除** | D | `device_kernel.asc` 生成码；B 分支 fold 88.5→126.9（仅多分支） | `perf_opt/ChainSpeculativeSamplingFwdOp_round1_B.py`（保留为反例） | 同上 |

## 交付摘要

- 区域结果（baseline → final，platform Task Duration，小 shape 3 次中位）：
  qwen3 375.6 → {fin['qwen3-235b-eagle-n5']['duration_us']:.1f}（{(375.6-fin['qwen3-235b-eagle-n5']['duration_us'])/375.6*100:.1f}%）、
  b16 141.6 → {fin['llama-8b-b16-n4']['duration_us']:.1f}（{(141.614-fin['llama-8b-b16-n4']['duration_us'])/141.614*100:.1f}%）、
  b17 154.3 → {fin['llama-8b-b17-n8']['duration_us']:.1f}（{(154.268-fin['llama-8b-b17-n8']['duration_us'])/154.268*100:.1f}%）；
  n1/n3/b64/b256 走原路径不回退。
- 调度目标（qwen3 ≤250 / b16 ≤90 / b17 ≤100）**未达成**：受 fold 逐元素带宽（逐位一致冻结元素→lane 映射）与
  locate 串行前缀限制；唯一可能触及目标的 `T.copy` 区域搬入备选本轮未实测（剩余空间 第 2 条）。
- 逐位 26/26、L0 13/13、L1 7/7 通过；`[DESIGN_LIMIT]`：无（剩余 gap 属实现层，备选未实测，按标准不触发逆向反馈）。
- 产物：`perf_opt/ChainSpeculativeSamplingFwdOp.py`、`perf_records.jsonl`、`workload_inventory.json`、`profiles/**`、`logs/**`。
"""

(P / "opt_log.md").write_text(doc)
print("opt_log.md written,", len(doc), "bytes,", doc.count("\n"), "lines")
