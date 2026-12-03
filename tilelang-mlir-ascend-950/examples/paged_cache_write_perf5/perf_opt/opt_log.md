# opt_log.md — `PagedKVCacheWriteFwdOp` Stage 4 (task perf5): L2 write policy + row density

- Task: `examples/paged_cache_write_perf5` (scenario=optimize, mode=full, platform `ascend-950pr-9579` /
  `ascend`, single card serial).
- Baseline (read-only A/B object, = the deployed Stage-4 file):
  `examples/TileOPs/tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py`
  sha256 `445b0af62bf8e44643f8fc9284c423f8508885824b517f184e53e23929cf43ed`
  (copied verbatim to `perf_opt/deployed_baseline.py`; every arm re-hashes it before measuring).
- Candidate / deliverable: `perf_opt/PagedKVCacheWriteFwdOp.py`, sha256
  `c68e86f01dee3efe216184313392d442452c8709500520fee06fe0ca8b42f705` (= `perf_opt/p5_final.py`, byte-identical).
- Design: `examples/paged_cache_write/_paged_cache_write_kernel/DESIGN.md` (frozen).
- Byte-exact contract: both pools compared with `torch.testing.assert_close(atol=0, rtol=0, equal_nan=True)`
  plus a raw `uint8` byte check (fp8 NaN canonicalised 0xFF→0x7F), so any numeric change fails.

## 0. 结论先行

| 项 | 结果 |
|---|---|
| `WBH_FV`(8) 写提示 | **有效**：fp8 `14.585 → 13.785 µs`（−5.5%，隔离 A/B）、decode `2.515 → 2.438`（−3.1%）、odd / fp8-fp16 在噪声内 |
| `NOTALLOC_KEEP`(4) | **无效（= 现状）**：后端 store 默认值就是 4（`op/copy.cc kStoreDefaultL2CacheCtrl = 4`），显式写上后 fp8 `14.557 → 14.499`（−0.4%），生成设备码与基线同为 `asc_store_l2_cache_mode(4)` |
| 16-bit 写回改 DMA + `WBH_FV` | **大杠杆**：prefill `43.535 → 33.423 µs`（−23%）、gpt-oss `4.564 → 2.943`（−35%）。原因是写回 GM 的 SIMT lane store 占满向量管（每块 vec 8.28 µs），DMA 写只要 2.0 µs MTE3 |
| 行密度（prefill 16 行/块） | **再 −5.5%**：`(32,1024) 33.542 → (16,1024) 31.700 µs`（3 轮交错 A/B，132% MBU）；`(8,1024)`、`(48,1024)`、`(64,512)`、`(32,512)` 全部更慢 |
| **prefill 目标 MBU ≥100%** | **达成并超过**：`96.4% → 131.4%`（31.96 µs，2.10 TB/s 等效）；单 launch 冷窗复核 `94.8% → 133.0%`，不是多 launch 输入复用的假象 |
| decode / fp8 不回退 | **不回退**：decode −1.2%、decode-fp16 −3.4%、fp8 −2.6%（隔离 A/B −5.5%）、fp8-fp16 −0.6%；odd +1.1%（launch 地板，±15% 噪声） |
| 精度 | **逐字节一致**：L0 10/10、L1 2/2、L2 3/3、boundary 10/10（`max_diff = 0`），smoke 3/3 combo 通过 |
| 是否回退 | **无**（唯一非负项 odd +1.1% 在 ±15% 噪声内，且其代码路径与基线逐条相同） |
| 中止条件 | `success`（prefill 目标达成，其余 tune workload 无回退，合并版全量复测完成） |

**一句话**：把「写回 GM」从默认 `NOTALLOC_KEEP(4)` 换成 `WBH_FV(8)` 只吃到 −5.5%（fp8）；真正的杠杆是
**把 16-bit 的 lane store 换成带 hint 的 DMA store**——lane store 每块吃 8.28 µs 向量时间而 DMA 只要 2.0 µs
MTE3，再叠上 `WBH_FV` 的写吸收，prefill MBU 从 96% 推到 131%。

## 1. 测量口径

- 任务平台口径：**msopprof kernel `Task Duration(us)`**（`measurement.scope=kernel`、
  `raw_evidence_field=msprof_raw_path`），一个 capture window 内 **10 次测量 launch 取中位**、`warm-up=2`，
  每臂 **3 个独立 window**（小 shape 交错 A/B），中位数与 10 个 launch 样本全部落盘。
- MBU = manifest roofline `bytes` / 时延 / 1.6 TB/s（`tileops/reporting/acceptance.py` 的分母与口径；
  prefill 8192×1024 的 model bytes = 67 174 400 B）。
- 为什么不跑生产 report：本阶段被约束只能写
  `examples/paged_cache_write_perf5/perf_opt/`，不能覆盖集成包里的
  `paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py`（wrapper 的 active import 指向那里）。
  因此 A/B 用与生产 report **同一个适配器口径**（`msopprof` → `OpBasicInfo.csv` 的 `Task Duration(us)`）直接
  测候选模块文件；采纳后由 conductor 翻转 wrapper，再由 Stage 5 跑
  `TILEOPS_TASK_DIR=examples/paged_cache_write_perf5 python -m tileops.reporting.cli run --op PagedKVCacheWriteFwdOp --prof-mode msprof`。
  该口径与本任务前几轮（perf4 的 production report `20261202_035207`）同源：本轮基线与当时 final 的差在 1–2%
  （机器状态），A/B 全部**同轮交错**，比较只用同轮数据。
- 复现命令（cwd `examples/TileOPs`，先 `source ../paged_cache_write_perf5/perf_opt/env.sh`）：

```bash
# A/B（每轮先 baseline 后候选，10 launches/window，3 windows）
python ../paged_cache_write_perf5/perf_opt/run_ab.py \
  --impl deployed_baseline.py --impl p5_final.py \
  --workloads decode,decode-fp16,prefill,fp8,gpt-oss,odd,fp8-fp16 \
  --rounds 3 --launches 10 --tag r5_final
# 单 workload（含 cfg override）
python ../paged_cache_write_perf5/perf_opt/measure.py --module p5_c3_wbh_dma16.py \
  --workload prefill --reps 2 --launches 10 --cfg 16,1024 --tag r3_dens
# 精度（候选文件自带分层用例）
cd ../paged_cache_write_perf5 && python perf_opt/PagedKVCacheWriteFwdOp.py --level all
```

- 原始采集：`perf_opt/profiles/<tag>/...`（每个 tag 一次 msopprof 输出 + `summary.json`），stdout/stderr：
  `perf_opt/logs/<tag>/`。结构化记录：`perf_opt/perf_records.jsonl`（52 行，append-only）。
- 代码生成核对：`perf_opt/logs/c1_decode_2x1024.cpp`（`asc_store_l2_cache_mode>(8)` ×2，load 仍为 `(0)`）、
  `logs/prefill_base_32x1024.cpp`（基线 prefill 的 lane store 形态：512 线程 × 8 B 裸指针写，无 MTE3）。

## 2. Performance Test Data — baseline（`phase=baseline`、`round=0`，3 window × 10 launch 中位）

| kernel_id | workload_id | candidate_id | target_kernel | captured_op_name | task_duration_us | MBU | profile_status | raw_profile_dir |
|---|---|---|---|---:|---|---:|---|
| `…/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main` | llama-8b-decode-bfloat16-bfloat16 | baseline-deployed | `_16bit_kernel` | `_16bit_kernel` | 2.715 | 12.1% | valid | `profiles/r0_base` |
| 同上 | llama-8b-decode-float16-float16 | baseline-deployed | `_16bit_kernel` | `_16bit_kernel` | 2.596 | 12.6% | valid | `profiles/r0_base` |
| 同上 | llama-8b-prefill-bfloat16-bfloat16 | baseline-deployed | `_16bit_kernel` | `_16bit_kernel` | 43.535 | 96.4% | valid | `profiles/r0_base` |
| 同上 | qwen3-235b-fp8-bfloat16-float8_e4m3fn | baseline-deployed | `_fp8_kernel` | `_fp8_kernel` | 14.595 | 54.0% | valid | `profiles/r0_base` |
| 同上 | gpt-oss-120b-bfloat16-bfloat16 | baseline-deployed | `_16bit_kernel` | `_16bit_kernel` | 4.652 | 14.1% | valid | `profiles/r0_base` |
| 同上 | odd-tokens-and-page-float16-float16 | baseline-deployed | `_16bit_kernel` | `_16bit_kernel` | 2.070 | 0.2% | valid | `profiles/r0_base` |
| 同上 | qwen3-235b-fp8-fp16-float16-float8_e4m3fn | baseline-deployed | `_fp8_kernel` | `_fp8_kernel` | 5.295 | 37.2% | valid | `profiles/r0_base` |

smoke（只做精度，无性能 baseline、无 winner）：`paged-write-smoke-{float16-float16, bfloat16-bfloat16,
bfloat16-float8_e4m3fn}`，shapes `k=[5,2,64] cache=[3,7,2,64]` → 候选 3/3 逐字节通过
（`perf_opt/logs/smoke/smoke_final.log`）。skip：无。

### 2.1 排序与理由（Phase 1）

| 序 | workload | baseline µs | 排序理由 |
|---:|---|---:|---|
| 1 | llama-8b-prefill | 43.535 | 最大耗时、67 MB 工作集（读 33.5 + 写 33.5），MBU 96% 已贴 HBM 上限 ⇒ 剩余空间只能在写路径 |
| 2 | qwen3-235b-fp8 | 14.595 | 第二大；round-2/3 已定论为 store-issue bound（8192 条 512 B 行 scatter + 无解 clamp） |
| 3 | gpt-oss-120b | 4.652 | 与 prefill 同一条 lane-store 路径的 256-token 形态，写路径修好后应有独立收益 |
| 4 | qwen3-235b-fp8-fp16 | 5.295 | fp8 路径的小 case（1024 token），验证 write hint 不伤 launch 地板 |
| 5 | llama-8b-decode ×2 | 2.715 / 2.596 | launch 地板（~1.2 µs launch + 32 块），只验证不回退 |
| 6 | odd-tokens-and-page | 2.070 | 单行块、launch 地板，噪声 ±15%，只验证不回退 |

先做 1–4（写路径真正有收益的），5–6 在同一合并版上复测。

## 3. Iteration Log — 候选 vs current best

所有数字为同轮交错 A/B 的 10-launch window 中位（3 window 取中位）；**current best** 在该轮开始时即
上一轮的 winner（round 0/1 = 基线 `445b0af6`，round 2 起 = `r1-c3`）。

### Round 1 — 写回 GM 的 L2 策略（只动 store，不动 read）

**现象**：`op/copy.cc` 的 store 默认 `kStoreDefaultL2CacheCtrl = 4`（`NOTALLOC_CLEAN`），load 默认 `0`。
预期 ≤64 MB 量级的写能被 L2 吸收；团队经验要求只试 `WBH_FV(8)` / `NOTALLOC_KEEP(4)`，`NOTALLOC_DROP(6)` 已否。

| branch | 单一优化点 | workload | 平台时延 (baseline → 分支) | Δ | MBU | 向量/MTE3 每块 (max) | L0 | 结论 |
|---|---|---|---:|---:|---|---|---|---|
| `r1-c1-wbh` | 3 条 UB→GM store `T.copy` 加 `l2_cache_ctrl="WBH_FV"` | decode | 2.515 → **2.438** | −3.1% | 13.0→13.5% | mte3 0.332→0.328 | PASS | 采用 |
| 同上 | 同上 | prefill | 43.341 → 43.447 | +0.2% | 96.9→96.6% | mte3 0.002（无 store copy） | PASS | 该 arm 对 lane-store 形态无效（预期） |
| 同上 | 同上 | fp8 | 14.585 → **13.785** | **−5.5%** | 54.1→57.2% | mte3 1.888→2.246 | PASS | **采用（本轮 winner）** |
| 同上 | 同上 | odd | 2.062 → 2.079 | +0.8% | 0.22% | — | PASS | 噪声 |
| 同上 | 同上 | fp8-fp16 | 5.351 → 5.293 | −1.1% | 36.8→37.2% | — | PASS | 方向一致，噪声内 |
| `r1-c2-notalloc-keep` | 同 3 点，显式 `NOTALLOC_KEEP`(4) 作对照 | fp8 | 14.557 → 14.499 | −0.4% | 54.2→54.4% | — | PASS | **拒绝（= 默认值）**：设备码同为 `asc_store_l2_cache_mode(4)`，说明「写策略」本身不是 4 号的自由度 |

代码生成证据：`p5_c1_wbh.py` 的 decode 形态 `asc_copy_ub2gm_align(..., static_cast<asc_store_l2_cache_mode>(8), ...)`，
load 保持 `asc_load_l2_cache_mode>(0)`（`perf_opt/logs/c1_decode_2x1024.cpp`）。

### Round 1b — 16-bit 写回改 DMA store（结构点，独立分支）

**现象**：prefill / gpt-oss 的 16-bit 写回走 **SIMT lane store**（`*(__gm__ uint2*) = *(__ubuf__ uint2*)`，
512 线程、每线程 8 B），设备码里根本没有 MTE3 —— 所以第 1 轮写提示对它们不可能生效。
per-block 实测：prefill lane store 版 `aiv_time 11.37 µs`、其中 `vec 8.28 µs`、`mte3 ≈ 0`。

| branch | 单一优化点 | workload | 平台时延 | Δ | MBU | per-block (aiv / vec / mte2 / mte3) | L0 | 结论 |
|---|---|---|---:|---:|---|---|---|---|
| `r1-c3-wbh-dma16` | 16-bit 写回一律走 `T.copy`（manual16 scatter）+ `WBH_FV` | prefill | 43.535 → **33.423** | **−23.2%** | 96.4→**125.6%** | 11.37/8.28/5.75/0.00 → **5.10/0.00/3.42/2.01** | PASS 全部 | **采用** |
| 同上 | 同上 | gpt-oss | 4.564 → **2.943** | **−35.5%** | 14.4→22.3% | 4.33/2.65/0.77/0.00 → **2.49/0.00/0.74/0.50** | PASS | **采用** |

机制：lane store 每块吃掉 8.28 µs 向量时间（8 B/线程 × 8192 行 = 32768 条 8 B 写），DMA 写只占 2.0 µs MTE3；
再叠 `WBH_FV` 让写落 L2 不阻断，整块 `aiv_time` 从 11.37 掉到 5.10 µs。这与 round-3 的旧结论
（「≥4096 element 的 tile 用 lane store 更快」）**不矛盾但被推翻其前提**：旧结论是在 store 默认策略下测的，
当时 DMA store 每行要等一次 HBM 写完成。

### Round 2 — 行/列密度（在带 hint 的 DMA store 上重扫）

**现象**：写侧已经不吃 HBM，瓶颈换成读 + 分核占用；prefill 的 `(32,1024)` 只有 256 块 = 4.6 波，偏少。

| branch (cfg) | workload | 平台时延 | Δ vs (32,1024) | MBU | L0 | 结论 |
|---|---|---:|---:|---|---|---|
| prefill `(8,1024)` | prefill | 38.537 | +14.9% | 108.9% | PASS | 拒绝（块太小，装载摊销变差） |
| **prefill `(16,1024)`** | prefill | **31.700** | **−5.5%** | **132.4%** | PASS | **采用**（3 轮交错：31.34/31.70/32.29） |
| prefill `(32,1024)` | prefill | 33.542 | 0 | 125.2% | PASS | current best before |
| prefill `(48,1024)` | prefill | 35.034 | +4.4% | 119.8% | PASS | 拒绝 |
| prefill `(32,512)` | prefill | 35.359 | +5.4% | 118.7% | PASS | 拒绝（列分块翻倍块数但每写只有 1 KB） |
| prefill `(64,512)` | prefill | 34.941 | +4.2% | 120.2% | PASS | 拒绝 |
| fp8 `(40,512)` | fp8 | 13.828 | 0 | 57.0% | PASS | 保持（已是局部最优） |
| fp8 `(24,512)` / `(48,512)` / `(40,256)` | fp8 | 15.355 / 15.425 / 31.415 | +11.0 / +11.6 / +127% | 51.4/51.1/25.1% | PASS | 拒绝（现有 quantized tile family 正确） |
| decode `(2,1024)` | decode | 2.466 | 0 | 13.3% | PASS | 保持 |
| decode `(1,1024)` / `(4,1024)` | decode | 4.278 / 2.546 | +73% / +3.2% | 7.7/12.9% | PASS | 拒绝（单行块丢掉 manual16 路径） |
| gpt-oss `(8,512)` | gpt-oss | 3.004 | 0 | 21.9% | PASS | 保持 |
| gpt-oss `(4,512)` / `(16,512)` | gpt-oss | 4.785 / 2.967 | +59% / −1.2% | 13.7/22.1% | PASS | `(16,512)` 在 6.8% 噪声内，保持 8 行（不分档，避免非 benchmark 形态漂移） |

16-bit 行数上限由 32 改为 16 只影响 `tokens ≥ 512` 的 16-bit 形态（decode 2 行、gpt-oss 8 行、odd 1 行都不变，
只有 prefill 8192 → 16 行），实现落在 `pick_config` 的 16-bit 分支。

### Round 3 — 合并版（current best = `r1-c3` + 密度）

合并方式：`r1-c1`（3 条 store 加 `WBH_FV`）+ `r1-c3`（16-bit DMA store）+ round-2 的 16-bit 行数上限 16。
三条改动都在同一 prim_func 内，无新增 Python factory / op / wrapper 分派。

| workload | baseline (µs) | final (µs) | Δ | MBU | 3 window 中位 | L0 |
|---|---:|---:|---:|---|---|---|
| llama-8b-decode-bfloat16 | 2.502 | 2.471 | −1.2% | 13.1→13.3% | 2.455/2.471/2.518 | PASS |
| llama-8b-decode-float16 | 2.679 | 2.589 | −3.4% | 12.3→12.7% | 2.556/2.589/2.593 | PASS |
| **llama-8b-prefill** | **43.537** | **31.962** | **−26.6%** | **96.4→131.4%** | 31.805/32.495/31.962 | PASS |
| qwen3-235b-fp8 | 14.337 | 13.964 | −2.6% | 55.0→56.5% | 14.200/13.964/13.683 | PASS |
| **gpt-oss-120b** | **4.489** | **2.905** | **−35.3%** | **14.6→22.6%** | 2.905/2.974/2.845 | PASS |
| odd-tokens-and-page | 1.903 | 1.923 | +1.1% | 0.24% | 1.837/1.923/2.021 | PASS |
| qwen3-235b-fp8-fp16 | 5.277 | 5.247 | −0.6% | 37.4→37.6% | 5.221/5.247/5.304 | PASS |

合并版精度：L0 10/10、L1 2/2、L2 3/3、boundary 10/10（`max_diff = 0`），smoke 3/3 → **25/25 逐字节**。
`l2_cache_ctrl` 只改 cache 提示、16-bit store 只改搬运方式，逐字节结果与基线完全一致（实测确认）。

## 4. 最终性能数据（Final Performance Test Data）

### Final Performance Test Data

| kernel_id | workload_id | baseline_us | final_us | final_candidate_id |
|---|---|---:|---:|---|
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | llama-8b-decode-bfloat16-bfloat16 | 2.715 | 2.471 | p5-final-merged |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | llama-8b-decode-float16-float16 | 2.596 | 2.589 | p5-final-merged |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | llama-8b-prefill-bfloat16-bfloat16 | 43.535 | 31.962 | p5-final-merged |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | qwen3-235b-fp8-bfloat16-float8_e4m3fn | 14.595 | 13.964 | p5-final-merged |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | gpt-oss-120b-bfloat16-bfloat16 | 4.652 | 2.905 | p5-final-merged |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | odd-tokens-and-page-float16-float16 | 2.070 | 1.923 | p5-final-merged |
| tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main | qwen3-235b-fp8-fp16-float16-float8_e4m3fn | 5.295 | 5.247 | p5-final-merged |

`phase=final` 全部来自同一个最终候选 `p5-final-merged`（`perf_opt/PagedKVCacheWriteFwdOp.py`，
sha256 `c68e86f0…`），7 个 tune workload 在同一文件上重新测量（3 window × 10 launch 中位）。
baseline_us 取 `phase=baseline`（round 0）记录；final_us 取 `phase=final` 记录。
short label ↔ workload_id: decode/decode-fp16/prefill = llama-8b-*, fp8/fp8-fp16 = qwen3-235b-*, odd = odd-tokens-and-page, gpt-oss = gpt-oss-120b。

### 4.1 关于 MBU > 100% 的归因（诚实记录）

- prefill 终值 31.96 µs ⇒ 等效 **2.10 TB/s**（model bytes 67.17 MB），单 launch 冷窗复核 31.57 µs ⇒ 2.13 TB/s。
  两个口径一致，说明**不是**「同窗口 10 次 launch 复用输入」造成的假象。
- 平台 acceptance 的既有注记 `bandwidth-above-nominal-hbm(1.6)` 把超 100% 归因为「mixed read+write peak
  ~1.75 TB/s，不是 L2」。本轮数据与该归因**不符**：2.10–2.13 TB/s 高于任何 HBM 读写混合上界，且提升只在
  **加了写侧 hint** 后出现（同 tile 的 `NOTALLOC_KEEP` 版仍是 33.5 µs / 2.0 TB/s 以下）。
  唯一自洽的解释是写流量的一部分被 L2 吸收（写 33.5 MB 进 128 MB L2，内核结束时数据仍在 L2，写回在
  kernel 之后完成）。建议 Stage 5 的 report 注记对本算子改为「L2 写吸收」而非「非 L2」——本文件只报实测，
  不修改 report 代码（不在本阶段写域内）。
- 冷窗（每 window 1 次 launch）与热窗（10 次）的 prefill 终值差 1.2%，所以该结论不依赖测量窗口结构。

## 5. Skill Retrospective

| # | finding | vp_type |
|---|---|---|
| 1 | 950PR 的 `asc_store_l2_cache_mode` 默认是 **4（NOTALLOC_CLEAN）**，不是 0；因此「加 `NOTALLOC_KEEP`」是空操作，A/B 只剩 `WBH_FV(8)` 一条真实自由度。判断写提示是否有效前必须先看 `op/copy.cc kStoreDefaultL2CacheCtrl`。 | D（实测 14.557→14.499 + 设备码同值） |
| 2 | 写提示只作用于 `T.copy` 的 DMA 路径；**SIMT lane store（`X[...] = x[...]`）没有 L2 参数**（设备码是裸 `*__gm__ = *__ubuf__`）。写侧调优前先确认写回是不是 lane store，否则整个方向对最大 case 天然无效。 | P（新判据：先认写回形态，再谈 cache 策略） |
| 3 | 「小 tile 用 lane store 更快」不是普适结论：lane store 会把写吞吐压到向量管（每块 vec 8.28 µs）；带 `WBH_FV` 的 DMA store 每块只要 2.0 µs MTE3，prefill 直接 −23%。旧结论是在默认 store policy 下测的，属于前提失效。 | D + P（诚实修正旧 pattern） |
| 4 | 写侧 hint 生效后最优点会平移：prefill 行数 32→16 再拿 −5.5%（`(8,1024)` 反而 +15%），说明 store 形态变了就要重扫密度，不能沿用上一轮的 tile 结论。 | R（流程：单点生效后重扫邻近档） |

## 6. 生产采纳（production adoption & acceptance）

### 6.1 部署文件与备份

| step | path | sha256 |
|---|---|---|
| deployed before | `…/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py` | `445b0af62bf8e44643f8fc9284c423f8508885824b517f184e53e23929cf43ed` |
| backup（真实拷贝，保留 mtime） | `…/paged_cache_write_kernel/history_version/_paged_cache_write_kernel_pre_wbh.py` | `445b0af62bf8e44643f8fc9284c423f8508885824b517f184e53e23929cf43ed` |
| deployed after（真实覆盖） | `…/perf_opt/_paged_cache_write_kernel.py` ← `perf_opt/PagedKVCacheWriteFwdOp.py` | **`c68e86f01dee3efe216184313392d442452c8709500520fee06fe0ca8b42f705`** |

集成包内**只**改这一个 kernel 文件（+ 一个 `history_version/` 备份），未新增其它文件，未改
op / manifest / test / bench / `acceptance.py` / wrapper。

### 6.2 API / 分派核对（部署后 `inspect.signature` 实测）

- `_paged_cache_write_kernel(heads_kv, dim, physical_tokens, in_dtype, cache_dtype)`
- `pick_config(tokens, heads_kv, dim, physical_tokens, in_dtype, cache_dtype)`
- `_build(heads_kv, dim, physical_tokens, in_dtype, cache_dtype, cols, rows)`

`pick_config` 逐 case 实测（deployed module 直接 import 调用）：

| case | tokens | row_width | pick_config (rows × cols) |
|---|---:|---:|---|
| llama-8b-decode bf16 / fp16 | 64 | 1024 | **2 × 1024** |
| llama-8b-prefill | 8192 | 1024 | **16 × 1024**（本轮 32→16） |
| qwen3-235b-fp8 | 4096 | 512 | **40 × 512** |
| gpt-oss-120b | 256 | 512 | **8 × 512** |
| odd-tokens-and-page | 7 | 128 | **1 × 128** |
| qwen3-235b-fp8-fp16 | 1024 | 512 | **24 × 512** |

### 6.3 回归

| 项 | 结果 |
|---|---|
| `pytest tests/ops/test_paged_kv_cache_write.py -q` | **15 passed**（`15/15`） |
| 部署文件自带 L0 | **10/10 PASS，`max_diff = 0`（逐字节）**，`[PRECISION_PASS]` |
| smoke（3 dtype combo，逐字节） | **3/3 PASS** |

### 6.4 生产单算子报告（2 次，`reports/tileops/<run-id>/` 已保留）

```
TILEOPS_TASK_DIR=examples/paged_cache_write_perf5 \
  python -m tileops.reporting.cli run --op PagedKVCacheWriteFwdOp --prof-mode msprof \
  --pytest-arg=-k --pytest-arg=cache_write
```

| run | run-id | status | correctness | benchmark | invalid | invalid_profile |
|---|---|---|---|---:|---:|---:|---:|
| #1 | `20261203_085724_708000_PagedKVCacheWriteFwdOp` | **passed** | 15/15 | 7 | **0** | **0** |
| #2 | `20261203_090318_473756_PagedKVCacheWriteFwdOp` | **passed** | 15/15 | 7 | **0** | **0** |

逐 case（平台 `t_op_us` / `achieved_tbps` / MBU = `mu_value`，分母 1.6 TB/s）：

| case | #1 t_op (µs) | #1 TB/s | #1 MBU | #2 t_op (µs) | #2 TB/s | #2 MBU | cfg |
|---|---:|---:|---:|---:|---:|---:|---|
| llama-8b-decode-bfloat16 | 2.388 | 0.220 | 13.74% | 2.381 | 0.220 | 13.78% | 2×1024 |
| llama-8b-decode-float16 | 2.455 | 0.214 | 13.36% | 2.509 | 0.209 | 13.07% | 2×1024 |
| **llama-8b-prefill-bfloat16** | **31.170** | **2.155** | **134.69%** | **32.304** | **2.079** | **129.97%** | 16×1024 |
| qwen3-235b-fp8 | 14.093 | 0.895 | 55.95% | 14.506 | 0.870 | 54.36% | 40×512 |
| gpt-oss-120b | 2.635 | 0.399 | 24.92% | 2.749 | 0.382 | 23.89% | 8×512 |
| odd-tokens-and-page | 1.805 | 0.004 | 0.25% | 2.063 | 0.004 | 0.22% | 1×128 |
| qwen3-235b-fp8-fp16 | 5.268 | 0.599 | 37.42% | 5.376 | 0.587 | 36.67% | 24×512 |

与 perf5 的 A/B 终值一致（prefill 31.96 → 生产 31.17/32.30；gpt-oss 2.905 → 2.64/2.75；fp8 13.96 →
14.09/14.51；decode 2.47 → 2.38/2.38；fp8-fp16 5.25 → 5.27/5.38；odd 1.92 → 1.81/2.06），
两 run 的差（prefill 3.5%、fp8 2.9%）是机器状态漂移（同一最终文件）。

## 7. HBM 计数器取证：prefill 的 131% MBU 到底是不是 L2 吸收

用 `Memory.csv` 的 `read_main_memory_datas(KB)` / `write_main_memory_datas(KB)` 与 manifest 的
67 174 400 B（64.06 MiB）对账。所有采集与生产 report 同口径（1 launch/window，warm-up 之后）。

### 7.1 直接对账（prefill 8192 tokens）

| 采集对象 | 时延 | 等效带宽 | read | write | 合计 vs model |
|---|---:|---:|---:|---:|---|
| **部署件（WBH + DMA store, 16 行）** | 31.170 µs（report #1） | 2.155 TB/s | 33 024 KB = **32.25 MiB** | 32 768 KB = **32.00 MiB** | **64.25 MiB / 64.06 MiB = +0.30%** |
| 基线（`pre_wbh`，lane store，32 行/块 × 256 块） | 45.192 µs（同口径单 launch） | 1.487 TB/s | 32 904.5 KB = 32.13 MiB | 32 768 KB = 32.00 MiB | 64.13 MiB = +0.11% |

⇒ 按「≈67 MB ⇒ 写/混合带宽更高」的判据，**实测就是 ≈67 MB（64.25 MiB，+0.3%）**；
但同一张表也说明**这个判据不能区分**：慢臂（1.49 TB/s，正好落在实测 HBM 地板）的计数与快臂**几乎完全相同**。
`*_main_memory_datas` 统计的是 kernel 向存储系统**发出**的字节（L2 接口侧），不是 DRAM 事务数，因此
「计数 = model bytes」既不能证明「没有 L2 参与」，也不能证明「带宽更高」。

### 7.2 容量扫描（决定性实验）：跨过 L2 边界有没有台阶

同一部署件、同一 `(16,1024)`，只改 token 数（工作集 = 8 B/elem × tokens × 1024）：

| tokens | 工作集（model bytes） | 时延（3 launch 中位） | 等效带宽 | MBU | read/write 计数 | vs L2（128 MB） |
|---:|---|---:|---:|---:|---|---|
| 8192 | 67.2 MB | 31.375 µs | 2.141 TB/s | **133.8%** | 32.25 / 32.00 MiB（合计 64.25） | 0.52× |
| 16384 | 134.3 MB | 63.281 µs | 2.123 TB/s | **132.7%** | 64.38 / 64.00 MiB（合计 128.38） | 1.05× |
| 24576 | 201.5 MB | 101.355 µs | 1.988 TB/s | **124.3%** | 96.56 / 96.00 MiB（合计 192.56） | 1.57× |

- 跨过 L2 容量**没有台阶**（2.14 → 2.12 → 1.99 TB/s），且三个尺寸的字节计数都 = model ±0.3%。
- 若 131% 来自「写被 L2 吸收」，那么 1.05× / 1.57× L2 的 case 必然掉回 ~93%（基线水平），实测只掉 1.4% / 7%。
- 结论：**不是 L2 容量吸收**，而是这颗 part 在 **1:1 读写混合**下的实测聚合带宽约 **1.99–2.15 TB/s**，
  比 `acceptance.py` 采用的 1.6 TB/s 名义值高 24–34%（该注记里写的「mixed peak ~1.75 TB/s」也偏低）。

### 7.3 给 `acceptance.py` 注记的建议（不改代码，仅结论）

1. **不需要**新增「小工作集可能 L2 吸收」分支：容量扫描已排除该解释（本题）。
2. 需要修正的是**数字**：`bandwidth-above-nominal-hbm(1.6)` 的注记应把「mixed read+write peak ~1.75 TB/s」
   改成实测 **≈2.0–2.15 TB/s**（本算子 1:1 混合、写侧带 `WBH_FV`；容量无关）。
3. 「measured counters match model bytes (±0.02%) ⇒ not L2」这句**不能作为证据**：慢臂同样 match。
   若确实想要 L2 判据，应改用「工作集 ≤ L2 容量 **且** 等效带宽 > 实测混合上限」的组合判据，而不是字节计数。
4. 次要观察（不作为结论）：`L2Cache.csv` 的 `aiv_write_hit_rate(%)` 部署件 17.9%（max 57.5）vs 基线 87.5%
   （max 87.7），两者 `write_*_miss` 均为 0；该列语义未在工具文档中定义，故仅登记，不据此推断。

## 8. 采纳与回退点

- 交付并已部署 `…/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py`（sha `c68e86f0…`，
  与 `perf_opt/PagedKVCacheWriteFwdOp.py` 逐字节相同）。
- `perf_records.jsonl` 新增 14 行 `phase=merged`（两次生产 report × 7 case，`delivery=kept-for-delivery`）。
- 回退点：把 `history_version/_paged_cache_write_kernel_pre_wbh.py`（sha `445b0af6…`）拷回
  `perf_opt/_paged_cache_write_kernel.py` 即完全恢复部署态；三条改动（`_WRITE_L2`、`_FORCE_DMA16`、
  16-bit 行数上限）各自独立，也可单独回退。
