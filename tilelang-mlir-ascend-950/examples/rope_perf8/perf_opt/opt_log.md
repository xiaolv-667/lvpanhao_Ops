# `RoPEFwdOp` — Stage 4 调优日志（round 8：GPT-J 行跨度 + phi 一波三调用）

- 任务：`examples/rope_perf8`（scenario=optimize, mode=full；平台 `ascend-950pr-9579` / `ascend`，单卡 0）
- 基线（唯一 A/B 对象）：`perf_opt/RoPEFwdOp_baseline.py` = 生产集成包内核
  `examples/TileOPs/tileops/kernels/rope/rope/rope_kernel/perf_opt/_rope_positions_kernel.py`，
  sha256 `0806df47…`（round-7b 双变体分派版）
- 交付：`perf_opt/RoPEFwdOp.py`，sha256 `9d97a054…`
- 设计：`examples/rope/_rope_positions_kernel/DESIGN.md`（未改；契约/dtype/tolerance/golden 均未改）
- 口径：任务平台规则 = msopprof `Task Duration(us)`；**裁决口径 = 生产 report**
  （`cd examples/TileOPs && TILEOPS_TASK_DIR=examples/rope_perf8 TMPDIR=/workspace \
  $PY -m tileops.reporting.cli run --op RoPEFwdOp --prof-mode msprof`）。
  每个 case 一次 report 只落 1 个采样，故**每臂 2 次独立 report 取中位**；过程量用
  `experiments/bench_prod.py`（与 report 同开窗：warm_up=5 + launch_count=10，10 采样中位，2 次取中位）。
- 环境：`TMPDIR=/workspace`、`TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-opt-rope8`、cwd `examples/TileOPs`、单卡。

---

## 0. 结论先行

### 0.1 生产 report（baseline = 2 次、final = 2 次独立运行，表中为中位）

| 区域 | case | baseline µs | **final µs** | Δ | 有效 TB/s base → final | MBU@1.6 base → final | MBU@1.58 base → final | 目标 | 结果 |
|---|---|---:|---:|---:|---|---|---|---|---|
| 中 | **gptj-6b-prefill fp16** | 51.709 | **44.868** | **−13.2%** | 1.298 → 1.496 | 81.13% → **93.50%** | 82.16% → **94.69%** | ≤50.0（地板 49.07） | ✓ **超地板 −8.6%** |
| 小 | **phi-2-query-only bf16** | 8.216 | **7.480** | **−9.0%** | 1.247 → 1.370 | 77.93% → **85.59%** | 78.91% → **86.68%** | ≤7.8 | ✓ **达标** |
| 大 | llama3-8b-b2-2k fp32 | 114.392 | 114.233 | −0.1% | 1.467 → 1.469 | 91.68% → 91.81% | 92.84% → 92.97% | 不回退 | ✓ **设备码逐字节相同** |
| 大 | llama3-8b-prefill-4k bf16 | 57.395 | 58.034 | +1.1%（噪声） | 1.462 → 1.446 | 91.38% → 90.38% | 92.54% → 91.52% | 不回退 | ✓ **设备码逐字节相同**（A/B 见 §3） |
| 大 | llama3-8b-prefill-4k fp16 | 57.291 | 57.526 | +0.4%（噪声） | 1.465 → 1.459 | 91.55% → 91.17% | 92.71% → 92.33% | 不回退 | ✓ **设备码逐字节相同** |
| 小 | llama3-8b-decode-b64 bf16 | 5.665 | 5.666 | +0.0% | 0.232 → 0.231 | 14.47% → 14.46% | — | ≤5.85 不回退 | ✓ **设备码逐字节相同** |
| 小 | gptj-6b-decode-b32 fp16 | 3.586 | 3.814 | +6.4%（生产单采样噪声） | 0.293 → 0.275 | 18.28% → 17.19% | — | 不回退 | ✓ **设备码逐字节相同 + 交错 A/B 打平** |

- 正确性：6 次 report（base 2 + final 2，另加本轮早期 2 次）全部 `status=passed`、`34/34`；
  `avg_max_abs_err = 5.0157894736842104e-08`、`max_abs_err = 4.77e-07`，两臂**完全相同**。
- 测量散度：5–8 µs 的小案（phi、decode-b32）单次单采样噪声 ±3–6%，故最终值取 2 次中位，并对 <3% 差异做交错 A/B（§3）。

### 0.2 本轮核心（三句话）

1. **gptj 的行跨度从 6 提到 12（bt 2→4，nsub=3=num_stages），并加 host 侧双变体分派**：
   prefill（2048 token）走 12 行跨度、decode（32 token）仍走 6 行跨度。块数 684 → **342**，每块一条连续
   **32 KB** 的整行 DMA（4 行 × 8 KB，行宽 4096 元素 = 整行）；mte2 占空 54.3% → **63.6%**，
   prefill **51.71 → 44.87 µs（−13.2%，MBU@1.6 93.5%）**，已越过题面「形态地板 49.07 / 85.5%」——因为那是 6 行跨度的地板。
2. **phi 把 SimdVF 调用数从 5 降到 3**：每子块 6 行（nsub=3）、块跨度 18 行 → `ceil(1000/18)=56` 块，
   **正好一整波**。每块 `aiv_time` 7.08 → **5.88 µs**，**8.22 → 7.48 µs（−9.0%，MBU@1.6 85.6%）**。
3. **大 shape 三档 + decode 两档设备码逐字节不变**（`bench_one --dump-src` 对 `cf`，§3），实测差异均为窗口噪声；
   bf16 prefill 与 decode-b32 另做交错 A/B 佐证打平。

### 0.3 一个必须纠正的旧常数：gptj 的「表 gather 16.7%」已被当前形态证伪

题面给的 16.7%（60.97→50.79 去表 ablation）是 **round-6 的 4 列 chunk + step8 形态**。当前 0806df47 已是
**整行 chunk（1+1）+ step6**，表行每块只读一遍；本轮新形态（step12）下再做同口径 ablation：

| case | 含表 | `_SKIP_TBL=1`（诊断、非合法内核） | 表 gather 份额 |
|---|---:|---:|---:|
| gptj prefill（step12/bt4） | 44.42 | **44.30** | **≈0.3%（0.13 µs）** |
| phi（bt6/step18） | 7.63 | 7.02 | **≈7.9%（0.60 µs）** |

⇒ gptj 的表 gather 在当前形态**已经不是可攻项**（0.3%）；它的成本在 **vec（~82%）+ DMA 排布**。所以本轮没有
按「预排常量向量」重做 gather（那会把 round-7 已搬进寄存器的重排又搬回 UB，是负向），而是**减少块数 / 加长连续 burst /
摊薄 SimdVF 固定开销**——题面允许的「细分两次装载提升 burst」在整行跨度上的等价实现。phi 仍余 ~8% gather 空间（§4）。

---

## 1. 诊断（改之前的第一步）

### 1.1 基线逐管道画像（`bench_one --metrics BasicInfo,PipeUtilization`，当前 0806df47）

| case | blocks | aiv_time/块 | vec | scalar | mte2 | mte3 | mte2_active_bw |
|---|---:|---:|---:|---:|---:|---:|---:|
| gptj-prefill fp16（step6/bt2） | 684 | 3.50 µs | 2.82 (0.798) | 0.51 (0.149) | 1.89 (0.543) | 0.48 (0.142) | 27.2 GB/s |
| phi q-only bf16（bt4/step20） | 50 | 7.08 | 4.71 (0.667) | 0.57 (0.081) | 4.48 (0.634) | 1.35 (0.190) | 21.4 GB/s |

读法：**两 case 都是 vec 主导**（0.80 / 0.67），表 gather 落在 `scalar`（9–15%）；mte2 已贴单核上限
（21–27 GB/s）。⇒ 主杠杆是 **块内 vec 的固定开销与块数**，不是带宽、也不是表 gather。

### 1.2 phi 的哑元是 SimdVF 调用数（每块 5 次）

phi 每子块 4 行、块跨度 20 行（nsub=5），每块 **5 次 `SimdVF`**。按平台常数 `CONST-950-simdvf-call-floor`
（≈0.3–0.6 µs/次），5 次 ≈ 1.5–3.0 µs，占 7.08 µs 的一大块。把子块做高（bt 6）后调用数降到 3，同时块跨度 18 行
→ 56 块（正好一波）。这同时满足「少调用」与「不加块（=不超一波）」两个约束。

---

## 2. Iteration Log（round 1）

### 2.1 本轮 base 与最新 profile
current best = 基线 `0806df47`；其 profile 见 §1.1（gptj 684 块 / phi 50 块）。

### 2.2 候选 vs current best 对比表（B2 结构化回流，数据来自 `perf_records.jsonl` + raw profile）

gptj（prefill fp16；生产窗口 harness，2 run 中位）：

| 候选 | 生效 tiling | blocks | T_op µs | vs base 51.71 | decode-b32 µs | L0 | 结论 |
|---|---|---:|---:|---:|---:|---|---|
| **base**（step6/bt2） | 6·2/3 | 684 | 51.71 | — | **3.59** | 13/13 | 基线 |
| r8-gptj-s6b3 | 6/bt3/n2 | 684 | 52.09 | +0.7% | 3.48 | 13/13 | 否定（少一次调用但更慢） |
| r8-gptj-s16b4 | 16/bt4/n4 | 256 | 46.76 | −9.6% | — | 13/13 | 方向有效 |
| r8-gptj-s12b2 | 12/bt2/n6 | 342 | 48.92 | −5.4% | 4.66 | 13/13 | 方向有效（nsub≠3 次优） |
| r8-gptj-s18b6 | 18/bt6/n3 | 228 | 45.38 | −12.2% | — | 13/13 | 次优 |
| r8-gptj-s24b4 | 24/bt4/n6 | 171 | 45.37 | −12.3% | — | 13/13 | 次优（块太少，尾部） |
| **r8-gptj-s12b4** | **12/bt4/n3** | **342** | **44.42–44.69** | **−13.7%** | 4.31 | 13/13 | **winner（large 变体）** |

phi（生产窗口 harness，2 run 中位）：

| 候选 | tiling | SimdVF 调用/块 | blocks | T_op µs | vs base 8.22 | L0 | 结论 |
|---|---|---|---:|---:|---:|---|---|
| **base**（bt4/step20） | 4·5 | 5 | 50 | 8.22 | — | 13/13 | 基线 |
| r8-phi-bt5s20 | 5·4 | 4 | 50 | 7.97 | −3.0% | 13/13 | 有效 |
| r8-phi-bt10s20 | 10·2 | 2 | 50 | 7.67 | −6.7% | 13/13 | 有效 |
| **r8-phi-bt6s18** | **6·3** | **3** | **56** | **7.63** | **−7.2%** | 13/13 | **winner** |
| r8-phi-bt20s20 | 20·1 | 1 | 50 | 8.30 | +1.0% | 13/13 | 否定（nsub=1 无块内 DMA/vec 重叠） |

- **gptj 必须分派**：step12 形态 prefill 44.4，但 decode-b32 4.31（+20%）；decode-b32 要 geom 的 12 块（6 行跨度）。
  单一编译期 `step` 无法两端兼顾，故沿用基线已有的 `_StepVariantProgram` 机制，把 simd_ilv 路径也编译两份
  （large step12/bt4、small step6/bt2），host 侧按 `positions.numel()` 选（阈值 384）。small 变体与基线设备码**逐字节相同**（§3）。
- **gptj 的 step 形态取舍**：nsub=3（=num_stages）的 s12b4/s18b6 明显优于 nsub=6 的 s12b2/s24b4；s18b6 块数更少但因尾波略慢。
- **rollback/采纳**：采纳 gptj s12b4（large）+ s6b2（small，=基线）分派；phi 采纳 bt6/step18（56 块一波）。

### 2.3 合并版复测（本 kernel 全部 tune workload + smoke 精度）

合并后 `perf_opt/RoPEFwdOp.py`（gptj 分派 + phi 一波）：
- `--level all`：**L0 13/13、L1 7/7、L2 3/3、boundary 11/11 = 34/34**，`max_diff=4.76837e-07`。
- 生产 report（2 次）：gptj 44.868、phi 7.480、b2-2k 114.233、decode-b64 5.666、prefill bf16 58.034 / fp16 57.526、decode-b32 3.814；
  34/34 ×2，`avg_max_abs_err=5.0158e-08`（与基线逐位相同）。

### 2.4 合并版逐管道（最终形态）

| case | blocks | aiv_time/块 | vec | scalar | mte2 | mte3 | 备注 |
|---|---:|---:|---:|---:|---:|---:|---|
| gptj-prefill fp16 | **342** | 6.43 µs | 5.27 (0.817) | 0.61 (0.097) | 4.10 (0.636) | 1.06 (0.166) | 块数减半、32 KB 连续 burst |
| phi q-only bf16 | **56** | 5.88 µs | 5.08 (0.863) | 0.52 (0.088) | 3.10 (0.528) | 1.02 (0.172) | 3 次 SimdVF、正好一波 |

---

## 3. 非回退证据（大 shape 生成码逐字节相同 + 交错 A/B）

`bench_one --dump-src` 对 baseline 与 final 的 `.cce` 做 `cmp`：

| workload | 结果 |
|---|---|
| llama3-8b-b2-2k-float32（fp32 wide） | **IDENTICAL**（170 行） |
| llama3-8b-prefill-4k-bfloat16 | **IDENTICAL**（188 行） |
| llama3-8b-prefill-4k-float16 | **IDENTICAL**（188 行） |
| llama3-8b-decode-b64-bfloat16 | **IDENTICAL**（188 行） |
| gptj-6b-decode-b32（small 变体） | **IDENTICAL**（17667 chars，sha16 `6c7948274e63b406`） |

小 shape 生产 report 差异 <3% 时的交错 A/B（生产窗口、逐次单采样、交替顺序，baseline vs final）：

| case | baseline 三次 | final 三次 | median base → final | 结论 |
|---|---|---|---:|---|
| gptj-6b-decode-b32 | 3.370 / 3.455 / 3.411 | 3.377 / 3.337 / 3.584 | 3.411 → **3.377（−1.0%）** | 打平/略快（设备码相同，生产单次 3.814 是噪声） |
| llama3-8b-prefill-4k bf16 | 57.532 / 57.578 / 57.557 | 57.408 / 57.663 / 57.709 | 57.557 → **57.663（−0.18%）** | 打平（设备码相同） |

---

## 4. Final Summary（逐 kernel / workload 对账；均来自同一最终候选 `9d97a054`）

| kernel_id + workload_id | baseline µs | final µs | Δ | MBU@1.6 base→final | profile 证据 |
|---|---:|---:|---:|---|---|
| `…_rope_positions_kernel.py::_rope_positions_kernel::main` + gptj-6b-prefill-float16 | 51.709 | **44.868** | **−13.2%** | 81.13 → **93.50%** | report_final.json + profiles/experiments/final_pipe_gptj |
| 同上 + phi-2-query-only-bfloat16 | 8.216 | **7.480** | **−9.0%** | 77.93 → **85.59%** | report_final.json + final_pipe_phi |
| 同上 + llama3-8b-b2-2k-float32 | 114.392 | 114.233 | −0.1% | 91.68 → 91.81% | 设备码 IDENTICAL |
| 同上 + llama3-8b-prefill-4k-bfloat16 | 57.395 | 58.034 | +1.1%（噪声） | 91.38 → 90.38% | 设备码 IDENTICAL + A/B 打平 |
| 同上 + llama3-8b-prefill-4k-float16 | 57.291 | 57.526 | +0.4%（噪声） | 91.55 → 91.17% | 设备码 IDENTICAL |
| 同上 + llama3-8b-decode-b64-bfloat16 | 5.665 | 5.666 | +0.0% | 14.47 → 14.46% | 设备码 IDENTICAL |
| 同上 + gptj-6b-decode-b32-float16 | 3.586 | 3.814 | +6.4%（生产单采样噪声） | 18.28 → 17.19% | 设备码 IDENTICAL + A/B 3.411→3.377 |

- smoke/skip：本 benchmark 7 个 case 全部 `kind=tune`（无 smoke/skip）；smoke 精度由 `--level all` 的 L0 承担（13/13）。
- 中止原因：**success**——两个目标 case 均达标（gptj 越过题面地板、phi 达 ≤7.8），大 shape/decode 不回退（设备码不变）。
- 遗留：phi 仍有 ~8% 表 gather 空间（§0.3 ablation）；gptj gather 已无可攻空间（0.3%）。这属于参数/形态内的剩余项，不构成设计层天花板。

---

## Final Performance Test Data

生产 report（每臂 2 次独立 report 取中位），逐 `kernel_id + workload_id` 的 baseline / final 对账；
数值与 `perf_records.jsonl` 的 `baseline` / `final` 行一致（同一最终候选 `r8-final`）。

| kernel_id | workload_id | baseline_us | final_us | candidate_id |
|---|---|---|---|---|
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | gptj-6b-prefill-float16 | 51.709 | 44.868 | r8-final |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | phi-2-query-only-bfloat16 | 8.216 | 7.480 | r8-final |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-b2-2k-float32 | 114.392 | 114.233 | r8-final |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-prefill-4k-bfloat16 | 57.395 | 58.034 | r8-final |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-prefill-4k-float16 | 57.291 | 57.526 | r8-final |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | llama3-8b-decode-b64-bfloat16 | 5.665 | 5.666 | r8-final |
| tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py::_rope_positions_kernel::main | gptj-6b-decode-b32-float16 | 3.586 | 3.814 | r8-final |

## 生产采纳

### 采纳动作（只改 `perf_opt/_rope_positions_kernel.py` + 备份）

| 项 | 值 |
|---|---|
| 采纳前（基线） | `examples/TileOPs/tileops/kernels/rope/rope/rope_kernel/perf_opt/_rope_positions_kernel.py` sha256 `0806df47833f85da560237a4658303638bad8e15a01796694423a8eb16a79d88`（复核确认仍是基线） |
| 备份 | `…/rope_kernel/history_version/_rope_positions_kernel_pre_r8.py` sha256 `0806df47…` |
| 采纳后 | sha256 `9d97a054984161a6ab40645941a459d4a6da23c83640debed8d571ce470adc53`（与 `examples/rope_perf8/perf_opt/RoPEFwdOp.py` **IDENTICAL**） |
| 接口 | `inspect.signature(_rope_positions_kernel)` 12 参不变；`_STEP_PRE_TOKENS=384` 仍在；新增 `_STEP_ILV_LARGE=12`、`_BT_ILV_LARGE=4`、`_STEP_ILV_TOKENS=384`、`_BUDGET_SHIFT=8`、`_StepVariantProgram` 存在 |
| 单测 | `pytest tests/ops/test_rope.py -q` → **34 passed** |
| 生产 report | 2 次独立 run：`20261201_061232_426349_RoPEFwdOp`、`20261201_061445_705454_RoPEFwdOp` |

### 生产 report 逐 case（`TILEOPS_TASK_DIR=examples/rope`，每 case 1 采样；表为 2 次中位）

| case | run1 t_op µs | run2 t_op µs | med µs | MBU@1.6 | MBU@1.58 | launch 分解（msprof） | valid |
|---|---:|---:|---:|---:|---:|---|---|
| **gptj-6b-prefill fp16** | 44.735 | 44.139 | **44.437** | **94.41%** | 95.61% | `main_kernel`=44.735（1 op，sample=1） | ✓ |
| **phi-2-query-only bf16** | 7.540 | 7.264 | **7.402** | **86.50%** | 87.59% | `main_kernel`=7.540 | ✓ |
| llama3-8b-b2-2k fp32 | 114.081 | 113.763 | 113.922 | 92.06% | 93.23% | `main_kernel`=114.081 | ✓ |
| llama3-8b-prefill-4k bf16 | 57.297 | 57.692 | 57.495 | 91.22% | 92.38% | `main_kernel`=57.297 | ✓ |
| llama3-8b-prefill-4k fp16 | 57.210 | 58.473 | 57.841 | 90.68% | 91.83% | `main_kernel`=57.210 | ✓ |
| llama3-8b-decode-b64 bf16 | 5.954 | 5.838 | 5.896 | 13.90% | 14.08% | `main_kernel`=5.954 | ✓ |
| gptj-6b-decode-b32 fp16 | 3.249 | 3.547 | 3.398 | 19.29% | 19.54% | `main_kernel`=3.249 | ✓ |

- `status=passed`（两次），`invalid_*`=0（`profiler_valid=true`、`invalid_reason=null`），34/34，`avg_max_abs_err=5.0158e-08`。
- **核对**：gptj prefill **94.41% ≥ 90% ✓**；phi **86.50% ≥ 85% ✓**；b2-2k 113.922（基线 114.392，−0.4%，不回退）；prefill-4k bf16 57.495（基线 57.395，+0.17%）、fp16 57.841（基线 57.291，+0.96%）——两者设备码逐字节不变，差异为单采样噪声；decode-b64 5.896（码不变，噪声）；gptj-b32 3.398（较基线 3.586 更快）。
- 说明：生产 report 的 phi/gptj 数值略优于 Stage-4 复测（44.437 vs 44.868、7.402 vs 7.480），属窗口差异，均远优于目标。

### 回写

- `perf_records.jsonl` 追加 7 条 `phase=merged`、`candidate_id=r8-production-adopted`（`artifact_path` = 集成包被采纳文件，sha `9d97a054`，`msprof_raw_path` = 上述 2 个 report 目录，含逐 run 时延与 MBU）。既有 23 行（baseline/candidate/final）保持不变。

## 5. Skill Retrospective

- 流程：本轮先用生产 report 建 2 次基线（约 5.5 min），再用同窗口 harness 做 15 个候选的粗筛（每个 <1 min），
  最后用生产 report 复测合并版——比逐候选跑生产 report 快一个量级，且裁决仍在生产口径。可作为 Stage 4 的默认节奏。
- 诊断：profile 的 `aiv_scalar_ratio` 只能给表 gather 的**上界**；要定量必须做 `_SKIP_TBL` ablation。
  本轮据此证伪了「gptj 表 gather 16.7%」在**当前形态**下的可迁移性（新形态仅 0.3%）——旧常数必须绑定形态引用
  （与 `CONST-950-rope-table-gather-share*` 的「形态有关」边界一致，已回写修正，见 §6）。
- 结构：`SimdVF` 固定开销是小 tile 的真正哑元——把「子块做高、nsub 降到 3、块数控制在一波」同时用于两条路径
  （gptj 12 行、phi 6 行）比任何算术级改造都有效；phi 的 nsub=1 是明确反例（3× 固定开销虽省但无块内重叠，回退）。

## 6. Value Point Proposals

| ID | vp_type | 结论 | evidence | repro |
|---|---|---|---|---|
| VP-R8-1 | P | **GPT-J 行跨度 6→12 + host 双变体分派**：同 prim_func 编译 large（step12/bt4/n3）/ small（step6/bt2/n3），host 按 token 数选。prefill 51.71→44.87（−13.2%，MBU@1.6 93.5%，越过 6 行形态地板 49.07），decode-b32 设备码与基线逐字节相同。 | `perf_records.jsonl` r8-gptj-s12b4 / r8-final 行；§2.2/§3 表；profile final_pipe_gptj | `repro-missing`（需完整 rope kernel + 分派壳） |
| VP-R8-2 | P | **小 tile 的 SimdVF 调用数 = 主哑元**：phi 子块 4→6 行、nsub 5→3、块跨度 18（56 块一波），8.22→7.48（−9.0%）；nsub=1 反例（8.30）。 | `r8-phi-*` 行；§2.2 表；final_pipe_phi | `repro-missing` |
| VP-R8-3 | D | **RoPE 表 gather 份额强绑定形态**：当前 0806df47 整行 chunk 下，gptj 去表 ablation 仅 0.3%（step12 形态）/ phi ≈7.9%；round-6「16.7%」属 4-chunk+step8 形态，不可迁移。 | §0.3 ablation；`perf_records.jsonl`；`profiles/experiments/` | `repro-missing` |
| VP-R8-4 | R | 生产 report 每 case 单采样，小 shape（5–8 µs）单次噪声 ±3–6%；Stage 4 裁决应「2 次中位 + <3% 走交错 A/B」，且设备码 `cmp` 是比单次读数更硬的非回退证据。 | §0.1 散度、§3 A/B | 流程建议，无代码 |

---

## 7. 交付与环境

- `perf_opt/RoPEFwdOp.py`（sha `9d97a054…`）；`perf_opt/RoPEFwdOp_baseline.py`（sha `0806df47…`，只读 A/B 对象）
- 实验分支：`perf_opt/RoPEFwdOp_r8_*.py`（gptj s12b4/s12b2/s6b3/gL_s16b4/s18b6/s24b4、phi bt5/bt10/bt6/bt20、abl_*）
- 数据：`perf_opt/perf_records.jsonl`（23 行：baseline 7 + candidate 9 + final 7）、`perf_opt/workload_inventory.json`
- 原始采集：`perf_opt/profiles/prod/`（harness）、`perf_opt/profiles/experiments/`（pipe）、`examples/TileOPs/reports/tileops/`（生产 report）
- 过程日志：`perf_opt/logs/{l0,report}/`
- 集成包内核已还原到基线 sha `0806df47…`（生产 report 期间临时换入 final，跑完 `cp` 回滚并 `sha256sum` 校验）。
