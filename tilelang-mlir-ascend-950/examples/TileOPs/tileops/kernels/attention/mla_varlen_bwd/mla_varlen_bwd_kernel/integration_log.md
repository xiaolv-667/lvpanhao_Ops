# Integration Log -- MLAVarlenBwdOp

> **Latest round (2026-12-01): `dk` single-head NaN fix acceptance — see the last section.**
> Verdict `INTEGRATE_COMPLETED`; correctness 12/12, benchmark **partial** (msopprof 600 s hard timeout
> on `ds-v3-mixed` + `kimi` events fallback — profiler infrastructure, not the kernel).

- meta: `examples/TileOPs/tileops/kernels/attention/mla_varlen_bwd/.migration_meta.json`
- task dir (`TILEOPS_TASK_DIR`): `/workspace/tilelang-mlir-ascend-950/examples/mla_varlen_bwd`
- platform: ascend-950pr-9579 / ascend (CANN 9.2.1, dav-3510, 28 Cube / 56 Vector), 1 x NPU 0, serial
- **this run (2026-11-26)**: re-integration + re-acceptance after the **v5 redesign (A5, multi-buffer
  epilogue)** of `_bwd_kernel`: the query loop is `T.serial` over two statically expanded half bodies
  `F(k) -> GA(k) -> EP(k) -> GB(k-1)`, i.e. `GB` runs one iteration late beside the *next* iteration's
  `EP` and reads the **other** half's buffers (`qT/doT/pT/dsT` exist twice, `q/do/lse/delta` twice,
  `k/v/kT/L0A/L0B/L0C` and the UB half tiles stay single-version), with an odd/even drain that replays
  `GB(loop_ed-1)`. `num_stages` is now a **contract (= 2)** of the source, not a scheduler hint.
  **0 fix attempts**: no failure was encountered in this session.

## 集成（deterministic）

`integrate_kernel.py --meta <meta> --task-dir examples/mla_varlen_bwd` -> `[ok] integration complete`,
`wrapper_rewritten: false`, `wrapper_mode_updated: false`, `ascend_mode: null (unchanged)`,
`smoke-ok ['_bwd_kernel', '_delta_kernel', '_dq_land_kernel']`.

| function | integrated file | result |
|---|---|---|
| `_bwd_kernel` | `.../mla_varlen_bwd_kernel/_bwd_kernel.py` (v5, md5 `4df7899b64fdad2b5ceb0328c8d1b0e8`) | `cmp` identical to task dir |
| `_delta_kernel` | `.../_delta_kernel.py` | `cmp` identical |
| `_dq_land_kernel` | `.../_dq_land_kernel.py` | `cmp` identical |

`design_docs` (copied by the script, verified `cmp` against `examples/mla_varlen_bwd/{func}/DESIGN.md`):

- `_bwd_kernel_DESIGN.md` — refreshed from the v5 design doc (224,671 B, identical)
- `_delta_kernel_DESIGN.md`, `_dq_land_kernel_DESIGN.md` — identical
- none missing, no `[warn]` from the script

### Wrapper: **source activation flipped to baseline** (only edit made by this session)

The script left the wrapper untouched (`wrapper_rewritten: false`), but its **active** block was still
the previous generation's Stage 4 drop-in:

- `..._kernel/perf_opt/_bwd_kernel.py` = v4 Cube kernel, `_STAGES = 3`, md5 `6e2e693565b2...`
  (the v4 Stage-4 winner, produced 2026-11-25 08:21 — *before* the v5 redesign);
- `task_timeline.jsonl` shows `migration-func _bwd_kernel -> DEV_LOOP done @ 2026-11-26T02:52:46Z`,
  i.e. A5 is a **Stage 3 (design v5) product**, not a Stage 4 drop-in.

Leaving `perf_opt` active would have measured the **superseded v4 kernel** (~168.5 ms / 563.7 ms) and
silently reported the v5 gain as absent. Per the wrapper's own policy comment ("the perf_opt source
becomes active once tuned drop-in kernels land ...; the baseline (Stage 3) source is active
otherwise"), the baseline block is now active and the v4 `perf_opt` block is commented out with a note
that it is superseded until a **v5** Stage 4 winner lands. Backup:
`history_version/mla_varlen_bwd_s5_preA5.py`.

- glue contract re-checked by `inspect.signature` binding (not just the import smoke, which only
  imports): `factory_config() -> {block_n:96, block_m:64, num_stages:2, head_slab:32}`;
  `build_kernel(batch, heads, dim_qk, dim_v, is_causal, scale, dtype, total_kv, a2_fast, head_slab)`
  binds the wrapper's 8 positional args; `plan_launch(batch, total_kv, heads, *, block_n=)` binds;
  the v5 guard `cfg["num_stages"] != 2 -> ValueError` is satisfied (`2`).
- **multi-launch retained**: `prep` (delta) -> `_main_for(total_kv)` = `plan_launch(...)` +
  `build_kernel(...)` cached per `(geometry, block_n, plan.slab)` -> `dq_acc` zeroed **once** ->
  one `main(...)` per `plan.launches` entry with `h_off[index:index+1]` (int32) ->
  `land(dq_acc)` after the last slab. `ascend_mode = None`.

Launch plans of the reported workloads (`block_n=96`, `HEAD_SLAB_DEFAULT=32`; `blocks == useful`,
`idle == 0`, `launches * max_grid <= 65535`):

| workload | tiles | slab | launches | max grid | blocks | useful | idle |
|---|---:|---:|---:|---:|---:|---:|---:|
| ds-v3-8x4k | 349 | 32 | 4 | 11,168 | 44,672 | 44,672 | 0 |
| ds-v3-mixed | 342 | 32 | 4 | 10,944 | 43,776 | 43,776 | 0 |
| kimi-k2-4x8k | 345 | 32 | 4 | 11,040 | 44,160 | 44,160 | 0 |
| smoke | 8 | 8 | 1 | 64 | 64 | 64 | 0 |

## 验证结果

- report run dir: `examples/TileOPs/reports/tileops/20261126_025737_402618_MLAVarlenBwdOp/`
- report_run_json: `examples/TileOPs/reports/tileops/20261126_025737_402618_MLAVarlenBwdOp/run.json`
- report_md: `examples/TileOPs/reports/tileops/20261126_025737_402618_MLAVarlenBwdOp/report.md`
- report.html / benchmark.md / benchmark.json in the same directory
- `run.json#status` = **passed**; `summary`: `correctness_passed=true` (12/12),
  `benchmark_passed=true` (4/4), `invalid_acceptance_count=0`, `invalid_profile_count=0`,
  `profiler_fallback_count=0`, `kernel_filter_fallback_count=0`, `msprof_case_count=4`
- standalone `pytest tests/ops/test_mla_varlen_bwd.py -q` -> **12 passed** (137.3 s), through the
  A5 baseline source; the report re-runs the same 12 cases (`passed_cases=12`)

### performance（msprof, kernel-only `t_op_us`；报告表 `Latency` 列是多 launch 的单次样本中位数，不用它判性能）

| workload | dtype | T_op (us) | ms | TFLOP/s | MFU (cube, 378 peak) | MFU (measured 370.5) |
|---|---|---:|---:|---:|---:|---:|
| ds-v3-8x4k | bfloat16 | 138,353.98 | 138.35 | 103.66 | 27.42% | 27.98% |
| ds-v3-8x4k | float16 | 138,298.76 | 138.30 | 103.70 | 27.43% | 27.99% |
| ds-v3-mixed | bfloat16 | 441,697.67 | 441.70 | 86.54 | 22.90% | 23.36% |
| kimi-k2-4x8k | bfloat16 | 140,302.38 | 140.30 | 102.20 | 27.04% | 27.58% |

- `acceptance.unit = cube` for all four cases; `invalid = 0`, `blocked = 0`
  (`acceptance_summary.MLAVarlenBwdOp.metrics.MFU`: best 27.43% / worst 22.90%).
- vs the Stage 3 dev measurements (A5): 8x4k 138.35 vs 139.5 (-0.8%), mixed 441.70 vs 440.2 (+0.3%),
  kimi 140.30 vs 140.4 (-0.1%) — reproduced, single-run variance.
- vs the last integrated report (v4 baseline `_STAGES=2`, 2026-11-25 06:19): 8x4k 203.55 -> 138.35
  (**-32.0%**), mixed 689.09 -> 441.70 (**-35.9%**), kimi 194.26 -> 140.30 (**-27.8%**).
  vs the v4 **adopted** `perf_opt` (`_STAGES=3`: 168.5 / 563.7 / 158.3): -17.9% / -21.6% / -11.4%,
  matching the dev's -17.2% / -21.9% / -11.3% (the caliber difference is the baseline chosen).
- breakdown (8x4k bf16): `_bwd_main_kernel` 131,692.75 us + `_dq_land_main_kernel` 3,280.24 +
  `ZerosLike` (dq_acc clear) 1,972.64 + `_delta_main_kernel` 1,408.36 = 138,353.98 us.
  mixed: `_bwd_main_kernel` 435,142 us of 441,698.
- **口径**: the acceptance rule requires 90% of peak, so `0P/4F` on MFU is expected for this op
  (previously `0P/4F` at 18.6%); `report.md` also carries `report-underreports: use t_op_us`.
- compile note: the v5 body emits `Python Z3 scheduler failed ... falling back to topological sort`
  — expected, the loop is `T.serial` over two static halves by design.

## 调试历史（若有）

- attempt 0 (this session): no failure -> no fix, no attempt consumed. Integration was byte-identical
  to the task-dir products on the first run (`wrapper_rewritten: false`), correctness 12/12 standalone
  and in the report, 8x4k non-silent check PASS, benchmark produced `t_op_us` for all four cases with
  `invalid_*` all 0. The single code edit (wrapper activation flip) is a *correctness-of-measurement*
  fix, not a failure fix: it prevents measuring the superseded v4 kernel.
- Earlier sessions (kept for history): attempt 1 fixed the scaffold's two-level factory call in the
  wrapper glue (backups `history_version/mla_varlen_bwd_s5_attempt0.py` / `_attempt1.py`); the
  head-slab grid bug (66,560 > 65,535 silently truncated on 8x4k) was routed to design/kernel rework,
  then re-integrated.

### 8x4k non-silent check (integration-side, no large reference recomputed)

`MLAVarlenBwdOp` over `MLAVarlenBwdWorkload([4096]*8, [4096]*8, H=128, 192, 128, bf16, causal=True)`
(plan: `tiles=349 slab=32 launches=4`, 4 x 11,168 blocks, 0 idle):

```
dq: finite=True per-request-nonzero=[100650231, 100648505, 100650619, 100649276,
                                    100650040, 100648888, 100650999, 100647931]
    zero-heads=[] heads[0,125,126,127]=[6290688, 6291072, 6290880, 6290496] absmax=3.96875
dk: finite=True per-request-nonzero=[100663296, 100663295, 100663295, 100663296,
                                    100663296, 100663296, 100663296, 100663296]
    zero-heads=[] heads[0,125,126,127]=[6291456, 6291456, 6291456, 6291456] absmax=3.6875
dv: finite=True per-request-nonzero=[67108864, 67108863, 67108864, 67108864,
                                    67108863, 67108862, 67108862, 67108864]
    zero-heads=[] heads[0,125,126,127]=[4194304, 4194304, 4194304, 4194304] absmax=6.5625
head128-nonzero: PASS
```

All 8 requests and all 128 heads (including the 125/126/127 tail heads and the 4th head slab) receive
non-zero, finite gradients -> the lagged-`GB` + drain structure did not drop any iteration's `dq`
atomic, and the grid/head-slab mapping still covers the whole problem.

## 修改文件清单（本 session）

- 集成包（脚本写入，允许范围）：`_bwd_kernel.py` / `_bwd_kernel_DESIGN.md` /
  `_delta_kernel.py` / `_delta_kernel_DESIGN.md` / `_dq_land_kernel.py` / `_dq_land_kernel_DESIGN.md` /
  `__init__.py`
- wrapper（本 session 手工改，胶水层 import 选择块）：`mla_varlen_bwd.py` — baseline active,
  v4 `perf_opt` commented out with rationale; **no** logic / launch / dtype change
- 本次写入：`integration_report.json` + 本 log（重写）
- `history_version/` 新增：`integration_log_s5_prev3.md`、`integration_report_s5_prev3.json`、
  `_bwd_kernel_s5_preA5.py`、`_delta_kernel_s5_preA5.py`、`_dq_land_kernel_s5_preA5.py`、
  `../history_version/mla_varlen_bwd_s5_preA5.py`
- **未修改**：`tests/`、`benchmarks/`、`tileops/manifest/`、`tileops/ops/`、`tileops/workloads/`、
  `tileops/reporting/compute_units.json`（仍为 `cube`）、
  `examples/mla_varlen_bwd/` 既有产物（仅在 `RETROSPECTIVE.md` 追加 Stage 5 章节）、
  集成包内 `*_DESIGN.md` 的设计内容（仅由脚本按 Stage 1 产物刷新）、`perf_opt/` 内容（保留不删）

## 验证命令

```
export TMPDIR=/workspace ASCEND_RT_VISIBLE_DEVICES=0 \
       TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/mla_varlen_bwd
cd examples/TileOPs
/workspace/venv-ascend950/bin/python .agents/skills/add-npu-op/scripts/integrate_kernel.py \
  --meta tileops/kernels/attention/mla_varlen_bwd/.migration_meta.json \
  --task-dir /workspace/tilelang-mlir-ascend-950/examples/mla_varlen_bwd
/workspace/venv-ascend950/bin/python -m pytest tests/ops/test_mla_varlen_bwd.py -q
/workspace/venv-ascend950/bin/python /tmp/opencode/mla_s5_head128_check.py
/workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op MLAVarlenBwdOp --prof-mode msprof
```

- msprof temp dirs: none left under `/tmp/tileops_msprof_*`; artifacts live under
  `reports/tileops/20261126_025737_402618_MLAVarlenBwdOp/artifacts/msprof/` (2.3 GB, `/workspace`).

## Stage 5 round — `dk` 单 head 整块 NaN 修复后的集成验收 — 2026-12-01

本轮**只验收**：kernel / op / manifest / test / bench / wrapper 均未改动，集成包内除本 log 与
`integration_report.json` 外无新增文件，未运行 `integrate_kernel.py`。

### 1. 部署件核验

| 文件 | 本轮 sha256 | 上一版 sha256 | 备份 |
|---|---|---|---|
| `.../mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py` | **`1053425b…`** | `53967036…` | `history_version/_bwd_kernel_pre_dkfix.py`（= `53967036…`，实测一致） |

`diff -u history_version/_bwd_kernel_pre_dkfix.py perf_opt/_bwd_kernel.py` 只有 **masked epilogue 两处**
（`a2_fast` 分支 + always-masked 分支），语义均为

```python
dsv = T.if_then_else(vis, pv * (dp_u[i, j] - dlt_u[j]), T.cast(0, "float32"))
dsT_u[i, j] = T.cast(dsv, dt)
```

tile/GEMM/launch-plan/调度零改动。生效路由复核：`mla_varlen_bwd._bwd_kernel.__module__ ==
tileops.kernels.attention.mla_varlen_bwd.mla_varlen_bwd_kernel.perf_opt._bwd_kernel`；report 前后 sha
均为 `1053425b…`。

> 集成包 baseline 路径 `_bwd_kernel.py`（`06287b0b…`）不是生效路由，本轮未触碰，**不含**本次修复。

### 2. pytest

`pytest tests/ops/test_mla_varlen_bwd.py -q` -> **12 passed, 14 warnings in 273.31 s**(0:04:33)。

### 3. 边界几何复核（`examples/batch2/verify_edges/sweep.py`）

`--op mla_varlen --fast`：**3/4 几何跑通，第 4 个几何被验证工具自身打断**。

| 几何 | 非有限 cell | `dq`/`dk`/`dv` 逐位 | golden 分级 |
|---|---:|---|---|
| H4 q_lens=[96] | **0** | 全部一致 | marginal（1 ulp） |
| H4 q_lens=[97] | **0** | 全部一致 | marginal（1 ulp） |
| H4 q_lens=[96,1,96] | **0** | 全部一致 | marginal（1 ulp） |

**工具缺陷**：`--fast` 分支用 `for ql in ([97] if fast else [[97], …])`（`sweep.py:511`）构造 H128 几何，fast 路径得到
`lens=97`（int）→ `TypeError: 'int' object is not iterable`（`tileops/workloads/attention.py:393`）。
正确写法是 `[[97]]`。`sweep.py` 是验证工具、不在本 stage 编辑范围，因此**不改**；H128 路径改由下面
的 `--case` 复现命令覆盖（非 fast 列表里该几何参数构造正确）。

**4 个原失败几何中的 varlen 两个**（独立进程各跑 2 次）：

| 几何 | 修复前 | 本轮 |
|---|---|---|
| `H128 q_lens=[1]` | `dk[0,50,:]` **192** 格非有限 | 非有限 **0**，全部逐位一致，**golden PASS**（2/2 进程） |
| `H128 q_lens=[96,97]` | `dk[96:193,117,:]` **18624** 格非有限 | 非有限 **0**，全部逐位一致，marginal（2/2 进程） |

### 4. 生产报告（性能验收）

- `run.json`: `examples/TileOPs/reports/tileops/20261201_041026_200296_MLAVarlenBwdOp/run.json`
- `report.md`: `examples/TileOPs/reports/tileops/20261201_041026_200296_MLAVarlenBwdOp/report.md`
- `status = partial`；`correctness_passed=true`（**12/12**）、`invalid_acceptance_count=0`、
  `invalid_profile_count=0`、`kernel_filter_fallback_count=0`；`benchmark_passed=false`（1 failed）、
  `profiler_fallback_count=1`、`case_count=3`

| case | dtype | 本轮 t_op_us | 修复前（`20261126_202658`） | Δ | 口径 |
|---|---|---:|---:|---:|---|
| ds-v3-8x4k | bfloat16 | 132 296.14 | 132 052.53 | **+0.18%** | msprof ✅ |
| ds-v3-8x4k | float16 | 132 046.02 | 132 244.27 | **-0.15%** | msprof ✅ |
| kimi-k2-4x8k | bfloat16 | 140 876.72 | 137 447.40 | +2.49%（**不可比**） | events 回退 |
| ds-v3-mixed | bfloat16 | —（未测到） | 384 707.38 | — | msprof 超时 |

**partial 的两个原因（均为采集侧，不是 kernel/正确性）**：

1. `ds-v3-mixed`（q_lens `[512,1024,2048,4096,8192,16384]`，T_op ≈385 ms）：
   `msopprof` 子进程 **`subprocess.TimeoutExpired` after 600 s** —— 超时是框架硬编码
   `tileops/benchmark/msprof.py:569` 的 `timeout=600`；该次采集已写盘 **6.8 GB** dump
   （`/workspace/tileops_msprof_m5tsg1xe`），属采集数据量/耗时问题。该异常不被
   `_bench_with_mode` 的 `except (TypeError, RuntimeError, FileNotFoundError)` 捕获，故整个 case FAILED。
2. `kimi-k2-4x8k`：`msopprof` 未产出可解析的采样（dump 3.6 GB，含 `OpBasicInfo` 等 CSV，但框架判定
   无可用样本）→ `RuntimeError` → 回退 `events`
   （`run.json#warnings`: `requested msprof but recorded events`）。events 是 host 事件口径，
   与 msprof 基线不可直接比较（msprof 报的是 kernel-only 的 `t_op_us` 求和，events 是 host 事件计时）。

按 Stage 5 规则：benchmark 失败/口径无效**只记录、不修复、不重试**。可比的 msprof 两例为
**+0.18% / -0.15%**，无 >1% 回退；正确性 12/12 与 `invalid_*` 全 0 不受影响。

### 5. 结论

- NaN：**消失**（两个原失败几何 0 非有限，2 进程各 2 次）；`dk/dv` 逐位一致；`dq` 在 varlen 的这些
  几何上也逐位一致（无 F3 命中）。
- 性能：msprof 可比项无回退；`ds-v3-mixed`/`kimi` 的 msprof 数字本轮**不可得/不可比**，
  需要复测时建议在空闲机器上用 `TILEOPS_MSPROF_OUTPUT_DIR` 或单 case 重跑（不属于本 stage）。

### 6. 命令

```bash
cd /workspace/tilelang-mlir-ascend-950/examples/TileOPs
export TMPDIR=/workspace TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-dkfix \
       TILEOPS_TASK_DIR=/workspace/tilelang-mlir-ascend-950/examples/mla_varlen_bwd
/workspace/venv-ascend950/bin/python -m pytest tests/ops/test_mla_varlen_bwd.py -q
/workspace/venv-ascend950/bin/python ../batch2/verify_edges/sweep.py --op mla_varlen --fast
/workspace/venv-ascend950/bin/python ../batch2/verify_edges/sweep.py --op mla_varlen --case "H128 q_lens=[1]"
/workspace/venv-ascend950/bin/python ../batch2/verify_edges/sweep.py --op mla_varlen --case "H128 q_lens=[96, 97]"
/workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op MLAVarlenBwdOp --prof-mode msprof
```

## Stage 5 round 2 — 报告复测（目标 passed）+ baseline 同步 + sweep 修复 — 2026-12-01

### 1. 报告复测：仍是 `partial`（不是 kernel 问题，是 msopprof 不稳）

机器状态先确认：`npu-smi info` 无运行进程、NPU 0 利用率 0；`df -h /workspace` = 152 G 可用；
`/workspace/tileops_msprof_*` 与 `/tmp/tileops_msprof_*` 已清空后再启动。

| attempt | run-id | status | msprof 有效 | 失败形态 |
|---|---|---|---:|---|
| 1（上一轮） | `20261201_041026_200296_MLAVarlenBwdOp` | partial | 2/4 | mixed 600 s 超时；kimi events 回退 |
| 2（本轮，空闲机） | `20261201_043044_720420_MLAVarlenBwdOp` | partial | **0/4** | mixed 600 s 超时；8x4k ×2 + kimi 均 events 回退 |

attempt 2 的逐 case（`t_op_us`，全部为 events 口径）：

| case | dtype | t_op_us | 口径 |
|---|---|---:|---|
| ds-v3-8x4k | bfloat16 | 140 978.91 | events（msprof 崩溃后回退） |
| ds-v3-8x4k | float16 | 145 157.76 | events |
| kimi-k2-4x8k | bfloat16 | 140 349.57 | events |
| ds-v3-mixed | bfloat16 | — | msopprof 600 s 超时，无数字 |

#### 根因定位（三次探针，全部有日志）

1. **`ds-v3-mixed`**：msopprof 在 **约 19 s 内写完 6.7 GB dump** 后**卡住不动**（`gqsq4ml2` 目录
   `device0` 子目录时间戳停在 04:32:33），随后被框架**硬编码的 `subprocess.run(..., timeout=600)`**
   杀掉（`tileops/benchmark/msprof.py:569`）。2 次全量 attempt 都是 600 s，属确定性复现。
2. **8x4k / kimi**：msopprof **`exit -11`（SIGSEGV）**，崩在 DBI 插桩阶段——日志在
   `[INFO] Start profiling ... kernel: _dq_land_main_kernel` 之后出现
   `BinaryInstrumentation.cpp: dump probe symbols failed` / `generate link ordering file failed` /
   `New function context get failed, dbi mode 7`，随后 exit -11。单 case 探针 **3/3 复现**。
3. **对照（排除"工具坏了"与"varlen 不能 profile"）**：
   - `bench_mla_dense_bwd -k kimi-k2-8k` 同条件下 `prof_mode=msprof` 成功 ⇒ 工具本身可用；
   - `bench_mla_varlen_bwd -m smoke`（小 packed case）`prof_mode=msprof` 成功（5.2 / 4.86 ms）
     ⇒ varlen 在小规模可 profile。

结论：`status=passed` + 4/4 msprof 在当前工具链下**拿不到**，且按要求**不改框架代码**
（`tileops/reporting/*`、`benchmark/msprof.py`）。可比的 msprof 数字只有 attempt 1 的
`8x4k bf16 +0.18%` / `fp16 -0.15%`（对 `20261126_202658` 基线），无 >1% 回退；`kimi`/`mixed`
本轮没有 msprof 口径数字，events 数字不能与 msprof 基线直接比。

### 2. baseline 路径同步 dk 修复（移植，不是覆盖）

`baseline`（`06287b0b…`，Stage-3）与 `perf_opt`（`1053425b…`，调优版）不是同一份代码 ⇒ 手工移植。

| 项目 | 值 |
|---|---|
| 备份 | `history_version/_bwd_kernel_baseline_pre_dkfix.py` = `06287b0b…`（实测一致） |
| 移植后 | `_bwd_kernel.py` = `1c90722b…` |
| 位置 | `_epilogue` 两条 masked arm（`a2_fast` else + always-masked），2 hunk / +14 行 |
| 未改 | fast arm 的 `p * (dp - dlt)`、tile/GEMM/launch-plan/调度 |
| wrapper | 仍 import `perf_opt`（未动切换块） |

```diff
-                        dsT_u[i, j] = T.cast(pv * (dp_u[i, j] - dlt_u[j]), dt)
+                        dsv = T.if_then_else(vis, pv * (dp_u[i, j] - dlt_u[j]),
+                                             T.cast(0, "float32"))
+                        dsT_u[i, j] = T.cast(dsv, dt)
```

**两条路径 smoke（`H=128, q_lens=[1], bf16`）**：`perf_opt` 与 baseline 均 dq/dk/dv 非有限 = **0**；
baseline 移植后另跑 `[1]` 与 `[96,97]` × 6 个 seed，**12/12 全 0 非有限**。

诚实记录：varlen 的**移植前** baseline 在干净进程里没能复现 NaN（该缺陷依赖 UB 残留状态，
`RESULT.md` §3.3 已注明「换输入数据可以躲开」）；同批做的 dense `S=193,H=127` A/B 移植前 **37 056**
非有限、移植后 **0**，证明移植有效且 baseline 路径确实执行被改的文件。

### 3. `sweep.py --fast` 的 varlen H128 bug 已修

`examples/batch2/verify_edges/sweep.py:511`：`[97]` → `[[97]]`（fast 分支构造 H128 几何时 `lens`
是 int，`MLAVarlenBwdWorkload` 报 `TypeError: 'int' object is not iterable`）。备份在
`/tmp/opencode/s5_dkfix/sweep.py.bak`（`28966ca6…`），修后 `e727db10…`。

`--op mla_varlen --fast` 现在 **4/4**：

| 几何 | 非有限 | dq/dk/dv 逐位 | golden |
|---|---:|---|---|
| H4 q_lens=[96] | 0 | 一致 | marginal（1 ulp） |
| H4 q_lens=[97] | 0 | 一致 | marginal |
| H4 q_lens=[96,1,96] | 0 | 一致 | marginal |
| **H128 q_lens=[97]** | **0** | 一致 | marginal |

## Stage 5 round 3 — msprof 恢复尝试（≤30 min）与 events 口径报告 — 2026-12-01

### 0. 判别实验（最先做）：修复前内核是否同样崩？

不改任何文件，`importlib` 载入 `history_version/_bwd_kernel_pre_dkfix.py`（`53967036…`）并替换
wrapper 全局工厂，用**同一条** `ManifestBenchmark` 路径跑 `ds-v3-8x4k`（bf16, msprof）：

| 内核 | 结果 |
|---|---|
| PRE-fix `53967036` | **msopprof `exit -11`（SIGSEGV）**，34 s，回退 events（`latency_us` 140 934.9） |
| POST-fix `1053425b` | 同样 `exit -11` |

⇒ **与本次 dk 修复无关**，是工具/内核规模问题；不需要为性能评估回退修复。

### 1-4. 恢复步骤（逐步记录）

| 步骤 | 动作 | 结果 |
|---|---|---|
| 1 | 清理 `/tmp|/workspace tileops_msprof_*`、`/tmp/opencode/msprof*`；记录环境 | `df -h /workspace` 152 G 可用；`df -i /tmp` 1%；`npu-smi` 无进程、0% 占用 |
| 2 | 单 case `-k 8x4k-bfloat16` | `exit -11`，**3/3** 复现（04:47–04:50） |
| 3 | 只读检查 CLI / adapter 旋钮 | 只有 `TILEOPS_MSPROF_{KERNEL_NAME,LAUNCH_COUNT,WARM_UP,OUTPUT_DIR,KEEP_OUTPUT}`；`benchmark_profiler_args` 硬编码 `--dump=off --aic-metrics=Roofline`；`msopprof op --help` **没有** DBI 开关 |
| 4a | `TILEOPS_MSPROF_LAUNCH_COUNT=2 WARM_UP=1` | **msprof 成功但采集不完整**：`captured_op_count=2`（仅 `ZerosLike`、`_delta_main_kernel`），`t_op_us=3365.13 us`（应 ≈132 000）⇒ **口径无效** |
| 4b | `TILEOPS_MSPROF_LAUNCH_COUNT=4 WARM_UP=5`（正好一整次调用的 4 个 launch） | **再次 `exit -11`** ⇒ 只要插桩到 `_bwd_main_kernel`/`_dq_land_main_kernel` 就崩 |
| 5 | 回退 events 口径，跑完整报告 | 见下：**`status=passed`，4/4** |

### 5. events 口径报告（本轮交付）

- run-id: `20261201_050309_088746_MLAVarlenBwdOp`
- `run.json`: `examples/TileOPs/reports/tileops/20261201_050309_088746_MLAVarlenBwdOp/run.json`
- `status = passed`；correctness **12/12**；`benchmark_passed=true`（4/4）；
  `invalid_acceptance_count=0`、`invalid_profile_count=0`、`profiler_fallback_count=0`、
  `kernel_filter_fallback_count=0`、`warnings=[]`；`prof_mode=events`（显式请求，故不计 fallback）

| case | dtype | t_op_us (events) | msprof 基线（11-26） | 说明 |
|---|---|---:|---:|---|
| ds-v3-8x4k | bfloat16 | 141 520.34 | 132 052.53 | events 含 launch 开销，不可直接比 |
| ds-v3-8x4k | float16 | 145 154.83 | 132 244.27 | 同上 |
| ds-v3-mixed | bfloat16 | 393 809.45 | 384 707.38 | 同上 |
| kimi-k2-4x8k | bfloat16 | 143 090.30 | 137 447.40 | 同上 |

**不可比说明**：msprof 是 kernel-only 的 `t_op_us` 求和；events 是 host 事件（含 launch 开销），
本报告整体高 ~2–7%，因此**不能用这组数判回退**。

### 6. events 口径下做 pre/post A/B（并做了顺序对照）

| case | PRE-fix (53967036) | POST-fix (1053425b) | 一阶 delta |
|---|---:|---:|---:|
| ds-v3-8x4k bf16 | 141 583.8 | 143 388.8 | +1.27% |
| ds-v3-8x4k fp16 | 143 587.8 | 147 817.9 | +2.95% |
| ds-v3-mixed | 392 411.0 | 396 393.2 | +1.01% |
| kimi-k2-4x8k | 283 922.0 | 290 720.0 | +2.39% |

**顺序对照**（同一 case，先 POST 后 PRE）：POST 141 797.3 → PRE 142 614.6，即 **+0.58% 反向**；
同一 POST 内核两次测量也差 1.1%。⇒ events 口径的 run-to-run 噪声 ≈ ±1–1.5%，上述 "+1.0…+3.0%"
**是噪声量级，不能当作回退证据**。

### 7. 结论与建议口径

- msprof 在本机对**大 packed case** 不可用（两版内核同样 `exit -11`；mixed 600 s 超时），
  在小 case（smoke）与 dense 算子上正常 ⇒ 基础设施问题，非 kernel、非本次修复。
- 官方口径建议：**沿用 2026-11-26 的 msprof 报告作为性能基线**，用本轮 msprof 有效的
  `8x4k bf16 +0.18% / fp16 −0.15%` 作为「修复无性能回退」的证据；`kimi`/`mixed` 的 msprof 数字
  待 msopprof 修好后补测（触发条件：DBI 插桩到 `_bwd_main_kernel`/`_dq_land_main_kernel`）。
- 本轮同时交付一份 `status=passed` 的 events 报告（上表），仅用于「4 case 全部有数、无 NaN」的完整性。
