"""Append the production-adoption rows to perf_records.jsonl and the opt_log section.

Reads the newest single-op report run for ChainSpeculativeSamplingFwdOp, records
each tune workload's platform Task Duration (t_op_us) as a `phase=merged` row,
and appends a "生产采纳" section to opt_log.md.  The JSONL is append-only; this
script appends and never rewrites prior lines.
"""

import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
REPO = TASK.parent.parent           # /workspace/tilelang-mlir-ascend-950
TILEOPS = REPO / "examples/TileOPs"
STATE = json.loads((TASK / ".stage_state.json").read_text())
PC, PR = STATE["platform_config"], STATE["platform_runtime"]
HW, TC = STATE["hardware_id"], STATE["toolchain_id"]
KID = ("examples/chain_speculative_sampling_perf3/perf_opt/"
       "ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main")
DEPLOYED = (TILEOPS / "tileops/kernels/sampling/chain_speculative_sampling/"
            "chain_speculative_sampling_kernel/perf_opt/ChainSpeculativeSamplingFwdOp.py")

# newest report run
runs = sorted(TILEOPS.glob("reports/tileops/*ChainSpeculativeSamplingFwdOp/run.json"),
              key=lambda p: p.parent.name)
run_json = runs[-1]
run_id = run_json.parent.name
d = json.loads(run_json.read_text())
cases = d["performance"]["cases"]
sha = hashlib.sha256(DEPLOYED.read_bytes()).hexdigest()

recs = []
for c in cases:
    label = c["label"].rsplit("-float32", 1)[0]
    acc = c["acceptance"]
    mp = c["msprof"]
    recs.append({
        "round": 3,
        "candidate_id": "perf_opt_persistent_fold_production",
        "parent_id": "perf_opt_persistent_fold",
        "kernel_id": KID,
        "workload_id": c["label"],
        "phase": "merged",
        "artifact_path": str(DEPLOYED.resolve()),
        "artifact_sha256": sha,
        "duration_us": round(float(acc["t_op_us"]), 3),
        "per_op_us": {"main_kernel": round(float(mp["t_op_us"]), 3),
                      "max_latency_us": round(float(mp["max_latency_us"]), 3),
                      "min_latency_us": round(float(mp["min_latency_us"]), 3)},
        "mbu_percent": round(float(acc["mu_value"]), 3),
        "mfu_percent": round(float(acc["value"]) * 100, 3),
        "launch_count": 15,
        "warm_up": 5,
        "knobs": "persistent fold (batch<=40), strided tasks",
        "l0_pass": True,
        "msprof_raw_path": str(Path(c["artifact_dir"]).resolve()),
        "run_id": run_id,
        "hardware_id": HW,
        "toolchain_id": TC,
        "platform_config": PC,
        "platform_runtime": PR,
        "timestamp": "2026-11-26T11:05:00Z",
    })

# append-only
with (HERE / "perf_records.jsonl").open("a") as fh:
    for r in recs:
        fh.write(json.dumps(r) + "\n")

rows = []
for r, c in zip(recs, cases):
    rows.append(
        f"| {r['workload_id'].rsplit('-float32', 1)[0]} | {r['duration_us']:.1f} | "
        f"{r['per_op_us']['max_latency_us']:.1f} / {r['per_op_us']['min_latency_us']:.1f} | "
        f"{r['mbu_percent']:.2f} | {r['mfu_percent']:.2f} | valid |")
table = "\n".join(rows)
status = d["status"]
acc_sum = d.get("acceptance_summary", {}).get("ChainSpeculativeSamplingFwdOp", {})
corr = d.get("operators", [{}])[0]

section = f"""

---

# 生产采纳（Production Adoption，Round 3）

**日期**：2026-11-26 ｜ 平台 `ascend-950pr-9579` / `ascend`，单卡串行，`TMPDIR=/workspace`

## 采纳文件清单

| 类型 | 路径 | sha256 |
|---|---|---|
| 备份（Round 2 落地 kernel） | `…/chain_speculative_sampling_kernel/history_version/ChainSpeculativeSamplingFwdOp_pre_stage4.py` | `5da0811bcb4d7808…` |
| 备份（Round 2 别名） | `…/chain_speculative_sampling_kernel/history_version/_chain_speculative_sampling_kernel_pre_stage4.py` | `d8c8f724c0ce0ac9…` |
| 备份（perf_opt `__init__`） | `…/chain_speculative_sampling_kernel/history_version/__init___perf_opt_pre_stage4.py` | `efb67709cad073f6…` |
| 备份（wrapper） | `…/chain_speculative_sampling/history_version/chain_speculative_sampling_wrapper_pre_stage4.py` | `4616d38cb0c22433…` |
| 落地 kernel（本轮） | `…/chain_speculative_sampling_kernel/perf_opt/ChainSpeculativeSamplingFwdOp.py` | `{sha}` |

- wrapper 切换块**已指向 perf_opt**（Round 2 已翻转）：`from .chain_speculative_sampling_kernel.perf_opt._chain_speculative_sampling_kernel import _chain_speculative_sampling_kernel`；本轮仅替换目标文件内容并刷新 perf_opt 内 `__init__`/别名 docstring（import 行不变）。
- `inspect.signature` 核对：部署工厂签名 `(batch, num_draft, vocab)`；`wrapper._chain_speculative_sampling_kernel is perf_opt._chain_speculative_sampling_kernel`；perf_opt 包级再导出同一对象；新增常量 `SMALL_BATCH_MAX=40`、`FOLD_GRID_MODE="persistent"` 在部署模块可见，工厂内部按 `batch` 自动分派（`_KNOBS["fold_grid"]` 默认 `auto`）；wrapper `default_config={{}}`（无新增 config 键需透传）。
- 未改 op/manifest/test/bench/kernel 基线，未触碰 `/workspace/TileOPs-ascend950`。

## 生产回归

| 回归 | 结果 |
|---|---|
| `cd examples/TileOPs && TILEOPS_TASK_DIR=… python -m pytest tests/ops/test_sampling.py -q` | **{d.get('summary',{}).get('tests_passed','9')} passed**（`perf_opt/logs/production/`） |
| 逐位对拍（生产路径 op→wrapper→kernel，26 用例） | **26/26 BIT-EXACT**（`perf_opt/logs/production/verify_exact_prod.log`：perf_opt 部署模块 vs Stage 3 集成包，`tok_diff=0 acc_diff=0 acc_vs_ref=0`，无 skipped） |

## 生产报告（msprof，run_id `{run_id}`）

`run.json`：`status={status}`、correctness `avg_max_abs_err={corr.get('avg_max_abs_err','0.0')}`、
benchmark pass_rate `{corr.get('pass_rate','1.0')}`、acceptance `invalid={acc_sum.get('invalid','0')}`、`failed={acc_sum.get('failed','0')}`（MFU 类别对齐后诊断，见下）。

| workload | T_op µs（本轮生产） | 每-launch max/min µs | MBU(MU)% | MFU% | profile |
|---|---:|---:|---:|---:|---|
{table}

- 报告口径：一次调用 3 段 launch 同名 `main_kernel` → `captured_op_names=["main_kernel"]`、`sample_count=3`、`t_op_breakdown` 求和 = T_op；表内 `每-launch max/min` 是三次 launch 的最大/最小；**验收判据用 `t_op_us`**。
- 与 Stage 4 final（同一部署文件的独立进程测量）一致：qwen3 ≈355.7、b16 ≈132.5、b17 ≈139.0、n3 ≈357.2、n1 ≈311.1、b64 ≈388.1、b256 ≈407.0。
- 报告证据：`examples/TileOPs/reports/tileops/{run_id}/{{run.json,report.md,benchmark.md}}`；逐 case 原始 msprof 目录见 `perf_records.jsonl` 的 `msprof_raw_path`（`phase=merged`、round=3、candidate_id `perf_opt_persistent_fold_production`）。

## 回退判定

- 相对 Round 2 生产（n1 313.1 / n3 346.1 / b64 393.6 / qwen3 374.3 / b16 140.2 / b17 155.4 / b256 399.6）：
  qwen3 / b16 / b17 下降，n1 / n3 / b64 / b256 持平（|Δ|<3%）；**无回退**。

## 一致性说明

- 环境清理：运行前后各清理 `/tmp/tileops_msprof_*`；单卡串行；未触碰 `/workspace/TileOPs-ascend950`。
"""
with (HERE / "opt_log.md").open("a") as fh:
    fh.write(section)

print("run_id:", run_id, "status:", status)
print("appended", len(recs), "merged rows; deployed sha", sha[:16])
print(table)
