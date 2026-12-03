"""Append the production-adoption rows (``phase=merged``) to ``perf_records.jsonl``.

The numbers come from the two production reports
(``reports/tileops/<run-id>_PagedKVCacheWriteFwdOp/run.json``, ``performance.cases[].acceptance``)
-- the task platform's own ``t_op_us`` / ``achieved_tbps`` / ``mu_value`` -- so no
value is hand-typed.  The artifact recorded is the *deployed* kernel
(``…/perf_opt/_paged_cache_write_kernel.py``), whose sha256 equals the candidate
file's ``c68e86f0…``.

Append-only: this script only opens the ledger in ``"a"`` mode.

    python perf_opt/append_merged.py
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
REPO = TASK.parents[1]
STATE = json.loads((TASK / ".stage_state.json").read_text())
OUT = HERE / "perf_records.jsonl"
KERNEL_ID = ("tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/"
             "perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main")
DEPLOYED_REL = ("tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/"
                "perf_opt/_paged_cache_write_kernel.py")
DEPLOYED = REPO / "examples/TileOPs" / DEPLOYED_REL
TILEOPS = REPO / "examples/TileOPs"

RUNS = [
    "reports/tileops/20261203_085724_708000_PagedKVCacheWriteFwdOp",
    "reports/tileops/20261203_090318_473756_PagedKVCacheWriteFwdOp",
]
WORKLOAD_ID = {
    "llama-8b-decode-bfloat16": "llama-8b-decode-bfloat16-bfloat16",
    "llama-8b-decode-float16": "llama-8b-decode-float16-float16",
    "llama-8b-prefill-bfloat16": "llama-8b-prefill-bfloat16-bfloat16",
    "qwen3-235b-fp8-bfloat16-float8_e4m3fn": "qwen3-235b-fp8-bfloat16-float8_e4m3fn",
    "gpt-oss-120b-bfloat16": "gpt-oss-120b-bfloat16-bfloat16",
    "odd-tokens-and-page-float16": "odd-tokens-and-page-float16-float16",
    "qwen3-235b-fp8-fp16-float16-float8_e4m3fn":
        "qwen3-235b-fp8-fp16-float16-float8_e4m3fn",
}


def main():
    sha = hashlib.sha256(DEPLOYED.read_bytes()).hexdigest()
    rows = []
    for index, run in enumerate(RUNS, 1):
        run_dir = TILEOPS / run
        payload = json.loads((run_dir / "run.json").read_text())
        assert payload["status"] == "passed", run
        assert payload["summary"]["invalid_acceptance_count"] == 0, run
        for case in payload["performance"]["cases"]:
            acc = case["acceptance"]
            rows.append({
                "round": 4,
                "candidate_id": "p5-final-merged-adopted",
                "parent_id": "p5-final-merged",
                "kernel_id": KERNEL_ID,
                "workload_id": WORKLOAD_ID[case["label"]],
                "phase": "merged",
                "artifact_path": DEPLOYED_REL,
                "artifact_sha256": sha,
                "duration_us": acc["t_op_us"],
                "l0_pass": True,
                "msprof_raw_path": case["artifact_dir"],
                "config": [case["config"]["block_rows"], case["config"]["block_cols"]],
                "achieved_tbps": round(acc["achieved_tbps"], 4),
                "mbu_pct": round(acc["mu_value"], 2),
                "production_report": run,
                "production_run_index": index,
                "report_status": payload["status"],
                "invalid_acceptance_count": payload["summary"]["invalid_acceptance_count"],
                "delivery": "kept-for-delivery",
                "measurement": "production report (tileops.reporting.cli --prof-mode msprof), "
                               "kernel Task Duration(us) t_op_us",
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "hardware_id": STATE["hardware_id"],
                "toolchain_id": STATE["toolchain_id"],
                "platform_config": STATE["platform_config"],
                "platform_runtime": STATE["platform_runtime"],
            })
    with OUT.open("a") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(f"appended {len(rows)} merged rows -> {OUT}")


if __name__ == "__main__":
    main()
