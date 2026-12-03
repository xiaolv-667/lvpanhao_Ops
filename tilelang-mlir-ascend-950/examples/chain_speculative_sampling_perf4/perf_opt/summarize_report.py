"""Summarise a tileops-report run.json: per-case T_op / MU(MBU) / MFU / stage split.

Usage: python summarize_report.py <run-id or path-to-run.json>
"""

import json
import sys
from pathlib import Path

p = Path(sys.argv[1])
if p.is_dir():
    p = p / "run.json"
d = json.load(open(p))
print("run_id:", p.parent.name)
print("status:", d["status"], "| correctness:", d["correctness"]["status"])
acc = d.get("acceptance_summary", {}).get("ChainSpeculativeSamplingFwdOp", {})
print(
    "acceptance: cases=%s passed=%s failed=%s invalid=%s blocked=%s metric=%s"
    % (acc.get("cases"), acc.get("passed"), acc.get("failed"),
       acc.get("invalid"), acc.get("blocked"), acc.get("metric"))
)
print()
print("| workload | t_op_us | MBU(MU)% | MFU% | valid | chain | locate | fold |")
print("|---|---:|---:|---:|---|---:|---:|---:|")
tot = 0.0
for c in d["performance"]["cases"]:
    m = c["msprof"]
    a = c["acceptance"]
    tot += m["t_op_us"]
    print(
        "| %s | %.2f | %.2f | %.2f | %s | %.2f | %.2f | %.2f |"
        % (c["label"], m["t_op_us"], a["mu_value"], a["value"] * 100.0,
           c["profiler_valid"], m["min_latency_us"], m["latency_us"], m["max_latency_us"])
    )
print("sum t_op (informational): %.1f" % tot)
