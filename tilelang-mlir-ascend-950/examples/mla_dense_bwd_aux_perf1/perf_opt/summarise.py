"""Summarise a measurement batch: per-case T_op and per-launch breakdown.

    python perf_opt/summarise.py profiles/round0/baseline profiles/round3/final ...

Prints one line per case with the median T_op, the per-op table of the median
repetition, and the launch count, i.e. exactly the numbers the log's tables and
``perf_records.jsonl`` rows carry (nothing is retyped by hand).
"""

import json
import sys
from pathlib import Path

ORDER = ["Range", "ZerosLike", "_delta_main", "_bwd_main", "_dq_land_main"]
CASES = [
    "ds-v3-b2-8k-bfloat16", "ds-v3-4k-bfloat16", "ds-v3-4k-float16",
    "kimi-k2-8k-bfloat16", "ds-v2-lite-3k-bfloat16",
]


def op_rows(payload):
    rows = {}
    for name, entry in payload["ops"].items():
        rows[name] = entry["sum_us"]
    return rows


def main():
    for tag in sys.argv[1:]:
        d = Path(tag)
        print(f"\n### {tag}")
        head = (f"{'case':26s} {'T_op_med':>10s} {'reps':>28s} {'spread':>7s} "
                f"{'launches':>8s} " + " ".join(f"{n:>12s}" for n in ORDER))
        print(head)
        for case in CASES:
            path = d / f"{case}.json"
            if not path.is_file():
                continue
            p = json.loads(path.read_text())
            rows = op_rows(p)
            cells = " ".join(f"{rows.get(n, 0.0):12.1f}" for n in ORDER)
            others = {k: v for k, v in rows.items() if k not in ORDER}
            reps = p.get("repeats_us", [p["task_duration_us"]])
            print(f"{case:26s} {p.get('median_us', p['task_duration_us']):10.1f} "
                  f"{str([round(x, 1) for x in reps]):>28s} "
                  f"{p.get('spread_pct', 0.0):6.2f}% {p['per_call_launches']:8d} {cells}")
            if others:
                print(f"{'':26s} extra ops: {others}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
