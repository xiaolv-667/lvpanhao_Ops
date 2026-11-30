"""Create one round-1 experiment branch from ``_r1_base.py``.

Each branch differs from the base by exactly one region-table change (the
per-branch single optimisation point); the file is a full copy so ``capture.py``
measures a real artifact and ``perf_records.jsonl`` can hash it.

Usage::

    python make_branch.py --name pf_down_ns2 --prefill '{"down_ns": 2}'
    python make_branch.py --name dec_bn64 --decode '{"gu_bn": 128, "down_bn": 64}'
"""

import argparse
import ast
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
PERF_OPT = HERE.parent
BASE = PERF_OPT / "_r1_base.py"

TABLE_RE = re.compile(r"REGION_CONFIGS = \{.*?\n\}\n", re.S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tiny", default="")
    ap.add_argument("--decode", default="")
    ap.add_argument("--prefill", default="")
    ap.add_argument("--from", dest="src", default=str(BASE))
    args = ap.parse_args()

    src = Path(args.src)
    text = src.read_text()
    table = {
        "tiny": json.loads(args.tiny) if args.tiny else {},
        "decode": json.loads(args.decode) if args.decode else {},
        "prefill": json.loads(args.prefill) if args.prefill else {},
    }
    body = "REGION_CONFIGS = {\n"
    for region in ("tiny", "decode", "prefill"):
        body += f'    "{region}": {json.dumps(table[region])},\n'
    body += "}\n"
    new_text, count = TABLE_RE.subn(body, text)
    if count != 1:
        raise SystemExit(f"REGION_CONFIGS block not found exactly once (found {count})")
    out = PERF_OPT / f"SharedExpertMLPFwdOp_round1_{args.name}.py"
    out.write_text(new_text)
    ast.parse(new_text)
    print(f"wrote {out}")
    print(body)


if __name__ == "__main__":
    main()
