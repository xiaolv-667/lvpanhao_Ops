"""Create an experiment branch from the round-6 candidate base.

    python perf_opt/experiments/mk(c6)branch.py --out perf_opt/RoPEFwdOp_r1_x.py \
        --set _HPC_ELEMS_WIDE=2048 _BT_WIDE=4
Only module-level ``NAME = value`` lines of the base are rewritten (the base is
Stage-4 owned); the precision suite, golden and CLI are copied verbatim.
"""

import argparse
import re


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="perf_opt/RoPEFwdOp_c6base.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    text = open(a.base, encoding="utf-8").read()
    for item in a.set:
        name, _, raw = item.partition("=")
        pattern = re.compile(rf"^{name} = .*$", re.M)
        if not pattern.search(text):
            raise SystemExit(f"constant {name} not found")
        text = pattern.sub(f"{name} = {raw}", text, count=1)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"{a.out}: {len(text)} chars, overrides={a.set}")


if __name__ == "__main__":
    main()
