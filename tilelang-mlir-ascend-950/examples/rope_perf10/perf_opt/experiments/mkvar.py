"""Generate a candidate kernel by overriding the module-level tiling constants.

The frozen factory exposes every Stage-4 tiling knob as a module-level constant
(``_STEP_ILV`` / ``_BT_ILV`` / ``_TILE_ELEMS_ILV`` / ``_STEP_SHIFT`` /
``_BT_SHIFT`` / ...), so a candidate is a pure constant splice of the baseline
file (byte-identical apart from the overridden lines).  The small-half (phi)
path is additionally pair-budget capped at ``budget_rows`` (4 for phi-2); to let
its ``bt`` grow the splice introduces ``_BUDGET_SHIFT`` and uses it in that
branch only (the other branches keep ``budget_rows`` untouched).

    python experiments/mkvar.py --src perf_opt/RoPEFwdOp_baseline.py \
        --out perf_opt/RoPEFwdOp_r8_phi_bt10.py --set _BT_SHIFT=10 _STEP_SHIFT=20
"""

import argparse
import re
import sys

CONST_RE = re.compile(r"^(_[A-Z0-9_]+)\s*=\s*[^\n#]*(#[^\n]*)?$", re.MULTILINE)

SHIFT_BT_OLD = "bt = max(1, min(_BT_SHIFT, ub_ilv, max(budget_rows, 1), step))"
SHIFT_BT_NEW = "bt = max(1, min(_BT_SHIFT, ub_ilv, max(_BUDGET_SHIFT, 1), step))"
ANCHOR_STEP_SHIFT = "_STEP_SHIFT = 18          # rows one block walks (small-half path)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE")
    args = ap.parse_args()

    text = open(args.src, encoding="utf-8").read()
    overrides = {}
    for item in args.set:
        k, _, v = item.partition("=")
        overrides[k.strip()] = v.strip()

    for name, val in overrides.items():
        if name == "_BUDGET_SHIFT":
            continue  # introduced below, not a pre-existing constant
        pat = re.compile(rf"^{re.escape(name)}\s*=\s*[^\n#]*(#[^\n]*)?$", re.MULTILINE)

        def repl(m):
            line = m.group(0)
            comment = "  " + line[line.index("#"):] if "#" in line else ""
            return f"{name} = {val}{comment}"

        text, n = pat.subn(repl, text)
        if n == 0:
            sys.exit(f"constant {name!r} not found in {args.src}")

    if "_BUDGET_SHIFT" in overrides:
        if SHIFT_BT_OLD not in text:
            sys.exit("shift bt anchor not found")
        text = text.replace(SHIFT_BT_OLD, SHIFT_BT_NEW)
        text, n = re.subn(
            r"^(_STEP_SHIFT\s*=\s*[^\n]*)$",
            r"\1\n_BUDGET_SHIFT = " + overrides["_BUDGET_SHIFT"] + "  # phi pair budget",
            text, count=1, flags=re.MULTILINE,
        )
        if n == 0:
            sys.exit("_STEP_SHIFT anchor not found for _BUDGET_SHIFT")

    open(args.out, "w", encoding="utf-8").write(text)
    print(f"wrote {args.out}  overrides={overrides}")
    header = text.split("\ndef ", 1)[0]
    for m in CONST_RE.finditer(header):
        if m.group(1) in overrides or m.group(1) == "_BUDGET_SHIFT":
            print("   ", m.group(0).strip())


if __name__ == "__main__":
    main()
