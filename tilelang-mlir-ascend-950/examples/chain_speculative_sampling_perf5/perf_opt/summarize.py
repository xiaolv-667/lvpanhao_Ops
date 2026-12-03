"""Print the baseline vs candidate vs final comparison table from capture JSONs."""

import glob
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES = ["llama-8b-b16-n4", "llama-8b-b17-n8", "llama-8b-b64-n4", "ds-v3-mtp-n1",
         "ds-v3-mtp-n3", "qwen3-235b-eagle-n5", "llama2-7b-b256-n1"]


def med(tag, case):
    vals = []
    for f in sorted(glob.glob(str(HERE / "profiles" / tag / f"{case}_r*.json"))):
        d = json.load(open(f))
        if "t_op_us" in d:
            vals.append(d)
    return vals


def main():
    hdr = f"{'case':24s} {'base':>7s} {'r1A':>7s} {'final':>7s} {'delta':>7s} | " \
          f"{'fold b':>7s} {'fold a':>7s} {'fold f':>7s} | {'loc f':>6s} {'chain f':>7s}"
    print(hdr)
    for c in CASES:
        b, a, f = med("r0", c), med("r1A", c), med("final", c)
        if not b:
            print(f"{c:24s} (no baseline)")
            continue
        bb = min(x["t_op_us"] for x in b)
        aa = min(x["t_op_us"] for x in a) if a else float("nan")
        ff = min(x["t_op_us"] for x in f) if f else float("nan")
        fs = {k: [x["stages"][k]["duration_us"] for x in f] for k in ("fold", "locate", "chain")} if f else None
        bs = [x["stages"]["fold"]["duration_us"] for x in b]
        as_ = [x["stages"]["fold"]["duration_us"] for x in a] if a else [float("nan")]
        print(f"{c:24s} {bb:7.1f} {aa:7.1f} {ff:7.1f} {(ff/bb-1)*100:6.1f}% | "
              f"{bs[0]:7.1f} {as_[0]:7.1f} {fs['fold'][0]:7.1f} | "
              f"{fs['locate'][0]:6.1f} {fs['chain'][0]:7.1f}")


if __name__ == "__main__":
    main()
