"""Interleaved A/B/A/B runner for the chain-speculative-sampling stages.

Each sample is one ``collect.py`` capture (msopprof, kernel Task Duration, the
platform protocol).  Arms are visited in a rotating order every round so machine
drift is spread over both arms; the median per arm is the adjudicated number.

Usage (cwd = examples/TileOPs):
  python ab_chain.py --a <implA.py> --b <implB.py> --rounds 3 \
      --cases ds-v3-mtp-n3 qwen3-235b-eagle-n5 llama-8b-b16-n4 --label ab1
"""

import argparse
import glob
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def capture(impl, case, out_dir, tag, launch_count=15):
    script = str(HERE / "collect.py")
    cmd = [PY, script, "--impl", str(impl), "--label", case,
           "--out", str(Path(out_dir) / f"{case}_{tag}"),
           "--launch-count", str(launch_count), "--warm-up", "5",
           "--json", str(Path(out_dir) / f"{case}_{tag}.json"), "--tag", tag]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-1500:])
    return json.load(open(Path(out_dir) / f"{case}_{tag}.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--cases", nargs="+", required=True)
    ap.add_argument("--label", default="ab")
    args = ap.parse_args()
    out = HERE / "profiles" / args.label
    out.mkdir(parents=True, exist_ok=True)
    arms = {"A": os.path.abspath(args.a), "B": os.path.abspath(args.b)}
    res = {c: {"A": [], "B": []} for c in args.cases}
    for r in range(args.rounds):
        order = ["A", "B"] if r % 2 == 0 else ["B", "A"]
        for case in args.cases:
            for k in order:
                d = capture(arms[k], case, out, f"r{r}{k}")
                res[case][k].append(d)
                print(json.dumps({"round": r, "arm": k, "case": case,
                                  "t_op": d["t_op_us"],
                                  "fold": d["stages"]["fold"]["duration_us"]}), flush=True)
    print("\ncase,medA,medB,delta%,foldA,foldB,folddelta%")
    for case in args.cases:
        mA = statistics.median([x["t_op_us"] for x in res[case]["A"]])
        mB = statistics.median([x["t_op_us"] for x in res[case]["B"]])
        fA = statistics.median([x["stages"]["fold"]["duration_us"] for x in res[case]["A"]])
        fB = statistics.median([x["stages"]["fold"]["duration_us"] for x in res[case]["B"]])
        print(f"{case},{mA:.2f},{mB:.2f},{(mB/mA-1)*100:+.2f},{fA:.2f},{fB:.2f},"
              f"{(fB/fA-1)*100:+.2f}")
    json.dump({c: {k: [x["t_op_us"] for x in v] for k, v in res[c].items()}
               for c in args.cases}, open(out / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    sys.exit(main())
