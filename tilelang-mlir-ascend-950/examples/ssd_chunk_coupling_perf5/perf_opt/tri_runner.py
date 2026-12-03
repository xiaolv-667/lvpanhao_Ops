"""Interleaved multi-arm runner for the SSD chunk-coupling Stage-4 tuning.

Same measurement protocol as ``ab_runner.py`` (one operator call inside
``msopprof --launch-count=1 --warm-up=0 --kernel-name=main``, ``Task
Duration(us)`` from OpBasicInfo.csv) but with an arbitrary number of arms.

Every ``--rounds`` the arms are visited in a rotating order, so slow machine
drift within the window is spread evenly over the arms instead of biasing the
first/last position.  The printed median per arm is the only number used for
adjudication.

Usage (cwd must be ``examples/TileOPs``)::

    python tri_runner.py --workload wl2 --rounds 3 \
        --arms name=path.py name2=path2.py ...
"""

import argparse
import hashlib
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_one as bench  # noqa: E402

import torch  # noqa: E402
import torch_npu  # noqa: F401,E402


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True, help="name=path")
    ap.add_argument("--workload", default="wl2")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--label", default="tri")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    arms = []
    for spec in args.arms:
        name, path = spec.split("=", 1)
        arms.append((name, os.path.abspath(path), sha(os.path.abspath(path))))
    out_root = os.path.abspath(
        args.out_root
        or os.path.join(os.path.dirname(arms[0][1]), "profiles", args.label)
    )
    os.makedirs(out_root, exist_ok=True)
    for name, path, h in arms:
        print(f"[ARM] {name} {path} sha256={h}", flush=True)

    # warm every arm so neither compilation nor binary load lands in a capture
    for _name, path, _h in arms:
        mod = bench.load_module(path)
        batch, nc, q, g, n, dtype = bench.WORKLOADS[args.workload]
        mod._launch(batch, nc, g, q, n, dtype)
        torch.npu.synchronize()

    samples = {name: [] for name, _p, _h in arms}
    n = len(arms)
    for r in range(args.rounds):
        order = [(r + i) % n for i in range(n)]
        for k in order:
            name, path, _h = arms[k]
            total, _per, _out = bench.run_capture(
                path, args.workload, out_root, f"{args.label}_{args.workload}_r{r}_{k}{name}",
                warmup=0,
            )
            samples[name].append(total)
            print(json.dumps({"round": r, "arm": name, "total_us": round(total, 3)}), flush=True)

    medians = {}
    for name, _p, _h in arms:
        s = sorted(samples[name])
        med = statistics.median(s)
        medians[name] = med
        print(json.dumps({"arm": name, "samples": [round(v, 3) for v in s],
                          "median_us": round(med, 3)}), flush=True)
    ref = arms[0][0]
    print(json.dumps({"reference": ref,
                      "delta_pct": {k: round((v / medians[ref] - 1.0) * 100.0, 2)
                                    for k, v in medians.items()}}, indent=1), flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"workload": args.workload,
                       "arms": [{"name": nm, "path": p, "sha256": h} for nm, p, h in arms],
                       "samples": samples, "medians": medians}, f, indent=1)


if __name__ == "__main__":
    main()
