"""Interleaved multi-arm screen on the production measurement axis + pipe breakdown.

One window per arm per round (``msopprof --launch-count=N --warm-up=W``, the same
capture the production report uses), rotating the arm order every round so a
monotone machine drift cannot favour one arm.  Reports the pooled
``Task Duration(us)`` median per window *and* the AI-vector pipe breakdown
(``aiv_time`` / ``vec`` / ``mte2`` / ``mte3``) from the same window.

    python perf_opt/experiments/ab_pipe.py --arms a.py b.py c.py --rounds 4
"""

import argparse
import csv
import glob
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from msprof_util import parse_durations, run_capture  # noqa: E402

TASK = os.path.join(os.path.dirname(PERF))

import torch  # noqa: E402
import torch_npu  # noqa: F401,E402

from bench_one import geometry, make_inputs  # noqa: E402

CHILD = r'''
import importlib.util, sys, torch, torch_npu
torch.npu.set_device(0)
path, args_path, upb, nlaunch = {path!r}, {args!r}, {upb!r}, {nlaunch!r}
spec = importlib.util.spec_from_file_location("variant_mod", path)
mod = importlib.util.module_from_spec(spec)
sys.modules["variant_mod"] = mod
spec.loader.exec_module(mod)
pos, query, key, cos, sin, key_heads = torch.load(args_path)
pos, query, cos, sin = pos.to("npu"), query.to("npu"), cos.to("npu"), sin.to("npu")
key = None if key is None else key.to("npu")
g = {geom!r}
fn = mod._build(g["query_heads"], g["key_heads"], g["head_size"], g["rotary_dim"],
                g["max_position"], g["dtype"], g["position_dtype"], None, g["neox"],
                upb, False)
torch.npu.synchronize()
for _ in range(nlaunch):
    mod._launch(fn, pos, query, key, cos, sin, None, key_heads)
torch.npu.synchronize()
'''


def pipe_stats(out_dir):
    rows = []
    for p in glob.glob(os.path.join(out_dir, "**", "PipeUtilization*.csv"), recursive=True):
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("block_id") in (None, ""):
                    continue
                rows.append(r)
    if not rows:
        return {}
    g = lambda k: (float(rows[0][k]) if rows[0].get(k) not in (None, "", "NA") else None)
    return {"aiv": g("aiv_time(us)"), "vec": g("aiv_vec_time(us)"),
            "scalar": g("aiv_scalar_time(us)"), "mte2": g("aiv_mte2_time(us)"),
            "mte3": g("aiv_mte3_time(us)")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--workload", default="phi-2-query-only-bfloat16")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--launch-count", type=int, default=10)
    ap.add_argument("--warm-up", type=int, default=5)
    ap.add_argument("--metrics", default="PipeUtilization")
    ap.add_argument("--tag", default="screen")
    args = ap.parse_args()

    import tempfile
    g = geometry(args.workload)
    pos, query, key, cos, sin = make_inputs(args.workload)
    tmp = tempfile.mkdtemp(prefix="rope_screen_", dir=os.environ.get("TMPDIR", "/tmp"))
    args_path = os.path.join(tmp, "args.pt")
    torch.save([pos, query, key, cos, sin, g["key_heads"]], args_path)
    del pos, query, key, cos, sin

    import importlib.util
    recs = []
    for rnd in range(1, args.rounds + 1):
        order = args.arms if rnd % 2 else list(reversed(args.arms))
        for arm in order:
            path = os.path.abspath(os.path.join(os.path.dirname(HERE), os.path.basename(arm))) \
                if not os.path.isabs(arm) else arm
            if not os.path.exists(path):
                path = os.path.abspath(os.path.join(PERF, os.path.basename(arm)))
            spec = importlib.util.spec_from_file_location("arm_mod", path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules["arm_mod"] = mod
            spec.loader.exec_module(mod)
            script = os.path.join(tmp, "run.py")
            open(script, "w").write(CHILD.format(
                path=path, args=args_path, upb=mod._UNITS_PER_BLOCK,
                nlaunch=args.warm_up + args.launch_count, geom=g))
            out_dir = os.path.join(PERF, "profiles", "experiments",
                                   f"{args.tag}_{os.path.basename(path)[:-3]}_r{rnd}")
            res = run_capture(script, out_dir, metrics=args.metrics,
                              launch_count=args.launch_count, warm_up=args.warm_up)
            rec = {"round": rnd, "arm": os.path.basename(path), "wall": res["median_us"],
                   "samples": res["samples"], **pipe_stats(out_dir)}
            recs.append(rec)
            print(json.dumps(rec), flush=True)

    print()
    arms = [os.path.basename(a) for a in args.arms]
    summary = {}
    for arm in arms:
        v = [r for r in recs if r["arm"] == arm]
        med = statistics.median([r["wall"] for r in v])
        summary[arm] = {
            "wall_median": round(med, 3),
            "wall_vals": [r["wall"] for r in v],
            "aiv": round(statistics.median([r["aiv"] for r in v]), 3),
            "vec": round(statistics.median([r["vec"] for r in v]), 3),
            "scalar": round(statistics.median([r["scalar"] for r in v]), 3),
            "mte2": round(statistics.median([r["mte2"] for r in v]), 3),
        }
        print(arm, json.dumps(summary[arm]))
    base = summary[arms[0]]["wall_median"]
    for arm in arms[1:]:
        s = summary[arm]
        print(f"{arm}: {base:.3f} -> {s['wall_median']:.3f}  "
              f"({(s['wall_median'] - base) / base * 100:+.2f}%)  "
              f"aiv {summary[arms[0]]['aiv']:.3f} -> {s['aiv']:.3f}")
    out = os.path.join(PERF, "profiles", f"screen_{args.tag}.json")
    json.dump({"recs": recs, "summary": summary}, open(out, "w"), indent=2)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
