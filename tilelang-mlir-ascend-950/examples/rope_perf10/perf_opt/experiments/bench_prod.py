"""Production-protocol benchmark for one RoPE kernel variant (Stage 4, round 6).

Same capture as ``tileops.benchmark.msprof`` (what the accepted `report` uses):
one process, ``warm_up`` warm launches + ``launch_count`` measured launches,
one msopprof window, median of the captured ``Task Duration(us)`` samples.

Usage (cwd = the task directory ``examples/rope_perf6``):

    python perf_opt/experiments/bench_prod.py --module perf_opt/RoPEFwdOp_x.py \
        --workload llama3-8b-b2-2k-float32 [--reps 2] [--dump-src] [--no-l0]
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msprof_util import run_capture  # noqa: E402

import torch  # noqa: E402
import torch_npu  # noqa: F401,E402

from bench_one import WORKLOADS, geometry, load_module, make_inputs  # noqa: E402

CHILD = r'''
import importlib.util, sys, torch, torch_npu
torch.npu.set_device(0)
path, args_path, upb, staged, nlaunch = {path!r}, {args!r}, {upb!r}, {staged!r}, {nlaunch!r}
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
                upb, staged)
torch.npu.synchronize()
for _ in range(nlaunch):
    mod._launch(fn, pos, query, key, cos, sin, None, key_heads)
torch.npu.synchronize()
'''


def build(mod, wid, staged=False):
    g = geometry(wid)
    return mod._build(
        g["query_heads"], g["key_heads"], g["head_size"], g["rotary_dim"],
        g["max_position"], g["dtype"], g["position_dtype"], None, g["neox"],
        mod._UNITS_PER_BLOCK, staged,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--workload", required=True, choices=sorted(WORKLOADS))
    ap.add_argument("--launch-count", type=int, default=10)
    ap.add_argument("--warm-up", type=int, default=5)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--metrics", default="Roofline")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--no-l0", action="store_true")
    ap.add_argument("--dump-src", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    module = os.path.abspath(args.module)
    here = os.path.dirname(os.path.abspath(__file__))
    perf_opt = os.path.dirname(here)
    staged = False
    g = geometry(args.workload)

    if args.dump_src:
        mod = load_module(module)
        fn = build(mod, args.workload, staged)
        src = None
        for attr in ("get_kernel_source", "kernel_source"):
            if hasattr(fn, attr):
                src = getattr(fn, attr)() if callable(getattr(fn, attr)) else getattr(fn, attr)
                break
        if src is None:
            src = str(fn)
        out = os.path.join(perf_opt, "profiles", "src",
                           os.path.basename(module)[:-3] + "_" + args.workload + ".cce")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as f:
            f.write(src)
        print(f"source -> {out}  ({len(src)} chars, {src.count(chr(10))} lines)")
        return 0

    if not args.no_l0:
        r = subprocess.run([sys.executable, module, "--level", "L0"],
                           cwd=os.path.dirname(module), capture_output=True,
                           text=True, timeout=3600)
        ok = "cases passed" in r.stdout and "0 case(s) failed" not in r.stdout
        log_dir = os.path.join(perf_opt, "logs", "l0")
        os.makedirs(log_dir, exist_ok=True)
        with open(os.path.join(log_dir, os.path.basename(module)[:-3] + ".log"), "w") as f:
            f.write(r.stdout + r.stderr)
        print(f"[L0] rc={r.returncode} ok={ok}")
        if r.returncode != 0 or not ok:
            print(r.stdout[-3000:], r.stderr[-3000:])
            return 1

    # compile in this process as well, so a bad variant fails fast
    mod = load_module(module)
    build(mod, args.workload, staged)

    nlaunch = args.warm_up + args.launch_count
    tmp = tempfile.mkdtemp(prefix="rope_prod_", dir=os.environ.get("TMPDIR", "/tmp"))
    args_path = os.path.join(tmp, "args.pt")
    pos, query, key, cos, sin = make_inputs(args.workload)
    torch.save([pos, query, key, cos, sin, g["key_heads"]], args_path)
    del pos, query, key, cos, sin
    torch.npu.empty_cache()
    script = os.path.join(tmp, "run.py")
    with open(script, "w") as f:
        f.write(CHILD.format(path=module, args=args_path, upb=mod._UNITS_PER_BLOCK,
                             staged=staged, geom=g, nlaunch=nlaunch))

    out_root = os.path.abspath(args.out_root or os.path.join(perf_opt, "profiles",
                                                             "prod"))
    tag = args.tag or (os.path.basename(module)[:-3] + "_" + args.workload)
    results = []
    pooled = []
    for rep in range(args.reps):
        out_dir = os.path.join(out_root, f"{tag}_r{rep}")
        res = run_capture(script, out_dir, metrics=args.metrics,
                          launch_count=args.launch_count, warm_up=args.warm_up)
        results.append(res["median_us"])
        pooled.extend(res["samples"])
        print(json.dumps({"run": os.path.basename(out_dir), **res}), flush=True)

    med = sorted(results)[len(results) // 2]
    pooled_sorted = sorted(pooled)
    summary = {"module": os.path.basename(module), "workload": args.workload,
               "medians": results, "median_us": round(med, 3),
               "pooled_n": len(pooled),
               "pooled_median_us": round(pooled_sorted[len(pooled_sorted) // 2], 3),
               "pooled_min_us": pooled_sorted[0], "pooled_max_us": pooled_sorted[-1],
               "pooled_mean_us": round(sum(pooled) / len(pooled), 3),
               "protocol": f"msopprof {args.metrics} launch_count={args.launch_count} "
                           f"warm_up={args.warm_up} (production report口径)"}
    print(json.dumps(summary))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
