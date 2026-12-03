"""Direct msopprof diagnosis for one EngramGateConvFwd kernel variant.

Runs the candidate module's factory directly (one operator call per capture) with
the full pipe-utilization metric set, and prints:
  * OpBasicInfo Task Duration(us) (platform T_op unit)
  * per-block aiv_time / vec / scalar / mte2 / mte3 (max across blocks)

Usage (cwd = examples/TileOPs, after source env-950pr.sh):
    python perf_opt/diagnose.py --module <variant.py> --workload s96 [--reps 3]
"""

import argparse
import csv
import glob
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile

import torch
import torch_npu  # noqa: F401

WORKLOADS = {
    "s32": (1, 32, 256, "float16"),
    "s64": (2, 64, 512, "float16"),
    "s128": (1, 128, 256, "bfloat16"),
    "s96": (3, 96, 768, "bfloat16"),
}
_DT = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def load_module(path):
    name = "engram_fwd_var_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_inputs(wl):
    M, seq_len, d, dt = WORKLOADS[wl]
    t = _DT[dt]
    g = torch.Generator().manual_seed(5)
    H = torch.randn(M, seq_len, d, generator=g, dtype=torch.float32).to(t)
    k = (torch.randn(M, seq_len, d, generator=g, dtype=torch.float32) * 0.1).to(t)
    v = (torch.randn(M, seq_len, d, generator=g, dtype=torch.float32) * 0.1).to(t)
    wh = torch.ones(d, dtype=t)
    wv = torch.ones(d, dtype=t)
    cw = (torch.randn(4, d, generator=g, dtype=torch.float32) * 0.02).to(t)
    return H, k, v, wh, wv, cw


CHILD = r'''
import importlib.util, os, sys, torch, torch_npu
torch.npu.set_device(0)
path = {path!r}
spec = importlib.util.spec_from_file_location("variant_mod", path)
mod = importlib.util.module_from_spec(spec)
sys.modules["variant_mod"] = mod
spec.loader.exec_module(mod)
args = torch.load({args!r})
args = [a.to("npu") if isinstance(a, torch.Tensor) else a for a in args]
fn = mod._engram_gate_conv_fwd_kernel(*{geom!r})
torch.npu.synchronize()
fn(*args)
torch.npu.synchronize()
'''


def _read_task_durations(out):
    rows = []
    for p in sorted(glob.glob(os.path.join(out, "**", "OpBasicInfo*.csv"), recursive=True)):
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                name = (row.get("Op Name") or "").strip()
                raw = (row.get("Task Duration(us)") or "").strip()
                blk = (row.get("Block Dim") or "").strip()
                if name and raw:
                    rows.append((name, float(raw), blk))
    return rows


def _read_pipe(out):
    blocks = []
    for p in sorted(glob.glob(os.path.join(out, "**", "PipeUtilization*.csv"), recursive=True)):
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                if (row.get("sub_block_id") or "") != "vector0":
                    continue

                def num(k):
                    v = (row.get(k) or "").strip()
                    try:
                        return float(v)
                    except ValueError:
                        return float("nan")

                blocks.append({
                    "aiv_time": num("aiv_time(us)"),
                    "vec": num("aiv_vec_time(us)"),
                    "scalar": num("aiv_scalar_time(us)"),
                    "mte2": num("aiv_mte2_time(us)"),
                    "mte3": num("aiv_mte3_time(us)"),
                })
    return blocks


def run_capture(module_path, wl, out_root, tag, warmup, launch_count):
    M, seq_len, d, dt = WORKLOADS[wl]
    tmp = tempfile.mkdtemp(prefix="diag_", dir=os.environ.get("TMPDIR", "/workspace"))
    try:
        args_path = os.path.join(tmp, "args.pt")
        torch.save(list(make_inputs(wl)), args_path)
        torch.npu.empty_cache()
        script = os.path.join(tmp, "run.py")
        with open(script, "w") as f:
            f.write(CHILD.format(path=module_path, args=args_path, geom=(M, seq_len, d, 1e-6, dt)))
        env = dict(os.environ)
        env["PYTHONPATH"] = os.getcwd() + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        if warmup:
            subprocess.run([sys.executable, script], cwd=os.getcwd(), env=env,
                           capture_output=True, timeout=1800)
        out = os.path.join(out_root, tag)
        if os.path.isdir(out):
            shutil.rmtree(out)
        os.makedirs(out)
        os.chmod(out, 0o700)
        cmd = ["msopprof", f"--output={out}", f"--launch-count={launch_count}", "--warm-up=0",
               "--aic-metrics=BasicInfo,PipeUtilization,ArithmeticUtilization,Memory,"
               "MemoryUB,MemoryL0,L2Cache,ResourceConflictRatio",
               sys.executable, script]
        res = subprocess.run(cmd, cwd=os.getcwd(), env=env, capture_output=True, text=True,
                             timeout=1800)
        if res.returncode != 0:
            raise RuntimeError(f"msopprof failed rc={res.returncode}: {res.stderr[-3000:]}")
        tds = _read_task_durations(out)
        if not tds:
            raise RuntimeError("no OpBasicInfo rows")
        return tds, _read_pipe(out), out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _stats(vals):
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return {}
    s = sorted(vals)
    n = len(s)
    med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return {"min": round(s[0], 4), "median": round(med, 4), "max": round(s[-1], 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--workload", default="s96")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--launch-count", type=int, default=1)
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()
    module = os.path.abspath(args.module)
    out_root = os.path.abspath(args.out_root or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "profiles", "diag"))
    os.makedirs(out_root, exist_ok=True)
    mod = load_module(module)
    M, seq_len, d, dt = WORKLOADS[args.workload]
    mod._engram_gate_conv_fwd_kernel(M, seq_len, d, 1e-6, dt)
    torch.npu.synchronize()

    totals, blocks_all = [], []
    for rep in range(args.reps):
        tag = f"{os.path.basename(module)[:-3]}_{args.workload}_r{rep}"
        tds, blocks, out = run_capture(module, args.workload, out_root, tag, 1, args.launch_count)
        total = sum(t for _, t, _ in tds)
        totals.append(total)
        blocks_all.extend(blocks)
        print(json.dumps({"run": tag, "total_us": round(total, 3),
                          "launches": [(n, round(t, 3), b) for n, t, b in tds]}), flush=True)
    s = sorted(totals)
    n = len(s)
    med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    def mx(k):
        v = [b[k] for b in blocks_all if not math.isnan(b[k])]
        return round(max(v), 4) if v else None
    print(json.dumps({"SUMMARY": {
        "module": os.path.basename(module), "workload": args.workload,
        "t_op_samples": [round(v, 3) for v in totals], "t_op_median_us": round(med, 3),
        "max_block": {"aiv_time": mx("aiv_time"), "vec": mx("vec"), "scalar": mx("scalar"),
                      "mte2": mx("mte2"), "mte3": mx("mte3")},
    }}, indent=2))


if __name__ == "__main__":
    main()
