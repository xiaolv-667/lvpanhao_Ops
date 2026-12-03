"""Full-metrics msopprof diagnosis for one EngramGateConvFwd kernel variant.

Runs ONE operator call under `msopprof` with the full pipe-utilization metric set,
then parses:
  * OpBasicInfo*.csv     -> per-launch Task Duration(us) (the platform T_op unit)
  * PipeUtilization*.csv -> per-block aiv_time/aiv_total_cycles/aiv_vec/scalar/mte2/mte3

It also prints the derived per-element cost (cycles/element and per 128-lane
step), the per-core effective read GB/s, and the aggregate pipe occupancy, so
the ChainSpec-style "per-element GM round-trip" hypothesis can be accepted or
rejected from measurement.

Usage (cwd = examples/TileOPs, after `source env-950pr.sh`):
    python diagnose.py --module <variant.py> --workload s96 [--reps 3]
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

# label -> (M, seq_len, d, dtype)  (tileops.manifest:EngramGateConvFwdOp)
WORKLOADS = {
    "s32": (1, 32, 256, "float16"),
    "s64": (2, 64, 512, "float16"),
    "s128": (1, 128, 256, "bfloat16"),
    "s96": (3, 96, 768, "bfloat16"),
}
_DT = {"float16": torch.float16, "bfloat16": torch.bfloat16}
CLK_GHZ = 1.65  # Current Freq in OpBasicInfo.csv
VL = 64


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
    """Aggregate PipeUtilization across blocks; return list of per-block dicts."""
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

                blocks.append(
                    {
                        "aiv_time": num("aiv_time(us)"),
                        "aiv_total_cycles": num("aiv_total_cycles"),
                        "vec_time": num("aiv_vec_time(us)"),
                        "vec_ratio": num("aiv_vec_ratio"),
                        "scalar_time": num("aiv_scalar_time(us)"),
                        "scalar_ratio": num("aiv_scalar_ratio"),
                        "mte2_time": num("aiv_mte2_time(us)"),
                        "mte2_ratio": num("aiv_mte2_ratio"),
                        "mte3_time": num("aiv_mte3_time(us)"),
                        "mte3_ratio": num("aiv_mte3_ratio"),
                        "mte2_bw": num("aiv_mte2_active_bw(GB/s)"),
                    }
                )
    return blocks


def _stats(vals):
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return {}
    s = sorted(vals)
    n = len(s)
    med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    return {"min": s[0], "median": med, "max": s[-1], "mean": sum(s) / n}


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
        cmd = [
            "msopprof", f"--output={out}", f"--launch-count={launch_count}", "--warm-up=0",
            "--aic-metrics=BasicInfo,PipeUtilization,ArithmeticUtilization,Memory,"
            "MemoryUB,MemoryL0,L2Cache,ResourceConflictRatio",
            sys.executable, script,
        ]
        res = subprocess.run(cmd, cwd=os.getcwd(), env=env, capture_output=True, text=True,
                             timeout=1800)
        if res.returncode != 0:
            raise RuntimeError(f"msopprof failed rc={res.returncode}: {res.stderr[-3000:]}")
        tds = _read_task_durations(out)
        if not tds:
            raise RuntimeError("no OpBasicInfo rows")
        blocks = _read_pipe(out)
        return tds, blocks, out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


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
        os.path.dirname(os.path.abspath(__file__)), "..", "profiles", "diag"))
    os.makedirs(out_root, exist_ok=True)

    # warm the tilelang cache in-process (no compile inside the capture)
    mod = load_module(module)
    M, seq_len, d, dt = WORKLOADS[args.workload]
    mod._engram_gate_conv_fwd_kernel(M, seq_len, d, 1e-6, dt)
    torch.npu.synchronize()

    totals, logs = [], []
    blocks_all = []
    for rep in range(args.reps):
        tag = f"{os.path.basename(module)[:-3]}_{args.workload}_r{rep}"
        tds, blocks, out = run_capture(module, args.workload, out_root, tag, 1, args.launch_count)
        total = sum(t for _, t, _ in tds)
        totals.append(total)
        blocks_all.extend(blocks)
        logs.append({"run": tag, "total_us": round(total, 3),
                     "launches": [(n, round(t, 3), b) for n, t, b in tds]})
        print(json.dumps(logs[-1]), flush=True)

    s = sorted(totals)
    n = len(s)
    med = s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])
    # per-element accounting (dominant block = max aiv_total_cycles)
    blk = max(blocks_all, key=lambda b: b["aiv_total_cycles"]) if blocks_all else {}
    halo_rows = 3
    rows = seq_len  # per block owned rows = RC; we infer from geometry below
    # geometry: rc divides seq_len, grid=M*seq_len/rc; get rc from module
    geo = mod.geometry(M, seq_len, d)
    rc = geo["RC"]
    proc_elems = (rc + halo_rows) * d
    owned_elems = rc * d
    per_elem_proc = blk.get("aiv_total_cycles", float("nan")) / proc_elems
    per_elem_owned = blk.get("aiv_total_cycles", float("nan")) / owned_elems
    # per-core bytes: reads 3*(rc+3)*d*2 bytes; writes 2*rc*d*2 + 4*rc*4
    elem = 2
    read_bytes = 3 * (rc + 3) * d * elem
    write_bytes = 2 * rc * d * elem + 4 * rc * 4
    aiv_time = blk.get("aiv_time", float("nan"))
    read_gbs = read_bytes / aiv_time / 1e3 if aiv_time == aiv_time else float("nan")
    summary = {
        "module": os.path.basename(module),
        "workload": args.workload,
        "geometry": geo,
        "t_op_samples": [round(v, 3) for v in totals],
        "t_op_median_us": round(med, 3),
        "per_launch": logs[0]["launches"] if logs else None,
        "max_block": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in blk.items()},
        "per_block_stats": {
            "aiv_time": _stats([b["aiv_time"] for b in blocks_all]),
            "vec_ratio": _stats([b["vec_ratio"] for b in blocks_all]),
            "scalar_ratio": _stats([b["scalar_ratio"] for b in blocks_all]),
            "mte2_ratio": _stats([b["mte2_ratio"] for b in blocks_all]),
            "mte3_ratio": _stats([b["mte3_ratio"] for b in blocks_all]),
        },
        "per_element": {
            "proc_elems_per_block": proc_elems,
            "owned_elems_per_block": owned_elems,
            "cycles_per_elem_processed": round(per_elem_proc, 3),
            "cycles_per_elem_owned": round(per_elem_owned, 3),
            "cycles_per_128lane_step_processed": round(per_elem_proc * 128, 1),
            "cycles_per_128lane_step_owned": round(per_elem_owned * 128, 1),
            "read_GBps_per_core": round(read_gbs, 2),
            "read_B_per_block": read_bytes,
            "write_B_per_block": write_bytes,
        },
    }
    print(json.dumps({"SUMMARY": summary}, indent=2))


if __name__ == "__main__":
    main()
