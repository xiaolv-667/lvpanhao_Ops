"""Full-metrics msopprof diagnosis for one EngramGateConvBwd kernel variant.

Two launches per call (fused compute + ordered reduction); platform T_op is the
sum of both launch Task Durations.  Parses OpBasicInfo (per-launch) and
PipeUtilization (per-block) and prints per-element cost / per-core bandwidth so
the ChainSpec "per-element GM round-trip" hypothesis can be decided from data.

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

WORKLOADS = {
    "s32": (1, 32, 256, "float16"),
    "s64": (2, 64, 512, "float16"),
    "s128": (1, 128, 256, "bfloat16"),
    "s96": (3, 96, 768, "bfloat16"),
}
_DT = {"float16": torch.float16, "bfloat16": torch.bfloat16}
CLK_GHZ = 1.65


def load_module(path):
    name = "engram_bwd_var_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_inputs(wl):
    M, seq_len, d, dt = WORKLOADS[wl]
    t = _DT[dt]
    g = torch.Generator().manual_seed(104)
    H = torch.randn(M, seq_len, d, generator=g, dtype=torch.float32).to(t)
    k = (torch.randn(M, seq_len, d, generator=g, dtype=torch.float32) * 0.1).to(t)
    v = (torch.randn(M, seq_len, d, generator=g, dtype=torch.float32) * 0.1).to(t)
    wh = torch.ones(d, dtype=t)
    wv = torch.ones(d, dtype=t)
    cw = (torch.randn(4, d, generator=g, dtype=torch.float32) * 0.02).to(t)
    dY = (torch.randn(M, seq_len, d, generator=g, dtype=torch.float32) * 0.1).to(t)
    h_f = H.float()
    rrms_h = (h_f ** 2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
    h_norm = h_f * rrms_h * wh.float()
    k_f = k.float()
    rrms_k = (k_f ** 2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
    k_norm = k_f * rrms_k * wh.float()
    dot = (h_norm * k_norm).sum(dim=-1, keepdim=True)
    alpha = torch.sigmoid(dot / (d ** 0.5))
    v_hat = alpha * v.float()
    vh = v_hat.to(t)
    rrms_v = (vh.float() ** 2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
    return (
        dY, H, k, v, wh, wv, cw, vh, alpha.squeeze(-1).float(),
        rrms_h.squeeze(-1).float(), rrms_k.squeeze(-1).float(), rrms_v.squeeze(-1).float(),
    )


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
fn = mod._engram_gate_conv_bwd_kernel(*{geom!r})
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
        cap = os.path.basename(os.path.dirname(p))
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
                        "cap": cap,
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
    return {"min": s[0], "median": med, "max": s[-1], "mean": sum(vals) / n}


def run_capture(module_path, wl, out_root, tag, warmup, launch_count):
    M, seq_len, d, dt = WORKLOADS[wl]
    tmp = tempfile.mkdtemp(prefix="diag_", dir=os.environ.get("TMPDIR", "/workspace"))
    try:
        args_path = os.path.join(tmp, "args.pt")
        torch.save(list(make_inputs(wl)), args_path)
        torch.npu.empty_cache()
        script = os.path.join(tmp, "run.py")
        with open(script, "w") as f:
            f.write(CHILD.format(path=module_path, args=args_path, geom=(M, seq_len, d, dt)))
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
    ap.add_argument("--launch-count", type=int, default=2)
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()
    module = os.path.abspath(args.module)
    out_root = os.path.abspath(args.out_root or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "profiles", "diag"))
    os.makedirs(out_root, exist_ok=True)

    mod = load_module(module)
    M, seq_len, d, dt = WORKLOADS[args.workload]
    mod._engram_gate_conv_bwd_kernel(M, seq_len, d, dt)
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
    geo = mod.geometry(M, seq_len, d)
    rc = geo["RC"]
    # split blocks by launch capture (lexical order: launch0 < launch1)
    caps = sorted(set(b["cap"] for b in blocks_all))
    per_launch = {}
    for c in caps:
        bl = [b for b in blocks_all if b["cap"] == c]
        blk = max(bl, key=lambda b: b["aiv_total_cycles"])
        per_launch[c] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in blk.items()}
    # per-element for launch #0 (fused): rc owned + halo(LEAD=3 both sides -> RC+6 rows read)
    d_ = d
    # fused processes RC owned tokens; d_silu leads by 3; effective rows loaded = RC+6 window
    fused_elems = rc * d_
    blk0 = max([b for b in blocks_all if b["cap"] == caps[0]], key=lambda b: b["aiv_total_cycles"])
    per_elem = blk0["aiv_total_cycles"] / fused_elems
    # launch0 reads: vhat+dY (RC+6 window)*d*2 *2 tensors + H/k/v RC*d*2*3 + parts out
    read0 = 2 * (rc + 6) * d_ * 2 + 3 * rc * d_ * 2
    aiv0 = blk0["aiv_time"]
    summary = {
        "module": os.path.basename(module),
        "workload": args.workload,
        "geometry": geo,
        "t_op_samples": [round(v, 3) for v in totals],
        "t_op_median_us": round(med, 3),
        "per_launch": logs[0]["launches"] if logs else None,
        "launch_blocks": {c: len([b for b in blocks_all if b["cap"] == c]) // max(1, args.reps)
                          for c in caps},
        "max_block_per_launch": per_launch,
        "per_element_launch0": {
            "owned_tokens_per_block": rc,
            "owned_elems_per_block": fused_elems,
            "cycles_per_elem": round(per_elem, 3),
            "cycles_per_128lane_step": round(per_elem * 128, 1),
            "read_B_per_block_launch0": read0,
            "read_GBps_per_core_launch0": round(read0 / aiv0 / 1e3, 2) if aiv0 == aiv0 else None,
        },
    }
    print(json.dumps({"SUMMARY": summary}, indent=2))


if __name__ == "__main__":
    main()
