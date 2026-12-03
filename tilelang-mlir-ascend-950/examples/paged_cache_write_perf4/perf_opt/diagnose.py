"""Direct msopprof diagnosis for one PagedKVCacheWrite kernel variant.

Runs the candidate module's factory directly (one operator call per capture) and
prints OpBasicInfo Task Duration(us) and per-block pipe times (max across blocks).

Usage (cwd = examples/TileOPs, after source env-950pr.sh):
    python perf_opt/diagnose.py --module <variant.py> --workload decode [--reps 3]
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

# label -> (tokens, heads_kv, dim, num_pages, page_size, in_dtype, cache_dtype)
WORKLOADS = {
    "decode": (64, 8, 128, 4096, 16, "bfloat16", "bfloat16"),
    "decode-fp16": (64, 8, 128, 4096, 16, "float16", "float16"),
    "prefill": (8192, 8, 128, 4096, 16, "bfloat16", "bfloat16"),
    "fp8": (4096, 4, 128, 4096, 16, "bfloat16", "float8_e4m3fn"),
    "gpt-oss": (256, 8, 64, 4096, 16, "bfloat16", "bfloat16"),
    "odd": (7, 2, 64, 5, 7, "float16", "float16"),
    "fp8-fp16": (1024, 4, 128, 512, 32, "float16", "float8_e4m3fn"),
}
_DT = {"float16": torch.float16, "bfloat16": torch.bfloat16,
       "float8_e4m3fn": torch.float8_e4m3fn}


def load_module(path):
    name = "paged_var_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_inputs(wl):
    tokens, hkv, dim, npages, psize, in_dt, cache_dt = WORKLOADS[wl]
    t = _DT[in_dt]
    ct = _DT[cache_dt]
    g = torch.Generator().manual_seed(11)
    k = torch.randn(tokens, hkv, dim, generator=g, dtype=torch.float32).to(t)
    v = torch.randn(tokens, hkv, dim, generator=g, dtype=torch.float32).to(t)
    physical = npages * psize
    pool = torch.randn(npages, psize, hkv, dim, generator=g, dtype=torch.float32)
    k_cache = pool.to(ct)
    v_cache = (-pool).to(ct)
    drawn = torch.randperm(physical, generator=g)[:tokens].to(torch.int64)
    row_width = hkv * dim
    args = [k.view(tokens, row_width), v.view(tokens, row_width),
            k_cache.view(physical, row_width), v_cache.view(physical, row_width), drawn]
    if cache_dt == "float8_e4m3fn":
        args += [torch.tensor([1.25], dtype=torch.float32), torch.tensor([0.75], dtype=torch.float32)]
    return args, (tokens, hkv, dim, physical, in_dt, cache_dt)


CHILD = r'''
import importlib.util, os, sys, torch, torch_npu
torch.npu.set_device(0)
path = {path!r}
spec = importlib.util.spec_from_file_location("variant_mod", path)
mod = importlib.util.module_from_spec(spec)
sys.modules["variant_mod"] = mod
spec.loader.exec_module(mod)
args = [a.to("npu") if isinstance(a, torch.Tensor) else a for a in torch.load({args!r})]
geom = {geom!r}
fn = mod._paged_cache_write_kernel(geom[1], geom[2], geom[3], geom[4], geom[5])
cfg = {cfg_vals!r}
if cfg is None:
    cfg = mod.pick_config(geom[0], geom[1], geom[2], geom[3], geom[4], geom[5])
compiled = fn(*cfg)
torch.npu.synchronize()
compiled(*args)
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


def run_capture(module_path, wl, out_root, tag, warmup, launch_count, cfg_override=''):
    args, geom = make_inputs(wl)
    tmp = tempfile.mkdtemp(prefix="diag_", dir=os.environ.get("TMPDIR", "/workspace"))
    try:
        args_path = os.path.join(tmp, "args.pt")
        torch.save(args, args_path)
        torch.npu.empty_cache()
        script = os.path.join(tmp, "run.py")
        with open(script, "w") as f:
            f.write(CHILD.format(path=module_path, args=args_path, geom=geom, cfg_vals=tuple(int(x) for x in cfg_override.split(',')) if cfg_override else None))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--workload", default="decode")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--launch-count", type=int, default=1)
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--cfg", default="")
    args = ap.parse_args()
    module = os.path.abspath(args.module)
    out_root = os.path.abspath(args.out_root or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "profiles", "diag"))
    os.makedirs(out_root, exist_ok=True)
    mod = load_module(module)
    _tokens, hkv, dim, _npages, _psize, in_dt, cache_dt = WORKLOADS[args.workload]
    mod._paged_cache_write_kernel(hkv, dim, _npages * _psize, in_dt, cache_dt)
    torch.npu.synchronize()

    totals, blocks_all = [], []
    for rep in range(args.reps):
        tag = f"{os.path.basename(module)[:-3]}_{args.workload}_r{rep}"
        tds, blocks, out = run_capture(module, args.workload, out_root, tag, 1, args.launch_count, args.cfg)
        durs = sorted(t for _, t, _ in tds)
        total = durs[len(durs)//2] if len(durs) % 2 else 0.5*(durs[len(durs)//2-1]+durs[len(durs)//2])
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
