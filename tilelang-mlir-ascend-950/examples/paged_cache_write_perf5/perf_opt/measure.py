"""Platform latency measurement for one PagedKVCacheWrite kernel variant.

Task perf5 measurement front end.  It runs the candidate module's factory
directly (the module is the A/B object; nothing is deployed into the TileOPs
package) and reports the task platform's kernel metric -- ``Task Duration(us)``
from ``OpBasicInfo.csv`` -- for the *benchmark* workloads, with the production
protocol (warm-up + N measured launches in one capture window, median).

A separate prewarm child compiles outside the profiler, so the capture window
holds only the measured launches (a cold compile inside the window straddles
two calls, see perf4 ``collect.py``).

Usage (cwd = examples/TileOPs, after ``source perf_opt/env.sh``):
    python perf_opt/measure.py --module perf_opt/deployed_baseline.py \
        --workload prefill --launches 5 --reps 3 --tag r0/base

Writes ``profiles/<tag>/<module>_<workload>_r<k>.json`` and prints one summary
line per workload: median Task Duration, per-launch samples, block dim and the
roofline MBU (model bytes from the manifest roofline / 1.6 TB/s nominal).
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
from pathlib import Path

import torch
import torch_npu  # noqa: F401

HERE = Path(__file__).resolve().parent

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
NOMINAL_HBM_TBPS = 1.6  # task platform acceptance denominator


def model_bytes(wl):
    """Manifest ``PagedKVCacheWriteFwdOp.roofline.bytes`` for one workload.

    Every token's slot is non-negative in these benchmark cases (the workload
    draws distinct slots), so ``written == tokens``:
    ``2 * written * row * (in_elem + cache_elem) + tokens * 8`` plus the two
    fp32 scales when the cache is e4m3.
    """
    tokens, hkv, dim, _np, _ps, in_dt, cache_dt = WORKLOADS[wl]
    row = hkv * dim
    in_b = 2 if in_dt in ("float16", "bfloat16") else 1
    cache_b = 1 if cache_dt == "float8_e4m3fn" else 2
    total = 2 * tokens * row * (in_b + cache_b) + tokens * 8
    if cache_dt == "float8_e4m3fn":
        total += 8
    return total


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
    # identical to the migrated workload's gen_inputs (tileops.workloads.attention)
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
        args += [torch.tensor([1.25], dtype=torch.float32),
                 torch.tensor([0.75], dtype=torch.float32)]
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
print("CFG", cfg, flush=True)
for _ in range({warm}):
    compiled(*args)
torch.npu.synchronize()
for _ in range({launches}):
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


def _median(values):
    s = sorted(values)
    n = len(s)
    if not n:
        return float("nan")
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def run_capture(module_path, wl, out_root, tag, warm, launches, cfg_override=""):
    args, geom = make_inputs(wl)
    tmp = tempfile.mkdtemp(prefix="p5_measure_", dir=os.environ.get("TMPDIR", "/workspace"))
    try:
        args_path = os.path.join(tmp, "args.pt")
        torch.save(args, args_path)
        torch.npu.empty_cache()
        script = os.path.join(tmp, "run.py")
        cfg_vals = (tuple(int(x) for x in cfg_override.split(","))
                    if cfg_override else None)
        body = CHILD.format(path=module_path, args=args_path, geom=geom,
                            cfg_vals=cfg_vals, warm=warm, launches=launches)
        with open(script, "w") as f:
            f.write(body)
        env = dict(os.environ)
        env["PYTHONPATH"] = os.getcwd() + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        pre = subprocess.run([sys.executable, script], cwd=os.getcwd(), env=env,
                             capture_output=True, text=True, timeout=3600)
        if pre.returncode != 0:
            raise RuntimeError(f"prewarm failed: {pre.stderr[-2000:]}")
        cfg_line = next((ln for ln in pre.stdout.splitlines() if ln.startswith("CFG")), "")
        out = os.path.join(out_root, tag)
        if os.path.isdir(out):
            shutil.rmtree(out)
        os.makedirs(out)
        os.chmod(out, 0o700)
        cmd = ["msopprof", f"--output={out}", f"--launch-count={launches}", "--warm-up=0",
               "--aic-metrics=BasicInfo,PipeUtilization,ArithmeticUtilization,Memory,"
               "MemoryUB,MemoryL0,L2Cache,ResourceConflictRatio",
               sys.executable, script]
        res = subprocess.run(cmd, cwd=os.getcwd(), env=env, capture_output=True, text=True,
                             timeout=3600)
        if res.returncode != 0:
            raise RuntimeError(f"msopprof failed rc={res.returncode}: {res.stderr[-3000:]}")
        tds = _read_task_durations(out)
        if not tds:
            raise RuntimeError("no OpBasicInfo rows")
        log_dir = HERE / "logs" / Path(out_root).name
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f"{tag}.log").write_text("# " + " ".join(cmd) + "\n" + res.stdout +
                                            "\n--- stderr ---\n" + res.stderr)
        return tds, out, cfg_line
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _read_pipe(out):
    """Per-block pipe times of the target kernel (max across blocks, us)."""
    blocks = []
    for p in sorted(glob.glob(os.path.join(out, "**", "PipeUtilization*.csv"), recursive=True)):
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                sub = (row.get("sub_block_id") or "").strip()
                if not (sub.startswith("vector") or sub.startswith("cube")):
                    continue

                def num(k):
                    v = (row.get(k) or "").strip()
                    try:
                        return float(v)
                    except ValueError:
                        return float("nan")

                blocks.append({"sub": sub, "aiv_time": num("aiv_time(us)"),
                               "vec": num("aiv_vec_time(us)"),
                               "scalar": num("aiv_scalar_time(us)"),
                               "mte2": num("aiv_mte2_time(us)"),
                               "mte3": num("aiv_mte3_time(us)")})
    return blocks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--workload", required=True, choices=sorted(WORKLOADS))
    ap.add_argument("--reps", type=int, default=3, help="independent capture windows")
    ap.add_argument("--launches", type=int, default=5, help="measured launches per window")
    ap.add_argument("--warm", type=int, default=2, help="warm-up launches inside the window")
    ap.add_argument("--tag", default="diag")
    ap.add_argument("--cfg", default="", help="explicit block_rows,block_cols")
    ap.add_argument("--tokens", type=int, default=0,
                    help="override the workload token count (working-set probe)")
    ap.add_argument("--out-root", default=None)
    args = ap.parse_args()
    if args.tokens:
        tok, hkv, dim, npages, psize, in_dt, cache_dt = WORKLOADS[args.workload]
        # the pool must hold distinct slots for every token
        npages = max(npages, -(-args.tokens // psize))
        WORKLOADS[args.workload] = (args.tokens, hkv, dim, npages, psize, in_dt, cache_dt)

    module = os.path.abspath(args.module)
    out_root = os.path.abspath(args.out_root or os.path.join(HERE, "profiles", args.tag))
    os.makedirs(out_root, exist_ok=True)
    os.chmod(out_root, 0o700)

    samples, per_rep, cfg_line, pipes = [], [], "", []
    for rep in range(args.reps):
        tag = f"{os.path.basename(module)[:-3]}_{args.workload}_r{rep}"
        try:
            tds, out, cfg_line = run_capture(module, args.workload, out_root, tag,
                                             args.warm, args.launches, args.cfg)
        except RuntimeError as exc:
            print(f"FAIL {tag}: {exc}", flush=True)
            return 1
        durs = sorted(t for _, t, _ in tds)
        med = _median(durs)
        per_rep.append(med)
        samples.extend(durs)
        pipes.extend(_read_pipe(out))
        print(json.dumps({"run": tag, "cfg": cfg_line.replace("CFG ", ""),
                          "launches": [(n, round(t, 3), b) for n, t, b in tds],
                          "median_us": round(med, 3)}), flush=True)

    def mx(key, sub_prefix="vector"):
        v = [b[key] for b in pipes if b["sub"].startswith(sub_prefix) and not math.isnan(b[key])]
        return round(max(v), 4) if v else None

    med_all = _median(samples)
    spread = (max(per_rep) - min(per_rep)) / med_all * 100 if med_all else float("nan")
    payload = {
        "module": os.path.basename(module),
        "module_path": module,
        "workload": args.workload,
        "geometry": WORKLOADS[args.workload],
        "cfg": cfg_line.replace("CFG ", ""),
        "launches_per_window": args.launches,
        "warm_per_window": args.warm,
        "samples_us": [round(v, 4) for v in samples],
        "rep_medians_us": [round(v, 4) for v in per_rep],
        "median_us": round(med_all, 4),
        "spread_pct": round(spread, 3),
        "model_bytes": model_bytes(args.workload),
        "achieved_tbps": round(model_bytes(args.workload) / med_all / 1e6, 4),
        "mbu_pct": round(model_bytes(args.workload) / med_all / 1e6 / NOMINAL_HBM_TBPS * 100, 2),
        "max_block": {"aiv_time": mx("aiv_time"), "vec": mx("vec"),
                      "scalar": mx("scalar"), "mte2": mx("mte2"), "mte3": mx("mte3")},
        "raw_profile_dir": out_root,
        "measurement": "msopprof Task Duration(us), %d launches/window, median; "
                       "%d windows" % (args.launches, args.reps),
    }
    out_json = Path(out_root) / f"{os.path.basename(module)[:-3]}_{args.workload}.json"
    out_json.write_text(json.dumps(payload, indent=1) + "\n")
    print(json.dumps({"SUMMARY": payload}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
