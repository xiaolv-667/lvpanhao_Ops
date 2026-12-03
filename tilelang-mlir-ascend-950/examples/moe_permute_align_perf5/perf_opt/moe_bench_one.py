"""Single-call msopprof driver + project-test runner for a MoEPermuteAlignFwdOp variant.

Stage 4 launch-merge round.  The deployed operator issues 2 launches when
``g_place == 1`` (histogram+fill, then align with the placement fused in) and 3
otherwise (histogram+fill, align, placement).

Protocol (task platform, ``measurement.raw_evidence_field = msprof_raw_path``,
scope ``kernel``, unit ``us``): ``msopprof --launch-count=<n> --warm-up=0
--aic-metrics=Roofline`` around **exactly one** operator call, then sum every
captured ``Task Duration(us)`` row from ``OpBasicInfo*.csv``.  ``n`` is the
variant's own launch count for that geometry (``--launch-count`` is derived, not
hard-coded, so a merged variant is captured with its smaller count).  Every
reported number is the median of ``--reps`` independent capture processes.

The variant is injected by patching the deployed module's three factory globals
before the op class builds its kernel -- the frozen wrapper and the integration
package are never modified.

Usage (cwd = examples/TileOPs):
    python <this file> --variant <path.py> --workload kimi-k2-t4096 --reps 3
    python <this file> --variant <path.py> --l0          # run the op's own tests
"""

import argparse
import csv
import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile

import torch
import torch_npu  # noqa: F401

# label -> (tokens, top_k, num_experts, block_size)   (tileops.manifest:moe.yaml)
WORKLOADS = {
    "kimi-k2-t1": (1, 8, 384, 64),
    "kimi-k2-t32": (32, 8, 384, 64),
    "kimi-k2-t512": (512, 8, 384, 64),
    "kimi-k2-t4096": (4096, 8, 384, 64),
    "ds-v3-t1": (1, 8, 256, 64),
    "ds-v3-t32": (32, 8, 256, 64),
    "ds-v3-t512": (512, 8, 256, 64),
    "ds-v3-t4096": (4096, 8, 256, 64),
    "qwen3-235b-t1": (1, 8, 128, 64),
    "qwen3-235b-t32": (32, 8, 128, 64),
    "qwen3-235b-t512": (512, 8, 128, 64),
    "qwen3-235b-t4096": (4096, 8, 128, 64),
}

_WRAPPER_MOD = "tileops.kernels.moe.moe_permute_align.moe_permute_align"


def load_module(path):
    name = "moe_variant_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def install_variant(mod):
    """Point the deployed kernel class at the variant's three factories."""
    import importlib

    w = importlib.import_module(_WRAPPER_MOD)
    w._make_align_kernel = mod._make_align_kernel
    w._make_scatter_kernel = mod._make_scatter_kernel
    w._make_small_batch_kernel = mod._make_small_batch_kernel
    w.MoEPermuteAlignKernel.__init__.__globals__["_make_align_kernel"] = mod._make_align_kernel
    w.MoEPermuteAlignKernel.__init__.__globals__["_make_scatter_kernel"] = mod._make_scatter_kernel
    w.MoEPermuteAlignKernel.__init__.__globals__["_make_small_batch_kernel"] = (
        mod._make_small_batch_kernel
    )
    # Any kernel built before the patch must not leak into the measurement.
    return w


def make_inputs(label):
    tokens, top_k, E, B = WORKLOADS[label]
    gen = torch.Generator().manual_seed(1235)
    u = torch.rand(tokens, E, generator=gen)
    ids = torch.argsort(u, dim=1)[:, :top_k].to(torch.int32)
    # The op validates the 2-D (T, K) shape; it flattens internally.
    return ids.contiguous()


CHILD = r'''
import importlib, sys, torch, torch_npu
sys.path.insert(0, {cwd!r})
torch.npu.set_device(0)
import importlib.util
spec = importlib.util.spec_from_file_location("variant_mod", {path!r})
mod = importlib.util.module_from_spec(spec)
sys.modules["variant_mod"] = mod
spec.loader.exec_module(mod)
w = importlib.import_module({wrapper!r})
for name in ("_make_align_kernel", "_make_scatter_kernel", "_make_small_batch_kernel"):
    setattr(w, name, getattr(mod, name))
    w.MoEPermuteAlignKernel.__init__.__globals__[name] = getattr(mod, name)
from tileops.ops.moe.permute_align import MoEPermuteAlignFwdOp
flat = torch.load({args!r}).to("npu")
op = MoEPermuteAlignFwdOp(num_experts={E}, block_size={B})
torch.npu.synchronize()
out = op(flat)
torch.npu.synchronize()
'''


def expected_launches(mod, label):
    tokens, top_k, E, B = WORKLOADS[label]
    numel = tokens * top_k
    try:
        _, g_place, _, _ = mod._align_plan(numel, E, B)
    except Exception:  # noqa: BLE001 - a merged variant may drop the split plan
        return 1
    return 2 if g_place == 1 else 3


def _read_rows(out):
    rows = []
    for path in sorted(glob.glob(os.path.join(out, "**", "OpBasicInfo*.csv"), recursive=True)):
        launch = os.path.basename(os.path.dirname(path))
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                name = (row.get("Op Name") or "").strip()
                raw = (row.get("Task Duration(us)") or "").strip()
                if name and raw:
                    rows.append((launch, name, float(raw), (row.get("Block Dim") or "").strip()))
    rows.sort(key=lambda r: int(r[0]) if r[0].isdigit() else 0)
    return rows


def run_capture(variant_path, label, out_root, tag, warmup, launch_count):
    tokens, top_k, E, B = WORKLOADS[label]
    tmp = tempfile.mkdtemp(prefix="moe_bench_", dir=os.environ.get("TMPDIR", "/workspace"))
    try:
        args_path = os.path.join(tmp, "args.pt")
        torch.save(make_inputs(label), args_path)
        torch.npu.empty_cache()
        script = os.path.join(tmp, "run.py")
        with open(script, "w") as f:
            f.write(
                CHILD.format(
                    cwd=os.getcwd(), path=variant_path, wrapper=_WRAPPER_MOD,
                    args=args_path, E=E, B=B,
                )
            )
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
               "--aic-metrics=Roofline", sys.executable, script]
        res = subprocess.run(cmd, cwd=os.getcwd(), env=env, capture_output=True, text=True,
                             timeout=1800)
        if res.returncode != 0:
            raise RuntimeError(f"msopprof failed rc={res.returncode}: {res.stderr[-3000:]}")
        rows = _read_rows(out)
        if not rows:
            raise RuntimeError("no OpBasicInfo rows captured")
        return {
            "launches": [{"idx": r[0], "op": r[1], "us": round(r[2], 3), "block_dim": r[3]}
                         for r in rows],
            "total_us": round(sum(r[2] for r in rows), 3),
            "artifact": out,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_l0(variant_path):
    """Run the operator's own correctness suite against the variant."""
    os.environ["PYTHONPATH"] = os.getcwd() + (":" + os.environ.get("PYTHONPATH", ""))
    mod = load_module(variant_path)
    install_variant(mod)
    import pytest

    return pytest.main(["tests/ops/test_moe_permute_align.py", "-q", "-p", "no:cacheprovider"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--workload", default=None)
    ap.add_argument("--l0", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--launch-count", type=int, default=0,
                    help="override; default = the variant's own launch count for the workload")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    variant = os.path.abspath(args.variant)
    if args.l0:
        rc = run_l0(variant)
        print(json.dumps({"l0_exit": int(rc)}))
        return 0 if rc == 0 else 1

    if not args.workload:
        raise SystemExit("--workload is required unless --l0")
    out_root = os.path.abspath(args.out_root or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "profiles", "experiments"))
    os.makedirs(out_root, exist_ok=True)

    mod = load_module(variant)
    n = args.launch_count or expected_launches(mod, args.workload)
    tokens, top_k, E, B = WORKLOADS[args.workload]
    mod._make_align_kernel(tokens * top_k, E, B)  # warm the JIT cache in-process
    torch.npu.synchronize()

    results = []
    for rep in range(args.reps):
        tag = f"{os.path.basename(variant)[:-3]}_{args.workload}_r{rep}"
        cap = run_capture(variant, args.workload, out_root, tag, args.warmup, n)
        results.append(cap["total_us"])
        print(json.dumps({"run": tag, **cap}), flush=True)
    s = sorted(results)
    m = len(s)
    med = s[m // 2] if m % 2 else 0.5 * (s[m // 2 - 1] + s[m // 2])
    summary = {
        "variant": os.path.basename(variant),
        "workload": args.workload,
        "launch_count": n,
        "samples": [round(v, 3) for v in results],
        "median_us": round(med, 3),
    }
    print(json.dumps(summary))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
