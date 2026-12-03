"""Codegen dump for one impl file: the three stage kernels' device source.

Usage:
  python dump_codegen.py --impl perf_opt/X.py --shape qwen3-235b-eagle-n5 \
      --out perf_opt/profiles/codegen/<tag>/qwen3 [--knobs fold_dma=1]
"""

import argparse
import hashlib
import importlib.util
import os
import shutil
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

HERE = Path(__file__).resolve().parent
TILEOPS = HERE.parents[1] / "TileOPs"
SHAPES = {
    "llama-8b-b16-n4": (16, 4, 128256),
    "llama-8b-b64-n4": (64, 4, 128256),
    "ds-v3-mtp-n1": (64, 1, 129280),
    "ds-v3-mtp-n3": (64, 3, 129280),
    "qwen3-235b-eagle-n5": (32, 5, 151936),
    "llama-8b-b17-n8": (17, 8, 128256),
    "llama2-7b-b256-n1": (256, 1, 32000),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def asc_of(kernel):
    p = getattr(kernel, "_tilelang_cache_path", None)
    if isinstance(p, str):
        cand = os.path.join(p, "device_kernel.asc")
        if os.path.exists(cand):
            return cand
    for attr in ("artifact_path", "kernel_source", "source_path"):
        p = getattr(kernel, attr, None)
        if isinstance(p, str) and p.endswith(".asc"):
            return p
    for attr in ("libpath", "lib_path"):
        p = getattr(kernel, attr, None)
        if isinstance(p, str) and os.path.exists(os.path.join(os.path.dirname(p), "device_kernel.asc")):
            return os.path.join(os.path.dirname(p), "device_kernel.asc")
    raise RuntimeError(f"no device_kernel.asc on {type(kernel)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--shape", default="qwen3-235b-eagle-n5")
    ap.add_argument("--out", default="")
    ap.add_argument("--knobs", default="")
    args = ap.parse_args()

    spec = importlib.util.spec_from_file_location("impl_mod", args.impl)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["impl_mod"] = mod
    spec.loader.exec_module(mod)
    if args.knobs:
        for item in args.knobs.split(","):
            k, v = item.split("=")
            mod._KNOBS[k] = int(v) if v.lstrip("-").isdigit() else v
    print("impl_sha256 =", sha(args.impl))
    batch, num_draft, vocab = SHAPES[args.shape]
    out = Path(args.out or (HERE / "profiles" / "codegen" / Path(args.impl).stem / args.shape))
    out.mkdir(parents=True, exist_ok=True)
    k = mod._chain_speculative_sampling_kernel(batch, num_draft, vocab)
    print("describe =", k.describe() if hasattr(k, "describe") else type(k))
    for name, attr in (("chain", "k_chain"), ("fold", "k_fold"), ("locate", "k_locate")):
        kernel = getattr(k, attr, None)
        if kernel is None:
            print(f"  {name}: fused plan")
            continue
        dst = out / f"{name}.asc"
        shutil.copyfile(asc_of(kernel), dst)
        print(f"  {name}: {dst} sha={sha(dst)} lines={sum(1 for _ in open(dst))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
