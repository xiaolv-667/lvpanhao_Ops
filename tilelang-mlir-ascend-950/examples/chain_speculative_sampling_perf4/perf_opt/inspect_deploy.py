"""Diagnosis probe: which file the deployed wrapper really imports, plus codegen.

Usage (cwd = examples/TileOPs, after sourcing env-950pr.sh):

    python <this> [--shape qwen3-235b-eagle-n5] [--out <dir>]

Prints the effective source file of the factory the op wrapper imports, its
sha256, then compiles the three stage kernels for the requested workload and
copies each stage's ``device_kernel.asc`` into ``<out>``.
"""

import argparse
import hashlib
import importlib
import inspect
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
        if isinstance(p, str):
            cand = os.path.join(os.path.dirname(p), "device_kernel.asc")
            if os.path.exists(cand):
                return cand
    raise RuntimeError(f"no device_kernel.asc on {type(kernel)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="qwen3-235b-eagle-n5")
    ap.add_argument("--out", default=str(HERE / "profiles" / "codegen"))
    args = ap.parse_args()

    sys.path.insert(0, str(TILEOPS))
    mod = importlib.import_module(
        "tileops.kernels.sampling.chain_speculative_sampling.chain_speculative_sampling"
    )
    factory = mod._chain_speculative_sampling_kernel
    inner_fn = getattr(factory, "__wrapped__", factory)
    eff = inspect.getsourcefile(inner_fn)
    print(f"effective_source = {eff}")
    print(f"effective_sha256 = {sha(eff)}")
    print(f"factory_module  = {inner_fn.__module__}")
    print(f"wrapper_module  = {mod.__name__}")

    batch, num_draft, vocab = SHAPES[args.shape]
    print(f"shape {args.shape}: B={batch} N={num_draft} V={vocab}")
    import tilelang  # noqa: E402

    out = Path(args.out) / args.shape
    out.mkdir(parents=True, exist_ok=True)
    # Build through the deployment module's own factory so the codegen is what
    # the op actually runs.
    core = sys.modules[factory.__module__]
    k = core._chain_speculative_sampling_kernel(batch, num_draft, vocab)
    print("describe =", k.describe() if hasattr(k, "describe") else type(k))
    stages = [("chain", "k_chain"), ("fold", "k_fold"), ("locate", "k_locate")]
    for name, attr in stages:
        kernel = getattr(k, attr, None)
        if kernel is None:
            print(f"  {name}: (fused plan, no split kernel)")
            continue
        src = asc_of(kernel)
        dst = out / f"{name}.asc"
        shutil.copyfile(src, dst)
        print(f"  {name}: {src} -> {dst} sha={sha(dst)} lines={sum(1 for _ in open(dst))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
