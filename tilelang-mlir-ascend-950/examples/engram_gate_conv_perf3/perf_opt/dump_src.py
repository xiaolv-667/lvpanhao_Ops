"""Dump the generated device source of the deployed Engram fwd kernel.

    python perf_opt/dump_src.py --impl <file> --out <path> --M 3 --seq 96 --d 768
"""
import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILEOPS_ROOT = HERE.parents[1] / "TileOPs"
if str(TILEOPS_ROOT) not in sys.path:
    sys.path.insert(0, str(TILEOPS_ROOT))


def load(impl):
    if impl:
        spec = importlib.util.spec_from_file_location("dump_cand", impl)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["dump_cand"] = mod
        spec.loader.exec_module(mod)
        return mod
    from tileops.kernels.sequence_modeling.engram_gate_conv.engram_gate_conv_kernel.perf_opt._engram_gate_conv_fwd_kernel import (
        _engram_gate_conv_fwd_kernel as fn,
    )
    import types
    return types.SimpleNamespace(_engram_gate_conv_fwd_kernel=fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--M", type=int, default=3)
    ap.add_argument("--seq", type=int, default=96)
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    mod = load(args.impl)
    kernel = mod._engram_gate_conv_fwd_kernel(args.M, args.seq, args.d, 1e-6, args.dtype)
    src = kernel.get_kernel_source()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(src)
    print(f"[dump] {len(src.splitlines())} lines -> {out}")


if __name__ == "__main__":
    main()
