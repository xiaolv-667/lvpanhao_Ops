"""Dump the generated device source of the deployed Engram bwd kernel.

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

DEPLOYED = (
    TILEOPS_ROOT
    / "tileops/kernels/sequence_modeling/engram_gate_conv_bwd/engram_gate_conv_bwd_kernel/perf_opt/_engram_gate_conv_bwd_kernel.py"
)


def load(impl):
    path = impl or str(DEPLOYED)
    spec = importlib.util.spec_from_file_location("dump_cand", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dump_cand"] = mod
    spec.loader.exec_module(mod)
    return mod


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
    geo = mod.geometry(args.M, args.seq, args.d)
    fused = mod._build_fused(args.M, args.seq, args.d, args.dtype)
    reduce_fn = mod._build_reduce(geo["grid"], geo["dw"], args.d)
    parts = []
    for name, k in (("fused", fused), ("reduce", reduce_fn)):
        src = k.get_kernel_source()
        parts.append(f"// ===== launch {name} =====\n{src}")
        print(f"[dump] {name}: {len(src.splitlines())} lines")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts))


if __name__ == "__main__":
    main()
