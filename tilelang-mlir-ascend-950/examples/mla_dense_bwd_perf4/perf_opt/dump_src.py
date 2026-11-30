"""Dump the generated device source of one _bwd_kernel build (analysis helper).

    python perf_opt/dump_src.py --out perf_opt/logs/round0/src_base.txt
"""
import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILEOPS_ROOT = HERE.parents[1] / "TileOPs"
if str(TILEOPS_ROOT) not in sys.path:
    sys.path.insert(0, str(TILEOPS_ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()
    if args.impl:
        spec = importlib.util.spec_from_file_location("dump_cand", args.impl)
        mod = importlib.util.module_from_spec(spec)
        sys.modules["dump_cand"] = mod
        spec.loader.exec_module(mod)
    else:
        from tileops.kernels.attention.mla_dense_bwd.mla_dense_bwd_kernel import (
            _bwd_kernel as mod_bwd)
        import types
        mod = types.SimpleNamespace(_bwd_kernel=mod_bwd)
    scale = 192 ** -0.5
    kernel = mod._bwd_kernel(args.batch, args.heads, 192, 128, args.seq, args.seq,
                             True, scale, args.dtype)
    src = kernel.get_kernel_source()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(src)
    print(f"[dump] {len(src.splitlines())} lines -> {out}")
    for i, line in enumerate(src.splitlines()):
        if "simt_vf" in line or "exp" in line:
            print(f"{i:5d}: {line[:200]}")


if __name__ == "__main__":
    main()
