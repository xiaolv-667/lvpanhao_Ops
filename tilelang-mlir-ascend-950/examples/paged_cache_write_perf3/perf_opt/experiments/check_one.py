"""Fast single-workload byte-exactness gate for one variant module.

Compiles and runs exactly one benchmark geometry (plus, for the quantised
geometries, a small adversarial one) and compares both pools with the module's
own golden, i.e. the same assertion the L0/L1 levels use.  Used to gate every
experiment before spending an msprof capture on it.

    python perf_opt/experiments/check_one.py --variant pipe_s8 \
        --workload qwen3-235b-fp8-bfloat16-float8_e4m3fn
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PERF_OPT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import bench_one  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--workload", required=True)
    ap.add_argument("--rows", type=int, default=None)
    args = ap.parse_args()

    path = os.path.join(PERF_OPT, f"PagedKVCacheWriteFwdOp_{args.variant}.py")
    mod = bench_one.load_module(path)
    g = bench_one.geometry(args.workload)
    rows, cols = mod.pick_config(
        g["tokens"], g["heads_kv"], g["dim"], g["num_pages"] * g["page_size"],
        g["dtype"], g["cache_dtype"],
    )
    if args.rows:
        rows = args.rows
    ok = mod.run_case(
        level="check",
        name=args.workload,
        tokens=g["tokens"], heads_kv=g["heads_kv"], dim=g["dim"],
        num_pages=g["num_pages"], page_size=g["page_size"],
        in_dtype=g["dtype"], cache_dtype=g["cache_dtype"],
        k_scale=1.25 if g["cache_dtype"] == "float8_e4m3fn" else None,
        v_scale=0.75 if g["cache_dtype"] == "float8_e4m3fn" else None,
        block_rows=rows, block_cols=cols,
    )
    print(f"CHECK {'PASS' if ok else 'FAIL'} variant={args.variant} "
          f"wl={args.workload} tile={rows}x{cols}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
