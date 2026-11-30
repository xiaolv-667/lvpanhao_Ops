"""Byte-level comparison of the fp8 clamp forms on the L0-5 saturation geometry.

Prints the golden e4m3 byte for each adversarial value next to the byte each
candidate produces, so the exact semantic gap (NaN? +-inf? +-1000?) is visible
instead of just "4 of 32 differ".

    python perf_opt/experiments/probe_clamp.py --variants r3final c1_minmax
"""

import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PERF_OPT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import bench_one  # noqa: E402

VALUES = [
    1000.0, -1000.0, 448.0, -448.0, 1.2, -1.2, 1.0625, 1.1875,
    float("nan"), float("inf"), float("-inf"), 0.0, -0.0, 1.0, -1.0, 0.5,
]


def run(variant):
    path = os.path.join(PERF_OPT, f"PagedKVCacheWriteFwdOp_{variant}.py")
    mod = bench_one.load_module(path)
    tokens, hk, dm, pages, page_size = 1, 1, 16, 1, 2
    physical = pages * page_size
    row_width = hk * dm
    k = torch.tensor(VALUES, dtype=torch.float32).reshape(tokens, hk, dm).half()
    v = (-torch.tensor(VALUES, dtype=torch.float32)).reshape(tokens, hk, dm).half()
    kp = torch.zeros((pages, page_size, hk, dm), dtype=torch.float8_e4m3fn)
    vp = torch.zeros((pages, page_size, hk, dm), dtype=torch.float8_e4m3fn)
    slots = torch.tensor([1], dtype=torch.int64)
    ks = torch.tensor([1.0], dtype=torch.float32)
    vs = torch.tensor([1.0], dtype=torch.float32)
    gold_k, gold_v = mod.golden_paged_cache_write(k, v, kp, vp, slots, ks, vs)
    fn = mod._paged_cache_write_kernel(hk, dm, physical, "float16", "float8_e4m3fn")(
        1, row_width)
    kd, vd = k.npu(), v.npu()
    kpd, vpd = kp.npu(), vp.npu()  # npu() copies: view after, never before
    fn(kd.view(tokens, row_width), vd.view(tokens, row_width),
       kpd.view(physical, row_width), vpd.view(physical, row_width),
       slots.npu(), ks.npu(), vs.npu())
    torch.npu.synchronize()
    got_k = kpd.view(-1, row_width)[1].view(torch.uint8).cpu()
    got_v = vpd.view(-1, row_width)[1].view(torch.uint8).cpu()
    gk = gold_k.view(-1, row_width)[1].view(torch.uint8)
    gv = gold_v.view(-1, row_width)[1].view(torch.uint8)
    return (gk.tolist(), gv.tolist(), got_k.tolist(), got_v.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["r3final", "c1_minmax"])
    args = ap.parse_args()
    gk = gv = None
    rows = {}
    for var in args.variants:
        gk, gv, gk2, gv2 = run(var)
        rows[var] = (gk2, gv2)
    print(f"{'input':>8s} {'golden':>8s} " + " ".join(f"{v:>10s}" for v in args.variants))
    for idx, val in enumerate(VALUES):
        line = f"{val:8.1f} {gk[idx]:8d} "
        for var in args.variants:
            k, v = rows[var]
            mark = "" if k[idx] == gk[idx] and v[idx] == gv[idx] else "*"
            line += f" {k[idx]:4d}/{v[idx]:3d}{mark:1s}"
        print(line)
    print("(k/v bytes; * marks a mismatch against the golden)")


if __name__ == "__main__":
    sys.exit(main())
