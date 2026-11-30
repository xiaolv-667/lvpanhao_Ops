"""Locate the mismatching rows of one variant (byte-exact diff against the golden).

Reports, for each mismatching destination row, its slot, the source row that
holds the correct data, and the block / sub-tile it belongs to -- enough to tell
a race (varies per run) from a systematic defect (fixed set of rows).

    python perf_opt/experiments/diag_mismatch.py --variant pipe_s8 \
        --workload qwen3-235b-fp8-bfloat16-float8_e4m3fn --rows 80 --sub 8
"""

import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PERF_OPT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import bench_one  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--workload", required=True)
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--sub", type=int, default=8)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--via-write", action="store_true")
    ap.add_argument("--via-runcase", action="store_true")
    args = ap.parse_args()

    path = os.path.join(PERF_OPT, f"PagedKVCacheWriteFwdOp_{args.variant}.py")
    mod = bench_one.load_module(path)
    g = bench_one.geometry(args.workload)
    dev = "npu"
    # same inputs as the module's own run_case (that is the failing gate)
    t, hk, dm = g["tokens"], g["heads_kv"], g["dim"]
    numel = g["num_pages"] * g["page_size"]
    quant = g["cache_dtype"] == "float8_e4m3fn"
    k = mod._randn((t, hk, dm), g["dtype"], 0)
    v = mod._randn((t, hk, dm), g["dtype"], 1)
    pool = (g["num_pages"], g["page_size"], hk, dm)
    kp = mod._randn(pool, g["cache_dtype"], 2)
    vp = mod._randn(pool, g["cache_dtype"], 3)
    slots = mod._distinct_slots(t, numel, 0)
    ks = torch.tensor([1.25], dtype=torch.float32) if quant else None
    vs = torch.tensor([0.75], dtype=torch.float32) if quant else None
    k = k.view(t, hk * dm); v = v.view(t, hk * dm)
    kp = kp.view(numel, hk * dm); vp = vp.view(numel, hk * dm)
    pool4 = (g["num_pages"], g["page_size"], hk, dm)
    k4, v4 = k.view(g["tokens"], hk, dm), v.view(g["tokens"], hk, dm)
    gold_k, gold_v = mod.golden_paged_cache_write(
        k4, v4, kp.view(pool4), vp.view(pool4), slots, ks, vs
    )
    dk, dv = k.to(dev), v.to(dev)
    dslots = slots.to(dev)
    dks = None if ks is None else ks.to(dev)
    dvs = None if vs is None else vs.to(dev)
    rows = args.rows or mod.pick_config(
        g["tokens"], g["heads_kv"], g["dim"], g["num_pages"] * g["page_size"],
        g["dtype"], g["cache_dtype"])[0]
    row_width = g["heads_kv"] * g["dim"]
    physical = g["num_pages"] * g["page_size"]
    fn = mod._paged_cache_write_kernel(
        g["heads_kv"], g["dim"], physical, g["dtype"], g["cache_dtype"]
    )(rows, row_width)

    def launch(dkp, dvp):
        """Exactly the module's own _write() path (views of 4-D pool tensors)."""
        mod._write(
            k.view(g["tokens"], hk, dm).to(dev), v.view(g["tokens"], hk, dm).to(dev),
            dkp.view(pool4), dvp.view(pool4), slots.to(dev),
            None if ks is None else ks.to(dev), None if vs is None else vs.to(dev),
            rows, row_width,
        )
    args_list = [dk.view(-1, row_width), dv.view(-1, row_width),
                 torch.zeros_like(kp).view(physical, row_width).to(dev),
                 torch.zeros_like(vp).view(physical, row_width).to(dev), dslots]
    if dks is not None:
        args_list += [dks, dvs]
    if args.via_runcase:
        ok = mod.run_case(
            level="diag", name="runcase", tokens=t, heads_kv=hk, dim=dm,
            num_pages=g["num_pages"], page_size=g["page_size"],
            in_dtype=g["dtype"], cache_dtype=g["cache_dtype"],
            k_scale=1.25 if quant else None, v_scale=0.75 if quant else None,
            block_rows=rows, block_cols=row_width,
        )
        print(f"run_case -> {'PASS' if ok else 'FAIL'}")
    prev = None
    for run in range(args.runs):
        dkp = kp.to(dev).view(physical, row_width)
        dvp = vp.to(dev).view(physical, row_width)
        args_list[2] = dkp
        args_list[3] = dvp
        if args.via_write:
            launch(dkp, dvp)
        else:
            fn(*args_list)
        torch.npu.synchronize()
        gk = gold_k.view(physical, row_width).to(dev)
        bad = (dkp.view(torch.uint8) != gk.contiguous().view(torch.uint8)).any(dim=1)
        idx = bad.nonzero().squeeze(1)
        print(f"run{run}: {int(bad.sum())} of {physical} pool rows differ")
        if idx.numel():
            slot_to_src = {int(s): i for i, s in enumerate(slots.tolist()) if s >= 0}
            first = idx[:8].tolist()
            desc = []
            for s in first:
                src = slot_to_src.get(int(s), -1)
                desc.append(f"slot={s}(src_row={src}, blk={src // rows if src >= 0 else -1},"
                            f" sub={(src % rows) // args.sub if src >= 0 else -1},"
                            f" i_in_sub={src % args.sub if src >= 0 else -1})")
            print("  first differing rows:", "; ".join(desc))
            srcs = [slot_to_src[int(s)] for s in idx.tolist() if int(s) in slot_to_src]
            blocks = sorted({s // rows for s in srcs})
            subs = sorted({(s % rows) // args.sub for s in srcs})
            iis = sorted({s % args.sub for s in srcs})
            print(f"  differing blocks={blocks[:12]} ({len(blocks)} total)")
            print(f"  sub-tiles={subs[:12]} row-in-sub={iis}")
            key = tuple(sorted(idx.tolist()[:200]))
            if prev is not None:
                print(f"  same-as-previous-run prefix: {key == prev}")
            prev = key
    return 0


if __name__ == "__main__":
    sys.exit(main())
