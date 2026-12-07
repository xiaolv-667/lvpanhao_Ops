"""P0-b accounting: persistent 28-block grid vs grid=tiles, per core.

Reads two ``collect.py`` capture directories (``--base``/``--cand``) and prints
the per-core account of the AIC MTE2 stream:

* bytes and instruction counts (GM->L1 / HBM), to separate "more traffic" from
  "same traffic, lower achieved bandwidth";
* the L2 read classes (close hit / victim / far hit / miss), which is the only
  counter set that changed;
* the per-iteration price (bytes/iteration and MTE2 us/iteration), because a
  per-tile *prologue* effect and a *steady-state* effect differ by whether the
  delta is inside the iteration stream.

    python p0b_account.py --base profiles/p0b/base --cand profiles/p0b/cand \
        --base-json .../base.json --cand-json .../cand.json
"""

import argparse
import csv
import glob
from pathlib import Path

OP = "_bwd_main_kernel"
CORES = 28


def rows(directory, metric):
    out = []
    for path in glob.glob(f"{directory}/**/{OP}/*/{metric}_*.csv", recursive=True):
        out += list(csv.DictReader(open(path)))
    return out


def sums(directory, metric, keys):
    rr = rows(directory, metric)
    total = {key: 0.0 for key in keys}
    for row in rr:
        for key in keys:
            try:
                total[key] += float(row[key])
            except (TypeError, ValueError):
                pass
    return total, len(rr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", required=True)
    ap.add_argument("--iterations", type=int, required=True)
    args = ap.parse_args()
    mem = ["GM_to_L1_datas(KB)", "read_main_memory_datas(KB)",
           "write_main_memory_datas(KB)", "aic_mte2_instructions"]
    pipe = ["aic_mte2_time(us)", "aic_cube_time(us)", "aic_scalar_time(us)",
            "aic_mte1_time(us)", "aic_fixpipe_time(us)", "aic_time(us)",
            "aiv_time(us)", "aic_icache_miss_rate"]
    l2 = ["aic_read_close_hit", "aic_read_close_victim", "aic_read_close_miss",
          "aic_read_far_hit", "aic_read_far_miss"]
    b, nb = sums(args.base, "Memory", mem)
    c, nc = sums(args.cand, "Memory", mem)
    bp, _ = sums(args.base, "PipeUtilization", pipe)
    cp, _ = sums(args.cand, "PipeUtilization", pipe)
    b.update(bp)
    c.update(cp)
    b2, _ = sums(args.base, "L2Cache", l2)
    c2, _ = sums(args.cand, "L2Cache", l2)
    it_per_core = args.iterations / CORES
    print(f"blocks base={nb} cand={nc}; iterations/core={it_per_core:.0f}")
    print(f"{'metric':30s} {'base':>16s} {'cand':>16s} {'delta':>10s}  {'per-core base/cand'}")
    for key in mem:
        dv = (c[key] - b[key]) / b[key] * 100 if b[key] else 0.0
        print(f"{key:30s} {b[key]:16.3f} {c[key]:16.3f} {dv:+9.2f}%  "
              f"{b[key] / CORES:14.1f}/{c[key] / CORES:.1f}")
    tot_b = sum(b2.values())
    tot_c = sum(c2.values())
    print(f"{'L2 read requests':30s} {tot_b:16.0f} {tot_c:16.0f} "
          f"{(tot_c - tot_b) / tot_b * 100:+9.2f}%")
    for key in l2:
        share_b = b2[key] / tot_b * 100 if tot_b else 0.0
        share_c = c2[key] / tot_c * 100 if tot_c else 0.0
        print(f"  {key:28s} {b2[key]:16.0f} {c2[key]:16.0f} "
              f"{share_c - share_b:+8.2f}pp  ({share_b:.2f}% -> {share_c:.2f}%)")
    # both sums are over all 28 cores and ``iterations`` is the global count, so
    # these ratios are already per-core (one core's iteration stream).
    bytes_iter = b["GM_to_L1_datas(KB)"] * 1024 / args.iterations
    us_iter_b = b["aic_mte2_time(us)"] / args.iterations
    us_iter_c = c["aic_mte2_time(us)"] / args.iterations
    print(f"\nbytes/iteration (all {CORES} cores) = {bytes_iter:.1f} B")
    print(f"AIC MTE2 us/iteration (per core)    = {us_iter_b:.4f} -> {us_iter_c:.4f} "
          f"({(us_iter_c - us_iter_b) / us_iter_b * 100:+.2f}%)")
    bw_b = bytes_iter / (us_iter_b * 1e-6) / 1e9
    bw_c = bytes_iter / (us_iter_c * 1e-6) / 1e9
    print(f"achieved MTE2 bandwidth per core    = {bw_b:.1f} -> {bw_c:.1f} GB/s")
    extra = c["aic_mte2_time(us)"] - b["aic_mte2_time(us)"]
    print(f"extra MTE2 time per core            = {extra / CORES / 1000:.3f} ms")


if __name__ == "__main__":
    main()
