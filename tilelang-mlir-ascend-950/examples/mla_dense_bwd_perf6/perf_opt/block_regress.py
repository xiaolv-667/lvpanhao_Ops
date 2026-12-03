"""Per-block duration regression of the ``_bwd_main`` kernel (residual account).

Recomputes the account the task brief quotes:

    baseline block   : dur = a * n_it + c          (one key tile per block)
    persistent block : dur = a * N    + c_block    (N = sum of its tasks' n_it)

so the per-*task* fixed cost of the persistent kernel is ``c_block / tasks``.
Both fits read the per-block ``aiv_time(us)`` rows of the profiler's
``PipeUtilization`` CSV (the AIV is resident for the whole block), and take
``n_it = ceil(S_q/64) - max(0, (n0 - shift)//64)`` from the same formula the
collector uses.

Usage:
    python block_regress.py --profile profiles/round1/ds-v3-4k-bfloat16/base_r0 \
        --mode baseline --geo 1,4096,4096,128
    python block_regress.py --profile .../cand_r0 --mode persist --geo 1,4096,4096,128
"""

import argparse
import csv
import glob
import os
import statistics

BN, BM = 96, 64


def read_blocks(profile_dir):
    files = [f for f in glob.glob(os.path.join(profile_dir, "**", "PipeUtilization*.csv"),
                                 recursive=True) if "_bwd_main" in f]
    assert files, f"no _bwd_main PipeUtilization csv under {profile_dir}"
    per = {}
    for path in files:
        for row in csv.DictReader(open(path)):
            try:
                bid = int(row["block_id"])
            except (TypeError, ValueError):
                continue
            sub = (row.get("sub_block_id") or "")
            vals = {}
            for key in ("aiv_time(us)", "aic_time(us)", "aic_cube_time(us)",
                        "aic_mte2_time(us)", "aic_fixpipe_time(us)"):
                v = row.get(key)
                try:
                    vals[key] = float(v)
                except (TypeError, ValueError):
                    vals[key] = None
            slot = per.setdefault(bid, {})
            if sub.startswith("vector"):
                cur = slot.get("aiv")
                slot["aiv"] = vals["aiv_time(us)"] if cur is None else max(
                    cur, vals["aiv_time(us)"] or 0.0)
            else:
                for key in ("aic_time(us)", "aic_cube_time(us)", "aic_mte2_time(us)",
                            "aic_fixpipe_time(us)"):
                    if vals[key] is not None:
                        slot[key] = (slot.get(key) or 0.0) + vals[key]
    return per


def nit_of(pid, batch, heads, seq_q, seq_kv):
    ntiles = -(-seq_kv // BN)
    shift = seq_kv - seq_q
    tile = pid % (batch * ntiles)
    n0 = (tile % ntiles) * BN
    loop_st = max(0, (n0 - shift) // BM)
    loop_ed = max(-(-seq_q // BM), loop_st + 1)
    return max(0, loop_ed - loop_st)


def ols(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    a = sxy / sxx
    c = my - a * mx
    resid = [y - (a * x + c) for x, y in zip(xs, ys)]
    return a, c, statistics.stdev(resid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True)
    ap.add_argument("--mode", required=True, choices=["baseline", "persist"])
    ap.add_argument("--geo", required=True, help="batch,seq_q,seq_kv,heads")
    ap.add_argument("--cores", type=int, default=28)
    a = ap.parse_args()
    batch, seq_q, seq_kv, heads = (int(x) for x in a.geo.split(","))
    ntiles = -(-seq_kv // BN)
    grid = heads * batch * ntiles
    blocks = read_blocks(a.profile)
    xs, ys, tasks = [], [], []
    for bid, slot in sorted(blocks.items()):
        if slot.get("aiv") is None:
            continue
        if a.mode == "baseline":
            xs.append(nit_of(bid, batch, heads, seq_q, seq_kv))
            tasks.append(1)
        else:
            pids = list(range(bid, grid, a.cores))
            xs.append(sum(nit_of(p, batch, heads, seq_q, seq_kv) for p in pids))
            tasks.append(len(pids))
        ys.append(slot["aiv"])
    a_slope, c, sd = ols(xs, ys)
    total = sum(ys)
    print(f"blocks={len(ys)} mode={a.mode} grid={grid} tiles/core={grid / a.cores:.1f}")
    print(f"fit: dur = {a_slope:.4f} * x + {c:.4f}   (resid std {sd:.3f} us, "
          f"x = n_it per {'block' if a.mode == 'baseline' else 'core'})")
    if a.mode == "persist":
        per_task = c / statistics.mean(tasks)
        print(f"tasks/core = {statistics.mean(tasks):.1f} "
              f"(min {min(tasks)}, max {max(tasks)})")
        print(f"per-task fixed cost = {per_task:.3f} us "
              f"(baseline account: 6.78 us -> "
              f"{'amortised' if per_task < 6.78 else 'NOT amortised'})")
    print(f"sum aiv = {total:.1f} us, sum/28 = {total / a.cores:.1f} us")


if __name__ == "__main__":
    main()
