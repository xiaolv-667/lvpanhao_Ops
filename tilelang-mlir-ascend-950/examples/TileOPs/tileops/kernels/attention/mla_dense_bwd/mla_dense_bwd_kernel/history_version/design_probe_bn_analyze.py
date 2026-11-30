"""Summarise one `msopprof` capture of `_bwd_main_kernel` (probe helper).

    python design_probe_bn_analyze.py <prof_output_dir> [<dir> ...]
"""
import csv
import glob
import json
import os
import re
import statistics
import sys


def summarize(root):
    out = {}
    basics = sorted(glob.glob(os.path.join(root, "**", "OpBasicInfo*.csv"), recursive=True))
    durs = []
    for f in basics:
        for row in csv.DictReader(open(f)):
            if row.get("Task Duration(us)"):
                durs.append(float(row["Task Duration(us)"]))
    out["task_duration_us"] = durs
    pipes = sorted(glob.glob(os.path.join(root, "**", "PipeUtilization*.csv"), recursive=True))
    if pipes:
        cube, mte1, mte2, fix, aic, bw, cube_t, mte1_t = [], [], [], [], [], [], [], []
        for f in pipes:
            for r in csv.DictReader(open(f)):
                def g(k):
                    v = r.get(k, "NA")
                    return None if v in (None, "NA", "") else float(v)
                if g("aic_cube_ratio") is None:
                    continue
                cube.append(g("aic_cube_ratio")); mte1.append(g("aic_mte1_ratio"))
                mte2.append(g("aic_mte2_ratio")); fix.append(g("aic_fixpipe_ratio"))
                aic.append(g("aic_time(us)")); bw.append(g("aic_mte1_active_bw(GB/s)"))
                cube_t.append(g("aic_cube_time(us)")); mte1_t.append(g("aic_mte1_time(us)"))
        out["blocks"] = len(aic)
        out["aic_time_mean_us"] = statistics.mean(aic)
        out["aic_time_sum_us"] = sum(aic)
        out["cube_ratio_mean"] = statistics.mean(cube)
        out["mte1_ratio_mean"] = statistics.mean(mte1)
        out["mte2_ratio_mean"] = statistics.mean(mte2)
        out["fixpipe_ratio_mean"] = statistics.mean(fix)
        out["mte1_active_bw_mean"] = statistics.mean(bw)
        out["cube_over_aic_timeweighted"] = sum(cube_t) / sum(aic)
        out["mte1_over_aic_timeweighted"] = sum(mte1_t) / sum(aic)
        out["cube_plus_mte1_timeweighted"] = (sum(cube_t) + sum(mte1_t)) / sum(aic)
    return out


def main():
    res = {}
    for d in sys.argv[1:]:
        tag = os.path.basename(d.rstrip("/"))
        res[tag] = summarize(d)
        s = res[tag]
        print(f"[{tag}] task={[round(x) for x in s['task_duration_us']]} "
              f"blocks={s.get('blocks')} cube={s.get('cube_ratio_mean'):.4f} "
              f"mte1={s.get('mte1_ratio_mean'):.4f} fix={s.get('fixpipe_ratio_mean'):.4f} "
              f"mte1_bw={s.get('mte1_active_bw_mean'):.1f}GB/s "
              f"tw(cube)={s.get('cube_over_aic_timeweighted'):.4f} "
              f"tw(mte1)={s.get('mte1_over_aic_timeweighted'):.4f} "
              f"tw(cube+mte1)={s.get('cube_plus_mte1_timeweighted'):.4f}", flush=True)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
