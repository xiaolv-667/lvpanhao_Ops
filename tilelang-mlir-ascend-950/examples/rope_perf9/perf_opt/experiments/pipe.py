"""Summarize the per-block pipe breakdown (aiv_time, vec/scalar/mte2/mte3)."""
import csv, glob, json, os, sys
for d in sys.argv[1:]:
    rows = []
    for p in glob.glob(os.path.join(d, "**", "PipeUtilization*.csv"), recursive=True):
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if r.get("block_id") in (None, ""):
                    continue
                rows.append(r)
    out = {}
    if rows:
        r = rows[0]
        g = lambda k: (float(r[k]) if r.get(k) not in (None, "", "NA") else None)
        out = {"aiv_time": g("aiv_time(us)"), "vec": g("aiv_vec_time(us)"),
               "vec_r": g("aiv_vec_ratio"), "scalar": g("aiv_scalar_time(us)"),
               "scalar_r": g("aiv_scalar_ratio"), "mte2": g("aiv_mte2_time(us)"),
               "mte2_r": g("aiv_mte2_ratio"), "mte2_bw": g("aiv_mte2_active_bw(GB/s)"),
               "mte3": g("aiv_mte3_time(us)"), "mte3_r": g("aiv_mte3_ratio"),
               "mte3_bw": g("aiv_mte3_active_bw(GB/s)"), "icache": g("aiv_icache_miss_rate"),
               "cycles": g("aiv_total_cycles"), "nblocks": len(rows)}
    print(os.path.basename(d.rstrip('/')), json.dumps(out))
