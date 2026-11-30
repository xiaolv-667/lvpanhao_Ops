import json, sys, csv, glob, os
RUNS = [
 ("base_1127", "20261127_103123_687414_MLADenseBwdOp"),
 ("v5_run1", "20261129_150519_586338_MLADenseBwdOp"),
 ("v5_run2", "20261129_151029_929592_MLADenseBwdOp"),
 ("ab_base", "20261129_151337_595658_MLADenseBwdOp"),
]
extra = sys.argv[1:]
for i in range(0, len(extra), 2):
    RUNS.append((extra[i], extra[i+1]))
root = "/workspace/tilelang-mlir-ascend-950/examples/TileOPs/reports/tileops"
ORDER = ["ds-v3-b2-8k", "ds-v3-4k", "ds-v3-4k", "kimi-k2-8k", "ds-v2-lite-3k"]
data = {}
for name, rid in RUNS:
    d = json.load(open(f"{root}/{rid}/run.json"))
    rows = {}
    for c in d["performance"]["cases"]:
        art = c.get("artifact_dir"); cube=None
        if art and os.path.isdir(art):
            cands = sorted(glob.glob(os.path.join(art,'**','_bwd_main_kernel','*','ArithmeticUtilization_*.csv'), recursive=True))
            if cands:
                r = dict(zip(*list(csv.reader(open(cands[0])))[:2]))
                cube = r.get('aic_cube_ratio')
        key = (c["label"], c["params"]["dtype"])
        rows[key] = dict(t=c["acceptance"]["t_op_us"], mfu=c["acceptance"]["value"],
                         cube=float(cube) if cube not in (None,"NA") else None,
                         bd=c["msprof"]["t_op_breakdown"], status=d["status"],
                         corr=d["summary"]["correctness_passed"], bench=d["summary"]["benchmark_passed"])
    data[name] = rows
keys = list(data[RUNS[0][0]].keys())
hdr = "| case | dtype | " + " | ".join(n for n,_ in RUNS) + " |"
print(hdr); print("|" + "---|"*(len(RUNS)+2))
for k in keys:
    cells=[]
    for n,_ in RUNS:
        r = data[n][k]
        cells.append(f"{r['t']:.0f} / {r['mfu']:.2f}% / {r['cube']:.3f}")
    print(f"| {k[0]} | {k[1]} | " + " | ".join(cells) + " |")
print()
for k in keys:
    b = data["base_1127"][k]; v = data["v5_run1"][k]; v2=data["v5_run2"][k]; ab=data["ab_base"][k]
    print(f"{k[0]:12s} {k[1]:9s} v5_med={sorted([v['t'],v2['t']])[0]:.0f}/{sorted([v['t'],v2['t']])[1]:.0f} "
          f"vs 1127 {(v['t']/b['t']-1)*100:+.1f}% | vs A/B {(sorted([v['t'],v2['t']])[0]/ab['t']-1)*100:+.1f}% | "
          f"A/B vs 1127 {(ab['t']/b['t']-1)*100:+.2f}%")
print()
for k in keys:
    for n,_ in RUNS:
        bd = data[n][k]['bd']
        print(f"{n:9s} {k[0]:12s} main={bd['_bwd_main_kernel']:9.1f} delta={bd['_delta_main_kernel']:6.1f} land={bd['_dq_land_main_kernel']:7.1f} zeros={bd['ZerosLike_4_BYTES_high_performance_1']:6.1f}")
