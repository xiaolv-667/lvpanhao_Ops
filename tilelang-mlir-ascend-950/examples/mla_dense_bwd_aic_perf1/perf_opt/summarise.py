"""Pipe summary of one profile folder (analysis helper, no device use).

    python perf_opt/summarise.py profiles/final
"""
import json, sys
from pathlib import Path

for d in sys.argv[1:]:
    print(f"== {d}")
    for f in sorted(Path(d).glob("*.json")):
        if "_r" in f.stem:
            continue
        p = json.loads(f.read_text())
        if "case" not in p:
            continue
        c = p.get("pipe", {}).get("cube", {})
        v = p.get("pipe", {}).get("vector", {})
        main = p.get("median_main_us") or p.get("main_us")
        print(f"{p['case']:24s} T_op={p.get('median_us', p.get('task_duration_us')):9.1f} "
              f"main={main:9.1f} us/it={p.get('us_per_iteration', 0):.4f} "
              f"cube={c.get('aic_cube_share', 0):.3f} mte1={c.get('aic_mte1_share', 0):.3f} "
              f"mte2={c.get('aic_mte2_share', 0):.3f} fix={c.get('aic_fixpipe_share', 0):.3f} "
              f"scal={c.get('aic_scalar_share', 0):.3f} | aiv vec={v.get('aiv_vec_share', 0):.3f} "
              f"mte2={v.get('aiv_mte2_share', 0):.3f} mte3={v.get('aiv_mte3_share', 0):.3f}")
