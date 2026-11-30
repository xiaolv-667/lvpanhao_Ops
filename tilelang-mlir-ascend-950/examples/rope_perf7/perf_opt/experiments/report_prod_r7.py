"""Two independent production reports on the **adopted** package (acceptance, round 7).

No install/restore: the file under test is the installed production kernel
(``tileops/kernels/rope/rope/rope_kernel/perf_opt/_rope_positions_kernel.py``).

    TILEOPS_TASK_DIR=…/examples/rope TMPDIR=/workspace \
        /workspace/venv-ascend950/bin/python -m tileops.reporting.cli run --op RoPEFwdOp --prof-mode msprof

Each case lands one msprof sample, so the acceptance value is the median of two
independent runs (and the pair is shown).
"""

import json
import os
import statistics
import subprocess
import sys
import time

TILEOPS = "/workspace/tilelang-mlir-ascend-950/examples/TileOPs"
REPO = os.path.dirname(os.path.dirname(TILEOPS))
PERF = os.path.join(REPO, "examples/rope_perf7/perf_opt")
PY = "/workspace/venv-ascend950/bin/python"
PEAK = {"1.6": 1.6e12, "1.58": 1.58e12}   # documented / task-prompt convention


def run(n):
    env = dict(os.environ)
    env["TILEOPS_TASK_DIR"] = os.path.join(REPO, "examples/rope")
    env["TMPDIR"] = "/workspace"
    env.setdefault("TILELANG_CACHE_DIR", "/tmp/opencode/tl-cache-opt-rope7")
    env["ASCEND_RT_VISIBLE_DEVICES"] = env.get("ASCEND_RT_VISIBLE_DEVICES", "0")
    t0 = time.time()
    p = subprocess.run([PY, "-m", "tileops.reporting.cli", "run", "--op", "RoPEFwdOp",
                        "--prof-mode", "msprof"], cwd=TILEOPS, env=env,
                       capture_output=True, text=True)
    with open(os.path.join(PERF, "logs", f"production_report_r7_run{n}.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    rid = None
    for line in (p.stdout + p.stderr).splitlines():
        if "report=" in line:
            rid = line.split("/reports/tileops/")[-1].split("/")[0]
    assert p.returncode == 0 and rid, (p.returncode, (p.stdout + p.stderr)[-2000:])
    d = json.load(open(os.path.join(TILEOPS, "reports", "tileops", rid, "run.json")))
    cases = {}
    for c in d["performance"]["cases"]:
        acc = c.get("acceptance") or {}
        cases[c["label"] + "-" + c["params"]["dtype"]] = {
            "t_op_us": c["latency_us"],
            "roofline_bytes": acc.get("roofline_bytes"),
            "eff_tbps": acc.get("achieved_tbps"),
            "profiler_valid": c.get("profiler_valid"),
        }
    op = d["operators"][0]
    return {"run_id": rid, "status": d["status"], "seconds": round(time.time() - t0, 1),
            "correctness": f'{op["passed"]}/{op["cases"]}',
            "avg_max_abs_err": op["avg_max_abs_err"], "max_abs_err": op["max_abs_err"],
            "cases": cases}


def main():
    runs = [run(1), run(2)]
    labels = sorted(runs[0]["cases"])
    summary = {"candidate_id": "r7-adopted-production", "runs": [r["run_id"] for r in runs],
               "cases": {}, "status": [r["status"] for r in runs],
               "correctness": [r["correctness"] for r in runs],
               "avg_max_abs_err": [r["avg_max_abs_err"] for r in runs],
               "max_abs_err": [r["max_abs_err"] for r in runs]}
    print(f"{'case':38s} {'run1':>9s} {'run2':>9s} {'median':>9s} {'eff TB/s':>9s} "
          f"{'MBU@1.6':>8s} {'MBU@1.58':>9s}")
    for lab in labels:
        c = runs[0]["cases"][lab]
        vals = [r["cases"][lab]["t_op_us"] for r in runs]
        med = round(statistics.median(vals), 3)
        eff = c["roofline_bytes"] / (med * 1e-6)
        mbu = {k: round(eff / v * 100, 2) for k, v in PEAK.items()}
        summary["cases"][lab] = {"runs": vals, "median_us": med,
                                 "roofline_bytes": c["roofline_bytes"],
                                 "eff_tbps": round(eff / 1e12, 4), "mbu": mbu}
        print(f"{lab:38s} {vals[0]:9.3f} {vals[1]:9.3f} {med:9.3f} "
              f"{eff/1e12:9.4f} {mbu['1.6']:7.2f}% {mbu['1.58']:8.2f}%")
    print(json.dumps({k: summary[k] for k in ("runs", "status", "correctness",
                                              "avg_max_abs_err")}, indent=1))
    out = os.path.join(PERF, "profiles/report/adoption_r7.json")
    json.dump(summary, open(out, "w"), indent=2)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
