"""Production report for the rope Stage-4 round 8 task (acceptance / adjudication).

Runs the installed package's report (``tileops.reporting.cli run --op RoPEFwdOp
--prof-mode msprof``) and collects per-case Task Duration(us).  Adjudication is
the median of N independent reports (each case lands one msprof sample).

    python experiments/report_prod.py --runs 2 --candidate-id baseline-r7b --tag base

The file under test is whatever the installed package currently imports
(``tileops/kernels/rope/rope/rope_kernel/perf_opt/_rope_positions_kernel.py``);
the harness never edits the package -- swapping a candidate in/out is a
separate, explicit step (see experiments/with_kernel.py).
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time

TILEOPS = "/workspace/tilelang-mlir-ascend-950/examples/TileOPs"
REPO = os.path.dirname(os.path.dirname(TILEOPS))
PERF = os.path.join(REPO, "examples/rope_perf10/perf_opt")
TASK = os.path.join(REPO, "examples/rope_perf10")
PY = "/workspace/venv-ascend950/bin/python"
PEAK = {"1.6": 1.6e12, "1.58": 1.58e12}


def run(n, tag):
    env = dict(os.environ)
    env["TILEOPS_TASK_DIR"] = TASK
    env["TMPDIR"] = "/workspace"
    env.setdefault("TILELANG_CACHE_DIR", "/tmp/opencode/tl-cache-opt-rope10")
    env["ASCEND_RT_VISIBLE_DEVICES"] = env.get("ASCEND_RT_VISIBLE_DEVICES", "0")
    t0 = time.time()
    p = subprocess.run([PY, "-m", "tileops.reporting.cli", "run", "--op", "RoPEFwdOp",
                        "--prof-mode", "msprof"], cwd=TILEOPS, env=env,
                       capture_output=True, text=True)
    logdir = os.path.join(PERF, "logs", "report")
    os.makedirs(logdir, exist_ok=True)
    with open(os.path.join(logdir, f"{tag}_run{n}.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    rid = None
    for line in (p.stdout + p.stderr).splitlines():
        if "report=" in line:
            rid = line.split("/reports/tileops/")[-1].split("/")[0]
    assert p.returncode == 0 and rid, (p.returncode, (p.stdout + p.stderr)[-3000:])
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
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--candidate-id", default="baseline-r7b")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    runs = [run(i, args.tag) for i in range(1, args.runs + 1)]
    labels = sorted(runs[0]["cases"])
    summary = {"candidate_id": args.candidate_id, "tag": args.tag,
               "runs": [r["run_id"] for r in runs], "cases": {},
               "status": [r["status"] for r in runs],
               "correctness": [r["correctness"] for r in runs],
               "avg_max_abs_err": [r["avg_max_abs_err"] for r in runs],
               "max_abs_err": [r["max_abs_err"] for r in runs]}
    print(f"{'case':38s} " + " ".join(f"{'run'+str(i+1):>9s}" for i in range(len(runs)))
          + f" {'median':>9s} {'eff TB/s':>9s} {'MBU@1.6':>8s} {'MBU@1.58':>9s}")
    for lab in labels:
        c = runs[0]["cases"][lab]
        vals = [r["cases"][lab]["t_op_us"] for r in runs]
        med = round(statistics.median(vals), 3)
        eff = c["roofline_bytes"] / (med * 1e-6)
        mbu = {k: round(eff / v * 100, 2) for k, v in PEAK.items()}
        summary["cases"][lab] = {"runs": vals, "median_us": med,
                                 "roofline_bytes": c["roofline_bytes"],
                                 "eff_tbps": round(eff / 1e12, 4), "mbu": mbu}
        print(f"{lab:38s} " + " ".join(f"{v:9.3f}" for v in vals)
              + f" {med:9.3f} {eff/1e12:9.4f} {mbu['1.6']:7.2f}% {mbu['1.58']:8.2f}%")
    print(json.dumps({k: summary[k] for k in ("runs", "status", "correctness",
                                              "avg_max_abs_err", "max_abs_err")}, indent=1))
    out = args.json or os.path.join(PERF, "profiles", f"report_{args.tag}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(summary, open(out, "w"), indent=2)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
