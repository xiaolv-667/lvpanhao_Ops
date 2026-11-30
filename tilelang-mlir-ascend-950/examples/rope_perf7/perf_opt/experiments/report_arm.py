"""Run the **production report** on one kernel variant, N times, then restore.

Adjudication protocol of this task (see ``opt_log.md`` §0):

    cd examples/TileOPs
    TILEOPS_TASK_DIR=examples/rope TMPDIR=/workspace \
        /workspace/venv-ascend950/bin/python -m tileops.reporting.cli run \
            --op RoPEFwdOp --prof-mode msprof

The report is the production entry: it runs ``pytest tests/ops/test_rope.py``
(34 correctness cases, which also yield ``avg_max_abs_err``) and
``benchmarks/ops/bench_rope.py`` (7 parametrized cases, msopprof).  Each case
lands **one** msprof sample (``sample_count = 1``), so one arm = several
independent report runs and the value is their median.

The variant is installed at the production path for the duration of the run and
the previous content is restored afterwards (sha256 verified on both ends).

    python perf_opt/experiments/report_arm.py --module perf_opt/RoPEFwdOp_r7_x.py \
        --tag r7_x --reps 2
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
TASK = os.path.dirname(PERF)
REPO = os.path.dirname(os.path.dirname(TASK))
TILEOPS = os.path.join(REPO, "examples", "TileOPs")
PROD = os.path.join(TILEOPS, "tileops/kernels/rope/rope/rope_kernel/perf_opt/"
                             "_rope_positions_kernel.py")
PY = "/workspace/venv-ascend950/bin/python"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def run_report(out_dir):
    env = dict(os.environ)
    env["TILEOPS_TASK_DIR"] = os.path.join(REPO, "examples", "rope")
    env["TMPDIR"] = "/workspace"
    env.setdefault("TILELANG_CACHE_DIR", "/tmp/opencode/tl-cache-opt-rope7")
    env["ASCEND_RT_VISIBLE_DEVICES"] = env.get("ASCEND_RT_VISIBLE_DEVICES", "0")
    cmd = [PY, "-m", "tileops.reporting.cli", "run", "--op", "RoPEFwdOp",
           "--prof-mode", "msprof"]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=TILEOPS, env=env, capture_output=True, text=True)
    dt = time.time() - t0
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    run_id = None
    for line in (p.stdout + p.stderr).splitlines():
        if "report=" in line:
            run_id = line.split("report=")[1].split("/reports/tileops/")[-1].split("/")[0]
    if p.returncode != 0 or not run_id:
        return {"ok": False, "rc": p.returncode, "log": out_dir,
                "tail": (p.stdout + p.stderr)[-2000:]}
    rj = os.path.join(TILEOPS, "reports", "tileops", run_id, "run.json")
    d = json.load(open(rj))
    cases = {}
    for c in d["performance"]["cases"]:
        cases[c["label"] + "-" + c["params"]["dtype"]] = {
            "latency_us": c["latency_us"],
            "valid": c.get("profiler_valid"),
        }
    op = d["operators"][0]
    return {
        "ok": d["status"] == "passed",
        "rc": p.returncode,
        "run_id": run_id,
        "seconds": round(dt, 1),
        "status": d["status"],
        "correctness": f'{op["passed"]}/{op["cases"]}',
        "avg_max_abs_err": op["avg_max_abs_err"],
        "max_abs_err": op["max_abs_err"],
        "cases": cases,
        "log": os.path.join(out_dir, "report.log"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--keep-installed", action="store_true")
    args = ap.parse_args()

    module = os.path.abspath(args.module)
    out_dir = os.path.join(PERF, "profiles", "report", args.tag)
    os.makedirs(out_dir, exist_ok=True)

    before = sha(PROD)
    backup = os.path.join(out_dir, "production_before.py")
    shutil.copy2(PROD, backup)
    variant_sha = sha(module)
    shutil.copy2(module, PROD)
    assert sha(PROD) == variant_sha, "install mismatch"
    print(f"[install] {os.path.basename(module)} sha256={variant_sha[:12]} -> production "
          f"(was {before[:12]})", flush=True)

    results = []
    try:
        for rep in range(args.reps):
            r = run_report(os.path.join(out_dir, f"run{rep + 1}"))
            print(json.dumps({"rep": rep + 1, **{k: v for k, v in r.items()
                                                if k not in ("cases", "tail")}}), flush=True)
            results.append(r)
            if not r["ok"]:
                print(r.get("tail", ""), flush=True)
                break
    finally:
        if not args.keep_installed:
            shutil.copy2(backup, PROD)
            ok = sha(PROD) == before
            print(f"[restore] production sha256={sha(PROD)[:12]} match={ok}", flush=True)

    med = {}
    good = [r for r in results if r["ok"]]
    if good:
        labels = sorted(set().union(*[set(r["cases"]) for r in good]))
        for lab in labels:
            vals = sorted(r["cases"][lab]["latency_us"] for r in good
                          if lab in r["cases"])
            med[lab] = round(vals[len(vals) // 2], 3)
    summary = {
        "tag": args.tag,
        "module": os.path.basename(module),
        "artifact_sha256": variant_sha,
        "reps": len(results),
        "runs": [r.get("run_id") for r in results],
        "median_us": med,
        "raw": results,
        "avg_max_abs_err": good[0]["avg_max_abs_err"] if good else None,
        "correctness": good[0]["correctness"] if good else None,
    }
    with open(os.path.join(PERF, "profiles", "report", f"{args.tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in
                      ("tag", "median_us", "avg_max_abs_err", "correctness")}), flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
