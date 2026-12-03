"""Interleaved A/B adjudication driver on the production report protocol.

Both arms are the **production report** (`tileops.reporting.cli run --op
RoPEFwdOp --prof-mode msprof`), run alternately (A,B,B,A,... order alternates by
pair so a monotone machine drift cannot favour one arm), each report giving one
`Task Duration(us)` sample per case.  A candidate is swapped in by copying it
over the installed kernel module and the baseline is restored at the end.

    python perf_opt/experiments/ab_prod.py --a perf_opt/RoPEFwdOp_baseline.py \
        --b perf_opt/RoPEFwdOp_r10_tg96.py --pairs 6 --filter "-k dtype6 or phi"
"""

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

REPO = "/workspace/tilelang-mlir-ascend-950"
TILEOPS = os.path.join(REPO, "examples/TileOPs")
PERF = os.path.join(REPO, "examples/rope_perf10/perf_opt")
INSTALLED = os.path.join(
    TILEOPS, "tileops/kernels/rope/rope/rope_kernel/perf_opt/_rope_positions_kernel.py")
PY = "/workspace/venv-ascend950/bin/python"


def run_report(tag, n, filt):
    env = dict(os.environ)
    env["TILEOPS_TASK_DIR"] = os.path.join(REPO, "examples/rope_perf10")
    env["TMPDIR"] = "/workspace"
    env.setdefault("TILELANG_CACHE_DIR", "/tmp/opencode/tl-cache-opt-rope10")
    env["ASCEND_RT_VISIBLE_DEVICES"] = env.get("ASCEND_RT_VISIBLE_DEVICES", "0")
    cmd = [PY, "-m", "tileops.reporting.cli", "run", "--op", "RoPEFwdOp",
           "--prof-mode", "msprof"]
    if filt:
        cmd += ["--pytest-arg", filt]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=TILEOPS, env=env, capture_output=True, text=True)
    logdir = os.path.join(PERF, "logs", "report")
    os.makedirs(logdir, exist_ok=True)
    with open(os.path.join(logdir, f"{tag}_{n}.log"), "w") as f:
        f.write(p.stdout + "\n--- stderr ---\n" + p.stderr)
    rid = None
    for line in (p.stdout + p.stderr).splitlines():
        if "report=" in line:
            rid = line.split("/reports/tileops/")[-1].split("/")[0]
    assert p.returncode == 0 and rid, (p.returncode, (p.stdout + p.stderr)[-3000:])
    d = json.load(open(os.path.join(TILEOPS, "reports", "tileops", rid, "run.json")))
    op = d["operators"][0]
    cases = {c["label"] + "-" + c["params"]["dtype"]: c["latency_us"]
             for c in d["performance"]["cases"]}
    return {"run_id": rid, "status": d["status"], "cases": cases,
            "passed": op["passed"], "ncase": op["cases"],
            "avg_max_abs_err": op["avg_max_abs_err"], "max_abs_err": op["max_abs_err"],
            "seconds": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--filter", default="-k dtype6 or phi")
    ap.add_argument("--tag", default="ab")
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-restore", action="store_true")
    args = ap.parse_args()
    a = os.path.abspath(os.path.join(REPO, args.a))
    b = os.path.abspath(os.path.join(REPO, args.b))
    backup = args.filter
    del backup
    orig = None
    if os.path.exists(INSTALLED):
        orig = open(INSTALLED).read()

    out = {"a": os.path.basename(a), "b": os.path.basename(b), "pairs": args.pairs,
           "filter": args.filter, "runs": [], "meta": []}
    try:
        for i in range(1, args.pairs + 1):
            order = (("a", a), ("b", b)) if i % 2 else (("b", b), ("a", a))
            for arm, path in order:
                shutil.copyfile(path, INSTALLED)
                r = run_report(f"{args.tag}_{arm}", i, args.filter)
                r["arm"] = arm
                r["pair"] = i
                out["runs"].append(r)
                print(json.dumps({"pair": i, "arm": arm, "cases": r["cases"],
                                  "passed": f'{r["passed"]}/{r["ncase"]}',
                                  "max_abs_err": r["max_abs_err"],
                                  "s": r["seconds"]}), flush=True)
    finally:
        if orig is not None and not args.no_restore:
            open(INSTALLED, "w").write(orig)

    labels = sorted(out["runs"][0]["cases"])
    print()
    for arm in ("a", "b"):
        vals = [r["cases"][labels[0]] for r in out["runs"] if r["arm"] == arm]
        print(f"{arm} ({out[arm]}): n={len(vals)} median={statistics.median(vals):.3f} "
              f"min={min(vals):.3f} max={max(vals):.3f} vals={[round(v,3) for v in vals]}")
    pairs = []
    for i in range(1, args.pairs + 1):
        ra = [r for r in out["runs"] if r["arm"] == "a" and r["pair"] == i][0]
        rb = [r for r in out["runs"] if r["arm"] == "b" and r["pair"] == i][0]
        pairs.append((ra["cases"][labels[0]], rb["cases"][labels[0]]))
    diffs = [bb - aa for aa, bb in pairs]
    ma, mb = statistics.median([p[0] for p in pairs]), statistics.median([p[1] for p in pairs])
    out["summary"] = {"case": labels[0], "a_median": round(ma, 3), "b_median": round(mb, 3),
                      "delta_us": round(mb - ma, 3),
                      "delta_pct": round((mb - ma) / ma * 100, 2),
                      "paired_diffs": [round(d, 3) for d in diffs],
                      "b_faster_pairs": sum(1 for d in diffs if d < 0),
                      "pairs": pairs}
    print(json.dumps(out["summary"]))
    path = args.json or os.path.join(PERF, "profiles", f"ab_{args.tag}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(out, open(path, "w"), indent=2)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
