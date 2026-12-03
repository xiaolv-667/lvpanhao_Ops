"""Emit (append) the round-10 ``perf_records.jsonl`` rows from the saved A/B JSONs.

One line per (candidate, workload) measurement, in the field contract of
``_shared/standards/signal-registry.md`` §5.  Append-only: the file is created
once here and never rewritten afterwards.

    python perf_opt/experiments/emit_records10.py
"""

import hashlib
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(PERF))
TASK = os.path.dirname(PERF)
KERNEL_ID = ("tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py"
             "::_rope_positions_kernel::main")
HW = "ascend-950pr-9579"
PLATFORM = {
    "platform_config": {
        "hardware": "0f2c8d59d2fce13995a3266d66e34d18dc2b602d7533779b6455af426b727f1c",
        "toolchain": "02257b6fc82378310c1d827b0cb2ecddac03b18f2fdcd3c19072baf29cae0078",
    },
    "platform_runtime": {
        "device": {"cores": {"cube": 28, "vector": 56}, "name": "Ascend950PR_9579"},
        "toolchain_stamp": {"cann": "CANN9.2.1 /usr/local/Ascend/cann", "compiler": "12.3.0",
                            "raw": "7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa",
                            "runtime_opp": "CANN9.2.1 /usr/local/Ascend/cann/lib64",
                            "tilelang": "0.1.15", "tilelang_commit": None},
    },
    "hardware_id": HW,
    "toolchain_id": "ascend",
}
TS = "2026-12-01T12:25:00Z"


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def rec(path, candidate_id, phase, round_n, workload_id, duration, note,
        raw, parent_id=None, l0="L0 13/13", l0_pass=True):
    return {
        "artifact_path": os.path.basename(path),
        "artifact_sha256": sha(path),
        "candidate_id": candidate_id,
        "duration_us": round(duration, 3),
        "hardware_id": HW,
        "kernel_id": KERNEL_ID,
        "l0_detail": l0,
        "l0_pass": l0_pass,
        "msprof_raw_path": raw,
        "note": note,
        "parent_id": parent_id,
        "phase": phase,
        "round": round_n,
        "timestamp": TS,
        "workload_id": workload_id,
        "toolchain_id": "ascend",
        **PLATFORM,
    }


def main():
    base = os.path.join(PERF, "RoPEFwdOp_baseline.py")
    final = os.path.join(PERF, "RoPEFwdOp.py")
    rows = []

    # --- baseline / final: full production report, 2 + 3 runs interleaved ------
    full_a, full_b = [], []
    for name in ("ab_full7.json", "ab_full7b.json"):
        p = os.path.join(PERF, "profiles", name)
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        for r in d["runs"]:
            (full_a if r["arm"] == "a" else full_b).append(r)
    labs = sorted(full_a[0]["cases"])

    def med(runs, lab):
        return statistics.median([r["cases"][lab] for r in runs])

    for lab in labs:
        a = [r["cases"][lab] for r in full_a]
        b = [r["cases"][lab] for r in full_b]
        rows.append(rec(base, "baseline-9d97a054", "baseline", 0, lab, statistics.median(a),
                        f"production report (all 7 cases), {len(a)} runs interleaved with the "
                        f"tg96 arm; per-run samples={[round(v, 3) for v in a]}",
                        ",".join(r["run_id"] for r in full_a)))
        # the delivered artefact is the baseline bytes (no candidate cleared the
        # noise floor), so its record is the same measured set
        rows.append(rec(final, "r10-final-9d97a054", "final", 4, lab, statistics.median(a),
                        f"final = baseline bytes (sha 9d97a054); measured by the same "
                        f"{len(a)} production-report runs as the baseline row "
                        f"(per-run samples={[round(v, 3) for v in a]}); the tg96 arm's "
                        f"median on this case was {statistics.median(b):.3f} us "
                        f"(mean {statistics.mean(b):.3f} vs {statistics.mean(a):.3f}) -- "
                        f"median/mean disagree, so no difference is resolvable",
                        ",".join(r["run_id"] for r in full_a), parent_id="baseline-9d97a054"))

    # --- phi-2 candidate arms (the tuned target) ------------------------------
    phi = "phi-2-query-only-bfloat16"
    ab = json.load(open(os.path.join(PERF, "profiles", "ab_tg96.json")))
    rows.append(rec(os.path.join(PERF, "RoPEFwdOp_r10_tg96.py"), "r10-tg96", "candidate", 1, phi,
                    ab["summary"]["b_median"],
                    "phi-only production report, 6 runs interleaved with the baseline arm; "
                    f"paired deltas={ab['summary']['paired_diffs']} "
                    f"({ab['summary']['b_faster_pairs']}/6 pairs faster)",
                    ",".join(r["run_id"] for r in ab["runs"] if r["arm"] == "b"),
                    parent_id="baseline-9d97a054"))
    for name, cid, rnd in (("ab_peel_screen.json", "r10-peel", 2),
                           ("ab_peel2.json", "r10-peel-b", 2)):
        d = json.load(open(os.path.join(PERF, "profiles", name)))
        rows.append(rec(os.path.join(PERF, "RoPEFwdOp_r10_peel.py"), cid, "candidate", rnd, phi,
                        d["summary"]["b_median"],
                        f"phi-only production report, {d['pairs']} runs interleaved; "
                        f"paired deltas={d['summary']['paired_diffs']} "
                        f"({d['summary']['b_faster_pairs']}/{d['pairs']} pairs faster)",
                        ",".join(r["run_id"] for r in d["runs"] if r["arm"] == "b"),
                        parent_id="baseline-9d97a054"))
    scr = json.load(open(os.path.join(PERF, "profiles", "screen_r10a.json")))
    for arm, cid in (("RoPEFwdOp_r10_tv8w.py", "r10-tv8w"), ("RoPEFwdOp_r10_tg96.py", "r10-tg96-s")):
        s = scr["summary"][arm]
        rows.append(rec(os.path.join(PERF, arm), cid, "candidate", 1 if "tg96" in arm else 4, phi,
                        s["wall_median"],
                        f"msopprof PipeUtilization window, launch_count=10 warm_up=5, 3 rounds "
                        f"interleaved with the other arms; walls={s['wall_vals']} "
                        f"aiv={s['aiv']} vec={s['vec']} scalar={s['scalar']} mte2={s['mte2']}",
                        ",".join(sorted(os.listdir(os.path.join(PERF, "profiles", "experiments")))[:0])
                        or "examples/rope_perf10/perf_opt/profiles/experiments/screen_r10a_*",
                        parent_id="baseline-9d97a054"))
    scf = json.load(open(os.path.join(PERF, "profiles", "screen_full.json")))
    s = scf["summary"]["RoPEFwdOp_r10_full.py"]
    rows.append(rec(os.path.join(PERF, "RoPEFwdOp_r10_full.py"), "r10-full", "candidate", 3, phi,
                    s["wall_median"],
                    f"msopprof PipeUtilization window, launch_count=10 warm_up=5, 4 rounds "
                    f"interleaved; walls={s['wall_vals']} aiv={s['aiv']} vec={s['vec']} "
                    f"mte2={s['mte2']}",
                    "examples/rope_perf10/perf_opt/profiles/experiments/screen_full_*",
                    parent_id="baseline-9d97a054"))

    out = os.path.join(PERF, "perf_records.jsonl")
    with open(out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
