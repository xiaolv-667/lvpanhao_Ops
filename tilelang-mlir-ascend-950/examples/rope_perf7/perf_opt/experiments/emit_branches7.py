"""Append the round-7 **branch** rows to ``perf_opt/perf_records.jsonl`` (append-only).

Every value comes from a measurement file produced by
``experiments/bench_arm.py`` (harness = ``bench_prod.py``, msopprof Roofline with
warm_up=5 / launch_count=10, i.e. the same window as the production report) or
``experiments/report_arm.py`` (production report).  Nothing is hand-typed: the
script reads the ``median_us`` map and the referenced raw capture dirs.

    python perf_opt/experiments/emit_branches7.py
"""

import hashlib
import json
import os
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
TASK = os.path.dirname(PERF)
KERNEL_ID = ("tileops/kernels/rope/rope/rope_kernel/_rope_positions_kernel.py"
             "::_rope_positions_kernel::main")
STATE = json.load(open(os.path.join(TASK, ".stage_state.json"), encoding="utf-8"))
TS = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

# (round, candidate_id, parent_id, module, summary_json, phase, l0_pass, note)
BRANCHES = [
    (1, "r7-pre-fma", "baseline-r6-prod", "RoPEFwdOp_r7_pre_fma.py",
     "profiles/harness/h_r7_fma.json", "candidate", True,
     "vmul+vmula fusion in the 16-bit NeoX rotate; no gain (backend already "
     "contracts vmul/vsub into fma), numerically identical"),
    (1, "r7-abl-notbl", "baseline-r6-prod", "RoPEFwdOp_r7_abl_notbl.py",
     "profiles/harness/r7_abl_notbl.json", "candidate", False,
     "DIAGNOSTIC ablation: cos/sin gather replaced by constants, sizes the "
     "table-gather share (not a valid kernel)"),
    (1, "r7-s24", "baseline-r6-prod", "RoPEFwdOp_r7_s24.py",
     "profiles/harness/h_r7_s24.json", "candidate", True,
     "_STEP_PRE 16 -> 24 (nsub 2 -> 3 = _NUM_STAGES)"),
    (1, "r7-s24-gather1pass", "r7-s24", "RoPEFwdOp_r7_s24g.py",
     "profiles/harness/h_r7_s24g.json", "candidate", True,
     "one SIMT pass reads cos+sin (neutral)"),
    (1, "r7-s24-bt12", "r7-s24", "RoPEFwdOp_r7_s24bt12.py",
     "profiles/harness/h_r7_s24bt12.json", "candidate", True,
     "bt 8 -> 12 with stages 2 at step 24 (worse)"),
    (2, "r7-pat", "baseline-r6-prod", "RoPEFwdOp_r7_pat.py",
     "profiles/harness/h_r7_pat.json", "candidate", True,
     "cos/sin lane pattern built in registers (vselr + sign vector) instead of "
     "a (step x 64) scalar staging pass"),
    (2, "r7-pat-gather1pass", "r7-pat", "RoPEFwdOp_r7_patg.py",
     "profiles/harness/h_r7_patg.json", "candidate", True,
     "pattern + single-pass gather (neutral)"),
    (2, "r7-pat-s5", "r7-pat", "RoPEFwdOp_r7_pat_s5.py",
     "profiles/harness/h_r7_pat_s5.json", "candidate", True,
     "_STEP_ILV 4 -> 5 (nsub != stages)"),
    (2, "r7-pat-s6", "r7-pat", "RoPEFwdOp_r7_pat_s6.py",
     "profiles/harness/h_r7_pat_s6.json", "candidate", True,
     "_STEP_ILV 4 -> 6 (nsub 2 -> 3 = _NUM_STAGES)"),
    (2, "r7-pat-s7", "r7-pat", "RoPEFwdOp_r7_pat_s7.py",
     "profiles/harness/h_r7_pat_s7.json", "candidate", True,
     "_STEP_ILV 4 -> 7"),
    (2, "r7-pat-s8", "r7-pat", "RoPEFwdOp_r7_pat_s8.py",
     "profiles/harness/h_r7_pat_s8.json", "candidate", True,
     "_STEP_ILV 4 -> 8 (nsub 4)"),
    (2, "r7-pat-b3s9", "r7-pat", "RoPEFwdOp_r7_pat_b3s9.py",
     "profiles/harness/h_r7_pat_b3s9.json", "candidate", True,
     "gptj bt 2 -> 3, step 6 x 1.5 = 9 (nsub 3)"),
    (2, "r7-pat-b4s12", "r7-pat", "RoPEFwdOp_r7_pat_b4s12.py",
     "profiles/harness/h_r7_pat_b4s12.json", "candidate", True,
     "gptj bt 2 -> 4, step 12 (nsub 3)"),
    (2, "r7-patg-s6", "r7-pat-s6", "RoPEFwdOp_r7_patg_s6.py",
     "profiles/harness/h_r7_patg_s6.json", "candidate", True,
     "pattern + step 6 + single-pass gather"),
    (2, "r7-phi-sh18", "r7-pat", "RoPEFwdOp_r7_pat_sh18.py",
     "profiles/harness/h_r7_pat_sh18.json", "candidate", True,
     "phi bt 3 -> 6, step 9 -> 18 (nsub 3)"),
    (2, "r7-phi-sh12", "r7-pat", "RoPEFwdOp_r7_pat_sh12.py",
     "profiles/harness/h_r7_pat_sh12.json", "candidate", True,
     "phi bt 4, step 12"),
    (3, "r7-merge1", "r7-pat", "RoPEFwdOp_r7_merged1.py",
     "profiles/harness/h_m1g.json", "candidate", True,
     "pat + step6(ilv) + step24(pre) + padding-subtile guard (guard neutral)"),
    (3, "r7-merge2", "r7-merge1", "RoPEFwdOp_r7_merged2.py",
     "profiles/harness/h_r7_merged2.json", "candidate", True,
     "merge1 + step = bt*nsub invariant on the ilv/shift paths (root cause of "
     "the round-5 bt==step L0 failure)"),
    (3, "r7-phi-bt6s18", "r7-merge2", "RoPEFwdOp_r7_m2_sh18.py",
     "profiles/harness/h_r7_m2_sh18.json", "candidate", True,
     "phi one-wave tiling (56 blocks)"),
    (3, "r7-pre-b10s30", "r7-merge2", "RoPEFwdOp_r7_m2_b10s30.py",
     "profiles/harness/h_r7_m2_b10s30.json", "candidate", True,
     "prefill bt 10 / step 30"),
    (3, "r7-pre-b9s27", "r7-merge2", "RoPEFwdOp_r7_m2_b9s27.py",
     "profiles/harness/h_r7_m2_b9s27.json", "candidate", True,
     "prefill bt 9 / step 27"),
    (3, "r7-pre-b6s18", "r7-merge2", "RoPEFwdOp_r7_m2_b6s18.py",
     "profiles/harness/h_r7_m2_b6s18.json", "candidate", True,
     "prefill bt 6 / step 18"),
]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    n = 0
    with open(os.path.join(PERF, "perf_records.jsonl"), "a", encoding="utf-8") as f:
        for rnd, cid, parent, module, summary, phase, l0, note in BRANCHES:
            path = os.path.join(PERF, summary)
            if not os.path.exists(path):
                print(f"[skip] {cid}: no summary {summary}")
                continue
            s = json.load(open(path, encoding="utf-8"))
            mod = os.path.join(PERF, module)
            h = sha(mod)
            raw = ",".join(sorted({
                os.path.relpath(p, TASK) for p in
                (os.path.join(TASK, "examples/rope_perf7/perf_opt/profiles", "prod", d)
                 for d in os.listdir(os.path.join(PERF, "profiles", "prod"))
                 if d.startswith(s.get("tag", "@@") + "_"))
            })) if s.get("tag") else ""
            for wid, us in sorted(s["median_us"].items()):
                rec = {
                    "round": rnd, "candidate_id": cid, "parent_id": parent,
                    "kernel_id": KERNEL_ID, "workload_id": wid, "phase": phase,
                    "artifact_path": module, "artifact_sha256": h,
                    "duration_us": us, "l0_pass": l0,
                    "msprof_raw_path": raw,
                    "harness": s.get("harness", "production report"),
                    "timestamp": TS, "hardware_id": STATE["hardware_id"],
                    "toolchain_id": STATE["toolchain_id"],
                    "platform_config": STATE["platform_config"],
                    "platform_runtime": STATE["platform_runtime"],
                    "note": note,
                }
                f.write(json.dumps(rec, sort_keys=True) + "\n")
                n += 1
            print(f"[ok] {cid}: {len(s['median_us'])} rows sha256={h[:12]}")
    print(f"appended {n} branch rows")


if __name__ == "__main__":
    main()
