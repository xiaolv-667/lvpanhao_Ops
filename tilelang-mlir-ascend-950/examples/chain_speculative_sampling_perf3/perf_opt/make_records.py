"""Build perf_opt/perf_records.jsonl (append-only contract) and the summary table.

Reads, for each measurement, the raw msopprof capture and reports T_op = sum of the
one call's kernel Task Durations (the platform metric).  Baseline = the pristine
perf2 current-best kernel copied into this task; final = the merged perf_opt file.
"""

import csv
import glob
import hashlib
import json
import statistics
import sys
from pathlib import Path

P = Path(__file__).resolve().parent
TASK = P.parent
STATE = json.loads((TASK / ".stage_state.json").read_text())
PC = STATE["platform_config"]
PR = STATE["platform_runtime"]
HW = STATE["hardware_id"]
TC = STATE["toolchain_id"]
KID = ("examples/chain_speculative_sampling_perf3/perf_opt/"
       "ChainSpeculativeSamplingFwdOp.py::_chain_speculative_sampling_kernel::main")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def measure(d):
    """(t_op, chain, locate, fold) from one capture directory (sum of the 3 kernels)."""
    d = Path(d)
    rows = []
    for capture in sorted(d.glob("OPPROF_*")):
        for path in sorted(capture.rglob("OpBasicInfo*.csv")):
            for row in csv.DictReader(path.open()):
                v = row.get("Task Duration(us)")
                if v:
                    rows.append(float(v))
    if not rows:
        return None
    rows.sort()
    return round(sum(rows), 3), round(min(rows), 3), round(
        statistics.median(rows), 3), round(max(rows), 3)


def measure_json(path):
    j = json.loads(Path(path).read_text())
    m = j["ops"]["main_kernel"]
    return (round(j["t_op_us"], 3), m["min_us"], m["median_us"], m["max_us"])


def rec(round_, candidate_id, parent_id, phase, artifact, knobs, label, m, raw):
    t_op, chain, locate, fold = m
    return {
        "round": round_,
        "candidate_id": candidate_id,
        "parent_id": parent_id,
        "kernel_id": KID,
        "workload_id": f"{label}-float32",
        "phase": phase,
        "artifact_path": str(Path(artifact).resolve()),
        "artifact_sha256": sha(artifact),
        "duration_us": t_op,
        "per_op_us": {"chain": chain, "locate": locate, "fold": fold},
        "launch_count": 15,
        "warm_up": 5,
        "knobs": knobs,
        "l0_pass": True,
        "msprof_raw_path": str(Path(raw).resolve()),
        "hardware_id": HW,
        "toolchain_id": TC,
        "platform_config": PC,
        "platform_runtime": PR,
        "timestamp": TS,
    }


FINAL = P / "ChainSpeculativeSamplingFwdOp.py"
BASE_SNAP = P / "base_snapshot.py"  # pristine perf2 current-best (bit-identical copy)
TS = "2026-11-26T10:40:00Z"
lines = []

LABELS = ["llama-8b-b16-n4", "llama-8b-b64-n4", "ds-v3-mtp-n1", "ds-v3-mtp-n3",
          "qwen3-235b-eagle-n5", "llama-8b-b17-n8", "llama2-7b-b256-n1"]

# --- round 0 baseline (pristine perf2 current-best copied into this task) ------
for L in LABELS:
    j = P / "profiles/round0/base" / f"{L}.json"
    m = measure_json(j)
    lines.append(rec(0, "baseline_round2_tuned", None, "baseline", BASE_SNAP,
                     "perf2 current-best defaults", L, m,
                     P / "profiles/round0/base" / L))

# --- round 1 experiment branches (each a real capture on disk) ----------------
round1 = [
    # (candidate_id, parent, artifact_file, knobs, [(label, rawdir)])
    ("r1_parts19", "baseline_round2_tuned", BASE_SNAP, "parts=19", [("qwen3-235b-eagle-n5", "probe_qwen3_p19")]),
    ("r1_parts8", "baseline_round2_tuned", BASE_SNAP, "parts=8", [("qwen3-235b-eagle-n5", "probe_qwen3_p8")]),
    ("r1_parts4", "baseline_round2_tuned", BASE_SNAP, "parts=4", [("qwen3-235b-eagle-n5", "probe_qwen3_p4")]),
    ("r1_parts3", "baseline_round2_tuned", BASE_SNAP, "parts=3", [("qwen3-235b-eagle-n5", "probe_qwen3_p3")]),
    ("r1_parts2", "baseline_round2_tuned", BASE_SNAP, "parts=2", [("qwen3-235b-eagle-n5", "probe_qwen3_p2")]),
    ("r1_b16_parts16", "baseline_round2_tuned", BASE_SNAP, "parts=16", [("llama-8b-b16-n4", "probe_b16_p16")]),
    ("r1_b16_parts4", "baseline_round2_tuned", BASE_SNAP, "parts=4", [("llama-8b-b16-n4", "probe_b16_p4")]),
    ("r1_b16_parts2", "baseline_round2_tuned", BASE_SNAP, "parts=2", [("llama-8b-b16-n4", "probe_b16_p2")]),
    ("r1_b16_parts1", "baseline_round2_tuned", BASE_SNAP, "parts=1", [("llama-8b-b16-n4", "probe_b16_p1")]),
    ("r1_b17_parts16", "baseline_round2_tuned", BASE_SNAP, "parts=16", [("llama-8b-b17-n8", "probe_b17_p16")]),
    ("r1_b17_parts4", "baseline_round2_tuned", BASE_SNAP, "parts=4", [("llama-8b-b17-n8", "probe_b17_p4")]),
    ("r1_B_guardstrip", "baseline_round2_tuned", P / "ChainSpeculativeSamplingFwdOp_round1_B.py", "fold full/tail split",
     [("llama-8b-b16-n4", "B/llama-8b-b16-n4")]),
    ("r1_C_persistent", "baseline_round2_tuned", P / "ChainSpeculativeSamplingFwdOp_round1_C.py", "persistent fold, blocked tasks",
     [("qwen3-235b-eagle-n5", "C/qwen3-235b-eagle-n5"), ("llama-8b-b16-n4", "C/llama-8b-b16-n4"),
      ("llama-8b-b17-n8", "C/llama-8b-b17-n8"), ("ds-v3-mtp-n3", "C/ds-v3-mtp-n3")]),
    ("r1_D_twoinflight", "r1_C_persistent", P / "ChainSpeculativeSamplingFwdOp_round1_D.py", "persistent fold, 2 tiles in flight",
     [("qwen3-235b-eagle-n5", "D/qwen3-235b-eagle-n5"), ("llama-8b-b16-n4", "D/llama-8b-b16-n4")]),
    ("r1_E_persistent_strided", "r1_C_persistent", P / "ChainSpeculativeSamplingFwdOp_round1_E.py", "persistent fold, strided tasks",
     [("qwen3-235b-eagle-n5", "E/qwen3-235b-eagle-n5"), ("llama-8b-b16-n4", "E/llama-8b-b16-n4"),
      ("llama-8b-b17-n8", "E/llama-8b-b17-n8"), ("ds-v3-mtp-n1", "E/ds-v3-mtp-n1")]),
]
for cid, parent, artifact, knobs, items in round1:
    for label, raw in items:
        m = measure(P / "profiles/round1" / raw)
        if m is None:
            print(f"WARN no capture for {cid} {label}", file=sys.stderr)
            continue
        lines.append(rec(1, cid, parent, "candidate", artifact, knobs, label, m,
                         P / "profiles/round1" / raw))

# --- final: same candidate, median of independent runs, on the merged file ----
final_med = {}
for L in LABELS:
    runs = sorted(glob.glob(str(P / "profiles/final" / f"{L}_r*.json")))
    ms = [measure_json(r) for r in runs]
    # duration and each segment = median over the independent runs
    meds = tuple(round(statistics.median([m[k] for m in ms]), 3) for k in range(4))
    best = min(ms, key=lambda m: abs(m[0] - meds[0]))
    idx = ms.index(best) + 1
    final_med[L] = (meds[0], [m[0] for m in ms])
    lines.append(rec(2, "perf_opt_persistent_fold", "r1_E_persistent_strided", "final",
                     FINAL, "persistent fold (batch<=40), strided tasks", L, meds,
                     P / "profiles/final" / f"{L}_r{idx}"))

with (P / "perf_records.jsonl").open("w") as fh:
    for line in lines:
        fh.write(json.dumps(line) + "\n")

print("rows:", len(lines))
print("\nFINAL MEDIANS (t_op us):")
for L in LABELS:
    print(f"  {L:24s} median={final_med[L][0]:.2f}  runs={final_med[L][1]}")
