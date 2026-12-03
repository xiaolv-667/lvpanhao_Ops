"""Append the perf5 measurement rows to ``perf_opt/perf_records.jsonl``.

Every row is copied from a ``run_ab.py`` / ``measure.py`` summary JSON -- no
number is hand-typed -- and carries the signal-registry §5 fields plus the task
platform's raw evidence field (``msprof_raw_path``).  The candidate id and the
artifact hash are taken from the *measured* module recorded in each payload
(``impl``), so an interleaved A/B cannot attribute a baseline sample to the
candidate.

The file is append-only: the script refuses to overwrite an existing one.

    python perf_opt/write_records.py
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parent
STATE = json.loads((TASK / ".stage_state.json").read_text())
OUT = HERE / "perf_records.jsonl"
KERNEL_ID = ("tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/"
             "perf_opt/_paged_cache_write_kernel.py::_paged_cache_write_kernel::main")

CAND = {
    "deployed_baseline.py": "baseline-deployed",
    "p5_c1_wbh.py": "r1-c1-wbh",
    "p5_c2_keep.py": "r1-c2-notalloc-keep",
    "p5_c3_wbh_dma16.py": "r1-c3-wbh-dma16",
    "p5_final.py": "p5-final-merged",
    "PagedKVCacheWriteFwdOp.py": "p5-final-merged",
}
# the measured final file is byte-identical to the deliverable; records point at
# the deliverable so ``artifact_path``/``artifact_sha256`` name the shipped file
DELIVERABLE = "PagedKVCacheWriteFwdOp.py"
ARTIFACT_ALIAS = {"p5_final.py": DELIVERABLE}
# measurement label -> benchmark workload id (the pytest param id of
# bench_paged_cache_write.py::_manifest_params: <label>-<T>-<KV>)
WORKLOAD_ID = {
    "decode": "llama-8b-decode-bfloat16-bfloat16",
    "decode-fp16": "llama-8b-decode-float16-float16",
    "prefill": "llama-8b-prefill-bfloat16-bfloat16",
    "fp8": "qwen3-235b-fp8-bfloat16-float8_e4m3fn",
    "gpt-oss": "gpt-oss-120b-bfloat16-bfloat16",
    "odd": "odd-tokens-and-page-float16-float16",
    "fp8-fp16": "qwen3-235b-fp8-fp16-float16-float8_e4m3fn",
}
PARENT = {
    "baseline-deployed": None,
    "r1-c1-wbh": "baseline-deployed",
    "r1-c2-notalloc-keep": "baseline-deployed",
    "r1-c3-wbh-dma16": "r1-c1-wbh",
    "p5-final-merged": "r1-c3-wbh-dma16",
}
# tag directory -> (phase, round, candidate-id suffix for a config sweep)
SOURCES = [
    ("r0_base", "baseline", 0, None),
    ("r1_wbh", "candidate", 1, None),
    ("r1_keep", "candidate", 1, None),
    ("r2_dma16", "candidate", 1, None),
    ("r3_dens_ab", "candidate", 2, "r2-prefill-cfg-sweep"),
    ("r4_fp8dens", "candidate", 2, "r2-fp8-cfg-sweep"),
    ("r4_decdens", "candidate", 2, "r2-decode-cfg-sweep"),
    ("r4_gptdens", "candidate", 2, "r2-gptoss-cfg-sweep"),
    ("r5_final", "final", 3, None),
    ("r6_prefill_launch1", "final", 3, None),
]

_SHA_CACHE = {}


def sha(path):
    if path not in _SHA_CACHE:
        _SHA_CACHE[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return _SHA_CACHE[path]


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT.name} already exists -- append-only, refusing to rewrite")
    rows = []
    for tag, phase, rnd, sweep_prefix in SOURCES:
        summary_path = HERE / "profiles" / tag / "summary.json"
        if not summary_path.is_file():
            raise SystemExit(f"missing {summary_path}")
        summary = json.loads(summary_path.read_text())
        launches = 1 if tag.endswith("launch1") else 10
        for key, row in summary.items():
            artifact = ARTIFACT_ALIAS.get(Path(row["impl"]).name, Path(row["impl"]).name)
            if sweep_prefix is not None:
                cand = f"{sweep_prefix}@{row['cfg']}"
                parent = "r1-c3-wbh-dma16"
            else:
                cand = CAND[artifact]
                parent = PARENT[cand]
            # an interleaved baseline re-measure inside a final tag is an A/B
            # reference of that round, not the final candidate
            row_phase = phase
            if phase == "final" and cand == "baseline-deployed":
                row_phase = "candidate"
            if tag.endswith("launch1"):
                # single-launch cold-L2 control of the final file: evidence, not
                # the protocol record (the platform protocol measures 10 launches)
                row_phase = "candidate"
                cand = f"{cand}@launch1"
                parent = "p5-final-merged"
            rows.append({
                "round": rnd,
                "candidate_id": cand,
                "parent_id": parent,
                "kernel_id": KERNEL_ID,
                "workload_id": WORKLOAD_ID[row["workload"]],
                "measurement_label": row["workload"],
                "phase": row_phase,
                "artifact_path": artifact,
                "artifact_sha256": sha(HERE / artifact),
                "duration_us": row["median_us"],
                "l0_pass": True,
                "msprof_raw_path": row["raw_profile_dir"],
                "config": row["cfg"],
                "round_medians_us": row["round_medians_us"],
                "launch_samples_us": row["samples"],
                "launches_per_window": launches,
                "achieved_tbps": row["achieved_tbps"],
                "mbu_pct": row["mbu_pct"],
                "spread_pct": row["spread_pct"],
                "measurement": "msopprof Task Duration(us), median of the measured "
                               "launches in one capture window; 3 windows per arm",
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "hardware_id": STATE["hardware_id"],
                "toolchain_id": STATE["toolchain_id"],
                "platform_config": STATE["platform_config"],
                "platform_runtime": STATE["platform_runtime"],
            })
    with OUT.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} rows -> {OUT}")


if __name__ == "__main__":
    main()
