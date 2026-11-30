"""Interleaved A/B runner for the Stage-1 design probes.

Protocol (the one the task requires -- same session, alternating ``A B B A``):

  * ``A`` = the deployed module the TileOPs wrapper imports
    (``perf_opt/_ssd_chunk_coupling_kernel.py``), ``B`` = one probe module;
  * both sha256 values are written into every log line, and the deployed sha is
    checked against the recorded one (``probe_common.EXPECTED_SHA``);
  * one measurement = one operator call inside
    ``msopprof --launch-count=1 --warm-up=0 --kernel-name=main
    --aic-metrics=Roofline``, reading ``Task Duration(us)`` (kernel scope,
    summed over every launch of that call), exactly the platform
    ``measurement`` protocol used by Stage 4 / the production report;
  * per workload the order is A B B A, so drift is visible as an A/B/A drift;
  * the JIT cache is warmed in-process for every (module, workload) pair before
    the capture window, so compilation never lands inside a measurement.

Usage (cwd must be ``examples/TileOPs``):

    python design_probe_ab.py --b <probe.py> --workloads wl1,wl2 --label P1
"""

import argparse
import hashlib
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import design_probe_bench as bench  # noqa: E402
import probe_common  # noqa: E402

import torch  # noqa: E402
import torch_npu  # noqa: F401,E402


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def warm(module_path, wl):
    mod = bench.load_module(module_path)
    batch, nc, q, g, n, dtype = bench.WORKLOADS[wl]
    mod._launch(batch, nc, g, q, n, dtype)
    torch.npu.synchronize()
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default=probe_common.DEPLOYED)
    ap.add_argument("--b", required=True)
    ap.add_argument("--workloads", default="wl1,wl2")
    ap.add_argument("--label", default="probe")
    ap.add_argument("--out-root", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "probe_profiles"))
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    a_path = os.path.abspath(args.a)
    b_path = os.path.abspath(args.b)
    sha_a, sha_b = sha(a_path), sha(b_path)
    print(f"[AB] label={args.label}", flush=True)
    print(f"[AB] A={a_path}\n[AB] A-SHA256={sha_a}", flush=True)
    print(f"[AB] B={b_path}\n[AB] B-SHA256={sha_b}", flush=True)
    if sha_a != probe_common.EXPECTED_SHA:
        print(f"[AB][WARN] deployed sha != recorded {probe_common.EXPECTED_SHA}", flush=True)

    os.makedirs(args.out_root, exist_ok=True)
    rows = []
    for wl in args.workloads.split(","):
        wl = wl.strip()
        if not wl:
            continue
        warm(a_path, wl)
        warm(b_path, wl)
        samples = {"A": [], "B": []}
        per_op = {}
        for i, side in enumerate("ABBA"):
            mod = a_path if side == "A" else b_path
            tag = f"ab_{args.label}_{wl}_{i}{side}"
            total, per, _out = bench.run_capture(
                mod, wl, args.out_root, tag, warmup=1,
                kernel_name=os.environ.get("AB_KERNEL_NAME", "main") or None,
                launch_count=int(os.environ.get("AB_LAUNCH_COUNT", "1")),
            )
            samples[side].append(total)
            per_op.setdefault(side, []).append(per)
            print(json.dumps({"wl": wl, "side": side, "i": i, "total_us": round(total, 3),
                              "per_op": {k: round(v, 3) for k, v in per.items()},
                              "A_sha": sha_a[:16], "B_sha": sha_b[:16]}), flush=True)
        med_a = statistics.median(samples["A"])
        med_b = statistics.median(samples["B"])
        delta = (med_b / med_a - 1.0) * 100.0
        rows.append({"wl": wl, "A_samples": samples["A"], "B_samples": samples["B"],
                     "A_median": med_a, "B_median": med_b, "delta_pct": delta,
                     "A_per_op": per_op["A"], "B_per_op": per_op["B"]})
        print(json.dumps({"wl": wl, "A_median_us": round(med_a, 3),
                          "B_median_us": round(med_b, 3),
                          "delta_pct": round(delta, 2)}), flush=True)

    print(json.dumps({"label": args.label, "A_sha256": sha_a, "B_sha256": sha_b,
                      "rows": [{k: r[k] for k in ("wl", "A_samples", "B_samples",
                                                  "A_median", "B_median", "delta_pct")}
                               for r in rows]}, indent=1), flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"label": args.label, "A_sha256": sha_a, "B_sha256": sha_b,
                       "rows": rows}, f, indent=1)


if __name__ == "__main__":
    main()
