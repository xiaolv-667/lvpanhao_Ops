"""Interleaved A/B/B/A runner for one kernel variant (drift-cancelling protocol).

The machine drifts by a few percent between captures (observed: the same
persistent artifact measured 42.07 / 42.55 / 42.89 us in one window and
42.36 / 44.39 / 45.75 us twenty minutes later).  Comparing a candidate's
median against a baseline's median from a different window therefore mixes the
effect with the drift, so every reported delta here comes from one A B B A
sequence inside a single session:

  * ``A`` = the module the TileOPs wrapper imports (read-only baseline),
    ``B`` = the candidate module; both sha256 values are printed and stored;
  * one sample = one operator call inside the platform capture
    (``msopprof --launch-count=1 --warm-up=0 --kernel-name=main``,
    ``Task Duration(us)``), i.e. exactly the Stage 4 / production protocol;
  * the JIT cache is warmed for both modules before the window.

Usage (cwd must be ``examples/TileOPs``):

    python ab_runner.py --a <baseline.py> --b <candidate.py> --workloads wl2,wl3 --label r1
"""

import argparse
import hashlib
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_one as bench  # noqa: E402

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--workloads", default="wl2,wl3")
    ap.add_argument("--label", default="ab")
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    a_path, b_path = os.path.abspath(args.a), os.path.abspath(args.b)
    out_root = os.path.abspath(
        args.out_root or os.path.join(os.path.dirname(a_path), "profiles", args.label)
    )
    os.makedirs(out_root, exist_ok=True)
    sha_a, sha_b = sha(a_path), sha(b_path)
    print(f"[AB] label={args.label}\n[AB] A={a_path}\n[AB] A-SHA256={sha_a}", flush=True)
    print(f"[AB] B={b_path}\n[AB] B-SHA256={sha_b}", flush=True)

    rows = []
    for wl in [w.strip() for w in args.workloads.split(",") if w.strip()]:
        warm(a_path, wl)
        warm(b_path, wl)
        samples = {"A": [], "B": []}
        per_op = {"A": [], "B": []}
        for i, side in enumerate("ABBA"):
            mod = a_path if side == "A" else b_path
            total, per, _out = bench.run_capture(
                mod, wl, out_root, f"ab_{args.label}_{wl}_{i}{side}", warmup=1
            )
            samples[side].append(total)
            per_op[side].append({k: round(v, 3) for k, v in per.items()})
            print(json.dumps({"wl": wl, "side": side, "i": i, "total_us": round(total, 3),
                              "per_op": {k: round(v, 3) for k, v in per.items()}}), flush=True)
        med_a, med_b = statistics.median(samples["A"]), statistics.median(samples["B"])
        rows.append({
            "wl": wl, "A_samples": samples["A"], "B_samples": samples["B"],
            "A_median": med_a, "B_median": med_b,
            "delta_pct": (med_b / med_a - 1.0) * 100.0, "A_per_op": per_op["A"],
            "B_per_op": per_op["B"],
        })
        print(json.dumps({"wl": wl, "A_median_us": round(med_a, 3),
                          "B_median_us": round(med_b, 3),
                          "delta_pct": round((med_b / med_a - 1.0) * 100.0, 2)}), flush=True)

    print(json.dumps({"label": args.label, "A_sha256": sha_a, "B_sha256": sha_b,
                      "rows": [{k: r[k] for k in ("wl", "A_samples", "B_samples",
                                                  "A_median", "B_median", "delta_pct")}
                               for r in rows]}, indent=1), flush=True)
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"label": args.label, "A_sha256": sha_a, "B_sha256": sha_b, "rows": rows},
                      f, indent=1)


if __name__ == "__main__":
    main()
