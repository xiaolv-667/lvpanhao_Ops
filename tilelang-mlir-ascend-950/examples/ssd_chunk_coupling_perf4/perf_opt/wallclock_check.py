"""Profiler-free cross-check of a kernel variant's per-call device time.

Why this exists: the platform metric (``msopprof`` Task Duration) reported
``mamba2-grouped-prefill`` at ~42.4 us for the persistent-28 variant while the
roofline model's own "ideal" time for that case is 51.4 us (MFU would be 121 %).
Before accepting or rejecting such a number one has to establish that it is not
a capture artefact (missing launch / truncated grid / wrong kernel filter).  The
profiler counters already show the same main-memory bytes for both variants; this
script adds an *independent* wall-clock measurement:

  * steady state: ``--inner`` back-to-back launches between two synchronises,
    repeated ``--rounds`` times -> per-call microseconds including launch cost;
  * per call: one launch + ``torch.npu.synchronize()`` -> median over ``--sync-reps``.

Both sides use identical inputs and are interleaved A B B A, so a drift shows up
as A/B/A asymmetry.  No profiler is attached, so a number reproduced here cannot
be an msopprof capture artefact.

Usage (cwd must be ``examples/TileOPs``):

    python <this file> --a <baseline.py> --b <candidate.py> --workload wl3
"""

import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time

import torch
import torch_npu  # noqa: F401

WORKLOADS = {
    "smoke-fp16": (1, 2, 64, 1, 64, "float16"),
    "smoke-bf16": (1, 2, 64, 1, 64, "bfloat16"),
    "wl1": (1, 16, 256, 1, 128, "float16"),
    "wl2": (4, 8, 256, 1, 128, "bfloat16"),
    "wl3": (3, 12, 256, 8, 128, "float16"),
    "wl3b": (3, 12, 256, 8, 128, "bfloat16"),
}
_DT = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    name = "wc_" + os.path.basename(path).replace(".py", "").replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def make_inputs(wl, seed=0):
    batch, nc, q, g, n, dtype = WORKLOADS[wl]
    gen = torch.Generator().manual_seed(seed)
    shape = (batch, nc * q, g, n)
    c = torch.randn(shape, generator=gen, dtype=torch.float32).to(_DT[dtype]).to("npu")
    b = torch.randn(shape, generator=gen, dtype=torch.float32).to(_DT[dtype]).to("npu")
    return c, b


def steady(fn, c, b, inner, rounds):
    fn(c, b)
    torch.npu.synchronize()
    samples = []
    for _ in range(rounds):
        started = time.perf_counter()
        for _ in range(inner):
            fn(c, b)
        torch.npu.synchronize()
        samples.append((time.perf_counter() - started) * 1e6 / inner)
    return samples


def per_call(fn, c, b, reps):
    fn(c, b)
    torch.npu.synchronize()
    samples = []
    for _ in range(reps):
        started = time.perf_counter()
        fn(c, b)
        torch.npu.synchronize()
        samples.append((time.perf_counter() - started) * 1e6)
    return samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline module (read-only)")
    ap.add_argument("--b", required=True, help="candidate module")
    ap.add_argument("--workload", default="wl3")
    ap.add_argument("--inner", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--sync-reps", type=int, default=15)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    a_path, b_path = os.path.abspath(args.a), os.path.abspath(args.b)
    batch, nc, q, g, n, dtype = WORKLOADS[args.workload]
    mods = {"A": load(a_path), "B": load(b_path)}
    fns = {side: mods[side]._launch(batch, nc, g, q, n, dtype) for side in "AB"}
    c, b = make_inputs(args.workload)
    out = {
        "workload": args.workload,
        "params": {"batch": batch, "num_chunks": nc, "chunk_len": q,
                   "n_groups": g, "d_state": n, "dtype": dtype},
        "A": {"path": a_path, "sha256": sha(a_path)},
        "B": {"path": b_path, "sha256": sha(b_path)},
        "sides": {},
    }
    for side in "ABBA":
        st = steady(fns[side], c, b, args.inner, args.rounds)
        pc = per_call(fns[side], c, b, args.sync_reps)
        rec = out["sides"].setdefault(side, {"steady_us": [], "sync_us": []})
        rec["steady_us"].append(statistics.median(st))
        rec["sync_us"].append(statistics.median(pc))
        print(json.dumps({"side": side, "steady_median_us": round(statistics.median(st), 3),
                          "steady_samples_us": [round(v, 3) for v in st],
                          "sync_median_us": round(statistics.median(pc), 3),
                          "per_op": "n/a (profiler-free)"}), flush=True)

    summary = {}
    for side in "AB":
        st = statistics.median(out["sides"][side]["steady_us"])
        pc = statistics.median(out["sides"][side]["sync_us"])
        summary[side] = {"steady_us": round(st, 3), "sync_us": round(pc, 3)}
    delta = (summary["B"]["steady_us"] / summary["A"]["steady_us"] - 1.0) * 100.0
    out["summary"] = summary
    out["delta_steady_pct"] = round(delta, 2)
    print(json.dumps({"workload": args.workload, "A_steady_us": summary["A"]["steady_us"],
                      "B_steady_us": summary["B"]["steady_us"],
                      "delta_steady_pct": round(delta, 2),
                      "A_sync_us": summary["A"]["sync_us"],
                      "B_sync_us": summary["B"]["sync_us"]}, indent=1))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
