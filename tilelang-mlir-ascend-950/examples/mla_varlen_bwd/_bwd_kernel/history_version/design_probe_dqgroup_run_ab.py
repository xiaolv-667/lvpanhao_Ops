"""Alternating A/B of the grouped-dq probe against the **deployed** kernel.

A = the file the wrapper imports (baseline, ``dq_groups=1``);
B = ``design_probe_dqgroup.py`` at ``dq_groups=G``.
Both sha256 are recorded and both arms run in **one process**, interleaved
A,B,B,A, so device/session drift cannot favour one side.

Measured (events口径 -- msprof DBI aborts on ds-v3-mixed):
  zero   torch.zeros(G * total_q, H, D)          (one ZerosLike; scales with G)
  main   the N ``_bwd_main`` slab launches
  reduce torch ``sum`` over the G bands * scale * cast  (upper-bound land)
  total  zero + main + reduce

Also reports, per G:
  * scratch bytes (G * total_q * H * D * 4) and whether it fits 64 GiB / the
    device's 123 GiB;
  * total atomic bytes (RMW = 2 x tile-add volume) and the per-accumulator
    fanout (min / mean / max over (row, head));
  * dq numerics vs the A arm: max_abs, cells outside the DESIGN 8.2 tolerance;
  * dk/dv: bitwise-equal check (the grouping never touches them).

Usage:
    python design_probe_dqgroup_run_ab.py --case ds-v3-mixed-bfloat16 \
        --groups 1,4,8,16 --order A,B,B,A --repeat 3
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import design_probe_dqgroup_case as C  # noqa: E402

DEPLOYED = (
    HERE.parents[3] / "examples/TileOPs/tileops/kernels/attention/mla_varlen_bwd"
    "/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py"
)
PROBE = HERE / "design_probe_dqgroup.py"
INPUT_CACHE = Path("/workspace/mla_bwd_opt/inputs")
DT_BYTES = 4  # dq accumulator is fp32
BM = 64


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def iterations(q_lens, kv_lens, heads, block_n=96):
    total = 0
    for lq, lkv in zip(q_lens, kv_lens):
        shift = lkv - lq
        for kn in range(-(-lkv // block_n)):
            loop_st = max(0, (block_n * kn - shift) // BM)
            loop_ed = max(-(-lq // BM), loop_st + 1)
            total += max(0, loop_ed - loop_st)
    return total * heads


def fanout_stats(q_lens, kv_lens, heads, block_n=96):
    """Number of contributing key blocks per (query row, head)."""
    counts = {}
    for lq, lkv in zip(q_lens, kv_lens):
        shift = lkv - lq
        for kn in range(-(-lkv // block_n)):
            n0 = kn * block_n
            loop_st = max(0, (n0 - shift) // BM)
            loop_ed = max(-(-lq // BM), loop_st + 1)
            for kq in range(loop_st, loop_ed):
                for m in range(BM):
                    row = kq * BM + m
                    if row < lq:
                        counts[row] = counts.get(row, 0) + 1
    if not counts:
        return {"min": 0, "mean": 0.0, "max": 0}
    vals = list(counts.values())
    return {"min": min(vals), "mean": round(sum(vals) / len(vals), 2),
            "max": max(vals), "rows": len(vals)}


def check_dq(a, b, scale):
    """dq numerics of B (grouped) vs A (baseline)."""
    a32 = a.float()
    b32 = b.float()
    diff = (b32 - a32).abs()
    nan = int((b32 != b32).sum())
    nonfinite = int((~torch_is_finite(b32)).sum())
    atol, rtol = 5e-3, 1e-3
    bad = int((diff > atol + rtol * a32.abs()).sum())
    return {
        "max_abs": float(diff.max()) if diff.numel() else 0.0,
        "nan": nan,
        "nonfinite": nonfinite,
        "cells": int(diff.numel()),
        "bad_cells": bad,
        "bad_frac": round(bad / max(diff.numel(), 1), 6),
    }


def torch_is_finite(t):
    import torch
    return torch.isfinite(t)


def bitwise_equal(a, b):
    import torch
    return bool(torch.equal(a.view(torch.int16) if a.dtype != torch.float32
                            else a, b.view(torch.int16) if b.dtype != torch.float32
                            else b)) if a.dtype == b.dtype else False


def run_case(case, groups, order, repeat, out_json, log_path):
    inputs = INPUT_CACHE / f"{case}.pt"
    if not inputs.is_file():
        raise SystemExit(f"missing inputs {inputs}")
    kwargs, tensors = C.load_tensors(inputs)
    scale = kwargs["scale"]
    q_lens = list(kwargs["q_lens"])
    kv_lens = list(kwargs["kv_lens"])
    heads = kwargs["heads"]

    a_sha, b_sha = sha(DEPLOYED), sha(PROBE)
    log = []
    def emit(line):
        print(line, flush=True)
        log.append(line)

    emit(f"[A] deployed  sha256={a_sha}  {DEPLOYED}")
    emit(f"[B] dqgroup   sha256={b_sha}  {PROBE}")

    it = iterations(q_lens, kv_lens, heads)
    atomic_bytes = it * BM * kwargs["dim_qk"] * DT_BYTES * 2  # tile-add RMW
    fan = fanout_stats(q_lens, kv_lens, heads)
    emit(f"[model] iterations={it}  dq_atomic_RMW={atomic_bytes/1e9:.1f} GB  "
         f"fanout/row min/mean/max={fan['min']}/{fan['mean']}/{fan['max']}")

    results = []
    a_ref = None
    for g in groups:
        rows = []
        for turn, side in enumerate(order.split(",")):
            t0 = time.perf_counter()
            if side == "A":
                mod, label, path = C.load_impl("baseline")
                res = C.bench(mod, f"A_baseline", kwargs, tensors, 1,
                              repeat=repeat, keep=(a_ref is None or turn == 0))
            else:
                mod, label, path = C.load_impl(str(PROBE))
                res = C.bench(mod, f"B_G{g}", kwargs, tensors, g,
                              repeat=repeat, keep=True)
            res["side"] = side
            res["turn"] = turn
            res["wall_compile_s"] = round(time.perf_counter() - t0, 1)
            rows.append(res)
            if side == "A" and res.get("_dq") is not None:
                a_ref = res
            emit(f"  G={g:>2} {side}{turn}  zero={res['zero_us']:>9.1f}us  "
                 f"main={res['main_us']:>10.1f}us  reduce={res['reduce_us']:>9.1f}us  "
                 f"total={res['total_us']:>10.1f}us  scratch={res['scratch_bytes']/2**30:.1f}GiB")
            # free non-reference tensors
            if side == "A" and a_ref is not res:
                res.pop("_dq", None); res.pop("_dk", None); res.pop("_dv", None)
        # aggregate
        def med(side, key):
            vals = [r[key] for r in rows if r["side"] == side]
            return sorted(vals)[len(vals) // 2]
        a_main, b_main = med("A", "main_us"), med("B", "main_us")
        a_tot, b_tot = med("A", "total_us"), med("B", "total_us")
        b_res = next(r for r in rows if r["side"] == "B")
        entry = {
            "G": g,
            "A_main_us": round(a_main, 1), "B_main_us": round(b_main, 1),
            "A_total_us": round(a_tot, 1), "B_total_us": round(b_tot, 1),
            "d_main_pct": round((b_main - a_main) / a_main * 100, 2),
            "d_total_pct": round((b_tot - a_tot) / a_tot * 100, 2),
            "scratch_bytes": b_res["scratch_bytes"],
            "scratch_GiB": round(b_res["scratch_bytes"] / 2**30, 2),
            "atomic_bytes": atomic_bytes,
            "fanout": fan,
            "rows": rows,
        }
        if a_ref is not None and b_res.get("_dq") is not None:
            entry["dq_vs_A"] = check_dq(a_ref["_dq"], b_res["_dq"], scale)
            entry["dk_bitwise"] = bitwise_equal(a_ref["_dk"], b_res["_dk"])
            entry["dv_bitwise"] = bitwise_equal(a_ref["_dv"], b_res["_dv"])
        # keep a_ref device tensors, drop the rest
        if a_ref is not None:
            a_ref.pop("_dk", None); a_ref.pop("_dv", None)
        b_res.pop("_dq", None); b_res.pop("_dk", None); b_res.pop("_dv", None)
        results.append(entry)
        emit(f"  ==> G={g}: main {a_main:.1f}->{b_main:.1f} "
             f"({entry['d_main_pct']:+.2f}%)  total {a_tot:.1f}->{b_tot:.1f} "
             f"({entry['d_total_pct']:+.2f}%)  scratch {entry['scratch_GiB']} GiB"
             + (f"  dq max_abs={entry['dq_vs_A']['max_abs']:.3e} "
                f"bad={entry['dq_vs_A']['bad_cells']}/{entry['dq_vs_A']['cells']} "
                f"dk_bit={entry['dk_bitwise']} dv_bit={entry['dv_bitwise']}"
                if "dq_vs_A" in entry else ""))

    payload = {"case": case, "A_sha256": a_sha, "B_sha256": b_sha,
               "order": order, "repeat": repeat, "results": []}
    for entry in results:
        clean = {k: v for k, v in entry.items() if k != "rows"}
        clean["rows"] = [{k: v for k, v in r.items() if not k.startswith("_")}
                         for r in entry["rows"]]
        payload["results"].append(clean)
    if out_json:
        Path(out_json).write_text(json.dumps(payload, indent=1) + "\n")
    if log_path:
        Path(log_path).write_text("\n".join(log) + "\n")
    return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="ds-v3-mixed-bfloat16")
    ap.add_argument("--groups", default="1,4,8,16")
    ap.add_argument("--order", default="A,B,B,A")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--out", default="")
    ap.add_argument("--log", default="")
    args = ap.parse_args()
    groups = [int(x) for x in args.groups.split(",")]
    run_case(args.case, groups, args.order, args.repeat, args.out, args.log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
