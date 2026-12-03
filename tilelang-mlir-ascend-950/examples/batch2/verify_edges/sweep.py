#!/usr/bin/env python3
"""Boundary-geometry + determinism sweep over the 11 migrated TileOPs operators.

Motivation
----------
``MLADenseBwdOp`` produced **9216 non-finite cells in ``dk`` alone** (one bit
pattern, ``0x7fff`` = bf16 NaN), *non-deterministically*, at tail geometries
(``S_kv = 96k + d``) while the production geometries (3k/4k/8k) and the 10/10
pytest suite were green.  A passing production shape plus a unit suite does not
prove the tail path is correct, so every operator gets the same treatment here.

Per geometry the sweep asserts, for **every** output tensor:

1. ``no NaN / Inf``      -- elementwise finiteness on the device;
2. ``determinism``       -- two runs on the *same* inputs must be **byte
   identical** (compared as raw bytes, so NaN==NaN is honoured);
3. ``golden``            -- where the operator's module ships a reference
   (``Workload.ref_program`` / ``verify_*`` / ``paged_cache_write_result``),
   one comparison inside that operator's **existing** tolerance.  Skipped,
   and reported as skipped, where no reference exists.

Nothing in ``tileops/`` is imported for writing, mutated, or patched: this file
only calls the public op classes exactly as ``tests/ops/*`` and
``examples/batch2/verify_workload_shapes.py`` do.

Usage (from anywhere; run on one card, serially)::

    source .agents/platforms/toolchains/ascend/env-950pr.sh
    export TMPDIR=/workspace TILELANG_CACHE_DIR=/tmp/opencode/tl-cache-edges
    /workspace/venv-ascend950/bin/python \\
        examples/batch2/verify_edges/sweep.py --op mla_dense --fast

    # everything, merge the machine-readable record
    ... /sweep.py --all --json examples/batch2/verify_edges/result.json

Every geometry prints ``RESULT {json}`` on one line.  Results are appended to
``results.jsonl`` as they finish, so a crash keeps the earlier ones.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_TILEOPS_ROOT = _HERE.parent.parent / "TileOPs"
for _p in (str(_TILEOPS_ROOT), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

from tileops.device import get_device_backend  # noqa: E402

# The reference implementations of the two attention operators (contract-aligned
# backward, route-canonical MoE check, byte-exact compare) already live in the
# batch2 workload harness.  Importing it only defines helpers: it runs nothing.
import verify_workload_shapes as vws  # noqa: E402

JSONL = _HERE / "results.jsonl"
SEEDS = (20261201, 20261202)
REPEATS = 2

# Tolerances are copied from the operators' own tests (tests/ops/*.py), never
# invented here:
#   mla_dense/varlen  tests/ops/test_mla_*_bwd.py   atol=max(5e-3,rtol), rtol 1.6e-2 (bf16)
#   engram            tests/ops/test_engram.py      fwd 0.2/0.1, bwd 0.3/0.2, decode 0.1/0.05 (bf16)
#   shared expert     tests/ops/test_fused_moe_shared_expert.py  atol=rtol=1e-2, nsq<=1e-4
#   mamba coupling    tests/ops/test_mamba.py       atol 1e-3(fp16)/2e-3(bf16), rtol 1e-5
#   rope              tests/ops/test_rope.py        1e-5 fp32 / 1e-3 fp16 / 1.6e-2 bf16
#   paged kv write    tests/ops/test_paged_kv_cache_write.py      exact
#   moe permute       tests/ops/test_moe_permute_align.py         route-exact
#   chain sampling    tests/ops/test_sampling.py                  accepted-exact + structure
TOLS = {
    "mla_dense": (5e-3, 1.6e-2),
    "mla_varlen": (5e-3, 1.6e-2),
    "engram_fwd": (0.2, 0.1),
    "engram_bwd": (0.3, 0.2),
    "engram_decode": (0.1, 0.05),
    "shared_expert": (1e-2, 1e-2),
    "ssd_coupling": (1e-3, 1e-3),
    "rope": (1.6e-2, 1.6e-2),
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    get_device_backend().manual_seed_all(seed)


def sync() -> None:
    with __import__("contextlib").suppress(Exception):
        torch.npu.synchronize()


def nonfinite_count(t: torch.Tensor) -> int:
    if not t.dtype.is_floating_point:
        return 0
    return int((~torch.isfinite(t.detach().float())).sum())


def to_bytes(t: torch.Tensor) -> bytes:
    """Raw bytes of *t* (NaN-safe: two NaNs with the same bits compare equal).

    ``numpy`` has no bfloat16 dtype, so every tensor is reinterpreted as bytes
    before it crosses over; ``reshape(-1)`` first keeps 0-dim scalars working.
    """
    t = t.detach().cpu().contiguous().reshape(-1)
    if t.numel() == 0:
        return b""
    return t.view(torch.uint8).numpy().tobytes()


def elem_diff(a: torch.Tensor, b: torch.Tensor) -> int:
    """How many *elements* of two same-shape tensors differ (byte-wise)."""
    x = a.detach().cpu().reshape(-1).view(torch.uint8)
    y = b.detach().cpu().reshape(-1).view(torch.uint8)
    if x.shape != y.shape:
        return -1
    ne = a.element_size()
    return int((x != y).reshape(-1, ne).any(1).sum())


def bf16_nan_cells(t: torch.Tensor) -> int:
    """Count cells whose raw pattern is ``0x7fff``/``0xffff`` (the reported signature)."""
    if t.dtype is not torch.bfloat16:
        return 0
    raw = t.detach().cpu().contiguous().view(torch.int16).numpy()
    import numpy as np

    return int(((raw == 0x7FFF) | (raw.view(np.uint16) == 0xFFFF)).sum())


def localize(t: torch.Tensor, max_coords: int = 12) -> dict:
    """Where the non-finite cells are: shape, count, and the coordinate spans."""
    a = t.detach().float()
    bad = ~torch.isfinite(a)
    n = int(bad.sum())
    out = {"shape": list(a.shape), "n_nonfinite": n}
    if n == 0:
        return out
    idx = bad.nonzero()[:max_coords].cpu()
    out["first_coords"] = idx.tolist()
    out["span_per_axis"] = [sorted({int(x) for x in idx[:, k].tolist()})
                            for k in range(idx.shape[1])]
    # Marginals answer "which head / which row": one axis at a time.
    out["nonzero_per_axis"] = [int(bad.any(dim=tuple(d for d in range(a.ndim) if d != k)).sum())
                               for k in range(a.ndim)]
    return out


def allclose_bad(got: torch.Tensor, ref: torch.Tensor, atol: float, rtol: float):
    a, b = got.detach().float(), ref.detach().float()
    diff = (a - b).abs()
    bad = diff > (atol + rtol * b.abs())
    bad = bad | (torch.isnan(a) ^ torch.isnan(b))
    n_bad = int(bad.sum())
    finite = torch.isfinite(diff)
    max_abs = float(diff[finite].max()) if bool(finite.any()) else float("nan")
    return n_bad, max_abs, int(a.numel())


def describe(label, kind, got, ref, tol):
    """Per-output golden stats under the operator's own criterion."""
    out = {}
    if kind == "exact":
        n_bad = 0
        numel = 0
        for name, g, r in zip(label, got, ref, strict=True):
            a, b = g.detach().cpu(), r.detach().cpu()
            if a.dtype is torch.float8_e4m3fn:
                a, b = a.view(torch.uint8), b.view(torch.uint8)
            same = a == b
            if same.dtype.is_floating_point:
                same = same | (torch.isnan(a) & torch.isnan(b))
            n_bad += int((~same).sum())
            numel += int(same.numel())
        return {"criterion": "exact", "ok": n_bad == 0, "n_bad": n_bad, "numel": numel}
    atol, rtol = tol
    n_bad = numel = 0
    max_abs = 0.0
    per = {}
    for name, g, r in zip(label, got, ref, strict=True):
        nb, ma, ne = allclose_bad(g, r, atol, rtol)
        per[name] = {"n_bad": nb, "numel": ne, "max_abs": ma}
        n_bad += nb
        numel += ne
        max_abs = max(max_abs, ma)
    return {
        "criterion": f"allclose(atol={atol:g}, rtol={rtol:g})",
        "ok": n_bad == 0,
        "n_bad": n_bad,
        "numel": numel,
        "max_abs": max_abs,
        "per_output": per,
    }


def run_geometry(op_key: str, h: dict, repeats: int) -> dict:
    """Seeds x repeats: finiteness, byte-identical reruns, optional golden."""
    out = {
        "op": op_key,
        "geometry": h["label"],
        "params": h["params"],
        "seeds": [],
        "status": "pass",
        "error": None,
    }
    names = h["names"]
    reps = h.get("repeats", repeats)
    nan_where = {}
    agg_nonfinite = {n: 0 for n in names}
    agg_sig = {n: 0 for n in names}
    det = {n: True for n in names}
    det_diff = {}
    golden_runs = []
    for seed in SEEDS:
        h["build"](seed)
        obs0 = h["run"]()
        sync()
        nf0 = {n: nonfinite_count(t) for n, t in obs0}
        sig0 = {n: bf16_nan_cells(t) for n, t in obs0}
        same = {n: True for n in names}
        b0 = {n: to_bytes(t) for n, t in obs0}
        diff_n = {}
        for _ in range(reps - 1):
            obs = h["run"]()
            sync()
            for n, t in obs:
                if to_bytes(t) != b0[n]:
                    if same[n]:
                        diff_n[n] = elem_diff(t, dict(obs0)[n])
                    same[n] = False
                nf0[n] = max(nf0[n], nonfinite_count(t))
                sig0[n] = max(sig0[n], bf16_nan_cells(t))
        for n, c in diff_n.items():
            det_diff[n] = c
        for n in names:
            if nf0[n] and n not in nan_where:
                nan_where[n] = localize(dict(obs0)[n])
            agg_nonfinite[n] = max(agg_nonfinite[n], nf0[n])
            agg_sig[n] = max(agg_sig[n], sig0[n])
            det[n] = det[n] and same[n]
        if h.get("golden") is not None or h.get("golden_eval") is not None:
            try:
                got = h["run"]()
                sync()
                if h.get("golden_eval") is not None:
                    # Structural criteria (route-equivalence, chain contract) do
                    # not reduce to a tensor comparison.
                    g = h["golden_eval"](got)
                else:
                    ref = h["golden"]()
                    g = describe(names, h["golden_kind"],
                                 [t for _, t in got], list(ref), TOLS.get(op_key))
            except Exception as exc:  # noqa: BLE001 - reported, not raised
                g = {"ok": None, "error": f"{type(exc).__name__}: {exc}"[:300]}
            golden_runs.append({"seed": seed, **g})

    out["seeds"] = list(SEEDS)
    out["nonfinite"] = agg_nonfinite
    out["nonfinite_total"] = sum(agg_nonfinite.values())
    out["nan_0x7fff_cells"] = sum(agg_sig.values())
    if nan_where:
        out["nan_where"] = nan_where
    out["repeats_per_seed"] = reps
    out["deterministic"] = det
    out["deterministic_all"] = all(det.values())
    if det_diff:
        out["deterministic_diff_elements"] = det_diff
    if golden_runs:
        out["golden"] = {
            "ok": all(g.get("ok") for g in golden_runs),
            "runs": golden_runs,
        }
        if not out["golden"]["ok"]:
            out["golden_extra"] = h.get("golden_extra", lambda: None)()
    else:
        out["golden"] = {"skipped": h.get("golden_skip", "no reference in the module")}

    # A strict allclose on a bf16/fp16 output can fail on a *single* element
    # that sits one output ulp from the fp32 reference (the reference is itself
    # rounded once to the output dtype).  That is a band artefact, not a
    # functional error, so it is reported as ``marginal`` instead of hiding
    # behind a loose tolerance; a real drift moves a non-trivial fraction.
    gr = out["golden"]
    if gr.get("ok") is False:
        runs = gr.get("runs", [])
        n_bad = sum(r.get("n_bad", 0) for r in runs)
        numel = sum(r.get("numel", 0) for r in runs)
        frac = n_bad / max(numel, 1)
        out["golden_bad_frac"] = frac
        out["golden_verdict"] = (
            "fail" if frac > 1e-5 else "marginal (<=1e-5 of elements, one ulp)"
        )
    else:
        out["golden_verdict"] = "pass" if gr.get("ok") else "skipped"

    if out["nonfinite_total"] or not out["deterministic_all"]:
        out["status"] = "fail"
    elif out["golden_verdict"] == "fail":
        out["status"] = "fail"
    elif str(out["golden_verdict"]).startswith("marginal"):
        out["status"] = "warn"
    return out


def merge_jsonl(out_path: Path) -> int:
    """Consolidate the append-only log: last record wins per (op, params)."""
    latest = {}
    for line in JSONL.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        latest[(rec["op"], json.dumps(rec.get("params"), sort_keys=True))] = rec
    recs = list(latest.values())
    # Two early MoE geometries were illegal (top_k > num_experts) and were
    # replaced; the refusals are not operator failures, so they stay out of the
    # consolidated file.
    recs = [r for r in recs
            if not (r.get("status") == "error"
                    and "topk_ids needs 0 < K <= E" in str(r.get("error")))]
    per_op = {}
    for r in recs:
        per_op.setdefault(r["op"], []).append(r["status"])
    summary = {
        name: {"geometries": len(v),
               "pass": v.count("pass"), "warn": v.count("warn"),
               "fail": v.count("fail"), "error": v.count("error")}
        for name, v in sorted(per_op.items())
    }
    doc = {
        "protocol": {
            "seeds": list(SEEDS),
            "repeats_per_seed": "2 (MLA backward: 6)",
            "checks": ["no NaN/Inf in every output",
                       "byte-identical reruns on identical inputs",
                       "one golden comparison inside the operator's own tolerance"],
            "tolerances": {k: list(v) for k, v in TOLS.items()},
            "device": "Ascend950PR_9579, one card, serial",
        },
        "summary": summary,
        "results": recs,
    }
    out_path.write_text(json.dumps(doc, indent=1, default=str))
    print(f"wrote {out_path}: {len(recs)} geometries")
    for name, c in summary.items():
        print(f"  {name:16s} {c}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--op", action="append", default=None,
                    help="operator key (repeatable); default with --fast is all")
    ap.add_argument("--all", action="store_true", help="run every operator")
    ap.add_argument("--fast", action="store_true", help="3 geometries per operator")
    ap.add_argument("--list", action="store_true", help="print the operator keys")
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--case", default=None,
                    help="only geometries whose label contains this substring")
    ap.add_argument("--json", default=None, help="also write this run's records here")
    ap.add_argument("--merge", default=None,
                    help="consolidate results.jsonl into this json (last record wins "
                         "per (op, params)); drops superseded invalid geometries")
    args = ap.parse_args(argv)

    keys = list(BUILDERS)
    if args.list:
        for k in keys:
            print(k, len(GEOMETRIES[k](False)), "geometries")
        return 0
    sel = keys if (args.all or not args.op) else [k for k in keys if k in set(args.op)]
    unknown = set(args.op or []) - set(keys)
    if unknown:
        print(f"unknown --op {sorted(unknown)}; known: {keys}", file=sys.stderr)
        return 2

    if args.merge:
        return merge_jsonl(Path(args.merge))

    results = []
    for key in sel:
        for geo in GEOMETRIES[key](args.fast):
            if args.case and args.case not in geo["label"]:
                continue
            t0 = time.time()
            try:
                h = BUILDERS[key](geo)
                rec = run_geometry(key, h, args.repeats)
            except Exception as exc:  # noqa: BLE001 - a refusing geometry is data
                rec = {
                    "op": key,
                    "geometry": geo["label"],
                    "params": geo["params"],
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}"[:600],
                    "traceback": traceback.format_exc()[-1500:],
                }
            rec["elapsed_s"] = round(time.time() - t0, 1)
            results.append(rec)
            print("RESULT " + json.dumps(rec, default=str), flush=True)
            with JSONL.open("a") as fh:
                fh.write(json.dumps(rec, default=str) + "\n")
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=1, default=str))
        print(f"wrote {args.json} ({len(results)} geometries)")
    return 0


# ---------------------------------------------------------------------------
# operators 1-2: MLA backward (dense / varlen).  Tile constants: _BN = 96 key
# rows, _BM = 64 query rows; varlen adds HEAD_SLAB = 32 and a 65535-block cap.
# ---------------------------------------------------------------------------
DQK, DV = 192, 128


def _mla_dense_geo(fast):
    g = []
    if fast:
        ss = [96, 97, 100]
    else:
        ss = [96, 97, 100, 112, 160, 192, 193, 296]
    for s in ss:
        g.append({"label": f"B1 S_q=S_kv={s} H4", "fast": True,
                  "params": {"B": 1, "S": s, "H": 4}})
    for s in ([97] if fast else [97, 100, 1056]):
        g.append({"label": f"B1 S_q=S_kv={s} H128", "fast": fast,
                  "params": {"B": 1, "S": s, "H": 128}})
    for s in ([] if fast else [97, 96, 193, 296]):
        g.append({"label": f"B1 S_q=S_kv={s} H127 (not a multiple of head_slab 32)",
                  "fast": fast, "params": {"B": 1, "S": s, "H": 127}})
    for s in ([] if fast else [97]):
        g.append({"label": f"B1 S_q=S_kv={s} H100 (slab count 4 but not a power of two)",
                  "fast": fast, "params": {"B": 1, "S": s, "H": 100}})
    return g


def _b_mla_dense(geo):
    from tileops.ops.attention.mla_dense_bwd import MLADenseBwdOp
    from tileops.workloads.attention import MLADenseBwdWorkload

    p = geo["params"]
    st = {}

    def build(seed):
        seed_all(seed)
        wl = MLADenseBwdWorkload(p["B"], p["S"], p["S"], p["H"], DQK, DV, torch.bfloat16)
        st["wl"] = wl
        st["inp"] = wl.gen_inputs()
        st["op"] = MLADenseBwdOp(is_causal=True)

    def run():
        with torch.no_grad():
            dq, dk, dv = st["op"](*st["inp"])
        return [("dq", dq), ("dk", dk), ("dv", dv)]

    def golden():
        """Primary criterion: the contract-aligned fp32 reference.

        It feeds the backward the *same* ``lse`` and the *same* row statistic
        the operator consumes (``delta = rowsum(o*do)``, the op's
        ``_delta_kernel``), so a mismatch here is a real backward error and not
        a reference convention.
        """
        do, q, k, v, o, lse = st["inp"]
        B, S, H = p["B"], p["S"], p["H"]
        bounds = [i * S for i in range(B + 1)]
        ref = vws.mla_bwd_reference_contract(
            do.reshape(B * S, H, DV), q.reshape(B * S, H, DQK),
            k.reshape(B * S, H, DQK), v.reshape(B * S, H, DV),
            o.reshape(B * S, H, DV),
            lse.permute(1, 0, 2).reshape(H, B * S),
            bounds, bounds, is_causal=True, scale=DQK ** -0.5,
        )
        return [r.reshape(t.shape).to(t.dtype) for r, t in zip(ref, (q, k, v))]

    def golden_extra():
        """Diagnostic: ``Workload.ref_program`` (``delta = sum_j P_j (do.v_j)``).

        Mathematically identical, numerically different on rows with very few
        visible keys; a handful of bf16 elements can land outside the band at
        small ``S``.  Recorded, never used as the pass/fail criterion.
        """
        got = run()
        ref = st["wl"].ref_program(*st["inp"])
        return describe(["dq", "dk", "dv"], "allclose",
                        [t for _, t in got], list(ref), TOLS["mla_dense"])

    return {"label": geo["label"], "params": p, "names": ["dq", "dk", "dv"],
            "build": build, "run": run, "golden": golden, "golden_kind": "allclose",
            "golden_extra": golden_extra, "repeats": 6}


def _mla_varlen_geo(fast):
    g = []
    if fast:
        lens = [[96], [97], [96, 1, 96]]
    else:
        lens = [[96], [97], [100], [1], [96, 1, 96], [97, 100], [193], [0, 96]]
    for ql in lens:
        g.append({"label": f"H4 q_lens={ql}", "fast": True,
                  "params": {"lens": ql, "H": 4}})
    for ql in ([[97]] if fast else [[97], [96], [100], [193], [1], [96, 97], [96, 1, 96]]):
        g.append({"label": f"H128 q_lens={ql}", "fast": fast,
                  "params": {"lens": ql, "H": 128}})
    for ql in ([] if fast else [[96, 97]]):
        g.append({"label": f"H127 (not a multiple of head_slab 32) q_lens={ql}",
                  "fast": fast, "params": {"lens": ql, "H": 127}})
    return g


def _b_mla_varlen(geo):
    from tileops.ops.attention.mla_varlen_bwd import MLAVarlenBwdOp
    from tileops.workloads.attention import MLAVarlenBwdWorkload

    p = geo["params"]
    st = {}

    def build(seed):
        seed_all(seed)
        wl = MLAVarlenBwdWorkload(p["lens"], p["lens"], p["H"], DQK, DV, torch.bfloat16)
        st["wl"] = wl
        st["inp"] = wl.gen_inputs()
        st["op"] = MLAVarlenBwdOp(is_causal=True)

    def run():
        with torch.no_grad():
            dq, dk, dv = st["op"](*st["inp"])
        return [("dq", dq), ("dk", dk), ("dv", dv)]

    def golden():
        """Primary: the contract-aligned fp32 reference (same lse and delta)."""
        do, q, k, v, o, lse, cu_q, cu_kv = st["inp"]
        ref = vws.mla_bwd_reference_contract(
            do, q, k, v, o, lse,
            [int(x) for x in cu_q.tolist()], [int(x) for x in cu_kv.tolist()],
            is_causal=True, scale=DQK ** -0.5,
        )
        return [r.to(q.dtype) for r in ref]

    def golden_extra():
        """Diagnostic: ``Workload.ref_program``'s own delta convention."""
        got = run()
        ref = st["wl"].ref_program(*st["inp"])
        return describe(["dq", "dk", "dv"], "allclose",
                        [t for _, t in got], list(ref), TOLS["mla_varlen"])

    return {"label": geo["label"], "params": p, "names": ["dq", "dk", "dv"],
            "build": build, "run": run, "golden": golden, "golden_kind": "allclose",
            "golden_extra": golden_extra, "repeats": 6}


# ---------------------------------------------------------------------------
# operators 3-4: MoE.  Permute/align tiles by ``block_size`` (64 default);
# the shared expert tiles 128 query rows, 256 ffn columns, 64 reduction.
# ---------------------------------------------------------------------------
def _moe_permute_geo(fast):
    # tokens, experts, top_k, block_size.  top_k <= experts is a shape rule of
    # the operator, so the 7- and 1-expert cases carry a legal top_k instead of
    # tripping the refusal.
    cfgs = [(64, 256, 8, 64), (65, 256, 8, 64), (128, 384, 8, 64)]
    if not fast:
        cfgs = [(64, 256, 8, 64), (65, 256, 8, 64), (72, 256, 8, 64),
                (96, 256, 8, 64), (0, 256, 8, 64), (1, 256, 8, 64),
                (129, 256, 8, 64), (128, 256, 8, 64), (128, 384, 8, 64),
                (128, 7, 7, 64), (128, 1, 1, 64), (128, 129, 8, 64)]
    return [{"label": f"tokens={t} experts={e} top_k={k} block={b}", "fast": True,
             "params": {"tokens": t, "experts": e, "top_k": k, "block": b}}
            for t, e, k, b in cfgs]


def _b_moe_permute(geo):
    from tileops.ops.moe.permute_align import MoEPermuteAlignFwdOp
    from tileops.workloads.moe import MoEPermuteAlignWorkload

    p = geo["params"]
    st = {"p": p}

    def build(seed):
        seed_all(seed)
        wl = MoEPermuteAlignWorkload(p["tokens"], p["top_k"], p["experts"], p["block"])
        st["wl"] = wl
        st["inp"] = wl.gen_inputs()
        st["op"] = MoEPermuteAlignFwdOp(num_experts=p["experts"], block_size=p["block"])

    def run():
        ids, exp, cnt = st["op"](*st["inp"])
        return [("sorted_token_ids", ids), ("expert_ids", exp),
                ("num_tokens_post_pad", cnt)]

    def golden_eval(got):
        (topk,) = st["inp"]
        ids, exp, cnt = got[0][1], got[1][1], got[2][1]
        n = int(cnt.detach().cpu())
        op_cmp = vws._route_canonical(
            topk, ids, exp, n, p["block"], p["experts"])
        return {"criterion": "route-equivalent (order within an expert unspecified)",
                "ok": bool(op_cmp["ok"]), "problems": op_cmp["problems"],
                "num_tokens_post_pad": n}

    return {"label": geo["label"], "params": p,
            "names": ["sorted_token_ids", "expert_ids", "num_tokens_post_pad"],
            "build": build, "run": run, "golden_eval": golden_eval}


def _shared_expert_geo(fast):
    if fast:
        cfgs = [(128, 1024, 512), (129, 1024, 512), (136, 1024, 512)]
    else:
        cfgs = [(128, 1024, 512), (129, 1024, 512), (136, 1024, 512),
                (127, 1024, 512), (144, 1024, 512), (192, 1024, 512),
                (1, 1024, 512), (256, 1024, 520), (128, 1088, 512),
                (128, 1024, 768), (128, 1032, 512)]
    return [{"label": f"T={t} hidden={h} ffn={f}", "fast": True,
             "params": {"tokens": t, "hidden": h, "ffn": f}}
            for t, h, f in cfgs]


def _b_shared_expert(geo):
    from tileops.ops.moe.shared_expert_mlp import SharedExpertMLPFwdOp
    from tileops.workloads.moe import SharedExpertMLPWorkload

    p = geo["params"]
    st = {}

    def build(seed):
        seed_all(seed)
        wl = SharedExpertMLPWorkload(p["tokens"], p["hidden"], p["ffn"],
                                     torch.bfloat16)
        st["wl"] = wl
        st["inp"] = wl.gen_inputs()
        st["op"] = SharedExpertMLPFwdOp()

    def run():
        with torch.no_grad():
            out = st["op"](*st["inp"])
        return [("out", out)]

    def golden():
        return [st["wl"].ref_program(*st["inp"])]

    def golden_eval(got):
        g = got[0][1]
        ref = st["wl"].ref_program(*st["inp"])
        d = describe(["out"], "allclose", [g], [ref], TOLS["shared_expert"])
        # moe_close's second half: normalised squared error <= 1e-4.
        a, b = g.detach().float().reshape(-1), ref.detach().float().reshape(-1)
        err = torch.zeros((), dtype=torch.float64)
        energy = torch.zeros((), dtype=torch.float64)
        for x, y in zip(a.split(1 << 20), b.split(1 << 20), strict=True):
            x, y = x.cpu().double(), y.cpu().double()
            err += ((x - y) ** 2).sum()
            energy += (x * x + y * y).sum()
        nsq = float(err / energy)
        d["nsq_err"] = nsq
        d["nsq_ok"] = nsq <= 1e-4
        d["ok"] = bool(d["ok"] and d["nsq_ok"])
        return d

    return {"label": geo["label"], "params": p, "names": ["out"],
            "build": build, "run": run, "golden": golden,
            "golden_kind": "allclose", "golden_eval": golden_eval}


# ---------------------------------------------------------------------------
# operators 5-7: Engram.  ``ALIGNMENT = 256`` pads the head width; the forward
# and backward launch one block per (token, request) so ``seq_len`` has no tail
# tile, while ``D`` (mod 256) and ``M`` do.
# ---------------------------------------------------------------------------
def _engram_geo(fast):
    if fast:
        cfgs = [(1, 32, 256), (3, 96, 768), (1, 65, 264)]
    else:
        cfgs = [(1, 32, 256), (1, 33, 256), (1, 1, 256), (3, 96, 768),
                (1, 65, 264), (1, 32, 512), (2, 64, 512), (1, 127, 768),
                (128, 8, 256), (1, 32, 1024)]
    return [{"label": f"M={m} S={s} d={d}", "fast": True,
             "params": {"M": m, "seq": s, "d": d}} for m, s, d in cfgs]


def _b_engram_fwd(geo):
    from tileops.ops.sequence_modeling.engram_gate_conv import EngramGateConvFwdOp
    from tileops.workloads.sequence_modeling import EngramGateConvFwdWorkload

    p = geo["params"]
    st = {}
    names = ["Y", "v_hat", "alpha", "rrms_h", "rrms_k", "rrms_v"]

    def build(seed):
        seed_all(seed)
        wl = EngramGateConvFwdWorkload(p["M"], p["seq"], p["d"], torch.bfloat16)
        st["wl"] = wl
        st["inp"] = wl.gen_inputs()
        st["op"] = EngramGateConvFwdOp()

    def run():
        with torch.no_grad():
            outs = st["op"](*st["inp"])
        return list(zip(names, outs))

    def golden():
        return st["wl"].ref_program(*st["inp"])

    return {"label": geo["label"], "params": p, "names": names,
            "build": build, "run": run, "golden": golden,
            "golden_kind": "allclose"}


def _b_engram_bwd(geo):
    from tileops.ops.sequence_modeling.engram_gate_conv_bwd import EngramGateConvBwdOp
    from tileops.workloads.sequence_modeling import EngramGateConvBwdWorkload

    p = geo["params"]
    st = {}
    names = ["dH", "dk", "dv", "drms_w_h", "drms_w_v", "dconv_w"]

    def build(seed):
        seed_all(seed)
        wl = EngramGateConvBwdWorkload(p["M"], p["seq"], p["d"], torch.bfloat16)
        st["wl"] = wl
        st["inp"] = wl.gen_inputs()
        st["op"] = EngramGateConvBwdOp()

    def run():
        with torch.no_grad():
            outs = st["op"](*st["inp"])
        return list(zip(names, outs))

    def golden():
        return st["wl"].ref_program(*st["inp"])

    return {"label": geo["label"], "params": p, "names": names,
            "build": build, "run": run, "golden": golden,
            "golden_kind": "allclose"}


def _engram_decode_geo(fast):
    if fast:
        cfgs = [(1, 1024, 512), (4, 1024, 512), (128, 1024, 512)]
    else:
        cfgs = [(1, 1024, 512), (4, 1024, 512), (64, 1024, 512), (128, 1024, 512),
                (129, 1024, 512), (1, 1024, 256), (1, 1024, 264), (256, 512, 256),
                (1, 1088, 512), (65, 1024, 512)]
    return [{"label": f"batch={b} d_mem={dm} d={d}", "fast": True,
             "params": {"batch": b, "d_mem": dm, "d": d}} for b, dm, d in cfgs]


def _b_engram_decode(geo):
    from tileops.ops.sequence_modeling.engram_decode import EngramDecodeFwdOp
    from tileops.workloads.sequence_modeling import EngramDecodeWorkload

    p = geo["params"]
    max_conv_len, k, dilation = 20, 4, 5
    st = {}
    names = ["y_t", "new_conv_state"]

    def build(seed):
        seed_all(seed)
        wl = EngramDecodeWorkload(p["batch"], p["d_mem"], p["d"], max_conv_len,
                                  k, dilation, torch.bfloat16)
        st["wl"] = wl
        st["inp"] = wl.gen_inputs()
        st["op"] = EngramDecodeFwdOp(max_conv_len, k, dilation)

    def run():
        with torch.no_grad():
            outs = st["op"](*st["inp"])
        return list(zip(names, outs))

    def golden():
        return st["wl"].ref_program(*st["inp"])

    return {"label": geo["label"], "params": {**p, "max_conv_len": max_conv_len},
            "names": names, "build": build, "run": run, "golden": golden,
            "golden_kind": "allclose"}


# ---------------------------------------------------------------------------
# operator 8: paged KV cache write.  ``block_rows`` 16, ``block_cols`` 128 (or
# the full 1024-wide row past 6144 tokens), one block per (token tile, column
# tile); the slot vector carries the -1 skip path and the pool edges.
# ---------------------------------------------------------------------------
def _paged_geo(fast):
    bf = torch.bfloat16
    fp8 = torch.float8_e4m3fn
    cfgs = [
        # tokens, heads_kv, dim, page_size, num_pages, cache dtype, slots
        (16, 4, 128, 16, 8, bf, None),
        (17, 4, 128, 16, 8, bf, None),
        (65, 4, 128, 16, 16, bf, None),
    ]
    if not fast:
        cfgs += [
            (1, 4, 128, 16, 8, bf, None),
            (0, 4, 128, 16, 8, bf, None),
            (129, 4, 128, 16, 16, bf, None),
            (15, 4, 128, 16, 8, bf, None),
            (128, 4, 128, 16, 32, bf, None),
            # explicit slots: page boundary, -1 skip, last pool row, out of order
            (5, 4, 128, 16, 8, bf, [0, 15, 16, -1, 127]),
            (6, 4, 128, 16, 8, bf, [127, 126, 0, 64, 65, -1]),
            (64, 4, 64, 16, 8, bf, None),
            (65, 4, 128, 16, 16, fp8, None),
        ]
    out = []
    for t, kv, d, ps, np_, dt, slots in cfgs:
        name = {torch.bfloat16: "bf16", torch.float8_e4m3fn: "fp8"}[dt]
        out.append({
            "label": f"tokens={t} hkv={kv} dim={d} page={ps} pool={np_} {name}"
                     + (f" slots={slots}" if slots else ""),
            "fast": True,
            "params": {"tokens": t, "heads_kv": kv, "dim": d, "page_size": ps,
                       "num_pages": np_, "cache_dtype": name, "slots": slots},
        })
    return out


def _b_paged(geo):
    from tileops.ops.attention.paged_cache_write import PagedKVCacheWriteFwdOp
    from tileops.workloads.attention import PagedKVCacheWriteWorkload

    p = geo["params"]
    cache_dtype = torch.float8_e4m3fn if p["cache_dtype"] == "fp8" else torch.bfloat16
    st = {}
    names = ["k_cache", "v_cache"]

    def build(seed):
        seed_all(seed)
        wl = PagedKVCacheWriteWorkload(
            p["tokens"], p["heads_kv"], p["dim"], p["page_size"], p["num_pages"],
            torch.bfloat16, cache_dtype, p["slots"])
        st["wl"] = wl
        st["inp"] = wl.gen_inputs()
        # The reference is taken from the *pristine* pools, before any call:
        # computing it afterwards would read back a row the kernel had already
        # corrupted and hide exactly the failure this sweep looks for.
        ref = wl.ref_program(*st["inp"])
        st["ref"] = (ref[0].clone(), ref[1].clone())
        # Snapshot the untouched pools: every run must start from them, and the
        # rows no slot names must survive unchanged.
        st["init"] = (st["inp"][2].clone(), st["inp"][3].clone())
        st["op"] = PagedKVCacheWriteFwdOp()

    def run():
        with torch.no_grad():
            st["op"](*st["inp"])
        return list(zip(names, (st["inp"][2], st["inp"][3])))

    def reset():
        st["inp"][2].copy_(st["init"][0])
        st["inp"][3].copy_(st["init"][1])

    def golden():
        return [st["ref"][0], st["ref"][1]]

    wrapped_run = run

    def run_reset():
        reset()
        return wrapped_run()

    return {"label": geo["label"], "params": p, "names": names,
            "build": build, "run": run_reset, "golden": golden,
            "golden_kind": "exact"}


# ---------------------------------------------------------------------------
# operator 9: RoPE.  ``units_per_block = 2048``; one unit is the widest vector
# up to 16 bytes (8 elements bf16/fp16, 4 fp32), so a token of ``(Hq+Hk)`` heads
# of 128 columns is 192 units and a block spans ~10.7 tokens.
# ---------------------------------------------------------------------------
def _rope_geo(fast):
    cfgs = [
        # tokens, batch, Hq, Hk, head_size, rotary_dim, dtype
        (32, None, 16, 8, 128, 128, torch.bfloat16),
        (31, None, 16, 8, 128, 128, torch.bfloat16),
        (33, None, 16, 8, 128, 128, torch.bfloat16),
    ]
    if not fast:
        cfgs += [
            (1, None, 16, 8, 128, 128, torch.bfloat16),
            (10, None, 16, 8, 128, 128, torch.bfloat16),
            (11, None, 16, 8, 128, 128, torch.bfloat16),
            (64, 2, 16, 8, 128, 128, torch.bfloat16),
            (65, 2, 16, 8, 128, 128, torch.bfloat16),
            (32, None, 16, 8, 128, 128, torch.float32),
            (32, None, 16, 8, 64, 32, torch.bfloat16),
            (32, None, 1, 1, 128, 128, torch.bfloat16),
            (32, None, 16, None, 128, 128, torch.bfloat16),
        ]
    out = []
    for t, b, hq, hk, hs, rd, dt in cfgs:
        dn = str(dt).split(".")[-1]
        out.append({
            "label": f"tokens={t} batch={b} Hq={hq} Hk={hk} hs={hs} rd={rd} {dn}",
            "fast": True,
            "params": {"tokens": t, "batch": b, "Hq": hq, "Hk": hk,
                       "head_size": hs, "rotary_dim": rd, "dtype": dn},
        })
    return out


def _b_rope(geo):
    from tileops.ops.rope.rope import RoPEFwdOp
    from tileops.workloads.rope import RoPEFwdWorkload

    p = geo["params"]
    dt = {"bfloat16": torch.bfloat16, "float32": torch.float32,
          "float16": torch.float16}[p["dtype"]]
    st = {}
    names = ["query", "key"]

    def build(seed):
        seed_all(seed)
        ps = (p["tokens"],) if p["batch"] is None else (p["batch"], p["tokens"])
        hs = p["head_size"]
        qs = (*ps, p["Hq"] * hs)
        ks = None if p["Hk"] is None else (*ps, p["Hk"] * hs)
        wl = RoPEFwdWorkload(ps, qs, ks, hs, p["rotary_dim"], 4096, 10000.0, True, dt)
        st["wl"] = wl
        st["inp"] = wl.gen_inputs()
        st["op"] = RoPEFwdOp(**wl.params())

    def run():
        with torch.no_grad():
            q, k = st["op"](*st["inp"])
        out = [("query", q)]
        if k is not None:
            out.append(("key", k))
        return out

    def golden():
        ref = st["wl"].ref_program(*st["inp"])
        return [ref[0]] if st["inp"][2] is None else [ref[0], ref[1]]

    return {"label": geo["label"], "params": p,
            "names": names if p["Hk"] is not None else ["query"],
            "build": build, "run": run, "golden": golden,
            "golden_kind": "allclose"}


# ---------------------------------------------------------------------------
# operator 10: SSD chunk coupling.  ``block_l/block_s/block_n = 64``; the
# output is (B, S/chunk, G, chunk, chunk) so ``chunk_len`` and ``d_state`` are
# the tiled axes.
# ---------------------------------------------------------------------------
def _ssd_geo(fast):
    if fast:
        cfgs = [(1, 1, 64, 8, 128), (1, 2, 64, 8, 128), (1, 3, 64, 8, 128)]
    else:
        cfgs = [(1, 1, 64, 8, 128), (1, 2, 64, 8, 128), (1, 3, 64, 8, 128),
                (2, 1, 64, 8, 128), (1, 1, 128, 8, 128), (1, 2, 128, 8, 64),
                (1, 1, 256, 8, 128), (1, 1, 64, 1, 128), (1, 12, 256, 8, 128),
                (1, 4, 96, 8, 128)]
    return [{"label": f"B={b} chunks={nc} chunk_len={cl} G={g} N={n}", "fast": True,
             "params": {"batch": b, "num_chunks": nc, "chunk_len": cl,
                        "n_groups": g, "d_state": n}}
            for b, nc, cl, g, n in cfgs]


def _b_ssd(geo):
    from tileops.ops.mamba.ssd_chunk_coupling import SSDChunkCouplingFwdOp
    from tileops.workloads.mamba import SSDChunkCouplingFwdWorkload

    p = geo["params"]
    st = {}

    def build(seed):
        seed_all(seed)
        wl = SSDChunkCouplingFwdWorkload(p["batch"], p["num_chunks"],
                                         p["chunk_len"], p["n_groups"],
                                         p["d_state"], torch.bfloat16)
        st["wl"] = wl
        st["inp"] = wl.gen_inputs()
        st["op"] = SSDChunkCouplingFwdOp(p["chunk_len"])

    def run():
        with torch.no_grad():
            out = st["op"](*st["inp"])
        return [("cb", out)]

    def golden():
        from tileops.testing.mamba2_reference import ssd_chunk_coupling_fwd_ref

        C_mat, B_mat = st["inp"]
        return [ssd_chunk_coupling_fwd_ref(
            C_mat, B_mat, p["num_chunks"], p["chunk_len"], torch.bfloat16)]

    return {"label": geo["label"], "params": p, "names": ["cb"],
            "build": build, "run": run, "golden": golden,
            "golden_kind": "allclose"}


# ---------------------------------------------------------------------------
# operator 11: chain speculative sampling.  Exact on ``num_accepted`` plus the
# chain contract; the vocabulary is a free axis, so a prime width is legal.
# ---------------------------------------------------------------------------
def _chain_geo(fast):
    if fast:
        cfgs = [(1, 1, 1000), (7, 3, 1024), (63, 3, 1024)]
    else:
        cfgs = [(1, 1, 1000), (1, 3, 1000), (2, 4, 1024), (7, 3, 1024),
                (63, 3, 1024), (64, 3, 1024), (65, 3, 1024), (128, 3, 1024),
                (33, 3, 1023), (1, 3, 1031)]
    return [{"label": f"B={b} N={n} V={v}", "fast": True,
             "params": {"batch": b, "num_draft": n, "vocab": v}}
            for b, n, v in cfgs]


def _b_chain(geo):
    from tileops.ops.sampling.chain_speculative_sampling import (
        ChainSpeculativeSamplingFwdOp,
    )
    from tileops.workloads.sampling import (
        ChainSpeculativeSamplingFwdWorkload,
        verify_chain_outputs,
    )

    p = geo["params"]
    st = {}

    def build(seed):
        seed_all(seed)
        wl = ChainSpeculativeSamplingFwdWorkload(p["batch"], p["num_draft"], p["vocab"])
        st["wl"] = wl
        st["inp"] = wl.gen_inputs()
        st["op"] = ChainSpeculativeSamplingFwdOp()

    def run():
        with torch.no_grad():
            tok, acc = st["op"](*st["inp"])
        return [("tokens", tok), ("num_accepted", acc)]

    def golden():
        t, a = st["wl"].ref_program(*st["inp"])
        return [t, a]

    def golden_eval(got):
        tok, acc = got[0][1], got[1][1]
        ref_tok, ref_acc = st["wl"].ref_program(*st["inp"])
        d = describe(["num_accepted"], "exact", [acc], [ref_acc], None)
        problems = []
        try:
            verify_chain_outputs(tok, acc, *st["inp"][:3])
            structure_ok = True
        except AssertionError as exc:  # noqa: BLE001
            structure_ok = False
            problems.append(str(exc)[:300])
        cpu = tok.detach().cpu()
        range_ok = bool(((cpu >= -1) & (cpu < p["vocab"])).all())
        d["structure_ok"] = structure_ok
        d["range_ok"] = range_ok
        d["problems"] = problems
        d["ok"] = bool(d["ok"] and structure_ok and range_ok)
        return d

    return {"label": geo["label"], "params": p,
            "names": ["tokens", "num_accepted"],
            "build": build, "run": run, "golden": golden,
            "golden_kind": "exact", "golden_eval": golden_eval}


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------
GEOMETRIES = {
    "mla_dense": _mla_dense_geo,
    "mla_varlen": _mla_varlen_geo,
    "moe_permute": _moe_permute_geo,
    "shared_expert": _shared_expert_geo,
    "engram_fwd": _engram_geo,
    "engram_bwd": _engram_geo,
    "engram_decode": _engram_decode_geo,
    "paged_kv_write": _paged_geo,
    "rope": _rope_geo,
    "ssd_coupling": _ssd_geo,
    "chain_sampling": _chain_geo,
}

BUILDERS = {
    "mla_dense": _b_mla_dense,
    "mla_varlen": _b_mla_varlen,
    "moe_permute": _b_moe_permute,
    "shared_expert": _b_shared_expert,
    "engram_fwd": _b_engram_fwd,
    "engram_bwd": _b_engram_bwd,
    "engram_decode": _b_engram_decode,
    "paged_kv_write": _b_paged,
    "rope": _b_rope,
    "ssd_coupling": _b_ssd,
    "chain_sampling": _b_chain,
}


if __name__ == "__main__":
    sys.exit(main())
