"""Stage-1 probe: BLOCK_N sweep and L0B double-version feasibility (_bwd_kernel).

Question (design brief): is the L0B capacity wall breakable by shrinking
BLOCK_N (`_BN`) so that the dominant B operand gets a second version, letting
the L1->L0 `kT`/`q`/`do` traffic hide under the Cube mad?

The probe is *measurement only*: every variant is a byte copy of the pinned
production baseline (`perf_opt/_bwd_kernel.py`, sha 83f4be75...) with exactly
one knob changed, compiled from that copy and launched with the same inputs.

Variants
  base      untouched baseline (sha asserted)
  b80       `_BN = 96 -> 80` (the brief's P4: BLOCK_N effect alone)
  b64       `_BN = 64`       (brief P2)
  b48       `_BN = 48`       (brief P2; the only BN where `b_hi` fits twice)
  b80d/b96d `_BN = 80/96` + a *second* L0B version of `b_hi` (the brief's P1).
            Both are over the 64 KiB L0B budget by construction; included to
            learn whether the toolchain rejects the over-allocation.
  b48d      `_BN = 48` + second `b_hi` version: the only *constructible*
            double-buffer point (2*18432 + 24576 = 61440 B).

The double-version edit is exactly the brief's P1: `b_hi` gets a second static
name and the two half bodies of the v4 rotation use one version each, so the
other half's `kT` copy no longer waits for this half's dV mad. Nothing else
changes (no reordering, no arithmetic).

Stages (run in this order):
  --stage prep      write the variant files + sha256
  --stage time8k    production geometry (B=2, S=8192, H=128, causal, bf16):
                    alternating A/B/B/A launches, harness wall time
  --stage small     correctness vs the module's own fp64 golden + dk/dv ulp
                    against the baseline on three small geometries
                    (causal / shift+non-causal / non-divisible tail)
  --stage capacity  compile the over-budget variants and report the outcome

Usage:
  source .agents/platforms/toolchains/ascend/env-950pr.sh
  TMPDIR=/workspace /workspace/venv-ascend950/bin/python design_probe_bn.py \
      --stage all [--variants base,b80,...] [--device]
"""
import argparse
import hashlib
import importlib.util
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(os.path.dirname(HERE), "perf_opt", "_bwd_kernel.py")
BASE_SHA = "83f4be757e013b6fe9d36e82f027bb34020990a278aff45cb4e675720673480d"
JSON_OUT = os.path.join(HERE, "design_probe_bn_results.json")
_BARE_B_HI = __import__("re").compile(r"\bb_hi\b")


# ---------------------------------------------------------------------------
# variant files
# ---------------------------------------------------------------------------
def sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _sub(src, old, new, count=1):
    n = src.count(old)
    if n != count:
        raise AssertionError(f"expected {count} occurrence(s), found {n}: {old[:90]!r}")
    return src.replace(old, new)


def double_version_b_hi(src):
    """Give the dominant L0B operand (`b_hi`) a second static version.

    `b_hi` carries `kT` (192, _BN) and the `qT` / `doT` slabs.  Two versions, one
    per half body of the v4 rotation, remove the WAR edge
    `mad(dV of body A) -> copy(kT of body B)`.  The consumer is chosen by
    *static name* (an L0 operand region needs a static origin), which is why the
    rotation's two half bodies are what makes this expressible at all.
    """
    src = _sub(
        src,
        "            b_hi = T.alloc_l0b((dim_qk, _BN), dt)  "
        "# qT / doT / kT (kT reloaded last)",
        "            b_hi0 = T.alloc_l0b((dim_qk, _BN), dt)  "
        "# version A (half body A)\n"
        "            b_hi1 = T.alloc_l0b((dim_qk, _BN), dt)  "
        "# version B (half body B) -- PROBE",
    )
    src = _sub(
        src,
        "_scores(k_s, kT_s, v_s, q_s0, do_s0, a_k, b_hi, b_lo, st_c, dpt_c, st_u0, dp_u0)",
        "_scores(k_s, kT_s, v_s, q_s0, do_s0, a_k, b_hi0, b_lo, st_c, dpt_c, st_u0, dp_u0)",
    )
    src = _sub(
        src,
        "_scores(k_s, kT_s, v_s, q_s1, do_s1, a_k, b_hi, b_lo, st_c, dpt_c, st_u1, dp_u1)",
        "_scores(k_s, kT_s, v_s, q_s1, do_s1, a_k, b_hi1, b_lo, st_c, dpt_c, st_u1, dp_u1)",
    )
    # four `_gradients` call sites: body A, body B, drain x2.  Each is matched with
    # its own lagged offset so the macro definition and the in-macro `T.gemm` are
    # never touched.
    calls = [
        ("_gradients(pT_s1, dsT_s1, doT_s1, qT_s1, kT_s, a_k, a_p, a_t, b_hi,\n"
         "                               dq_c, dk_c, dv_c, dq_acc, b, m0_a - _BM, h,",
         "b_hi0"),
        ("_gradients(pT_s0, dsT_s0, doT_s0, qT_s0, kT_s, a_k, a_p, a_t, b_hi,\n"
         "                               dq_c, dk_c, dv_c, dq_acc, b, m0_b - _BM, h,",
         "b_hi1"),
        ("_gradients(pT_s0, dsT_s0, doT_s0, qT_s0, kT_s, a_k, a_p, a_t, b_hi,\n"
         "                           dq_c, dk_c, dv_c, dq_acc, b, last * _BM, h,",
         "b_hi0"),
        ("_gradients(pT_s1, dsT_s1, doT_s1, qT_s1, kT_s, a_k, a_p, a_t, b_hi,\n"
         "                           dq_c, dk_c, dv_c, dq_acc, b, last * _BM, h,",
         "b_hi0"),
    ]
    for old, ver in calls:
        src = _sub(src, old, old.replace("a_t, b_hi,", f"a_t, {ver},"))
    # drain: reload kT into version A (free: the last body is B when this branch
    # runs, and version A otherwise has no pending reader either)
    src = _sub(src, "\n                T.copy(kT_s, b_hi)\n",
               "\n                T.copy(kT_s, b_hi0)\n", count=2)
    if src.count("b_hi = T.alloc_l0b") or src.count("b_hi0 = T.alloc_l0b") != 1 \
            or src.count("b_hi1 = T.alloc_l0b") != 1:
        raise AssertionError("b_hi allocation rewrite failed")
    for ln in src.splitlines():
        if ln.lstrip().startswith("def "):
            continue
        if ("_scores(k_s" in ln or "_gradients(p" in ln
                or ("T.copy(kT_s" in ln and len(ln) - len(ln.lstrip()) > 8)) \
                and _BARE_B_HI.search(ln):
            raise AssertionError(f"a call site still uses the single buffer: {ln.strip()}")
    return src


VARIANTS = {
    "base": dict(bn=96, double=False),
    "b80": dict(bn=80, double=False),
    "b64": dict(bn=64, double=False),
    "b48": dict(bn=48, double=False),
    "b80d": dict(bn=80, double=True),
    "b96d": dict(bn=96, double=True),
    "b48d": dict(bn=48, double=True),
    "b32": dict(bn=32, double=False),
    "b64d": dict(bn=64, double=True),
    "b32d": dict(bn=32, double=True),
    "b88": dict(bn=88, double=False),
    "b128": dict(bn=128, double=False),
    "b72": dict(bn=72, double=False),
}


def variant_path(name):
    return os.path.join(HERE, f"design_probe_bn_{name}.py")


def make_variant(name):
    cfg = VARIANTS[name]
    src = open(BASE).read()
    if sha256(BASE) != BASE_SHA:
        raise SystemExit("baseline sha drifted; refusing to build variants")
    if cfg["bn"] != 96:
        src = _sub(src, "_BN = 96  # key rows of one block (DESIGN.md 5.2)",
                   f"_BN = {cfg['bn']}  # key rows of one block (PROBE: {name})")
    if cfg["double"]:
        src = double_version_b_hi(src)
    src = src.replace('"""_bwd_kernel (ascend)', f'"""_bwd_kernel (ascend) [PROBE {name}]')
    path = variant_path(name)
    with open(path, "w") as fh:
        fh.write(src)
    return path


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# stages
# ---------------------------------------------------------------------------
def stage_prep(names):
    rows = {}
    print(f"[prep] baseline {BASE}\n[prep] sha256 {sha256(BASE)}", flush=True)
    assert sha256(BASE) == BASE_SHA
    for n in names:
        p = make_variant(n)
        rows[n] = dict(path=os.path.relpath(p, HERE), sha256=sha256(p), **VARIANTS[n])
        print(f"[prep] {n:5s} bn={VARIANTS[n]['bn']:3d} double={VARIANTS[n]['double']!s:5s} "
              f"sha256={rows[n]['sha256'][:16]} {rows[n]['path']}", flush=True)
    return rows


def _mk_inputs(torch, mod, B, S_q, S_kv, H, dev="npu", seed=0, causal=True):
    dt = torch.bfloat16
    g = torch.Generator().manual_seed(seed)
    def rnd(shape):
        return torch.randn(shape, generator=g, dtype=torch.float32).to(dev).to(dt)
    q = rnd((B, S_q, H, 192))
    k = rnd((B, S_kv, H, 192))
    v = rnd((B, S_kv, H, 128))
    do = rnd((B, S_q, H, 128))
    scale = 192 ** -0.5
    t0 = time.perf_counter()
    lse, delta = mod._stats_npu(q, k, v, do, causal, chunk=4096)
    print(f"[in] B={B} S_q={S_q} S_kv={S_kv} H={H} causal={int(causal)} "
          f"stats {time.perf_counter() - t0:.1f}s", flush=True)
    return dict(q=q, k=k, v=v, do=do, lse=lse, delta=delta, scale=scale,
                B=B, S_q=S_q, S_kv=S_kv, H=H, causal=causal)


def _launch_args(torch, mod, inp):
    B, S_q, S_kv, H, dt = inp["B"], inp["S_q"], inp["S_kv"], inp["H"], torch.bfloat16
    scale = inp["scale"]
    fn = mod._launch(B, H, 192, 128, S_q, S_kv, inp["causal"], scale, "bfloat16")
    dq = torch.zeros((B, S_q, H, 192), dtype=torch.float32, device="npu")
    dk = torch.empty((B, S_kv, H, 192), dtype=dt, device="npu")
    dv = torch.empty((B, S_kv, H, 128), dtype=dt, device="npu")
    cu = torch.zeros(B + 1, dtype=torch.int32, device="npu")
    args = (inp["q"], inp["k"], inp["v"], inp["do"], inp["lse"], inp["delta"],
            cu, cu, dq, dk, dv)
    return fn, args, (dq, dk, dv)


def time_launch(torch, fn, args):
    torch.npu.synchronize()
    t0 = time.perf_counter()
    fn(*args)
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1e6  # us


def n_iterations(B, H, S_q, S_kv, BN, BM=64):
    ntiles = (S_kv + BN - 1) // BN
    loop_ed = (S_q + BM - 1) // BM
    shift = S_kv - S_q
    it = 0
    for t in range(ntiles):
        n0 = t * BN
        st = max(0, (n0 - shift) // BM)
        it += loop_ed - st
    return it * H * B, ntiles, loop_ed


def stage_time8k(torch, names, B=2, S=8192, H=128, reps=2, tag="H128"):
    """Alternating A/B/B/A on the production geometry; ratio is the metric."""
    base = load(BASE, "probe_time_base")
    inp = _mk_inputs(torch, base, B, S, S, H, seed=7)
    out = {}
    fns = {}
    for n in names:
        m = base if n == "base" else load(variant_path(n), f"probe_time_{n}")
        t0 = time.perf_counter()
        fn, args, bufs = _launch_args(torch, m, inp)
        print(f"[8k] {n:5s} compile+launch {time.perf_counter() - t0:.0f}s", flush=True)
        fns[n] = (fn, args, bufs)
        it, ntiles, loop_ed = n_iterations(B, H, S, S, m._BN)
        out[n] = dict(bn=m._BN, iters=it, ntiles=ntiles, loop_ed=loop_ed, samples=[])
    # alternating protocol: A B B A, twice
    for rnd in range(reps):
        for n in ["base"] + [x for x in names if x != "base"]:
            for _ in range(2):
                us = time_launch(torch, fns[n][0], fns[n][1])
                out[n]["samples"].append(us)
        print(f"[8k] round {rnd} done: " +
              " ".join(f"{n}={out[n]['samples'][-1]:.0f}" for n in names), flush=True)
    b = statistics.median(out["base"]["samples"])
    for n in names:
        med = statistics.median(out[n]["samples"])
        out[n]["median_us"] = med
        out[n]["us_per_iter"] = med / out[n]["iters"]
        out[n]["vs_base_pct"] = (med / b - 1.0) * 100.0
        out[n]["H"] = H
        print(f"[8k:{tag}] {n:5s} bn={out[n]['bn']:3d} median={med:9.0f} us  "
              f"{out[n]['us_per_iter']:.3f} us/iter  iters={out[n]['iters']}  "
              f"vs base {out[n]['vs_base_pct']:+.2f}%", flush=True)
    return out


def _ulp_stats(torch, a, b):
    """bf16 bit distance (raw int16 difference; exact within one sign)."""
    ai = a.view(torch.int16).to(torch.int32)
    bi = b.view(torch.int16).to(torch.int32)
    d = (ai - bi).abs()
    return dict(max=int(d.max()), nonzero=int((d != 0).sum()), gt1=int((d > 1).sum()),
                cells=int(d.numel()))


def stage_small(torch, names):
    """Correctness vs the module's own fp64 golden + dk/dv ulp vs the baseline."""
    cases = [
        dict(tag="causal-1k", B=2, S_q=1024, S_kv=1024, H=4, causal=True, seed=3),
        dict(tag="shift-noncausal", B=1, S_q=1024, S_kv=1536, H=4, causal=False, seed=5),
        dict(tag="tail-1k", B=1, S_q=1000, S_kv=1000, H=2, causal=True, seed=9),
        dict(tag="tiny", B=3, S_q=192, S_kv=192, H=2, causal=True, seed=11),
    ]
    res = {}
    ref = None  # (tag -> (dk, dv, dq) of the baseline)
    helper = load(BASE, "probe_small_helper")
    mods = {n: (helper if n == "base" else load(variant_path(n), f"probe_small_{n}"))
            for n in names}
    for c in cases:
        inp = _mk_inputs(torch, helper, c["B"], c["S_q"],
                         c["S_kv"], c["H"], seed=c["seed"], causal=c["causal"])
        for n in names:
            m = mods[n]
            fn, args, bufs = _launch_args(torch, m, inp)
            fn(*args)
            torch.npu.synchronize()
            dq, dk, dv = (x.clone() for x in bufs)
            key = (c["tag"], n)
            row = dict(tag=c["tag"], bn=m._BN, double=VARIANTS[n]["double"])
            if ref is None:
                ref = {}
            if c["tag"] not in ref:
                ref[c["tag"]] = (dk, dv, dq)
                row["is_ref"] = True
            rdk, rdv, rdq = ref[c["tag"]]
            row["dk_ulp"] = _ulp_stats(torch, dk, rdk)
            row["dv_ulp"] = _ulp_stats(torch, dv, rdv)
            dd = (dq - rdq).abs()
            row["dq_max_abs"] = float(dd.max())
            row["dq_rel"] = float((dd / rdq.abs().clamp_min(1e-30)).max())
            # correctness against this variant's own fp64 golden
            ok, info = m.run_case("probe", f"{c['tag']}-{n}", c["B"], c["S_q"],
                                  c["S_kv"], c["H"], "bfloat16", seed=c["seed"],
                                  is_causal=c["causal"])
            row["golden_ok"] = bool(ok)
            row["golden_info"] = {k: (float(v) if isinstance(v, float) else v)
                                  for k, v in info.items() if not isinstance(v, list)}
            res[f"{c['tag']}|{n}"] = row
            print(f"[small] {c['tag']:14s} {n:5s} bn={m._BN:3d} d={int(VARIANTS[n]['double'])} "
                  f"dk max_ulp={row['dk_ulp']['max']:2d} (gt1 {row['dk_ulp']['gt1']}/"
                  f"{row['dk_ulp']['cells']}) dv max_ulp={row['dv_ulp']['max']:2d} "
                  f"(gt1 {row['dv_ulp']['gt1']}) dq rel={row['dq_rel']:.2e} "
                  f"golden={'PASS' if ok else 'FAIL'}", flush=True)
            del dq, dk, dv, bufs
        del inp
    return res


def stage_capacity(torch, names):
    """Compile the over-budget variants and report what the toolchain does."""
    out = {}
    for n in names:
        m = load(variant_path(n), f"probe_cap_{n}")
        t0 = time.perf_counter()
        try:
            fn = m._launch(1, 1, 192, 128, 128, 128, True, 192 ** -0.5, "bfloat16")
            src = fn.get_kernel_source()
            import re
            offs = sorted({int(x) for x in re.findall(r"buf_dyn_l0b \+ (\d+)", src)})
            print(f"[cap] {n:5s} COMPILED in {time.perf_counter() - t0:.0f}s; "
                  f"l0b element offsets seen {offs}", flush=True)
            out[n] = dict(compiled=True, offsets=offs)
        except Exception as exc:  # noqa: BLE001 - the outcome is the datum
            full = str(exc)
            import re
            errs = [ln.strip() for ln in full.splitlines() if "error:" in ln]
            kind = (errs[0][:300] if errs else full.splitlines()[0][:300])
            print(f"[cap] {n:5s} REFUSED in {time.perf_counter() - t0:.0f}s: {kind}",
                  flush=True)
            out[n] = dict(compiled=False, error_kind=kind, error=full[:4000])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["prep", "time8k", "small", "capacity", "all"])
    ap.add_argument("--variants", default="base,b80,b64,b48,b48d")
    ap.add_argument("--cap-variants", default="b80d,b96d")
    ap.add_argument("--geom", default="128:base,b64;64:base,b64,b32",
                    help="timing geometries: H:variants;H:variants")
    args = ap.parse_args()
    names = [x for x in args.variants.split(",") if x]
    caps = [x for x in args.cap_variants.split(",") if x]

    out = {}
    if os.path.exists(JSON_OUT):
        out = json.load(open(JSON_OUT))
    if args.stage in ("prep", "all"):
        out["baseline"] = dict(path=os.path.relpath(BASE, HERE), sha256=sha256(BASE))
        out["variants"] = stage_prep(names + caps)
        json.dump(out, open(JSON_OUT, "w"), indent=1)

    torch = None
    if args.stage in ("time8k", "small", "capacity", "all"):
        import torch  # noqa: F811
        import torch_npu  # noqa: F401
    if args.stage in ("time8k", "all"):
        out.setdefault("time8k", {})
        for spec in args.geom.split(";"):
            mm = spec.split(":")
            hh = int(mm[0]); gg = mm[1].split(",") if len(mm) > 1 else names
            out["time8k"][f"H{hh}"] = stage_time8k(torch, gg, H=hh, tag=f"H{hh}")
            json.dump(out, open(JSON_OUT, "w"), indent=1)
    if args.stage in ("capacity", "all"):
        out["capacity"] = stage_capacity(torch, caps)
        json.dump(out, open(JSON_OUT, "w"), indent=1)
    if args.stage in ("small", "all"):
        out["small"] = stage_small(torch, names)
        json.dump(out, open(JSON_OUT, "w"), indent=1)
    print("[probe] done ->", JSON_OUT, flush=True)


if __name__ == "__main__":
    sys.exit(main())
