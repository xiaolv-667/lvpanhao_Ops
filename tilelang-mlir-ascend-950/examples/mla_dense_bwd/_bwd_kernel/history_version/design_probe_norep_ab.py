#!/usr/bin/env python3
"""Stage 1 design probe (revision "no re-read"): L1->L0 transpose vs L1 copies, V knob.

The deployed kernel (``perf_opt/_bwd_kernel.py``, sha256 ``51dc0e81...``) materialises
``qT_s``/``doT_s`` per iteration because DESIGN v4/v5 assumed the only free transpose
is ``GM -> L1``.  A varlen probe has since measured that ``asc_copy_l12l0b_transpose``
(L1 -> L0B, ``T.copy(..., transpose=True)``) costs the same as the plain copy
(323.2 vs 324.1 ns).  If that holds here, the two transposed L1 copies and their
second GM read disappear, which frees L1 for a prefetch depth the design has never
measured (``V=3``).

Arms (all generated *from the deployed file*, sha printed for every arm):

  ``A``  the deployed baseline, byte-identical (sha256 ``51dc0e81...``).
  ``P1`` ``qT_s`` deleted: dK's B operand becomes
         ``T.copy(q_s, b_hi[0:dim_qk, 0:_BM], transpose=True)`` (same GEMM shape).
  ``P2`` ``P1`` + ``doT_s`` deleted (dV's B operand, same treatment).
  ``P3`` ``P2`` + ``V=3``: three statically named versions of the four remaining
         per-iteration L1 buffers, i.e. three half bodies per ``T.serial`` step
         (``F -> GA -> EP -> GB(prev version)`` each), drain by ``(n_it-1) % 3``.
  ``P4`` ``P3`` reached through ``n_ver=4`` (optional; only run on request).

Timing is measured **in one session, alternating A/B/B/A** because the whole point of
this round is that cross-session numbers are not comparable (v5 was rejected after a
-4% local measurement turned into +28.7% in production).  Every arm is measured with
the same tensors, same stream, same order pattern; the harness number is only used as
a *ratio* against arm ``A`` of the same session.

Numerics: ``dk``/``dv`` must be **bitwise** equal to arm ``A`` (the rotation/depth
changes no accumulation order); ``dq_acc`` is an fp32 store-atomic target, so the
cross-block arrival order may differ by ~1e-7 relative.

Usage (from outside the repo root, so the dev-root ``tilelang/`` does not shadow the
installed one):

    source .agents/platforms/toolchains/ascend/env-950pr.sh
    TMPDIR=/workspace /workspace/venv-ascend950/bin/python \\
        examples/mla_dense_bwd/_bwd_kernel/history_version/design_probe_norep_ab.py \\
        --cases 8k,kimi --arms A,P1,P2,P3 --reps 5
"""

import argparse
import hashlib
import importlib.util
import os
import sys
import time

import torch
import torch_npu  # noqa: F401  -- registers torch.npu

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(TASK, "..", "..", ".."))
BASE = os.path.join(
    TASK, "..", "..", "TileOPs", "..", "..", "..", "..", "..",
)
# resolve explicitly instead of walking: the deployed body lives in the TileOPs package
BASE = "/workspace/tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/attention/" \
       "mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py"

_DQK, _DV = 192, 128
_DTYPE = "bfloat16"
_CASES = {
    # production shapes (DESIGN.md 8.3 / 14.1): batch, seq, heads
    "8k": (2, 8192, 128),
    "kimi": (1, 8192, 64),
    "4k": (1, 4096, 128),
    "3k": (4, 3072, 16),
}

# ---------------------------------------------------------------------------
# 1. variant generation (textual, asserted, sha-recorded)
# ---------------------------------------------------------------------------
_ALLOC_0 = "            q_s0 = T.alloc_l1((_BM, dim_qk), dt)"
_ALLOC_1 = '            dlt_u1 = T.alloc_shared((_BM,), "float32")\n'
_LOOP_0 = "            n_it = loop_ed - loop_st  # block-level scalar, >= 1"
_LOOP_1 = "            # ---- block tail: dk = scale * cast(dk_c), dv = cast(dv_c) --------"
_FILL_0 = "    @T.macro\n    def _fill("
_FILL_1 = "    @T.macro\n    def _scores("


def _sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _sub(src, old, new, count=1):
    got = src.count(old)
    if got != count:
        raise SystemExit(f"patch anchor hit {got} times (want {count}): {old[:70]!r}")
    return src.replace(old, new)


def _fill_block(keep_qT, keep_doT):
    sig = "    @T.macro\n    def _fill(q, dout, lse, delta, q_s, do_s"
    sig += ", qT_s" if keep_qT else ""
    sig += ", doT_s" if keep_doT else ""
    sig += ", lse_u, dlt_u, b, h, m0):\n"
    body = ['        """F(k): the query-row loads plus the two head-major statistics."""\n']
    body.append("        T.copy(q[b, m0 : m0 + _BM, h, :], q_s)\n")
    body.append("        T.copy(dout[b, m0 : m0 + _BM, h, :], do_s)\n")
    if keep_qT:
        body.append("        T.copy(q[b, m0 : m0 + _BM, h, :], qT_s, transpose=True)\n")
    if keep_doT:
        body.append("        T.copy(dout[b, m0 : m0 + _BM, h, :], doT_s, transpose=True)\n")
    body.append("        T.copy(lse[b, h, m0 : m0 + _BM], lse_u)\n")
    body.append("        T.copy(delta[b, h, m0 : m0 + _BM], dlt_u)\n\n")
    return sig + "".join(body)


def _alloc_block(n_ver, keep_qT, keep_doT):
    out = []
    for v in range(n_ver):
        out.append(f"            q_s{v} = T.alloc_l1((_BM, dim_qk), dt)\n")
        if keep_qT:
            out.append(f"            qT_s{v} = T.alloc_l1((dim_qk, _BM), dt)\n")
        out.append(f"            do_s{v} = T.alloc_l1((_BM, dim_v), dt)\n")
        if keep_doT:
            out.append(f"            doT_s{v} = T.alloc_l1((dim_v, _BM), dt)\n")
        out.append(f"            pT_s{v} = T.alloc_l1((_BN, _BM), dt)\n")
        out.append(f"            dsT_s{v} = T.alloc_l1((_BN, _BM), dt)\n")
        out.append(f'            lse_u{v} = T.alloc_shared((_BM,), "float32")\n')
        out.append(f'            dlt_u{v} = T.alloc_shared((_BM,), "float32")\n')
    return "".join(out)


def _fill_call(v, m0):
    a = f"q_s{v}, do_s{v}"
    if _KEEP[0]:
        a += f", qT_s{v}"
    if _KEEP[1]:
        a += f", doT_s{v}"
    return f"_fill(q, dout, lse, delta, {a}, lse_u{v}, dlt_u{v}, b, h, {m0})"


_KEEP = [True, True]  # (qT, doT) for the arm currently being generated


def _loop_block(n_ver):
    keep_qT, keep_doT = _KEEP
    # the buffers ``_gradients`` reads for its two B operands: the transposed
    # L1 copies when kept, otherwise the natural ``q_s``/``do_s`` of that version
    bq = (lambda v: f"qT_s{v}") if keep_qT else (lambda v: f"q_s{v}")
    bdo = (lambda v: f"doT_s{v}") if keep_doT else (lambda v: f"do_s{v}")
    out = []
    out.append("            n_it = loop_ed - loop_st  # block-level scalar, >= 1\n")
    out.append(f"            n_half = (n_it + {n_ver - 1}) // {n_ver}\n")
    out.append("            for i in T.serial(n_half):\n")
    for j in range(n_ver):
        prev = (j - 1) if j else (n_ver - 1)
        ind = "                "
        out.append(f"{ind}# ---- half body {j} (version {j}) --------------------\n")
        if j == 0:
            out.append(f"{ind}kq_{j} = loop_st + i * {n_ver}\n")
        else:
            out.append(f"{ind}kq_{j} = kq_{j - 1} + 1\n")
        guard = "            " if j == 0 else f"{ind}"
        if j == 0:
            out.append(f"{ind}m0_{j} = kq_{j} * _BM\n")
            out.append(f"{ind}{_fill_call(j, f'm0_{j}')}\n")
            out.append(f"{ind}_scores(k_s, kT_s, v_s, q_s{j}, do_s{j}, a_k, b_hi, b_lo, "
                       f"st_c, dpt_c, st_u{j % 2}, dp_u{j % 2})\n")
            out.append(f"{ind}_epilogue(sid, st_u{j % 2}, dp_u{j % 2}, p16_u, dsT_u, "
                       f"lse_u{j}, dlt_u{j}, pT_s{j}, dsT_s{j}, n0, m0_{j})\n")
            out.append(f"{ind}if kq_{j} > loop_st:\n")
            out.append(f"{ind}    _gradients(pT_s{prev}, dsT_s{prev}, {bdo(prev)}, {bq(prev)}, "
                       f"kT_s, a_k, a_p, a_t, b_hi,\n")
            out.append(f"{ind}               dq_c, dk_c, dv_c, dq_acc, b, m0_{j} - _BM, h,\n")
            out.append(f"{ind}               kq_{j} - 1 == loop_st)\n")
        else:
            out.append(f"{ind}if kq_{j} < loop_ed:\n")
            inner = ind + "    "
            out.append(f"{inner}m0_{j} = kq_{j} * _BM\n")
            out.append(f"{inner}{_fill_call(j, f'm0_{j}')}\n")
            out.append(f"{inner}_scores(k_s, kT_s, v_s, q_s{j}, do_s{j}, a_k, b_hi, b_lo, "
                       f"st_c, dpt_c, st_u{j % 2}, dp_u{j % 2})\n")
            out.append(f"{inner}_epilogue(sid, st_u{j % 2}, dp_u{j % 2}, p16_u, dsT_u, "
                       f"lse_u{j}, dlt_u{j}, pT_s{j}, dsT_s{j}, n0, m0_{j})\n")
            out.append(f"{inner}_gradients(pT_s{prev}, dsT_s{prev}, {bdo(prev)}, {bq(prev)}, "
                       f"kT_s, a_k, a_p, a_t, b_hi,\n")
            out.append(f"{inner}           dq_c, dk_c, dv_c, dq_acc, b, m0_{j} - _BM, h,\n")
            out.append(f"{inner}           kq_{j} - 1 == loop_st)\n")
    out.append("\n")
    out.append("            # ---- drain: GB(loop_ed-1) has no next half body ----\n")
    out.append("            last = loop_ed - 1\n")
    for j in range(n_ver):
        kw = "if" if j == 0 else "elif"
        out.append(f"            {kw} (n_it - 1) % {n_ver} == {j}:\n")
        out.append("                T.copy(kT_s, b_hi)\n")
        out.append(f"                _gradients(pT_s{j}, dsT_s{j}, {bdo(j)}, {bq(j)}, kT_s, "
                   "a_k, a_p, a_t, b_hi,\n")
        out.append("                           dq_c, dk_c, dv_c, dq_acc, b, last * _BM, h,\n")
        out.append("                           last == loop_st)\n")
    out.append("\n")
    return "".join(out)


def variant_source(n_ver, keep_qT, keep_doT):
    _KEEP[0], _KEEP[1] = keep_qT, keep_doT
    with open(BASE) as fh:
        src = fh.read()
    if not (keep_qT and keep_doT):
        a, b = src.index(_FILL_0), src.index(_FILL_1)
        src = src[:a] + _fill_block(keep_qT, keep_doT) + src[b:]
        if not keep_qT:
            src = _sub(src, "        T.copy(qT_p, b_hi[0:dim_qk, 0:_BM])",
                       "        T.copy(qT_p, b_hi[0:dim_qk, 0:_BM], transpose=True)")
        if not keep_doT:
            src = _sub(src, "        T.copy(doT_p, b_hi[0:dim_v, 0:_BM])",
                       "        T.copy(doT_p, b_hi[0:dim_v, 0:_BM], transpose=True)")
    a = src.index(_ALLOC_0)
    b = src.index(_ALLOC_1) + len(_ALLOC_1)
    src = src[:a] + _alloc_block(n_ver, keep_qT, keep_doT) + src[b:]
    a = src.index(_LOOP_0)
    b = src.index(_LOOP_1)
    src = src[:a] + _loop_block(n_ver) + src[b:]
    src = _sub(src, "    if n_versions != 2:", f"    if n_versions != {n_ver}:")
    src = _sub(src, "    a2_fast=True, n_versions=2,", f"    a2_fast=True, n_versions={n_ver},")
    return src


ARMS = {
    # name: (n_ver, keep_qT, keep_doT)
    "P1": (2, False, True),
    "P2": (2, False, False),
    "P3": (3, False, False),
    "P4": (4, False, False),
    # P5: the pure V knob on the *deployed* body (keeps both transposed L1 copies).
    # L1 = 3 x 106 496 + 98 304 = 417 792 B (79.7%) -- the number the design called
    # "V=3, never measured".
    "P5": (3, True, True),
    "P6": (4, True, True),   # V=4 on the deployed body: 4 x 106 496 + 98 304 = 524 288 B (100.0%)
}


def write_variants(names):
    paths = {}
    for name in names:
        if name in ("A", "A2"):
            # A2 = the same file loaded a second time: the *dq atomic-order floor*
            # control (dk/dv must still be bitwise, dq differs by arrival order).
            paths[name] = BASE
            continue
        n_ver, kq, kd = ARMS[name]
        src = variant_source(n_ver, kq, kd)
        path = os.path.join(HERE, f"design_probe_norep_{name.lower()}.py")
        with open(path, "w") as fh:
            fh.write(src)
        paths[name] = path
    return paths


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 2. tensors
# ---------------------------------------------------------------------------
def make_inputs(batch, sq, skv, heads, seed=0):
    """Inputs + the two per-query statistics.

    The statistics are computed exactly when the score matrix fits (the numeric
    cases); for the production shapes a dense score matrix would be tens of GB,
    so a *synthetic* ``lse``/``delta`` keeps ``exp`` in range instead.  Neither
    timing nor the bitwise A/B compare depends on their values being exact.
    """
    gen = torch.Generator().manual_seed(seed)
    td = torch.bfloat16
    f32 = lambda sh: torch.randn(sh, generator=gen, dtype=torch.float32)
    q = f32((batch, sq, heads, _DQK)).to(td)
    k = f32((batch, skv, heads, _DQK)).to(td)
    v = f32((batch, skv, heads, _DV)).to(td)
    dout = f32((batch, sq, heads, _DV)).to(td)
    scale = _DQK ** -0.5
    if batch * heads * sq * skv <= 8e7:
        qh = q.float().permute(0, 2, 1, 3)
        kh = k.float().permute(0, 2, 1, 3)
        s = (qh @ kh.transpose(-1, -2)) * scale
        lse = torch.logsumexp(s, dim=-1).contiguous()
        p = torch.softmax(s, dim=-1)
        delta = torch.einsum("bhqv,bhvd->bhq", p, dout.float().permute(0, 2, 1, 3))
        del s, p
        lse, delta = lse.contiguous(), delta.contiguous()
    else:
        lse = torch.full((batch, heads, sq), 8.0, dtype=torch.float32)
        delta = torch.full((batch, heads, sq), 0.1, dtype=torch.float32)
        del k, v
        k = f32((batch, skv, heads, _DQK)).to(td)
        v = f32((batch, skv, heads, _DV)).to(td)
    dev = "npu"
    return {
        "q": q.reshape(batch * sq, heads, _DQK).to(dev),
        "k": k.reshape(batch * skv, heads, _DQK).to(dev),
        "v": v.reshape(batch * skv, heads, _DV).to(dev),
        "dout": dout.reshape(batch * sq, heads, _DV).to(dev),
        "lse": lse.to(dev),
        "delta": delta.to(dev),
        "cu_q": (torch.arange(batch + 1, dtype=torch.int32) * sq).to(dev),
        "cu_kv": (torch.arange(batch + 1, dtype=torch.int32) * skv).to(dev),
    }


def make_outputs(batch, sq, skv, heads):
    dev = "npu"
    return {
        "dq_acc": torch.zeros((batch, sq, heads, _DQK), dtype=torch.float32, device=dev),
        "dk": torch.zeros((batch, skv, heads, _DQK), dtype=torch.bfloat16, device=dev),
        "dv": torch.zeros((batch, skv, heads, _DV), dtype=torch.bfloat16, device=dev),
    }


def launch_args(inp, out, batch, sq, skv, heads):
    return (
        inp["q"].view(batch, sq, heads, _DQK),
        inp["k"].view(batch, skv, heads, _DQK),
        inp["v"].view(batch, skv, heads, _DV),
        inp["dout"].view(batch, sq, heads, _DV),
        inp["lse"],
        inp["delta"],
        inp["cu_q"],
        inp["cu_kv"],
        out["dq_acc"],
        out["dk"],
        out["dv"],
    )


# ---------------------------------------------------------------------------
# 3. numeric A/B (dk/dv bitwise, dq relative) and alternating timing
# ---------------------------------------------------------------------------
_NUM_CASES = [
    # (batch, s_q, s_kv, heads, causal) -- every drain arm of V=2/V=3/V=4 + tails
    (1, 96, 96, 1, True),      # n_it = 1
    (1, 128, 128, 1, True),    # n_it = 2
    (1, 288, 288, 1, True),    # n_it = 3
    (1, 384, 384, 1, True),    # n_it = 4
    (1, 480, 480, 1, True),    # n_it = 5
    (1, 576, 576, 1, True),    # n_it = 6
    (2, 512, 512, 4, True),    # tail block + B=2 4-D view    (L0-9)
    (2, 512, 512, 4, False),   # non-causal                   (L0-10)
    (1, 512, 608, 2, True),    # shift>0 + tail               (L0-11)
]


def numeric(mods, names, verbose=True, only=None):
    rows = []
    cases = _NUM_CASES if not only else [_NUM_CASES[i] for i in only]
    for batch, sq, skv, heads, causal in cases:
        inp = make_inputs(batch, sq, skv, heads, seed=7)
        ref = ref_out = None
        for name in names:
            out = make_outputs(batch, sq, skv, heads)
            fn = mods[name]._launch(batch, heads, _DQK, _DV, sq, skv, causal,
                                    _DQK ** -0.5, _DTYPE, True)
            fn(*launch_args(inp, out, batch, sq, skv, heads))
            torch.npu.synchronize()
            got = {kk: vv.cpu() for kk, vv in out.items()}
            if ref is None:
                ref = got
                if verbose:
                    print(f"[NUM] {name:3s} ref B={batch} S_q={sq} S_kv={skv} H={heads} "
                          f"causal={int(causal)} |dk|max={got['dk'].float().abs().max():.3e}",
                          flush=True)
                del out
                continue
            dk_bw = bool(torch.equal(got["dk"], ref["dk"]))
            dv_bw = bool(torch.equal(got["dv"], ref["dv"]))
            den = ref["dq_acc"].abs().clamp_min(1e-30)
            dq_rel = float(((got["dq_acc"] - ref["dq_acc"]).abs() / den).max())
            dk_gap = float((got["dk"].float() - ref["dk"].float()).abs().max())
            dv_gap = float((got["dv"].float() - ref["dv"].float()).abs().max())
            rows.append((name, batch, sq, skv, heads, causal, dk_bw, dv_bw, dk_gap, dv_gap, dq_rel))
            if verbose:
                print(f"[NUM] {name:3s} B={batch} S_q={sq} S_kv={skv} H={heads} "
                      f"causal={int(causal)} dk_bit={dk_bw} dv_bit={dv_bw} "
                      f"dk_gap={dk_gap:.1e} dv_gap={dv_gap:.1e} dq_rel={dq_rel:.2e}", flush=True)
            del out, got
        del inp, ref
        torch.npu.empty_cache()
    return rows


def bench(mods, names, case, reps, order_start="baseline"):
    batch, seq, heads = _CASES[case]
    scale = _DQK ** -0.5
    kernels = {}
    for name in names:
        kernels[name] = mods[name]._launch(batch, heads, _DQK, _DV, seq, seq, True,
                                          scale, _DTYPE, True)
    inp = make_inputs(batch, seq, seq, heads, seed=3)
    out = make_outputs(batch, seq, seq, heads)
    args = launch_args(inp, out, batch, seq, seq, heads)
    for name in names:
        kernels[name](*args)
    torch.npu.synchronize()
    # A/B/B/A per round (palindrome over *all* arms) so warm-up and drift hit
    # every arm equally: [A,P1,P2,P3,P3,P2,P1,A]
    order = (names + names[::-1]) if order_start == "baseline" else (names[::-1] + names)
    times = {n: [] for n in names}
    for _ in range(reps):
        for name in order:
            torch.npu.synchronize()
            t0 = time.perf_counter()
            kernels[name](*args)
            torch.npu.synchronize()
            times[name].append((time.perf_counter() - t0) * 1e3)  # ms
    del inp, out, args, kernels
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default="8k,kimi")
    ap.add_argument("--arms", default="A,P1,P2,P3")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--numeric", default="1")
    ap.add_argument("--skip-time", action="store_true")
    ap.add_argument("--order-start", default="baseline", choices=("baseline", "variant"))
    ap.add_argument("--num-only", default="",
                    help="comma separated indices into _NUM_CASES")
    args = ap.parse_args()

    names = args.arms.split(",")
    print(f"[BASE] {BASE}", flush=True)
    print(f"[BASE] sha256 {_sha(BASE)}", flush=True)
    paths = write_variants(names)
    for name in names:
        print(f"[ARM] {name:3s} sha256 {_sha(paths[name])}  {paths[name]}", flush=True)
    mods = {}
    t0 = time.time()
    for name in names:
        mods[name] = load_mod(paths[name], f"norep_{name.lower()}")
        print(f"[LOAD] {name} in {time.time() - t0:.1f}s", flush=True)

    if args.numeric != "0":
        only = [int(x) for x in args.num_only.split(",")] if args.num_only else None
        numeric(mods, names, only=only)

    if not args.skip_time:
        for case in args.cases.split(","):
            t = time.time()
            times = bench(mods, names, case, args.reps, args.order_start)
            base = sorted(times[names[0]])
            med = base[len(base) // 2]
            best = base[0]
            print(f"[TIME] {case}: A best={best:.3f} ms med={med:.3f} "
                  f"(compile+run {time.time() - t:.0f}s)", flush=True)
            for name in names[1:]:
                v = sorted(times[name])
                if not v:
                    continue
                rb = v[0] / best
                rm = v[len(v) // 2] / med
                print(f"[TIME] {case}: {name} best={v[0]:.3f} ms med={v[len(v) // 2]:.3f} "
                      f"ratio_best={rb:.4f} ratio_med={rm:.4f} "
                      f"gain={(1 - rb) * 100:+.2f}% (best) / {(1 - rm) * 100:+.2f}% (med)",
                      flush=True)
                print(f"[TIME] {case}: {name} raw A={['%.3f' % x for x in times[names[0]]]} "
                      f"{name}={['%.3f' % x for x in times[name]]}", flush=True)
            del times
            torch.npu.empty_cache()


if __name__ == "__main__":
    main()
