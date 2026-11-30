"""Generate real (correctness-preserving) candidates from the deployed kernel.

c1_ub_atomic
    Move the ``dq`` store-atomic off the AIC's L0C->GM path:
      L0C --fixpipe(dual_copy)--> UB (per AIV half) --AIV MTE3 atomic--> dq_acc.
    The AIC releases ``dq_c`` after the on-chip copy; the GM read-modify-write
    overlaps the next half body's GEMMs.  Three UB versions match the three
    statically expanded half bodies.  dk/dv paths are untouched.

This is the candidate suggested by the ablation ladder: removing the atomic
entirely (p3) is the only single change that moves cube share past 0.45.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPLOY = (HERE.parents[2] / "TileOPs" / "tileops" / "kernels" / "attention"
          / "mla_varlen_bwd" / "mla_varlen_bwd_kernel" / "perf_opt" / "_bwd_kernel.py")
EXPECTED_SHA = "539670365a2081ee1f50ab37a907e344fae95dbd2701753e68efcb3a7417a6b9"

GRAD_SIG = """    def _gradients(pT_p, dsT_p, doT_p, qT_p, kT_s, a_k, a_t, b_hi, dq_c, dk_c, dv_c,
                   dq_acc, qoff_p, h, clear_prev):
"""
GRAD_SIG_NEW = """    def _gradients(pT_p, dsT_p, doT_p, qT_p, kT_s, a_k, a_t, b_hi, dq_c, dk_c, dv_c,
                   dq_u, sid, dq_acc, qoff_p, h, clear_prev):
"""

ATOMIC = """        # dQ accumulates across cores -> hardware store-atomic into fp32.
        T.set_atomic("add", "float32")
        T.copy(dq_c, dq_acc[qoff_p : qoff_p + _BM, h, :])
        T.set_atomic_none()
"""
ATOMIC_NEW = """        # dQ accumulates across cores -> hardware store-atomic into fp32.
        # Candidate c1: L0C -> UB (on-chip fixpipe) releases dq_c immediately;
        # the GM store-atomic is then issued by each AIV on its own half tile
        # (MTE3), overlapping the next half body's GEMMs.
        T.dual_copy(dq_c, dq_u)
        T.set_atomic("add", "float32")
        T.copy(dq_u,
               dq_acc[qoff_p + T.cast(sid, "int32") * (_BM // 2) :
                      qoff_p + T.cast(sid, "int32") * (_BM // 2) + _BM // 2, h, :])
        T.set_atomic_none()
"""

UB_ALLOC_ANCHOR = """            dsT_u = T.alloc_shared((_HN, _BM), dt)
"""
UB_ALLOC_NEW = """            dsT_u = T.alloc_shared((_HN, _BM), dt)
            # Candidate c1: dq staging in UB, one 32x192 fp32 half per AIV.
            # One version (24 576 B) is the largest that fits the dynamic-UB
            # limit; the AIV atomic has one half body before the next dual_copy.
            dq_u0 = T.alloc_shared((_BM // 2, dim_qk), "float32")
"""

GATE = "    _simd_body_gate(fn, (batch, heads, dim_qk, dim_v, is_causal, dtype, a2_fast))\n"
GATE_NEW = "    # candidate: gate kept (epilogue unchanged)\n    _simd_body_gate(fn, (batch, heads, dim_qk, dim_v, is_causal, dtype, a2_fast))\n"


def patch(src: str, old: str, new: str, count: int = 1) -> str:
    n = src.count(old)
    if n != count:
        raise SystemExit(f"anchor count={n} != {count}:\n{old[:200]}")
    return src.replace(old, new)


def main():
    raw = DEPLOY.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != EXPECTED_SHA:
        raise SystemExit(f"deployed sha {sha} != {EXPECTED_SHA}")
    s = raw.decode()

    s = patch(s, GRAD_SIG, GRAD_SIG_NEW)
    s = patch(s, ATOMIC, ATOMIC_NEW)
    s = patch(s, UB_ALLOC_ANCHOR, UB_ALLOC_NEW)

    # Thread the per-version dq_u and sid through every _gradients call.
    pat = re.compile(
        r"_gradients\(pT_s(\d), dsT_s\1, doT_s\1, qT_s\1, kT_s, a_k, a_t,\n"
        r"(\s*)b_hi, dq_c, dk_c, dv_c, dq_acc,")
    def repl(m):
        v = m.group(1)
        u = "0"
        return (f"_gradients(pT_s{v}, dsT_s{v}, doT_s{v}, qT_s{v}, kT_s, a_k, a_t,\n"
                f"{m.group(2)}b_hi, dq_c, dk_c, dv_c, dq_u{u}, sid, dq_acc,")
    s, n = pat.subn(repl, s)
    if n != 6:
        raise SystemExit(f"_gradients call sites patched={n} != 6")

    out = HERE / "c1_ub_atomic.py"
    out.write_text(s)
    print(f"[candidate] c1_ub_atomic {len(s)} B sha={hashlib.sha256(s.encode()).hexdigest()[:16]} sites={n}")


if __name__ == "__main__":
    main()
