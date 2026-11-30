"""Generate the Stage-4 dependency-attribution probe copies (diagnostic only).

Every probe is a byte copy of the deployed kernel
``.../mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py`` (sha256 53967036...) with
**asserted** textual patches, so ``diff`` is the complete design delta.  The
deployed file is never modified.

Probe list (each removes exactly one source of AIC occupancy / dependency):

* ``p1_no_ep``        : delete the three ``_epilogue`` calls (AIV EP + UB->L1
                        stores); the final dk/dv store is kept.
* ``p2_no_fixpipe``   : delete the two ``T.dual_copy(st_c/dpt_c -> UB)``
                        (L0C -> UB fixpipe legs) in ``_scores``.
* ``p3_no_atomic``    : delete the ``dq`` store-atomic (T.set_atomic + copy).
* ``p4_no_dv``        : delete only the dV GEMM instruction (operand copies
                        kept, so MTE1/L0 occupancy is unchanged).
* ``p5_v1``           : single half body per serial iteration
                        (``F -> GA -> EP -> GB``, no static 2/3-tile expansion,
                        no lagged GB, no drain).
* ``p6_gemm_only``    : keep only the five GEMMs and their operand movement
                        (``_fill`` + ``_scores``/``_gradients`` GEMMs); delete
                        EP, fixpipe, atomic, statistics loads and the final
                        dk/dv store.  This is the cube-only floor.

All probes are DIAGNOSTIC: p1/p2/p3/p4/p6 read stale pT/dsT/st_u or skip
outputs, so their numerics are intentionally wrong (except p5, which is a
semantics-preserving schedule change).  They are never proposed as candidates
without a separate correctness check.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEPLOY = (HERE.parents[2] / "TileOPs" / "tileops" / "kernels" / "attention"
          / "mla_varlen_bwd" / "mla_varlen_bwd_kernel" / "perf_opt" / "_bwd_kernel.py")
EXPECTED_SHA = "539670365a2081ee1f50ab37a907e344fae95dbd2701753e68efcb3a7417a6b9"


def patch(src: str, old: str, new: str) -> str:
    if src.count(old) != 1:
        raise SystemExit(f"patch anchor count={src.count(old)} != 1:\n{old[:200]}")
    return src.replace(old, new)


EP_A = """                        _epilogue(sid, st_u0, dp_u0, p16_u, dsT_u, lse_u0, dlt_u0,
                                  pT_s0, dsT_s0, n0, m0_a, len_q, len_kv, shift)
"""
EP_B = """                            _epilogue(sid, st_u1, dp_u1, p16_u, dsT_u, lse_u1, dlt_u1,
                                      pT_s1, dsT_s1, n0, m0_b, len_q, len_kv, shift)
"""
EP_C = """                            _epilogue(sid, st_u0, dp_u0, p16_u, dsT_u, lse_u2, dlt_u2,
                                      pT_s2, dsT_s2, n0, m0_c, len_q, len_kv, shift)
"""
FIXPIPE = """        # L0C -> UB: each AIV receives its own 48 key rows.
        T.dual_copy(st_c, st_u)
        T.dual_copy(dpt_c, dp_u)
"""
ATOMIC = """        # dQ accumulates across cores -> hardware store-atomic into fp32.
        T.set_atomic("add", "float32")
        T.copy(dq_c, dq_acc[qoff_p : qoff_p + _BM, h, :])
        T.set_atomic_none()
"""
DV_GEMM = """        T.gemm(a_k[0:_BN, 0:_BM], b_hi[0:dim_v, 0:_BM], dv_c, transpose_B=True,
               clear_accum=clear_prev)
"""

STATS_A = """                        T.copy(lse[h, qoff_a : qoff_a + _BM], lse_u0)
                        T.copy(delta[h, qoff_a : qoff_a + _BM], dlt_u0)
                        if kq_a + 1 < loop_ed:
                            T.copy(lse[h, qoff_a + _BM : qoff_a + 2 * _BM], lse_u1)
                            T.copy(delta[h, qoff_a + _BM : qoff_a + 2 * _BM], dlt_u1)
                        if kq_a + 2 < loop_ed:
                            T.copy(lse[h, qoff_a + 2 * _BM : qoff_a + 3 * _BM], lse_u2)
                            T.copy(delta[h, qoff_a + 2 * _BM : qoff_a + 3 * _BM], dlt_u2)
"""

LOOP_START = "                    # ---- half body A (version 0) ----\n"
LOOP_END = "                    # ---- block tail: dk = scale * cast(dk_c), dv = cast(dv_c) ----\n"
TAIL_START = "                    # ---- block tail: dk = scale * cast(dk_c), dv = cast(dv_c) ----\n"
COMPILE = "    fn = tilelang.compile(_bwd_main, target=\"ascend\")\n"

V1_BODY = """                    # probe p5: V=1, one half body per iteration, no lag.
                    for i in T.serial(n_it):
                        kq = loop_st + i
                        m0 = kq * _BM
                        qoff = q_start + m0
                        T.copy(lse[h, qoff : qoff + _BM], lse_u0)
                        T.copy(delta[h, qoff : qoff + _BM], dlt_u0)
                        _fill(q, dout, q_s0, do_s0, qT_s0, doT_s0, h, qoff)
                        _scores(k_s, v_s, q_s0, do_s0, a_k, b_lo, st_c, dpt_c,
                                st_u0, dp_u0)
                        _epilogue(sid, st_u0, dp_u0, p16_u, dsT_u, lse_u0, dlt_u0,
                                  pT_s0, dsT_s0, n0, m0, len_q, len_kv, shift)
                        _gradients(pT_s0, dsT_s0, doT_s0, qT_s0, kT_s, a_k, a_t,
                                   b_hi, dq_c, dk_c, dv_c, dq_acc, qoff, h,
                                   kq == loop_st)
"""


def base() -> str:
    raw = DEPLOY.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    if sha != EXPECTED_SHA:
        raise SystemExit(f"deployed kernel sha {sha} != {EXPECTED_SHA}")
    return raw.decode()


GATE = ("    _simd_body_gate(fn, (batch, heads, dim_qk, dim_v, is_causal, dtype, a2_fast))\n")


def write(name: str, src: str):
    src = patch(src, GATE, "    # probe: SIMD-body gate disabled (diagnostic copy)\n")
    out = HERE / f"{name}.py"
    out.write_text(src)
    print(f"[probe] {name:14s} {len(src):7d} B  sha={hashlib.sha256(src.encode()).hexdigest()[:16]}")


def main():
    s = base()
    write("p1_no_ep", patch(patch(patch(s, EP_A, "                        pass  # probe p1: EP(A) removed\n"),
                                  EP_B, "                            pass  # probe p1: EP(B) removed\n"),
                            EP_C, "                            pass  # probe p1: EP(C) removed\n"))

    write("p2_no_fixpipe", patch(s, FIXPIPE,
                                "        # probe p2: L0C->UB fixpipe removed (st_u/dp_u stale)\n"))

    write("p3_no_atomic", patch(s, ATOMIC,
                               "        # probe p3: dq store-atomic removed (dq_acc stale)\n"))

    write("p4_no_dv", patch(s, DV_GEMM,
                            "        # probe p4: dV GEMM removed (operand copies kept)\n"))

    start5 = s.index("                    n_third = (n_it + 2) // 3\n")
    end5 = s.index(TAIL_START)
    s5 = s[:start5] + V1_BODY + s[end5:]
    write("p5_v1", s5)

    s6 = s
    s6 = patch(s6, EP_A, "                        pass  # probe p6: EP(A) removed\n")
    s6 = patch(s6, EP_B, "                            pass  # probe p6: EP(B) removed\n")
    s6 = patch(s6, EP_C, "                            pass  # probe p6: EP(C) removed\n")
    s6 = patch(s6, FIXPIPE, "        # probe p6: fixpipe removed\n")
    s6 = patch(s6, ATOMIC, "        # probe p6: atomic removed\n")
    s6 = patch(s6, STATS_A, "                        # probe p6: statistics loads removed\n")
    s6 = patch(s6, TAIL_START, "                    # probe p6: dk/dv tail store removed\n")
    # drop everything from the tail marker to the compile call (store + casts)
    start = s6.index("                    # probe p6: dk/dv tail store removed\n")
    end = s6.index(COMPILE)
    s6 = s6[:start] + s6[end:]
    write("p6_gemm_only", s6)


if __name__ == "__main__":
    main()
