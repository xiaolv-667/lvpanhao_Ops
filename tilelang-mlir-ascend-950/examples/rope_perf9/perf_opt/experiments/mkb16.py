"""Round-9 candidate: `b16` -- rotate in the tensor dtype, 5 instructions per head.

The small-half (phi-2) path is vector-throughput bound: `aiv_vec_time` is 5.25 of
a 5.94 us block at ~2 cycles per SIMD instruction, and the rotate spends 7
instructions per head (vld+vcvt, vselr, vmul, vmula, vcvt+vsts).  Running the
same math in the tensor dtype removes both conversions, leaves 5 instructions
per head (vld, vselr, vmul, vmula, vsts) and halves the register/UB traffic
(64 elements = 128 B instead of 64 fp32 lanes = 256 B).

Numerics: two roundings instead of one.  Measured against the float32 golden on
the phi-2 / L0-3 / B-4 shapes over 6 seeds each: 0 violations of the op's bf16
gate (atol=rtol=1.6e-2), worst case 0.68 of the tolerance (opt_log.md round 2).

  python perf_opt/experiments/mkb16.py --out perf_opt/RoPEFwdOp_r9_b16.py
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
BASE = os.path.join(PERF, "RoPEFwdOp_baseline.py")

EDITS = [
    # module constants
    ("_PRE_WIDE = 0", "_B16 = 1  # round 9: rotate in the tensor dtype (small-half path)\n_PRE_WIDE = 0"),
    # compile-time flag (after hpc/cols are known)
    ("    cols_max = max(cols_q, cols_k)",
     "    cols_max = max(cols_q, cols_k)\n"
     "    # round 9: b16 path -- the whole 128 B (64 element) register covers the\n"
     "    # head's 2*half rotated columns plus the pass-through tail, so the rotate\n"
     "    # needs no dtype conversions (5 instructions per head instead of 7).\n"
     "    b16 = bool(_B16) and simd_shift and (half % 2 == 0) and (2 * half <= 64)"),
    # staging width
    ("""        cols_pad = _pad(cols_max)
        half_pad = _pad(half)""",
     """        cols_pad = _pad(cols_max)
        half_pad = _pad(half)
        cs_cols = 64 if b16 else half_pad"""),
    # stage the per-lane multiplier / sine pattern instead of the raw cos/sin rows
    ("                if _SKIP_TBL:",
     """                if b16:
                    # round 9: stage the per-lane pattern.  Register element e is
                    # column e of the head; the rotated window is e < 2*half
                    # (lo = e < half, hi = half <= e < 2*half) and every other
                    # lane is the identity (c = 1, s = 0) so the full-register
                    # store leaves the pass-through columns untouched.
                    for i, e in T.Parallel(step, 64):
                        cs_ub[i, e] = T.if_then_else(
                            e < 2 * half, COS[row_ub[i], e % half], T.cast(1.0, dtype))
                        sn_ub[i, e] = T.if_then_else(
                            e < 2 * half,
                            T.if_then_else(
                                e < half,
                                T.cast(0.0, dtype) - SIN[row_ub[i], e % half],
                                SIN[row_ub[i], e % half]),
                            T.cast(0.0, dtype))
                elif _SKIP_TBL:"""),
    # partner index (element granularity, 16-bit index register)
    ("""                if simd_ilv or simd_shift:
                    # The per-lane table pattern is built **in registers** from""",
     """                if b16:
                    # round 9: partner index.  Element e's partner is e +- half
                    # (the NeoX partner is the column half further on); the vselr
                    # u16 overload takes element indices.
                    for e in T.Parallel(64):
                        ix16_ub[e] = T.if_then_else(
                            e < 2 * half,
                            T.if_then_else(e < half, e + half, e - half),
                            e)
                elif simd_ilv or simd_shift:
                    # The per-lane table pattern is built **in registers** from"""),
    # rotate
    ("""                T.copy(X[row0 : row0 + nr, c0 : c0 + cols], x_ub[0:nr, 0:cols])
                if simd_ilv or simd_shift:
                    # One vld + one vcvt per head: the 64-column window holds the""",
     """                T.copy(X[row0 : row0 + nr, c0 : c0 + cols], x_ub[0:nr, 0:cols])
                if b16:
                    # round 9: one 128 B register per head, arithmetic in the
                    # tensor dtype: vld, vselr, vmul, vmula, vsts.
                    with T.SimdVF():
                        full16 = T.simd.pset(16)
                        pdx = T.simd.vld(ix16_ub[0])
                        accb = T.simd.alloc_local((1,), dtype)
                        for i in T.serial(bt):
                            c2 = T.simd.vld(cs_ub[i, 0], dist="NORM_B16")
                            s2 = T.simd.vld(sn_ub[i, 0], dist="NORM_B16")
                            for h in T.serial(hpc):
                                xv = T.simd.vld(x_ub[i, h * dim], dist="NORM_B16")
                                # vselr has no bf16 overload here: permute through
                                # the uint16 view and reinterpret back.
                                xs = T.reinterpret(
                                    dtype + "x64",
                                    T.simd.vselr(T.reinterpret("uint16x64", xv), pdx))
                                accb[0] = T.simd.vmul(xv, c2)
                                T.simd.vmula(accb[0], xs, s2)
                                T.simd.vsts(x_ub[i, h * dim], accb[0], full16, "NORM_B16")
                elif simd_ilv or simd_shift:
                    # One vld + one vcvt per head: the 64-column window holds the"""),
    # buffer plumbing
    ('                        idx_ub = T.alloc_shared((lanes64,), "int32")\n                    else:',
     '                        idx_ub = T.alloc_shared((lanes64,), "int32")\n'
     '                        ix16_ub = T.alloc_shared((64,), "uint16")\n                    else:', 3),
    ("                        pat_ub = sgn_ub = idx_ub = None",
     "                        pat_ub = sgn_ub = idx_ub = ix16_ub = None", 3),
    ("pat_ub, sgn_ub, idx_ub,", "pat_ub, sgn_ub, idx_ub, ix16_ub,", 5),
    ("                 pat_ub, sgn_ub, idx_ub):", "                 pat_ub, sgn_ub, idx_ub, ix16_ub):"),
    ("cs_ub = T.alloc_shared((step, half_pad), dtype)", "cs_ub = T.alloc_shared((step, cs_cols), dtype)", 3),
    ("sn_ub = T.alloc_shared((step, half_pad), dtype)", "sn_ub = T.alloc_shared((step, cs_cols), dtype)", 3),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    text = open(BASE, encoding="utf-8").read()
    for edit in EDITS:
        old, new = edit[0], edit[1]
        want = edit[2] if len(edit) > 2 else 1
        n = text.count(old)
        if n != want:
            sys.exit(f"anchor found {n}x, need {want}: {old[:120]!r}")
        text = text.replace(old, new)
    open(args.out, "w", encoding="utf-8").write(text)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
