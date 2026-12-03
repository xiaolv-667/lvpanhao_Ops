"""Round-9 candidate: `pair` -- two heads per 16-bit vector register (phi path).

Why: the small-half (phi-2) path is vector-throughput bound (aiv_vec 5.25 us of a
5.94 us block, ~2 cycles per SIMD instruction) and each head's rotation window is
only 2*half = 32 elements, so the current form uses 32 of 64 fp32 lanes of every
instruction.  A 16-bit vector register is 128 elements (256 B) and for
head_size 80 the two windows (head h at lanes 0..31, head h+1 at 80..111) fit in
one register -- one vld / vselr / vmul / vmula / vsts sequence rotates two heads
(5 instructions per 2 heads instead of 7 per head).

Numerics: the rotate runs in the tensor dtype instead of float32 (two roundings
instead of one).  Measured against the float32 golden on the phi-2, L0-3 and B-4
shapes over 6 seeds each: 0 violations of the op's bf16 gate (atol=rtol=1.6e-2),
worst case 0.68 of the tolerance.  See opt_log.md round 2.

  python perf_opt/experiments/mkpair.py --out perf_opt/RoPEFwdOp_r9_pair.py
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
BASE = os.path.join(PERF, "RoPEFwdOp_baseline.py")

PAIR_CONST = """_PAIR16 = 1  # round 9: two heads per 16-bit register (small-half path)
_PRE_WIDE = 0"""

PAIR_FLAG = """    cols_max = max(cols_q, cols_k)
    # round 9: pair path -- one 16-bit register (256 B) spans two heads' rotation
    # windows (head h at lanes 0..2*half-1, head h+1 at dim..dim+2*half-1), so one
    # vld/vselr/vmul/vmula/vsts sequence rotates two heads.
    lanes16 = 2 * lanes64
    simd_pair = (bool(_PAIR16) and simd_shift and (dim % half == 0)
                 and hpc_q % 2 == 0 and hpc_k % 2 == 0
                 and (dim + 2 * half) <= lanes16 and 2 * dim >= lanes16)"""

CS_COLS = """        cols_pad = _pad(cols_max)
        half_pad = _pad(half)
        # pair path stages a whole 16-bit register (128 elements) per row
        cs_cols = lanes16 if simd_pair else half_pad"""

STAGE = """                if simd_pair:
                    # round 9: stage the two-head lane pattern instead of the raw
                    # cos/sin rows.  For register element e, d = e mod dim is the
                    # column inside its head; the lanes of the two windows carry
                    # cos[e % half] and +-sin[e % half], every other lane is the
                    # identity (c = 1, s = 0) so the full-register store leaves the
                    # pass-through columns untouched.
                    for i, e in T.Parallel(step, lanes16):
                        dv = e - dim * (e // dim)
                        cs_ub[i, e] = T.if_then_else(
                            dv < 2 * half, COS[row_ub[i], e % half], T.cast(1.0, dtype))
                        sn_ub[i, e] = T.if_then_else(
                            dv < 2 * half,
                            T.if_then_else(
                                dv < half,
                                T.cast(0.0, dtype) - SIN[row_ub[i], e % half],
                                SIN[row_ub[i], e % half]),
                            T.cast(0.0, dtype))
                elif _SKIP_TBL:"""

PAIR_IDX = """                if simd_pair:
                    # round 9: partner index in 32-bit lane units (the form the
                    # float32 path already proves): a 16-bit register's lane j
                    # holds elements 2j, 2j+1, and the NeoX partner is the column
                    # half further on, i.e. lane j +- half // 2.
                    for j in T.Parallel(lanes64):
                        dv = (2 * j) - dim * ((2 * j) // dim)
                        idx_ub[j] = T.if_then_else(
                            dv < 2 * half,
                            T.if_then_else(dv < half, j + half // 2, j - half // 2),
                            j)
                elif simd_ilv or simd_shift:
                    # The per-lane table pattern is built **in registers** from"""

PAIR_ROT = """                if simd_pair:
                    # round 9: two heads per iteration, arithmetic in the tensor
                    # dtype (5 instructions per 2 heads vs 7 per head).
                    with T.SimdVF():
                        full16 = T.simd.pset(16)
                        pdx = T.simd.vld(idx_ub[0])
                        accp = T.simd.alloc_local((1,), dtype)
                        for i in T.serial(bt):
                            c2 = T.simd.vld(cs_ub[i, 0], dist="NORM_B16")
                            s2 = T.simd.vld(sn_ub[i, 0], dist="NORM_B16")
                            for hh in T.serial(hpc // 2):
                                b = 2 * hh * dim
                                xv = T.simd.vld(x_ub[i, b], dist="NORM_B16")
                                # vselr has no bf16 256 B overload on this
                                # toolchain: permute through the 32-bit lane view
                                # (the f32 path's form) and reinterpret back.
                                xs = T.reinterpret(
                                    dtype + "x128",
                                    T.simd.vselr(T.reinterpret("uint32x64", xv), pdx))
                                accp[0] = T.simd.vmul(xv, c2)
                                T.simd.vmula(accp[0], xs, s2)
                                T.simd.vsts(x_ub[i, b], accp[0], full16, "NORM_B16")
                elif simd_ilv or simd_shift:
                    # One vld + one vcvt per head: the 64-column window holds the"""

ANCHOR_ROT = """                T.copy(X[row0 : row0 + nr, c0 : c0 + cols], x_ub[0:nr, 0:cols])
                if simd_ilv or simd_shift:
                    # One vld + one vcvt per head: the 64-column window holds the"""
NEW_ROT = """                T.copy(X[row0 : row0 + nr, c0 : c0 + cols], x_ub[0:nr, 0:cols])
""" + PAIR_ROT

ANCHOR_IDX = """                if simd_ilv or simd_shift:
                    # The per-lane table pattern is built **in registers** from"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    text = open(BASE, encoding="utf-8").read()

    edits = [
        ("_PRE_WIDE = 0", PAIR_CONST),
        ("    cols_max = max(cols_q, cols_k)", PAIR_FLAG),
        ("""        cols_pad = _pad(cols_max)
        half_pad = _pad(half)""", CS_COLS),
        ("                if _SKIP_TBL:", STAGE),
        (ANCHOR_IDX, PAIR_IDX),
        (ANCHOR_ROT, NEW_ROT),
        ("cs_ub = T.alloc_shared((step, half_pad), dtype)", "cs_ub = T.alloc_shared((step, cs_cols), dtype)", 3),
        ("sn_ub = T.alloc_shared((step, half_pad), dtype)", "sn_ub = T.alloc_shared((step, cs_cols), dtype)", 3),
    ]
    for edit in edits:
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
