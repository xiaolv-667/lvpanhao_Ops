"""Round-9 candidate generator: apply one named code patch to the frozen baseline.

Every candidate is a byte-copy of ``perf_opt/RoPEFwdOp_baseline.py`` (sha
``9d97a054``) with exactly one patch spliced in.  Patches are gated on
``simd_shift`` (the small-half NeoX / phi-2 path) wherever they touch a branch
that the other benchmark geometries also compile, so the device code of the
llama / gptj cases stays byte-identical (verified with ``cmp`` of ``.cce``).

    python perf_opt/experiments/mkvar9.py --patch ilv2 --out perf_opt/RoPEFwdOp_r9_ilv2.py
    python perf_opt/experiments/mkvar9.py --list
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
BASE = os.path.join(PERF, "RoPEFwdOp_baseline.py")

# ---------------------------------------------------------------------------
# patch anchors (copied verbatim from the baseline file)
# ---------------------------------------------------------------------------
ACC_OLD = '                        acc = T.simd.alloc_local((1,), "float32")'
ACC_NEW = ('                        acc = T.simd.alloc_local(\n'
           '                            (2,) if simd_shift else (1,), "float32")')

HLOOP_OLD = """                            for h in T.serial(hpc):
                                xv = T.simd.vcvt(
                                    T.simd.vld(x_ub[i, h * dim], dist="UNPK_B16"),
                                    "float32", part=0)
                                xs = T.simd.vselr(xv, idx)
                                acc[0] = T.simd.vmul(xv, c2)
                                T.simd.vmula(acc[0], xs, s2)
                                T.simd.vsts(
                                    x_ub[i, h * dim],
                                    T.simd.vcvt(acc[0], dtype, part=0, sat=False),
                                    m32, "PK_B32",
                                )"""

def _indent(block, n=4):
    return "\n".join((" " * n + line) if line.strip() else line for line in block.splitlines())


HLOOP_NEW_ILV2 = """                            if simd_shift and hpc % 2 == 0:
                                # Two independent head chains per iteration: the
                                # 7-op rotate chain (vld, vcvt, vselr, vmul,
                                # vmula, vcvt, vsts) is latency-bound, so a
                                # second independent chain fills the stalls of
                                # the first (round 9, phi-2 path only).
                                for hh in T.serial(hpc // 2):
                                    xv0 = T.simd.vcvt(
                                        T.simd.vld(x_ub[i, 2 * hh * dim], dist="UNPK_B16"),
                                        "float32", part=0)
                                    xv1 = T.simd.vcvt(
                                        T.simd.vld(x_ub[i, (2 * hh + 1) * dim], dist="UNPK_B16"),
                                        "float32", part=0)
                                    xs0 = T.simd.vselr(xv0, idx)
                                    xs1 = T.simd.vselr(xv1, idx)
                                    acc[0] = T.simd.vmul(xv0, c2)
                                    T.simd.vmula(acc[0], xs0, s2)
                                    acc[1] = T.simd.vmul(xv1, c2)
                                    T.simd.vmula(acc[1], xs1, s2)
                                    T.simd.vsts(
                                        x_ub[i, 2 * hh * dim],
                                        T.simd.vcvt(acc[0], dtype, part=0, sat=False),
                                        m32, "PK_B32",
                                    )
                                    T.simd.vsts(
                                        x_ub[i, (2 * hh + 1) * dim],
                                        T.simd.vcvt(acc[1], dtype, part=0, sat=False),
                                        m32, "PK_B32",
                                    )
                            else:
""" + _indent(HLOOP_OLD)

GATHER_OLD = """                elif tvec > 1:
                    for i, kk in T.Parallel(step, half // tvec):
                        for v in T.vectorized(tvec):
                            cs_ub[i, kk * tvec + v] = COS[row_ub[i], kk * tvec + v]
                    for i, kk in T.Parallel(step, half // tvec):
                        for v in T.vectorized(tvec):
                            sn_ub[i, kk * tvec + v] = SIN[row_ub[i], kk * tvec + v]"""

GATHER_NEW_GS = """                elif tvec > 1:
                    if simd_shift:
                        # cos and sin rows of the same table row are independent
                        # GM reads; issuing them from one loop lets both be in
                        # flight at once instead of two serial round trips
                        # (round 9, phi-2 path only).
                        for i, kk in T.Parallel(step, half // tvec):
                            for v in T.vectorized(tvec):
                                cs_ub[i, kk * tvec + v] = COS[row_ub[i], kk * tvec + v]
                                sn_ub[i, kk * tvec + v] = SIN[row_ub[i], kk * tvec + v]
                    else:
                        for i, kk in T.Parallel(step, half // tvec):
                            for v in T.vectorized(tvec):
                                cs_ub[i, kk * tvec + v] = COS[row_ub[i], kk * tvec + v]
                        for i, kk in T.Parallel(step, half // tvec):
                            for v in T.vectorized(tvec):
                                sn_ub[i, kk * tvec + v] = SIN[row_ub[i], kk * tvec + v]"""

SHIFT_OLD = """        elif simd_shift:
            step = _STEP_SHIFT
            bt = max(1, min(_BT_SHIFT, ub_ilv, max(_BUDGET_SHIFT, 1), step))"""

SHIFT_NEW_ROWS = """        elif simd_shift:
            step = _STEP_SHIFT
            ub_shift = max(1, _TILE_ELEMS_SHIFT // cols_max)
            bt = max(1, min(_BT_SHIFT, ub_shift, max(_BUDGET_SHIFT, 1), step))"""

TILE_SHIFT_ANCHOR = ("_HPC_ELEMS_SHIFT = 2560  # column elements one chunk may hold (small-half path)")

GATHER_FUSED_OLD = """                for i in T.Parallel(step):
                    r = T.min(base + i, tokens - 1)
                    seen = T.cast(POS[r], "int64")
                    if has_off:
                        seen = seen + T.cast(OFF[r], "int64")
                    row_ub[i] = T.cast(T.max(0, T.min(seen, max_position - 1)), "int32")
"""

GATHER_FUSED_NEW = """                if simd_shift:
                    # Fuse row-index computation into the table gather: the
                    # position read and the table read are dependent GM loads
                    # either way, but this drops the row_ub staging round trip
                    # and its syncthreads (round 9, phi-2 path only).
                    for i, kk in T.Parallel(step, half // tvec):
                        r = T.min(base + i, tokens - 1)
                        seen = T.cast(POS[r], "int64")
                        if has_off:
                            seen = seen + T.cast(OFF[r], "int64")
                        row_ub[i] = T.cast(T.max(0, T.min(seen, max_position - 1)), "int32")
                        for v in T.vectorized(tvec):
                            cs_ub[i, kk * tvec + v] = COS[row_ub[i], kk * tvec + v]
                            sn_ub[i, kk * tvec + v] = SIN[row_ub[i], kk * tvec + v]
                else:
                    for i in T.Parallel(step):
                        r = T.min(base + i, tokens - 1)
                        seen = T.cast(POS[r], "int64")
                        if has_off:
                            seen = seen + T.cast(OFF[r], "int64")
                        row_ub[i] = T.cast(T.max(0, T.min(seen, max_position - 1)), "int32")
"""

DIAG_ANCHOR = '                if simd_ilv or simd_shift:\n                    # One vld + one vcvt per head:'

DIAG_NEW = """                if simd_ilv or simd_shift:
                    # DIAGNOSTIC ONLY (round 9): _DIAG_ROT=0 drops the rotate so
                    # the block is a pure DMA copy -> the tiling's memory floor.
                    # One vld + one vcvt per head:"""

HLOOP_GATE_OLD = "\n                            for h in T.serial(hpc):"
HLOOP_GATE_NEW = "\n                            for h in T.serial(hpc if _DIAG_ROT else 0):"

SKIP_TBL_ANCHOR = '_SKIP_TBL = 0  # DIAGNOSTIC ONLY'

TVEC_ANCHOR = "    tvec = _tvec_sel if (_tvec_sel > 1 and half % _tvec_sel == 0) else 1"

TVEC_NEW = """    tvec = _tvec_sel if (_tvec_sel > 1 and half % _tvec_sel == 0) else 1
    # round 9: smallest table gather for the small-half path -- one lane per row
    # loads the whole 32 B cos/sin row (a full sector) and positions are fused
    # into the same pass, so no row_ub round trip / syncthreads remains.
    tvec_g = 16 if (simd_shift and half % 16 == 0) else tvec"""

GATHER_ALL_OLD = """                for i in T.Parallel(step):
                    r = T.min(base + i, tokens - 1)
                    seen = T.cast(POS[r], "int64")
                    if has_off:
                        seen = seen + T.cast(OFF[r], "int64")
                    row_ub[i] = T.cast(T.max(0, T.min(seen, max_position - 1)), "int32")
                if _SKIP_TBL:
                    for i, k in T.Parallel(step, half):
                        cs_ub[i, k] = T.cast(1.0, dtype)
                        sn_ub[i, k] = T.cast(0.0, dtype)
                elif tvec > 1:
                    for i, kk in T.Parallel(step, half // tvec):
                        for v in T.vectorized(tvec):
                            cs_ub[i, kk * tvec + v] = COS[row_ub[i], kk * tvec + v]
                    for i, kk in T.Parallel(step, half // tvec):
                        for v in T.vectorized(tvec):
                            sn_ub[i, kk * tvec + v] = SIN[row_ub[i], kk * tvec + v]
                else:
                    for i, k in T.Parallel(step, half):
                        cs_ub[i, k] = COS[row_ub[i], k]
                    for i, k in T.Parallel(step, half):
                        sn_ub[i, k] = SIN[row_ub[i], k]
"""

_GATHER_TAIL = GATHER_ALL_OLD.split("                if _SKIP_TBL:\n", 1)[1]

GATHER_ALL_NEW = """                if simd_shift:
                    for i in T.Parallel(step):
                        r = T.min(base + i, tokens - 1)
                        seen = T.cast(POS[r], "int64")
                        if has_off:
                            seen = seen + T.cast(OFF[r], "int64")
                        row_ub[i] = T.cast(T.max(0, T.min(seen, max_position - 1)), "int32")
                    for i, kk in T.Parallel(step, half // tvec_g):
                        for v in T.vectorized(tvec_g):
                            cs_ub[i, kk * tvec_g + v] = COS[row_ub[i], kk * tvec_g + v]
                            sn_ub[i, kk * tvec_g + v] = SIN[row_ub[i], kk * tvec_g + v]
                else:
                    for i in T.Parallel(step):
                        r = T.min(base + i, tokens - 1)
                        seen = T.cast(POS[r], "int64")
                        if has_off:
                            seen = seen + T.cast(OFF[r], "int64")
                        row_ub[i] = T.cast(T.max(0, T.min(seen, max_position - 1)), "int32")
                    if _SKIP_TBL:
""" + _indent(_GATHER_TAIL, 4) + "\n"

PATCHES = {
    # E1: two interleaved head chains (ILP in the rotate inner loop)
    "ilv2": [(ACC_OLD, ACC_NEW), (HLOOP_OLD, HLOOP_NEW_ILV2)],
    # E9: gather lane width for the small-half path (tvec_g), cos/sin loops kept
    "tv": [
        (TVEC_ANCHOR,
         TVEC_ANCHOR + "\n    tvec_g = _TAB_VEC_SHIFT if (simd_shift and half % _TAB_VEC_SHIFT == 0) else tvec"),
        ("_SIMD_VL = 64", "_TAB_VEC_SHIFT = 8  # round 9: gather lanes per row (small-half path)\n_SIMD_VL = 64"),
        (GATHER_OLD,
         """                elif tvec > 1:
                    if simd_shift:
                        for i, kk in T.Parallel(step, half // tvec_g):
                            for v in T.vectorized(tvec_g):
                                cs_ub[i, kk * tvec_g + v] = COS[row_ub[i], kk * tvec_g + v]
                        for i, kk in T.Parallel(step, half // tvec_g):
                            for v in T.vectorized(tvec_g):
                                sn_ub[i, kk * tvec_g + v] = SIN[row_ub[i], kk * tvec_g + v]
                    else:
                        for i, kk in T.Parallel(step, half // tvec):
                            for v in T.vectorized(tvec):
                                cs_ub[i, kk * tvec + v] = COS[row_ub[i], kk * tvec + v]
                        for i, kk in T.Parallel(step, half // tvec):
                            for v in T.vectorized(tvec):
                                sn_ub[i, kk * tvec + v] = SIN[row_ub[i], kk * tvec + v]"""),
    ],
    # E8: fewer threads for the block-level table-gather VF call (phi path)
    "tg": [
        ("_THREADS = 256",
         "_THREADS = 256\n_THREADS_G = 128  # round 9: gather VF width (small-half path)"),
        ("            with T.SimtVF(threads=_THREADS):",
         "            with T.SimtVF(threads=(_THREADS_G if simd_shift else _THREADS)):"),
    ],
    # DIAGNOSTIC: rotate only half the heads (wrong output, same DMA traffic)
    "dhalf": [("\n                            for h in T.serial(hpc):",
               "\n                            for h in T.serial(hpc // 2):")],
    # DIAGNOSTIC: add a rotate gate so the same tiling can be measured as a copy
    "diag": [
        (SKIP_TBL_ANCHOR,
         "_DIAG_ROT = 1  # DIAGNOSTIC ONLY: 0 = pure copy (no rotate)\n" + SKIP_TBL_ANCHOR),
        (HLOOP_GATE_OLD, HLOOP_GATE_NEW),
    ],
    # E2: cos+sin gather issued from one loop (single round trip)
    "gs": [(GATHER_OLD, GATHER_NEW_GS)],
    # E4: bigger sub-tile (bt=9 -> nsub=2, same 18-row span / 56 blocks)
    "bt9s18": [
        (TILE_SHIFT_ANCHOR,
         TILE_SHIFT_ANCHOR + "\n_TILE_ELEMS_SHIFT = 25600  # small-half UB envelope for bt=9\n"),
        (SHIFT_OLD, SHIFT_NEW_ROWS),
        ("_BT_SHIFT = 6", "_BT_SHIFT = 9"),
        ("_BUDGET_SHIFT = 8", "_BUDGET_SHIFT = 9"),
    ],
    # E5: single 18-row sub-tile (nsub=1, one rotate pass per block)
    "bt18s18": [
        (TILE_SHIFT_ANCHOR,
         TILE_SHIFT_ANCHOR + "\n_TILE_ELEMS_SHIFT = 51200  # small-half UB envelope for bt=18\n"),
        (SHIFT_OLD, SHIFT_NEW_ROWS),
        ("_BT_SHIFT = 6", "_BT_SHIFT = 18"),
        ("_BUDGET_SHIFT = 8", "_BUDGET_SHIFT = 18"),
    ],
    # E6: fused position->gather (no row_ub round trip / syncthreads)
    "fuse": [(GATHER_FUSED_OLD, GATHER_FUSED_NEW)],
    # E7: minimum gather -- one 32 B lane per row, cos+sin in one pass, positions fused
    "gmin": [(TVEC_ANCHOR, TVEC_NEW), (GATHER_ALL_OLD, GATHER_ALL_NEW)],
}


def apply(text, patch, sets):
    for old, new in (PATCHES[patch] if patch else []):
        if text.count(old) != 1:
            sys.exit(f"patch {patch!r}: anchor found {text.count(old)}x, need 1:\n{old[:200]}")
        text = text.replace(old, new)
    for name, val in sets.items():
        lines = text.splitlines()
        idx = [i for i, line in enumerate(lines) if line.startswith(f"{name} = ")]
        if len(idx) != 1:
            sys.exit(f"constant {name!r} found {len(idx)}x at line start, need 1")
        line = lines[idx[0]]
        rest = line[len(name) + 3:]
        j = rest.find("#")
        comment = ("  " + rest[j:]) if j >= 0 else ""
        lines[idx[0]] = f"{name} = {val}{comment}"
        text = "\n".join(lines) + "\n"
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patch", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE")
    ap.add_argument("--out", required=True)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    if args.list:
        print(sorted(PATCHES))
        return 0
    if args.patch is not None and args.patch not in PATCHES:
        sys.exit(f"unknown patch {args.patch!r}; choose from {sorted(PATCHES)}")
    sets = {}
    for item in args.set:
        k, _, v = item.partition("=")
        sets[k.strip()] = v.strip()
    text = open(BASE, encoding="utf-8").read()
    out = apply(text, args.patch, sets)
    open(args.out, "w", encoding="utf-8").write(out)
    print(f"wrote {args.out}  patch={args.patch} sets={sets}  "
          f"delta_lines={len(out.splitlines()) - len(text.splitlines())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
