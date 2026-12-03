"""Splice experiment variants out of the frozen baseline kernel (round 10).

Each variant applies exactly one structural change to `perf_opt/RoPEFwdOp_baseline.py`
(sha 9d97a054...) so its measurement is attributable.

    python perf_opt/experiments/mkvar10.py --list
    python perf_opt/experiments/mkvar10.py tg96
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
BASE = os.path.join(PERF, "RoPEFwdOp_baseline.py")

ANCHOR_CONST = "_SIMD_ILV = 1\n_SIMD_SHIFT = 1\n"
ANCHOR_SIDE = "            with T.SimtVF(threads=_THREADS):\n                for i in T.Parallel(step):"

GATHER_SEL = ("            _gthr = _GATHER_THREADS_SHIFT if simd_shift else _THREADS\n"
              "            with T.SimtVF(threads=_gthr):\n"
              "                for i in T.Parallel(step):")

# --- peel anchors -----------------------------------------------------------
ANCHOR_SIDE_DOC = ('            """One tensor\'s column chunk at ``cb`` over ``nsub`` sub-tiles from ``rb``."""\n'
                   '            c0 = cb * cols\n'
                   '            base = rb * step\n')
ANCHOR_ROT_BLOCK = """                if simd_ilv or simd_shift:
                    # One vld + one vcvt per head: the 64-column window holds the"""
ANCHOR_LOOP_HDR = """            _stages = _NUM_STAGES_WIDE if (simd_rot and wide) else _NUM_STAGES
            for s in T.Pipelined(nsub, num_stages=_stages):
                row0 = base + s * bt"""
ANCHOR_ALLOC = "                    x_ub = T.alloc_shared((bt, cols_pad), dtype)\n"

ROT_MACRO = '''
        @T.macro
        def _rot_shift(x_ub, cs_ub, sn_ub, idx_ub, pat_ub, sgn_ub, irow, hpc, xrow=0):
            """Small-half NeoX rotate of one sub-tile whose table rows start at ``irow``.

            Factored out so the peeled first sub-tile and the pipelined remainder
            emit the same instruction sequence.
            """
            with T.SimdVF():
                m32 = T.simd.update_mask(2 * half, 32)
                idx = T.simd.vld(idx_ub[0])
                pat = T.simd.vld(pat_ub[0])
                sgn = T.simd.vld(sgn_ub[0])
                acc = T.simd.alloc_local((1,), "float32")
                for i in T.serial(bt):
                    c2 = T.simd.vselr(T.simd.vcvt(
                        T.simd.vld(cs_ub[irow + i, 0], dist="UNPK_B16"),
                        "float32", part=0), pat)
                    s2 = T.simd.vmul(T.simd.vselr(T.simd.vcvt(
                        T.simd.vld(sn_ub[irow + i, 0], dist="UNPK_B16"),
                        "float32", part=0), pat), sgn)
                    for h in T.serial(hpc):
                        xv = T.simd.vcvt(
                            T.simd.vld(x_ub[xrow + i, h * dim], dist="UNPK_B16"),
                            "float32", part=0)
                        xs = T.simd.vselr(xv, idx)
                        acc[0] = T.simd.vmul(xv, c2)
                        T.simd.vmula(acc[0], xs, s2)
                        T.simd.vsts(
                            x_ub[xrow + i, h * dim],
                            T.simd.vcvt(acc[0], dtype, part=0, sat=False),
                            m32, "PK_B32",
                        )

'''


def _sub(src, old, new):
    assert src.count(old) == 1, f"anchor matched {src.count(old)} times: {old[:60]!r}"
    return src.replace(old, new)


def gather_threads(n):
    """Prologue SimtVF region (positions + cos/sin gather) at `n` threads.

    The region's widest pass is `step * half // tvec` = 18 * 4 = 72 lanes, so 96
    threads (3 warps) covers it in one round; the baseline's 256 threads make 8
    warps execute the region for the same 72 lanes.  Scoped to the small-half
    (phi-2) path so every other geometry's device code stays identical.
    """

    def f(src):
        src = _sub(src, ANCHOR_CONST, f"_GATHER_THREADS_SHIFT = {n}\n" + ANCHOR_CONST)
        return _sub(src, ANCHOR_SIDE, GATHER_SEL)
    return f


def peel(src):
    """Issue sub-tile 0's DMA *before* the cos/sin gather (phi-2 path only).

    The emitted phi-2 kernel runs the whole gather (positions -> row id -> table
    row: two dependent GM round trips) as a prologue VF call with no DMA in
    flight, so its latency is fully exposed.  Peeling sub-tile 0's copy in front
    of it gives the gather a DMA to ride on; the rest of the block then runs the
    same two-stage pipelined loop over the remaining sub-tiles.
    """
    src = _sub(src, ANCHOR_CONST, f"_GATHER_THREADS_SHIFT = 96\n" + ANCHOR_CONST)
    src = _sub(src, ANCHOR_SIDE, GATHER_SEL)
    # 1. rotate helper (shared by the peeled sub-tile and the loop)
    src = _sub(src, "        @T.macro\n        def side(X, Y, POS, OFF, COS, SIN,",
               ROT_MACRO + "        @T.macro\n        def side(X, Y, POS, OFF, COS, SIN,")
    # 2. side() takes the peeled buffer
    src = _sub(src, "def side(X, Y, POS, OFF, COS, SIN, row_ub, cs_ub, sn_ub, x_ub, hpc, cols, rthreads, rb, cb,",
               "def side(X, Y, POS, OFF, COS, SIN, row_ub, cs_ub, sn_ub, x_ub, x0_ub, hpc, cols, rthreads, rb, cb,")
    src = src.replace("row_ub, cs_ub, sn_ub, x_ub, hpc_", "row_ub, cs_ub, sn_ub, x_ub, x0_ub, hpc_")
    assert src.count("x0_ub, hpc_") == 5, src.count("x0_ub, hpc_")
    # 3. peel the first sub-tile's copy in front of the gather
    src = _sub(src, ANCHOR_SIDE_DOC, ANCHOR_SIDE_DOC + """            if simd_shift:
                # r10: sub-tile 0's DMA is issued before the table gather, so the
                # gather's latency rides on it instead of preceding it.
                _n0 = T.min(bt, tokens - base)
                T.copy(X[base : base + _n0, c0 : c0 + cols], x0_ub[0:_n0, 0:cols])
""")
    # 4. after the gather: rotate + write back the peeled sub-tile
    src = _sub(src, ANCHOR_LOOP_HDR, """            _stages = _NUM_STAGES_WIDE if (simd_rot and wide) else _NUM_STAGES
            if simd_shift:
                _rot_shift(x0_ub, cs_ub, sn_ub, idx_ub, pat_ub, sgn_ub, 0, hpc)
                T.copy(x0_ub[0:_n0, 0:cols], Y[base : base + _n0, c0 : c0 + cols])
                _niter, _nstg, _s0 = nsub - 1, 2, 1
            else:
                _niter, _nstg, _s0 = nsub, _stages, 0
            for s in T.Pipelined(_niter, num_stages=_nstg):
                row0 = base + (s + _s0) * bt if _s0 else base + s * bt""")
    # 5. the loop's rotate: shift path calls the helper, everything else unchanged
    src = _sub(src, ANCHOR_ROT_BLOCK, """                if simd_shift:
                    _rot_shift(x_ub, cs_ub, sn_ub, idx_ub, pat_ub, sgn_ub, (s + _s0) * bt, hpc)
                elif simd_ilv:
                    # One vld + one vcvt per head: the 64-column window holds the""")
    # 6. the peeled buffer, allocated only on the path that uses it
    src = src.replace(ANCHOR_ALLOC,
                      ANCHOR_ALLOC + "                    x0_ub = (T.alloc_shared((bt, cols_pad), dtype)\n"
                      "                             if simd_shift else None)\n")
    assert src.count("if simd_shift else None)") == 3, src.count("if simd_shift else None)")
    return src


VARIANTS = {f"tg{n}": gather_threads(n) for n in (32, 64, 96, 128, 160)}
VARIANTS["peel"] = peel


ANCHOR_TVEC = "    _tvec_sel = _TAB_VEC_WIDE if (simd_rot and wide) else _TAB_VEC\n"


def tab_vec(n, threads=None):
    """Widen the cos/sin gather lane to `n` elements (16 B at n=8).

    The baseline delegates the split to the compiler, which emits 36 lanes and
    then unrolls them twice (2 x 8 B per lane = 72 GM gather accesses per
    table).  One 16 B lane halves the access count to 36 per table.
    """
    def f(src):
        src = _sub(src, ANCHOR_CONST,
                   f"_TAB_VEC_SHIFT = {n}\n" + ANCHOR_CONST)
        src = _sub(src, ANCHOR_TVEC,
                   "    _tvec_sel = (_TAB_VEC_WIDE if (simd_rot and wide) else\n"
                   "                  (_TAB_VEC_SHIFT if simd_shift else _TAB_VEC))\n")
        if threads:
            src = _sub(src, ANCHOR_SIDE, GATHER_SEL.replace(
                "_GATHER_THREADS_SHIFT = 96", ""))
            src = _sub(src, "            _gthr = _GATHER_THREADS_SHIFT if simd_shift else _THREADS",
                       f"            _gthr = {threads} if simd_shift else _THREADS")
        return src
    return f


ANCHOR_XALLOC = "                    x_ub = T.alloc_shared((bt, cols_pad), dtype)\n"


def full(src):
    """Hold the block's whole tile: every read is issued before the rotate starts.

    phi-2's pipelined loop is emitted as ``wait(in) -> rotate -> wait -> out`` per
    sub-tile, so each sub-tile's read (1.0 us) sits in front of its rotate
    (1.5 us) and the wall is the *sum*.  The block only walks nsub = 3 sub-tiles,
    which fit in UB at once (18 x 2560 bf16 = 90 KB), so all three reads are
    issued up front and the vector pipe runs underneath them.
    """
    src = _sub(src, ANCHOR_CONST, f"_GATHER_THREADS_SHIFT = 96\n" + ANCHOR_CONST)
    src = _sub(src, ANCHOR_SIDE, GATHER_SEL)
    src = _sub(src, "        @T.macro\n        def side(X, Y, POS, OFF, COS, SIN,",
               ROT_MACRO + "        @T.macro\n        def side(X, Y, POS, OFF, COS, SIN,")
    # the whole block's rows live in x_ub on this path
    assert src.count(ANCHOR_XALLOC) == 3
    src = src.replace(ANCHOR_XALLOC,
                      "                    _xrows = (nsub * bt) if simd_shift else bt\n"
                      "                    x_ub = T.alloc_shared((_xrows, cols_pad), dtype)\n")
    # issue every read before the gather
    src = _sub(src, ANCHOR_SIDE_DOC, ANCHOR_SIDE_DOC + """            if simd_shift:
                # r10: all three sub-tile reads are issued before the gather, so
                # each one overlaps the vector pipe instead of preceding it.
                _n0 = T.min(bt, tokens - base)
                _n1 = T.min(bt, tokens - (base + bt))
                _n2 = T.min(bt, tokens - (base + 2 * bt))
                T.copy(X[base : base + _n0, c0 : c0 + cols], x_ub[0 : _n0, 0:cols])
                T.copy(X[base + bt : base + bt + _n1, c0 : c0 + cols],
                       x_ub[bt : bt + _n1, 0:cols])
                T.copy(X[base + 2 * bt : base + 2 * bt + _n2, c0 : c0 + cols],
                       x_ub[2 * bt : 2 * bt + _n2, 0:cols])
""")
    # straight-line rotate + write-back; the pipelined loop is not emitted here
    hdr = """            _stages = _NUM_STAGES_WIDE if (simd_rot and wide) else _NUM_STAGES
            if simd_shift:
                _rot_shift(x_ub, cs_ub, sn_ub, idx_ub, pat_ub, sgn_ub, 0, hpc, 0)
                T.copy(x_ub[0 : _n0, 0:cols], Y[base : base + _n0, c0 : c0 + cols])
                _rot_shift(x_ub, cs_ub, sn_ub, idx_ub, pat_ub, sgn_ub, bt, hpc, bt)
                T.copy(x_ub[bt : bt + _n1, 0:cols],
                       Y[base + bt : base + bt + _n1, c0 : c0 + cols])
                _rot_shift(x_ub, cs_ub, sn_ub, idx_ub, pat_ub, sgn_ub, 2 * bt, hpc, 2 * bt)
                T.copy(x_ub[2 * bt : 2 * bt + _n2, 0:cols],
                       Y[base + 2 * bt : base + 2 * bt + _n2, c0 : c0 + cols])
            if not simd_shift:
                for s in T.Pipelined(nsub, num_stages=_stages):
                    row0 = base + s * bt"""
    old_hdr = """            _stages = _NUM_STAGES_WIDE if (simd_rot and wide) else _NUM_STAGES
            for s in T.Pipelined(nsub, num_stages=_stages):
                row0 = base + s * bt"""
    assert src.count(old_hdr) == 1
    src = src.replace(old_hdr, hdr)
    # re-indent the (now dead on this path) original loop body by 4 spaces
    lines = src.split("\n")
    i0 = next(i for i, ln in enumerate(lines) if ln == "                nr = T.min(bt, tokens - row0)")
    tail = "                T.copy(x_ub[0:nr, 0:cols], Y[row0 : row0 + nr, c0 : c0 + cols])"
    i1 = next(i for i, ln in enumerate(lines) if ln == tail)
    for i in range(i0, i1 + 1):
        if lines[i].strip():
            lines[i] = "    " + lines[i]
    src = "\n".join(lines)
    # nsub == 3 is what the straight-line block is written for
    src = _sub(src, "        @T.macro\n        def _rot_shift",
               "        assert (not simd_shift) or (nsub == 3 and bt == _BT_SHIFT), (nsub, bt)\n\n"
               "        @T.macro\n        def _rot_shift")
    return src


VARIANTS["full"] = full
VARIANTS["tv8w"] = tab_vec(8)
VARIANTS["tv8w96"] = tab_vec(8, 96)


def notbl(src):
    """DIAGNOSTIC: replace the table gather with constants (_SKIP_TBL=1)."""
    return _sub(src, "_SKIP_TBL = 0  # DIAGNOSTIC ONLY",
                "_SKIP_TBL = 1  # DIAGNOSTIC ONLY")


def nohang(src):
    """DIAGNOSTIC: gather but no rotate (half-rotate count = 0 -> rotate removed)."""
    return _sub(src, "                for h in T.serial(hpc):\n                    lo = h * dim + ch * _SIMD_VL",
                "                for h in T.serial(0):\n                    lo = h * dim + ch * _SIMD_VL")


VARIANTS["notbl"] = notbl


def main():
    if len(sys.argv) < 2 or sys.argv[1] == "--list":
        print("\n".join(sorted(VARIANTS)))
        return 0
    name = sys.argv[1]
    src = open(BASE).read()
    out = VARIANTS[name](src)
    dst = os.path.join(PERF, f"RoPEFwdOp_r10_{name}.py")
    open(dst, "w").write(out)
    print(f"{name} -> {dst}  ({len(src)} -> {len(out)} chars)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
