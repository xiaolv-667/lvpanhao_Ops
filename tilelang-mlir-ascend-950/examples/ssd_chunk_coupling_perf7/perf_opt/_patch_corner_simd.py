"""Patch: corner (masked 64x64) epilogue of the SSD row/half-panel artifacts
from per-lane ``T.SimtVF`` to a 64-lane ``T.SimdVF`` register pass.

Discipline: one main change per branch -- only the four masked-corner epilogues
of the two factories that serve the 780m (row-panel) and 2p7b (half-panel)
workloads change.  The persistent factory (grouped-prefill) is untouched, so its
compiled artifact stays byte-identical.

Usage: python _patch_corner_simd.py <src.py> <dst.py>
"""

import re
import sys

HELPER = '''def _corner_epilogue_simd(cvh, coh, cd, sh, sb, dtype):
    """Masked corner epilogue on the current AIV sub-block, 64-lane registers.

    The corner is a ``2*sb`` square of fp32 L0C results that has already been
    split by the hardware: this sub-block owns ``sh = sb // 2`` rows, and
    ``cd = sub_block_id * sh`` converts the local row index back to the global
    one, so the keep rule is ``j - i <= cd`` for every row.

    One row is exactly one 64-lane fp32 register.  ``vcmps`` builds the keep
    predicate (lane index vs the scalar ``i + cd``), ``vsel`` bit-selects the
    register against an exact ``+0.0`` (never ``x * 0``: a masked non-finite
    accumulator must still come out as an exact zero), and the single cast to
    the output dtype is the same one the per-lane spelling performed.
    """
    with T.SimdVF():
        full = T.simd.pset(32)
        zero = T.simd.vdup(T.float32(0.0), "float32", full)
        jvec = T.simd._bind(T.simd.vci(0, "int32"))
        for i in range(sh):
            keep = T.simd.vcmps(jvec, T.cast(i, "int32") + cd, op="le")
            row = T.simd.vsel(T.simd.vld(cvh[i, 0]), zero, keep)
            T.evaluate(
                T.simd.vsts(
                    coh[i, 0],
                    T.simd.vcvt(row, dtype, round="ROUND_R", sat=False, part=0),
                    full,
                    dist="PK_B32",
                )
            )


'''

BLOCK = re.compile(
    r"(?P<ind>[ \t]*)with T\.SimtVF\(threads=128\):\n"
    r"(?P=ind)[ \t]*for i, j in T\.Parallel\(SH, SB\):\n"
    r"(?P=ind)[ \t]*coh\[i, j\] = T\.cast\(\n"
    r"(?P=ind)[ \t]*T\.reinterpret\(\n"
    r"(?P=ind)[ \t]*T\.bitwise_and\(\n"
    r"(?P=ind)[ \t]*T\.reinterpret\(cvh\[i, j\], \"int32\"\),\n"
    r"(?P=ind)[ \t]*-T\.cast\(\(j - i\) <= cd, \"int32\"\),\n"
    r"(?P=ind)[ \t]*\),\n"
    r"(?P=ind)[ \t]*\"float32\",\n"
    r"(?P=ind)[ \t]*\),\n"
    r"(?P=ind)[ \t]*dtype,\n"
    r"(?P=ind)[ \t]*\)\n"
)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    text = open(src).read()
    # Only the row-panel (780m) and half-panel (2p7b) factories are patched;
    # the persistent factory (grouped-prefill) keeps its SimtVF epilogue so its
    # compiled artifact stays byte-identical to the baseline.
    keep_ranges = []
    for name in ("_ssd_chunk_coupling_kernel_row_panel", "_ssd_chunk_coupling_kernel_half_panel"):
        start = text.index("def " + name + "(")
        nxt = text.index("\ndef ", start + 10)
        keep_ranges.append((start, nxt))
    total = 0
    pieces, last = [], 0
    for m in BLOCK.finditer(text):
        if not any(a <= m.start() < b for a, b in keep_ranges):
            continue
        pieces.append(text[last:m.start()])
        pieces.append(f"{m.group('ind')}_corner_epilogue_simd(cvh, coh, cd, SH, SB, dtype)\n")
        last = m.end()
        total += 1
    pieces.append(text[last:])
    out = "".join(pieces)
    n = total
    if n != 8:
        raise SystemExit(f"expected 8 corner epilogues in the two tuned factories, found {n}")
    anchor = "def _tile_shape(chunk_len, d_state):"
    if anchor not in out:
        raise SystemExit("anchor for helper insertion missing")
    out = out.replace(anchor, HELPER + anchor, 1)
    open(dst, "w").write(out)
    print(f"patched {n} corner epilogues -> {dst}")


if __name__ == "__main__":
    main()
