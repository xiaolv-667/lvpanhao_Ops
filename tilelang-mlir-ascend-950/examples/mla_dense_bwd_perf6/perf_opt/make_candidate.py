"""Build the perf6 candidate from the frozen baseline (persistent grid only).

The baseline is the deployed Stage-4 body
``tileops/kernels/attention/mla_dense_bwd/mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py``
(sha256 51dc0e81..., the A5-rotation + SIMD-epilogue version *after* the SIMD
block-tail rollback).  The only runtime change applied here is the persistent
round-robin grid:

    T.Kernel(grid)                   ->  T.Kernel(min(grid, 28))
    h/b/n0 from the block index      ->  h/b/n0 from pid = bid + w * nblocks
    k/v/kT load + query loop + drain ->  inside the per-task loop (unchanged)
    all buffer declarations          ->  outside the per-task loop

Every anchor is asserted, so a drifted baseline fails loudly instead of
producing a silently different kernel.

Usage:
    python make_candidate.py            # writes MLADenseBwdOp.py next to this file
"""

import hashlib
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get(
    "BASE_KERNEL",
    HERE.parents[1] / "TileOPs/tileops/kernels/attention/mla_dense_bwd/"
    "mla_dense_bwd_kernel/perf_opt/_bwd_kernel.py",
))
BASE_SHA = "51dc0e816642334376c170bfc075e6260fbaf4696c058ca018ab7b6fff054977"
import os as _os

OUT = HERE / _os.environ.get("OUT_NAME", "MLADenseBwdOp.py")

DOC = '''
Persistent grid (task perf6, the SharedExpert round-robin): a launch whose tile
count lands in the band ``[128, 200]`` tiles per Cube core runs 28 blocks and
block ``bid`` walks the key tiles ``bid, bid + 28, ...``.  The L1 / L0 / UB
buffers are declared outside the task loop, so key tile t+1's first ``k/v/kT``
fills overlap key tile t's ``dk/dv`` cast and GM store, and the per-block
launch/ramp is paid once per block instead of once per key tile.  Measured on
this toolchain the band is what pays: 196 tiles per core is -4.42%/-4.47% at
4k-bf16/fp16 and -0.56% at kimi-k2-8k, while 73 tiles per core (ds-v2-lite-3k,
+0.49%) and 786 tiles per core (ds-v3-b2-8k, +1.09%, with the AIC MTE2 fill
time up 9.4%) do not, so out-of-band launches keep ``grid = tiles``.  The tile
(BM=64 / BN=96), the five GEMM forms, the L0 mapping, the A5 rotation
(``_s0``/``_s1`` + drain parity) and the ``dq`` atomic are untouched; ``dk``/
``dv`` are bit-identical because a key tile is still computed by exactly one
block in exactly the same arithmetic order.
'''


def sub(text, old, new, count=1):
    assert text.count(old) == count, (text.count(old), old[:120])
    return text.replace(old, new, count)


def main():
    text = BASE.read_text()
    got = hashlib.sha256(text.encode()).hexdigest()
    assert got == BASE_SHA, f"baseline sha drifted: {got} != {BASE_SHA}"

    # ---- 0. module constant + docstring -----------------------------------
    text = sub(
        text,
        'Content layout:\n',
        DOC.lstrip("\n") + "\nContent layout:\n",
    )
    text = sub(
        text,
        '_SENTINEL = -12345.0\n',
        '_SENTINEL = -12345.0\n'
        '# perf6: a launch whose tile count lands in the measured band runs a persistent\n'
        '# grid of ``PERSIST_CORES`` blocks instead of one block per key tile.  The band\n'
        '# is empirical (see the module docstring): 196 tiles per core is a measured\n'
        '# win (-4.4% at 4k, -0.6% at kimi-k2-8k), 73 and 786 tiles per core are not.\n'
        'PERSIST_CORES = 28\n'
        'PERSIST_MIN_TILES_PER_CORE = 128\n'
        'PERSIST_MAX_TILES_PER_CORE = 200\n',
    )

    # ---- 1. persistent geometry ------------------------------------------
    text = sub(
        text,
        '    dt = dtype\n',
        '    dt = dtype\n'
        '    # perf6: one wave of persistent blocks walks every key tile in turn.\n'
        '    tiles_per_core = grid / PERSIST_CORES\n'
        '    persist = (PERSIST_MIN_TILES_PER_CORE <= tiles_per_core\n'
        '               <= PERSIST_MAX_TILES_PER_CORE)\n'
        '    nblocks = PERSIST_CORES if persist else grid\n',
    )

    # ---- 2. kernel header: no per-block (h, b, n0) -----------------------
    text = sub(
        text,
        '        with T.Kernel(grid) as bid:\n'
        '            h = bid // (batch * ntiles)\n'
        '            tile = bid % (batch * ntiles)\n'
        '            b = tile // ntiles\n'
        '            n0 = (tile % ntiles) * _BN\n',
        '        with T.Kernel(nblocks) as bid:\n',
    )

    # ---- 3. task loop header + indent of the whole per-tile body ---------
    head = (
        '            # Whole-extent loads on the 4-D batch view: the OOB pass clamps the\n'
    )
    task_header = (
        '            # -------------------------------------------------------------\n'
        '            # perf6 persistent grid: block ``bid`` walks the key tiles\n'
        '            # ``bid, bid + nblocks, ...``.  Every buffer above lives outside\n'
        '            # this loop, so the next tile\'s k/v/kT fills are issued while the\n'
        '            # current tile\'s dk/dv cast + store is still on the AIV, and the\n'
        '            # per-block launch/ramp is paid once per block instead of once per\n'
        '            # key tile.  Every per-task value (``n0``, ``loop_st``, ``n_it``\n'
        '            # and therefore the A5 drain parity) is recomputed here, so each\n'
        '            # task starts its rotation from half body A exactly like a\n'
        '            # standalone ``grid = tiles`` block would.\n'
        '            # -------------------------------------------------------------\n'
        '            nlocal = T.max(T.ceildiv(grid - bid, nblocks), 0) if persist else 1\n'
        '            for w in T.serial(nlocal):\n'
        '                pid = bid + w * nblocks if persist else bid\n'
        '                h = pid // (batch * ntiles)\n'
        '                tile = pid % (batch * ntiles)\n'
        '                b = tile // ntiles\n'
        '                n0 = (tile % ntiles) * _BN\n'
        '\n'
    )
    assert text.count(head) == 1
    start = text.index(head)
    tail_anchor = '            T.copy(out_v, dv[b, kown : kown + _HN, h, :])\n'
    assert text.count(tail_anchor) == 1
    end = text.index(tail_anchor) + len(tail_anchor)
    body = text[start:end]
    indented = "".join(
        ("    " + line if line.strip() else line) for line in body.splitlines(keepends=True)
    )
    text = text[:start] + task_header + indented + text[end:]

    OUT.write_text(text)
    print(f"wrote {OUT} sha256={hashlib.sha256(text.encode()).hexdigest()} "
          f"lines={len(text.splitlines())}")


if __name__ == "__main__":
    main()
