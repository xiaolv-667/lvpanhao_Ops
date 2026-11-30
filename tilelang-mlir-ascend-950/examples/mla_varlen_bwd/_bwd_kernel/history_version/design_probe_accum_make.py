"""Generate the three "dq accumulation scheme" probes (PA-B round) from the
**deployed** kernel.

Why probes and not candidates
-----------------------------
The Stage-4 diagnosis proved (p3: remove the `dq` store-atomic -> mixed -21.6%,
8x4k -27.0%, kimi -38.4%) that the `dq` GM read-modify-write is the largest
single non-cube cost, and that moving it to the AIV (c1) recovers only 1%
because the cost is GM **bytes**, not the AIC fixpipe slot.  The design question
is therefore purely a byte question: which accumulation scheme writes fewer
atomic bytes?  Each probe below is a byte/volume model of one candidate scheme,
built by text-patching the deployed file so that every other property (tiling,
buffers, A5 rotation) is held fixed.  Numerics are deliberately broken in all
four probes (stated per probe) -- they exist to price bytes, not to pass L2.

Probes
------
``p3_half_atomic``   dq atomic on even heads only  -> **0.5x** dq atomic bytes.
                     Models the "one CTA owns 2 key blocks, dq accumulates in
                     L0C across both, one atomic" design (P3): the dq row set
                     is halved in *writers per row* and in bytes.  Here the two
                     halves are disjoint heads, so per-row contention is NOT
                     reduced -> the measurement is a conservative (pessimistic)
                     price for the restructure.
``p2_plain_store``   dq written with a plain (racing) store -> the **main-side**
                     cost of the two-pass scheme (P2): 49 152 B/iter of pure
                     write instead of 49 152 write + 49 152 RMW read.
``p1_swap``          dq plain store, dk/dv become the per-iteration atomic
                     accumulators -> **2.5x** atomic bytes (122 880 B/iter).
                     This is the query-stationary (P1) byte model: there dq is
                     stationary (accumulates on chip) and dK/dV are the ones
                     that must be atomically summed across q blocks.
``p4_double_atomic`` the same dq atomic issued twice to disjoint row ranges
                     -> **2.0x** bytes.  Together with the 0x anchor
                     (`perf6/probes/p3_no_atomic.py`) and the 1x baseline this
                     gives the cost(bytes) slope that P1/P3 are read against.

Every patch is anchored on an exact snippet and its occurrence count is
asserted, so a moved baseline fails loudly instead of silently producing a
probe that measures nothing.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
DEPLOYED = (
    REPO / "examples/TileOPs/tileops/kernels/attention/mla_varlen_bwd"
    "/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py"
)
DEPLOYED_SHA = "539670365a2081ee1f50ab37a907e344fae95dbd2701753e68efcb3a7417a6b9"

ATOMIC = """        # dQ accumulates across cores -> hardware store-atomic into fp32.
        T.set_atomic("add", "float32")
        T.copy(dq_c, dq_acc[qoff_p : qoff_p + _BM, h, :])
        T.set_atomic_none()
"""

P3_HALF = """        # PA-B probe P3: half dq-atomic volume (even heads only).  DIAGNOSTIC:
        # odd heads never write dq (numerics broken).  Byte model of the
        # "one CTA owns 2 key blocks, dq_c accumulates across both, one atomic"
        # design: half the atomic bytes.  Per-row contention is unchanged
        # (disjoint heads), i.e. this is a *conservative* price.
        if (h % 2) == 0:
            T.set_atomic("add", "float32")
            T.copy(dq_c, dq_acc[qoff_p : qoff_p + _BM, h, :])
            T.set_atomic_none()
"""

P2_PLAIN = """        # PA-B probe P2: plain (non-atomic) dq partial store -- the main-side
        # cost of the two-pass scheme.  DIAGNOSTIC: racing key-block CTAs
        # (numerics broken).  49 152 B/iter pure write instead of write + RMW.
        T.copy(dq_c, dq_acc[qoff_p : qoff_p + _BM, h, :])
"""

P1_SWAP = """        # PA-B probe P1: query-stationary byte model.  dq becomes a plain
        # store; dK/dV become the per-iteration atomic accumulators:
        #   dk 96x192 fp32 = 73 728 B + dv 96x128 fp32 = 49 152 B = 122 880 B
        #   per iteration vs dq's 49 152 B  ->  **2.5x** atomic bytes.
        # The dv term is issued from ``dq_c`` (64x192 fp32 = 49 152 B, exactly
        # dv's byte count) so that every copy is a full-width tile.
        # DIAGNOSTIC: both stores target dq_acc rows (numerics broken).
        T.copy(dq_c, dq_acc[qoff_p : qoff_p + _BM, h, :])
        T.set_atomic("add", "float32")
        T.copy(dk_c, dq_acc[qoff_p : qoff_p + _BN, h, :])
        T.copy(dq_c, dq_acc[qoff_p + _BM : qoff_p + 2 * _BM, h, :])
        T.set_atomic_none()
"""

P4_DOUBLE = """        # PA-B probe P4: the same dq atomic issued twice, to disjoint row
        # ranges -> 2.0x atomic bytes (cost/byte slope calibration).
        # DIAGNOSTIC: dq_acc receives doubled data (numerics broken).
        T.set_atomic("add", "float32")
        T.copy(dq_c, dq_acc[qoff_p : qoff_p + _BM, h, :])
        T.copy(dq_c, dq_acc[qoff_p + _BM : qoff_p + 2 * _BM, h, :])
        T.set_atomic_none()
"""

P0_NONE = """        # PA-B probe P0: dq store removed entirely -> **0x** atomic bytes.
        # The 0-anchor of the cost(bytes) slope.  DIAGNOSTIC: dq_acc stays
        # zero (numerics broken); this reproduces perf6 `p3_no_atomic`.
"""

P1B_SWAP_NODQ = """        # PA-B probe P1b: the *faithful* query-stationary byte model.  In that
        # scheme dQ is stationary (one store per CTA, at the end -- i.e. ~0
        # traffic per iteration) and dK/dV are the per-iteration atomic
        # accumulators: 96x192 + 96x128 fp32 = 122 880 B/iter = 2.5x dq's
        # 49 152 B.  So this probe removes the dq store entirely and issues
        # exactly the dK/dV atomic volume.
        # (P1 -- which keeps the per-iteration dq plain store -- overstates the
        # scheme by one plain-store volume; the difference is priced by P2.)
        # The dv term is issued from ``dq_c`` (64x192 fp32 = 49 152 B = dv's
        # byte count) so every copy is a full-width tile.
        # DIAGNOSTIC: both stores target dq_acc rows (numerics broken).
        T.set_atomic("add", "float32")
        T.copy(dk_c, dq_acc[qoff_p : qoff_p + _BN, h, :])
        T.copy(dq_c, dq_acc[qoff_p + _BM : qoff_p + 2 * _BM, h, :])
        T.set_atomic_none()
"""

PROBES = {
    "p0_no_atomic": (P0_NONE, "0x dq atomic bytes (slope anchor / p3 re-run)"),
    "p3_half_atomic": (P3_HALF, "0.5x dq atomic bytes (2-key-block CTA model)"),
    "p2_plain_store": (P2_PLAIN, "dq plain store (two-pass main side)"),
    "p1_swap": (P1_SWAP, "2.5x atomic bytes (query-stationary model)"),
    "p1b_swap_nodq": (P1B_SWAP_NODQ, "2.5x atomic bytes, dq store removed (faithful P1)"),
    "p4_double_atomic": (P4_DOUBLE, "2.0x dq atomic bytes (slope calibration)"),
}

HEADER = '''"""PA-B probe ``{name}`` -- {what}.

Generated by ``design_probe_accum_make.py`` from the deployed kernel
sha256 ``{sha}`` (the only legal baseline: the file the wrapper imports).
Numerics are deliberately broken (see the patch marker inside ``_gradients``);
this probe prices GM bytes, not correctness.
"""
'''


def main() -> int:
    src = DEPLOYED.read_text()
    sha = hashlib.sha256(DEPLOYED.read_bytes()).hexdigest()
    if sha != DEPLOYED_SHA:
        raise SystemExit(f"deployed moved: {sha} != {DEPLOYED_SHA}")
    count = src.count(ATOMIC)
    if count != 1:
        raise SystemExit(f"atomic anchor found {count}x, expected 1")

    for name, (repl, what) in PROBES.items():
        out = src.replace(ATOMIC, repl)
        if out == src:
            raise SystemExit(f"{name}: patch did not apply")
        # Drop the module docstring so the probe states what it is.
        first_end = out.index('"""', out.index('"""') + 3) + 3
        body = HEADER.format(name=name, what=what, sha=sha) + out[first_end:]
        path = HERE / f"design_probe_accum_{name}.py"
        path.write_text(body)
        print(f"[{name}] {what}\n  -> {path}  "
              f"sha256={hashlib.sha256(body.encode()).hexdigest()[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
