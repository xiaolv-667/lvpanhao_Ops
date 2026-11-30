#!/usr/bin/env python3
"""Build the fill probes from the **deployed** kernel (read-only input).

The deployment file is `examples/TileOPs/.../mla_varlen_bwd_kernel/perf_opt/
_bwd_kernel.py`, sha256 53967036...; every probe is that file plus an asserted
textual patch, so `diff` against it is the whole design delta of the probe.

Design space (one boolean per gradient GEMM):

  * ``nat_q``: dK's B operand is the natural ``q`` L1 tile (``q_s``, K-major)
    instead of the materialised ``qT``.  The transpose moves from the GM->L1
    DMA (MTE2, the second GM read) to the L1->L0B copy (MTE1,
    ``asc_copy_l12l0b_transpose``).
  * ``nat_do``: same for dV with ``do``.

Probes:
  P1     nat_q only
  P2     nat_do only
  P12    both

Everything else is the deployment: A5 rotation (lagged GB, explicit static
versions, ``T.serial``, drain), the SIMD epilogue, the packed semantics, the
head slab, the tail guards, the dq atomic and the grid assertions.
"""

import argparse
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
DEPLOYED = (
    REPO / "examples/TileOPs/tileops/kernels/attention/mla_varlen_bwd"
    "/mla_varlen_bwd_kernel/perf_opt/_bwd_kernel.py"
)
DEPLOYED_SHA = "539670365a2081ee1f50ab37a907e344fae95dbd2701753e68efcb3a7417a6b9"

FILL_OLD = '''    def _fill(q, dout, q_s, do_s, qT_s, doT_s, h, qoff):
        """F(k): the four query-row loads (statistics are issued once per iteration)."""
        T.copy(q[qoff : qoff + _BM, h, :], q_s)
        T.copy(dout[qoff : qoff + _BM, h, :], do_s)
        T.copy(q[qoff : qoff + _BM, h, :], qT_s, transpose=True)
        T.copy(dout[qoff : qoff + _BM, h, :], doT_s, transpose=True)'''

GRAD_OLD = '''    def _gradients(pT_p, dsT_p, doT_p, qT_p, kT_s, a_k, a_t, b_hi, dq_c, dk_c, dv_c,'''

CALLS = (  # (version, tail of the call line) -- 6 call sites, 2 per version
    ("2", "_gradients(pT_s2, dsT_s2, doT_s2, qT_s2, kT_s, a_k, a_t,", 2),
    ("0", "_gradients(pT_s0, dsT_s0, doT_s0, qT_s0, kT_s, a_k, a_t,", 2),
    ("1", "_gradients(pT_s1, dsT_s1, doT_s1, qT_s1, kT_s, a_k, a_t,", 2),
)

FILL_CALLS = (
    ("0", "_fill(q, dout, q_s0, do_s0, qT_s0, doT_s0, h, qoff_a)"),
    ("1", "_fill(q, dout, q_s1, do_s1, qT_s1, doT_s1, h, qoff_b)"),
    ("2", "_fill(q, dout, q_s2, do_s2, qT_s2, doT_s2, h, qoff_c)"),
)


def patch(text, old, new, count=1):
    """Asserted textual replacement: `old` must occur exactly `count` times."""
    got = text.count(old)
    if got != count:
        raise SystemExit(
            f"patch: expected {count} occurrence(s), found {got}:\n{old[:400]}")
    return text.replace(old, new)


def build_diag(text):
    """DIAGNOSTIC (semantics deliberately broken): drop **only** the two
    transposing GM reads.

    ``qT_s``/``doT_s`` are no longer filled, but every other instruction --
    including the L1->L0B copies that consume them and all five GEMMs -- is
    unchanged.  The kernel therefore does exactly the deployment's work minus
    40,960 B of GM read per half body, and nothing else.  ``dk``/``dv`` come out
    wrong on purpose: this probe prices *bytes*, not a candidate.
    """
    text = patch(text,
                 "        T.copy(q[qoff : qoff + _BM, h, :], qT_s, transpose=True)\n",
                 "")
    text = patch(text,
                 "        T.copy(dout[qoff : qoff + _BM, h, :], doT_s, transpose=True)\n",
                 "")
    return text


def build(text, nat_q, nat_do):
    """Return the probe body for one point of the design space."""
    note = []
    if nat_q:
        note.append("dK reads the natural q (no qT fill)")
    if nat_do:
        note.append("dV reads the natural do (no doT fill)")

    # ---- F(k) ------------------------------------------------------------
    args = "q, dout, q_s, do_s"
    loads = ["        T.copy(q[qoff : qoff + _BM, h, :], q_s)",
             "        T.copy(dout[qoff : qoff + _BM, h, :], do_s)"]
    if not nat_q:
        args += ", qT_s"
        loads.append("        T.copy(q[qoff : qoff + _BM, h, :], qT_s, transpose=True)")
    if not nat_do:
        args += ", doT_s"
        loads.append("        T.copy(dout[qoff : qoff + _BM, h, :], doT_s, transpose=True)")
    args += ", h, qoff"
    fill_new = "\n".join(
        [f"    def _fill({args}):",
         '        """F(k): the query-row loads (statistics are issued once per iteration).',
         "",
         "        PROBE: " + "; ".join(note) + ".  The operand that is now read in",
         "        natural form is loaded **once** here; the transposing L1->L0B",
         "        copy in ``_gradients`` builds the ``(N, K)`` L0B fractal.",
         '        """'] + loads)
    text = patch(text, FILL_OLD, fill_new)

    # ---- _gradients signature + operand names ----------------------------
    do_arg = "do_p" if nat_do else "doT_p"
    q_arg = "q_p" if nat_q else "qT_p"
    text = patch(text, GRAD_OLD,
                 "    def _gradients(pT_p, dsT_p, "
                 + do_arg + ", " + q_arg + ", kT_s, a_k, a_t, b_hi, dq_c, dk_c, dv_c,")
    if nat_do:
        text = patch(text, "        T.copy(doT_p, b_hi[0:dim_v, 0:_BM])",
                     "        T.copy(do_p, b_hi[0:dim_v, 0:_BM], transpose=True)")
    if nat_q:
        text = patch(text, "        T.copy(qT_p, b_hi[0:dim_qk, 0:_BM])",
                     "        T.copy(q_p, b_hi[0:dim_qk, 0:_BM], transpose=True)")

    # ---- per-version L1 tiles + call sites -------------------------------
    # The six per-iteration L1 tiles are declared once per version and the six
    # `_gradients` call sites (three half bodies + three drain arms) name the
    # matching version, so the drop is a pure 1:1 rename of tiles that are no
    # longer produced.
    for v in ("0", "1", "2"):
        if nat_q:
            text = patch(text, f"            qT_s{v} = T.alloc_l1((dim_qk, _BM), dt)\n", "")
        if nat_do:
            text = patch(text, f"            doT_s{v} = T.alloc_l1((dim_v, _BM), dt)\n", "")
        fill_args = ", ".join(
            ["q", "dout", f"q_s{v}", f"do_s{v}"]
            + ([] if nat_q else [f"qT_s{v}"])
            + ([] if nat_do else [f"doT_s{v}"])
            + ["h", f"qoff_{'abc'[int(v)]}"])
        text = patch(text, f"_fill(q, dout, q_s{v}, do_s{v}, qT_s{v}, doT_s{v}, "
                            f"h, qoff_{'abc'[int(v)]})",
                     f"_fill({fill_args})")
    for version, old, count in CALLS:
        new = (f"_gradients(pT_s{version}, dsT_s{version}, "
               + (f"do_s{version}" if nat_do else f"doT_s{version}") + ", "
               + (f"q_s{version}" if nat_q else f"qT_s{version}")
               + ", kT_s, a_k, a_t,")
        text = patch(text, old, new, count)
    return text


def banner(name, note):
    return (
        '"""PROBE {name} (design probe, generated by history_version/'
        "make_probe.py).\n\n"
        "Derived from the deployed kernel sha256 {sha} by an asserted textual\n"
        "patch; `diff` against that file is the entire probe delta.\n\n"
        "{note}\n\n"
        "PROBE ONLY: it answers 'does it compile and what is the per-iteration\n"
        "price', it is not a shipping artifact.\n\"\"\"\n"
    ).format(name=name, sha=DEPLOYED_SHA[:12], note=note)


def main():
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    text = DEPLOYED.read_text()
    got = hashlib.sha256(text.encode()).hexdigest()
    if got != DEPLOYED_SHA:
        raise SystemExit(f"deployed kernel changed: {got} != {DEPLOYED_SHA}")

    out = {
        "design_probe_fill_p1.py": (build(text, True, False),
                                    "P1: dK = dS^T @ q reads the natural q "
                                    "(the qT fill is gone)."),
        "design_probe_fill_p2.py": (build(text, False, True),
                                    "P2: dV = P^T @ do reads the natural do "
                                    "(the doT fill is gone)."),
        "design_probe_fill_diag_bytes.py": (build_diag(text),
                                            "DIAGNOSTIC: the two transposing GM reads (qT, doT)"
                                            " are removed and nothing else changes -- dk/dv are"
                                            " deliberately wrong; only the byte price is real."),
        "design_probe_fill_p12.py": (build(text, True, True),
                                     "P12: P1 + P2 -- both second GM reads "
                                     "(qT, doT) are gone."),
    }
    for name, (body, note) in out.items():
        body = banner(name.replace("design_probe_fill_", "").upper(), note) + body
        path = HERE / name
        path.write_text(body)
        print(f"[write] {name} sha256={hashlib.sha256(body.encode()).hexdigest()[:12]} "
              f"lines={len(body.splitlines())}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
