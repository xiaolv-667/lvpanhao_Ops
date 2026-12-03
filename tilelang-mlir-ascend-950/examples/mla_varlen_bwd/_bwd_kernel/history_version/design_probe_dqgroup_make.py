"""Generate the ``dqgroup`` probe: **grouped dq partial sums** for MLAVarlenBwd.

Hypothesis under test (Stage 1, v5 revision probe)
--------------------------------------------------
Today every ``(row, head)`` receives one store-atomic add per key block
(43-171 writers/row); the GM read-modify-write is ~370 GB (RMW) and deleting the
atomic saves mixed -21.2%.  The candidate changes the atomic *destination* to
``(row, head, g)`` with ``g = kv_block_index % G`` so the per-accumulator fanout
drops to ~G, then adds a reduction over the G partials.

This generator patches the deployed kernel **only in the address arithmetic of
the dq store**, holding every other property (tiling, buffers, A5 rotation,
5 GEMMs, dk/dv writes) byte-for-byte fixed, so an A/B isolates exactly the
destination-spreading effect.

Patch set (each anchored, count asserted):
  * ``_bwd_main`` dq_acc declaration -> ``(dq_groups * total_q, heads, dim_qk)``
    (G flat bands; group g occupies rows ``[g*T, (g+1)*T)``).
  * ``gid = (n0 // _BN) % dq_groups`` computed once per block (request-local key
    block index modulo G).
  * ``_gradients`` takes ``gid`` and stores to ``gid*total_q + qoff``.
  * factory / ``_launch`` / ``build_kernel`` thread ``dq_groups`` (default 1).

The reduction over the G bands is NOT in this file: the runner does it (torch
``sum`` over the band axis + scale + cast) so that main-side cost and reduction
cost are measured separately.  ``dq_groups=1`` reproduces the baseline exactly
(same address, same bytes) -- the control.

Generated from the deployed file the wrapper imports.  The deployed sha check
is informational (the target file may already carry the ``dk`` NaN guard); the
sha actually used is written into the probe header and the run log.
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

DECL = '        dq_acc: T.Tensor((total_q, heads, dim_qk), "float32"),  # type: ignore'
DECL_NEW = ('        dq_acc: T.Tensor((dq_groups * total_q, heads, dim_qk), "float32"),'
            '  # type: ignore')

GID_ANCHOR = "                    n0 = n0_l[0]\n"
GID_NEW = ("                    n0 = n0_l[0]\n"
           "                    gid = (n0 // _BN) % dq_groups\n")

SIG = ("    def _gradients(pT_p, dsT_p, doT_p, qT_p, kT_s, a_k, a_t, b_hi, "
       "dq_c, dk_c, dv_c,\n                   dq_acc, qoff_p, h, clear_prev):")
SIG_NEW = ("    def _gradients(pT_p, dsT_p, doT_p, qT_p, kT_s, a_k, a_t, b_hi, "
           "dq_c, dk_c, dv_c,\n                   dq_acc, gid, qoff_p, h, clear_prev):")

ATOMIC = "        T.copy(dq_c, dq_acc[qoff_p : qoff_p + _BM, h, :])"
ATOMIC_NEW = ("        T.copy(dq_c, dq_acc[gid * total_q + qoff_p : "
              "gid * total_q + qoff_p + _BM, h, :])")

CALL = "dv_c, dq_acc,"
CALL_NEW = "dv_c, dq_acc, gid,"

FACT = ("def _bwd_kernel(\n    batch, heads, dim_qk, dim_v, dense_seqlen_q, "
        "dense_seqlen_kv, is_causal, scale,\n    dtype, a2_fast=True, "
        "head_slab=HEAD_SLAB_DEFAULT,\n):")
FACT_NEW = ("def _bwd_kernel(\n    batch, heads, dim_qk, dim_v, dense_seqlen_q, "
            "dense_seqlen_kv, is_causal, scale,\n    dtype, a2_fast=True, "
            "head_slab=HEAD_SLAB_DEFAULT, dq_groups=1,\n):")

VAL_ANCHOR = '    if dtype not in _IN_DTYPES:\n'
VAL_NEW = ('    if int(dq_groups) < 1:\n'
           '        raise ValueError(f"dq_groups: must be >= 1, got {dq_groups}")\n'
           '    if dtype not in _IN_DTYPES:\n')

LAUNCH = ("def _launch(batch, heads, dim_qk, dim_v, is_causal, scale, dtype, "
          "a2_fast=True,\n            head_slab=HEAD_SLAB_DEFAULT):")
LAUNCH_NEW = ("def _launch(batch, heads, dim_qk, dim_v, is_causal, scale, dtype, "
              "a2_fast=True,\n            head_slab=HEAD_SLAB_DEFAULT, "
              "dq_groups=1):")

LAUNCH_CALL = ("    return _bwd_kernel(\n        batch, heads, dim_qk, dim_v, 0, 0, "
               "is_causal, scale, dtype, a2_fast, head_slab\n    )")
LAUNCH_CALL_NEW = ("    return _bwd_kernel(\n        batch, heads, dim_qk, dim_v, 0, 0, "
                   "is_causal, scale, dtype, a2_fast, head_slab, dq_groups\n    )")

BUILD = ("def build_kernel(batch, heads, dim_qk, dim_v, is_causal, scale, dtype, "
         "total_kv,\n                 a2_fast=True, head_slab=None):")
BUILD_NEW = ("def build_kernel(batch, heads, dim_qk, dim_v, is_causal, scale, dtype, "
             "total_kv,\n                 a2_fast=True, head_slab=None, dq_groups=1):")

BUILD_CALL = ("    fn = _launch(batch, heads, dim_qk, dim_v, is_causal, scale, dtype, "
              "a2_fast,\n                 head_slab=plan.slab)")
BUILD_CALL_NEW = ("    fn = _launch(batch, heads, dim_qk, dim_v, is_causal, scale, dtype, "
                  "a2_fast,\n                 head_slab=plan.slab, dq_groups=dq_groups)")

EMIT = "    return fn, plan, cfg\n"
EMIT_NEW = ("    fn.dq_groups = dq_groups\n    return fn, plan, cfg\n")


def _sub(text, old, new, count, what):
    found = text.count(old)
    if found != count:
        raise SystemExit(f"{what}: anchor found {found}x, expected {count}")
    return text.replace(old, new)


def main() -> int:
    src = DEPLOYED.read_text()
    sha = hashlib.sha256(DEPLOYED.read_bytes()).hexdigest()

    out = src
    out = _sub(out, DECL, DECL_NEW, 1, "dq_acc declaration")
    out = _sub(out, GID_ANCHOR, GID_NEW, 1, "gid computation")
    out = _sub(out, SIG, SIG_NEW, 1, "_gradients signature")
    out = _sub(out, ATOMIC, ATOMIC_NEW, 1, "atomic store")
    out = _sub(out, CALL, CALL_NEW, 6, "_gradients call sites")
    out = _sub(out, FACT, FACT_NEW, 1, "_bwd_kernel signature")
    out = _sub(out, VAL_ANCHOR, VAL_NEW, 1, "dq_groups validation")
    out = _sub(out, LAUNCH, LAUNCH_NEW, 1, "_launch signature")
    out = _sub(out, LAUNCH_CALL, LAUNCH_CALL_NEW, 1, "_launch -> factory call")
    out = _sub(out, BUILD, BUILD_NEW, 1, "build_kernel signature")
    out = _sub(out, BUILD_CALL, BUILD_CALL_NEW, 1, "build_kernel -> _launch call")
    out = _sub(out, EMIT, EMIT_NEW, 1, "build_kernel emits dq_groups on fn")

    header = (
        '"""``dqgroup`` probe -- grouped dq partial sums (G bands, g = kv % G).\n\n'
        'Generated by ``design_probe_dqgroup_make.py`` from\n'
        f'``{DEPLOYED}``\n'
        f'at sha256 ``{sha}`` (the bytes actually patched).\n\n'
        'Only the dq store address changes: band ``g = (n0 // _BN) % dq_groups``,\n'
        'flat tensor ``(dq_groups * total_q, heads, dim_qk)``.  ``dq_groups=1``\n'
        'is the byte-for-byte control.  The G-way reduction is done by the runner\n'
        '(torch ``sum`` over the band axis + scale + cast), not in this file.\n'
        '"""\n'
    )
    # Drop the deployed module docstring, keep the rest verbatim.
    first_end = out.index('"""', out.index('"""') + 3) + 3
    body = header + out[first_end:]

    path = HERE / "design_probe_dqgroup.py"
    path.write_text(body)
    print(f"[dqgroup] patched {sha[:12]} -> {path}\n"
          f"  sha256={hashlib.sha256(body.encode()).hexdigest()[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
