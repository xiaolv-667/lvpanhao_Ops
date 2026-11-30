"""Generate the BN=128 experiment (`design_probe_accum_bn128.py`) from the
**deployed** kernel.

Why
---
The measured cost curve (see ``design_probe_accum_*_run.log``) says half the
``dq`` store-atomic volume is worth -16.6% (mixed), but no capacity-feasible way
to halve the *store count* exists (``design_probe_accum_capacity.py`` section C).
The only remaining lever on the store count is a larger key block: the store
count scales as 1/BN.  At BN=128 the deployed budgets are

    L0C  278 528 B = 106.2%   (dk_c + dv_c are persistent, st/dpt/dq transient)
    L0B   73 728 B = 112.5%   (b_hi is (dim_qk, BN))
    L0A   65 536 B = 100.0%   (a_k + a_t, zero margin)

This generator produces the two structural changes that make BN=128 fit, so the
question "is BN=128 worth it?" can be *measured* instead of argued:

 (1) **dQ's reduction axis chunked.**  ``dq = dS^T ... k`` reduces over key rows.
     Feeding ``b_hi`` a (192, 64) chunk of ``kT`` and ``a_t`` a (64, 64) chunk of
     ``dsT``, with the second GEMM on ``clear_accum=False``, keeps
     ``b_hi = (192,64)`` -> L0B = 49 152 B (75.0%) and ``a_t = (64,64)`` ->
     L0A = 57 344 B (87.5%).  Same partial sums, summed chunk-major; ``dq`` is an
     fp32 atomic accumulator either way, so the arithmetic is unchanged up to
     fp32 summation order.
 (2) **``st_c`` / ``dpt_c`` share one L0C buffer** (``SC_MERGE``): the two score
     GEMMs are already sequential in ``_scores``; the only new cost is that the
     first ``dual_copy`` (L0C->UB fixpipe) must retire before the second GEMM
     writes the buffer (a WAR that did not exist).  L0C 278 528 -> 245 760 B
     (93.75%).

``bn128a`` = (1) only   -> expected to fail on L0C (106.2%).
``bn128b`` = (1) + (2)  -> the capacity-feasible point.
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

CONST = 'BLOCK_N = 96  # key rows per block (DESIGN.md 5.2; half tile 48 = 3*16 for nd2nz)'
CONST_NEW = ('BLOCK_N = 128  # PA-B experiment: larger key block halves the dq atomic\n'
             '                # store count; half tile 64 = 4*16 (nd2nz) -- budgets in the\n'
             '                # probe docstring')
HN = '_HN = _BN // 2  # key rows per AIV (dual_copy 2:1 split; 48 % 16 == 0 for nd2nz)'
HN_NEW = ('_HN = _BN // 2  # key rows per AIV (dual_copy 2:1 split; 64 % 16 == 0 for nd2nz)\n'
          '_BNCH = 64  # PA-B: key-row chunk of dQ\'s reduction axis (keeps b_hi (192,64))')

BHI = '            b_hi = T.alloc_l0b((dim_qk, _BN), dt)  # qT / doT / kT (kT reloaded last)'
BHI_NEW = ('            # PA-B BN=128: (dim_qk, _BNCH) -- kT arrives in 64-key-row chunks\n'
           '            b_hi = T.alloc_l0b((dim_qk, _BNCH), dt)  # qT / doT / kT chunk')

AT = '            a_t = T.alloc_l0a((_BN, _BM), dt)  # MN-major: dsT for dQ (trans_A)'
AT_NEW = ('            # PA-B BN=128: (64, 64) -- dsT arrives in 64-key-row chunks\n'
          '            a_t = T.alloc_l0a((_BNCH, _BM), dt)  # MN-major: dsT chunk (trans_A)')

DQ = """        T.copy(dsT_p, a_t)
        # kT must be reloaded into b_hi AFTER qT/doT (DESIGN.md 9.2).
        T.copy(kT_s, b_hi)
        T.gemm(a_t, b_hi, dq_c, transpose_A=True, transpose_B=True, clear_accum=True)
"""
DQ_NEW = """        # PA-B BN=128: dQ's reduction axis (key rows) is fed in _BNCH chunks so
        # b_hi stays (192,64) and a_t stays (64,64).  Both chunks write the same
        # dq_c (fp32), the second with clear_accum=False: same partial sums,
        # summed chunk-major -- dq is an fp32 atomic accumulator either way.
        T.copy(dsT_p[0:_BNCH, :], a_t)
        T.copy(kT_s[:, 0:_BNCH], b_hi)
        T.gemm(a_t, b_hi, dq_c, transpose_A=True, transpose_B=True, clear_accum=True)
        T.copy(dsT_p[_BNCH:_BN, :], a_t)
        T.copy(kT_s[:, _BNCH:_BN], b_hi)
        T.gemm(a_t, b_hi, dq_c, transpose_A=True, transpose_B=True, clear_accum=False)
"""

SCORES = """        T.copy(k_s, a_k)
        T.copy(q_s, b_lo)
        T.gemm(a_k, b_lo, st_c, transpose_B=True, clear_accum=True)
        T.copy(v_s, a_k[0:_BN, 0:dim_v])
        T.copy(do_s, b_lo[0:_BM, 0:dim_v])
        T.gemm(a_k[0:_BN, 0:dim_v], b_lo[0:_BM, 0:dim_v], dpt_c, transpose_B=True,
               clear_accum=True)
        # L0C -> UB: each AIV receives its own 48 key rows.
        T.dual_copy(st_c, st_u)
        T.dual_copy(dpt_c, dp_u)
"""
SCORES_MERGED = """        T.copy(k_s, a_k)
        T.copy(q_s, b_lo)
        T.gemm(a_k, b_lo, st_c, transpose_B=True, clear_accum=True)
        # PA-B BN=128: st_c and dP^T share ONE L0C buffer (245 760 B total =
        # 93.75%).  The price is a WAR: the fixpipe read of st_c must retire
        # before the dP GEMM writes the same buffer.  Values are unchanged.
        T.dual_copy(st_c, st_u)
        T.copy(v_s, a_k[0:_BN, 0:dim_v])
        T.copy(do_s, b_lo[0:_BM, 0:dim_v])
        T.gemm(a_k[0:_BN, 0:dim_v], b_lo[0:_BM, 0:dim_v], st_c, transpose_B=True,
               clear_accum=True)
        # L0C -> UB: each AIV receives its own _HN key rows.
        T.dual_copy(st_c, dp_u)
"""

HEADER = '''"""PA-B experiment ``{name}`` -- BN=128 with {what}.

Generated by ``design_probe_accum_bn128_make.py`` from the deployed kernel
sha256 ``{sha}`` (the only legal baseline: the file the wrapper imports).
Every GEMM and every store of the deployed body is preserved: this file measures
the *cost* of a capacity-feasible BN=128 body, it is not a numerics candidate
(``dq`` chunk order and the merged st/dP buffer both keep the same partial sums,
but no bitwise claim is made here).
"""
'''


def patch(src: str, old: str, new: str, name: str, count: int = 1) -> str:
    hits = src.count(old)
    if hits != count:
        raise SystemExit(f"{name}: anchor found {hits}x, expected {count}")
    return src.replace(old, new)


def build(src: str, merge: bool) -> str:
    out = src
    out = patch(out, CONST, CONST_NEW, "BLOCK_N")
    out = patch(out, HN, HN_NEW, "_HN")
    out = patch(out, BHI, BHI_NEW, "b_hi")
    out = patch(out, AT, AT_NEW, "a_t")
    out = patch(out, DQ, DQ_NEW, "dq-gemm")
    if merge:
        out = patch(out, SCORES, SCORES_MERGED, "_scores")
    return out


def main() -> int:
    src = DEPLOYED.read_text()
    sha = hashlib.sha256(DEPLOYED.read_bytes()).hexdigest()
    if sha != DEPLOYED_SHA:
        raise SystemExit(f"deployed moved: {sha} != {DEPLOYED_SHA}")

    for name, merge, what in (
        ("bn128a", False, "the chunked dQ reduction axis only (L0C still 106.2%)"),
        ("bn128b", True, "the chunked dQ axis + a shared st/dP L0C buffer"),
    ):
        body = build(src, merge)
        first_end = body.index('"""', body.index('"""') + 3) + 3
        text = HEADER.format(name=name, what=what, sha=sha) + body[first_end:]
        path = HERE / f"design_probe_accum_{name}.py"
        path.write_text(text)
        print(f"[{name}] {what}\n  -> {path}  "
              f"sha256={hashlib.sha256(text.encode()).hexdigest()[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
