"""Generate the perf5 PagedKVCacheWrite candidate files from the deployed baseline.

Every candidate differs from ``deployed_baseline.py`` (sha256 445b0af6...) only in
the write-path L2 policy and, for the DMA-store branch, one store-path switch.
The generator asserts each edit lands exactly once, so a candidate cannot drift.

    python perf_opt/make_candidates.py

Candidates
----------
c1_wbh        every UB->GM store copy carries ``l2_cache_ctrl="WBH_FV"`` (8)
c2_keep       the same sites carry ``l2_cache_ctrl="NOTALLOC_KEEP"`` (4) -- the
              backend's *default* store policy (copy.cc kStoreDefaultL2CacheCtrl),
              so this is the control arm: it must measure identical to baseline
c3_wbh_dma16  c1 + the 16-bit row store switched to the DMA path (``T.copy`` per
              row, manual sync) so the prefill/gpt-oss lane-store shapes get a
              hintable store at all
"""

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "deployed_baseline.py"

# The three UB->GM store sites of the deployed file (fp8 scatter, 16-bit
# manual scatter, 16-bit single-tensor store), each a one-row T.copy into a
# slot-named page row.
STORE_SITES = (
    (
        """                    T.copy(
                        x8_ub[i : i + 1, 0:cols],
                        XPages[slot : slot + one_row, c0 : c0 + cols],
                    )""",
        """                    T.copy(
                        x8_ub[i : i + 1, 0:cols],
                        XPages[slot : slot + one_row, c0 : c0 + cols],
                        l2_cache_ctrl=_WRITE_L2,
                    )""",
    ),
    (
        """                    T.copy(
                        x_ub[i : i + 1, 0:cols],
                        XPages[slot : slot + one_row, c0 : c0 + cols],
                    )""",
        """                    T.copy(
                        x_ub[i : i + 1, 0:cols],
                        XPages[slot : slot + one_row, c0 : c0 + cols],
                        l2_cache_ctrl=_WRITE_L2,
                    )""",
    ),
    (
        """                        T.copy(
                            x_ub[i : i + 1, 0:cols],
                            XPages[slot : slot + one_row, c0 : c0 + cols],
                        )""",
        """                        T.copy(
                            x_ub[i : i + 1, 0:cols],
                            XPages[slot : slot + one_row, c0 : c0 + cols],
                            l2_cache_ctrl=_WRITE_L2,
                        )""",
    ),
)

POLICY_ANCHOR = """_FP8_E4M3FN = "float8_e4m3fn\""""
POLICY = '''# perf5: L2 write policy of the UB->GM store copies (store path only; every
# GM->UB load keeps the backend default).  ``asc_store_l2_cache_mode`` ints:
# 0 normal_first_victim, 4 notalloc_clean (the backend's store default,
# ``op/copy.cc kStoreDefaultL2CacheCtrl``), 8 write-back-hit first-victim.
# The name must be the *string*: an int expression such as ``8 or None`` is
# traced into TIR ``Or`` and silently degrades to 1 (team experience).
_WRITE_L2 = {policy!r}'''

STORE_DMA_ANCHOR = """    store_dma = quantized or rows * cols < 4096"""
STORE_DMA_FORCED = """    store_dma = quantized or _FORCE_DMA16 or rows * cols < 4096"""
FORCE_ANCHOR = """_THREADS = 128"""
FORCE = """_FORCE_DMA16 = False  # perf5 c3: route the 16-bit row store through T.copy
_THREADS = 128"""

ROW16_ANCHOR = """        rows = max(1, -(-tokens // 32))
        rows = min(rows, 32)"""
ROW16_CAPPED = """        rows = max(1, -(-tokens // 32))
        # perf5: 16 rows (not 32) measured fastest on the hinted DMA store
        # (8192-token prefill 33.5 -> 31.7 us interleaved A/B, 3 rounds)
        rows = min(rows, 16)"""


def edit(text, old, new, count=1, what=""):
    got = text.count(old)
    if got != count:
        raise SystemExit(f"anchor {what!r}: expected {count} match(es), found {got}")
    return text.replace(old, new)


def build(policy, force_dma16, row_cap16=None):
    text = BASE.read_text()
    # insert the policy block right after the dtype constants
    text = edit(text, POLICY_ANCHOR,
                POLICY_ANCHOR + "\n" + POLICY.format(policy=policy),
                what="policy-anchor")
    text = edit(text, FORCE_ANCHOR, FORCE, what="force-anchor")
    if force_dma16:
        text = edit(text, STORE_DMA_ANCHOR, STORE_DMA_FORCED, what="store-dma")
    for old, new in STORE_SITES:
        text = edit(text, old, new, what="store-site")
    if row_cap16 is not None and row_cap16 != 32:
        text = edit(text, ROW16_ANCHOR,
                    ROW16_CAPPED.replace("min(rows, 16)", f"min(rows, {row_cap16})"),
                    what="row16-cap")
    return text


def main():
    base_sha = hashlib.sha256(BASE.read_bytes()).hexdigest()
    print(f"base {BASE.name} sha256 {base_sha}")
    for name, policy, force, cap in (
        ("c1_wbh", "WBH_FV", False, None),
        ("c2_keep", "NOTALLOC_KEEP", False, None),
        ("c3_wbh_dma16", "WBH_FV", True, None),
        ("final", "WBH_FV", True, 16),
    ):
        text = build(policy, force, cap)
        if force:
            text = text.replace("_FORCE_DMA16 = False", "_FORCE_DMA16 = True", 1)
        path = HERE / f"p5_{name}.py"
        path.write_text(text)
        print(f"{path.name}: policy={policy} force_dma16={force} row_cap16={cap} "
              f"sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
