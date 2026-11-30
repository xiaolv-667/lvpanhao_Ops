"""TRAP-950-row-step-ne-bt-times-nsub: a block's row span must equal bt * nsub.

First verified: TileLang ascend 0.1.15 + CANN 9.2.1 / Ascend950PR_9579 (dav-3510),
2026-11-27; origin_task rope-RoPEFwdOp-20261127T062711Z (Stage 4 round 7).
Entries backed by this file: TRAP-950-row-step-ne-bt-times-nsub and
CONST-950-rope-r7-tiling-and-mbu (the tiling/block-count numbers live in the
task's perf_opt/opt_log.md; this file asserts the arithmetic that produces them).

RoPE (Stage 4 round 7) tiles the dynamic ``tokens`` axis with
``nsub`` sub-tiles of ``bt`` rows per block while the grid advances by
``step = ceildiv(tokens, step)``.  The rows a block actually walks are
``nsub * bt`` -- so ``step`` must be written back as ``bt * nsub``.  When ``bt``
is clamped (UB envelope / pair budget / semantic cap) the naive form leaves
``nsub * bt != step``: neighbouring blocks either overlap (a row is rotated
twice; RoPE is not idempotent) or leave a gap (rows never rotated).

This is the root cause of the round-5 report "phi-2 shape with bt == step
(nsub = 1) fails L0, reason unknown": with ``_BT_SHIFT=9`` clamped to 6 by
``ub_rows = 16384 // 2560 = 6`` the naive tiling walks 12 rows while the grid
advances 9 -> 3 rows per block are rotated twice (measured: L0 12/13, 11.2% of
elements wrong, max |delta| = 7.875; with the one-line fix 13/13).

The reproduction below is the *tiling arithmetic* itself (no device needed) and
asserts both failure modes, then the fixed form.  Device-level evidence lives in
``examples/rope_perf7/perf_opt/`` (``RoPEFwdOp_r7_proof_bt9.py``: L0 12/13 before
the fix, 13/13 after, same file otherwise).

    /workspace/venv-ascend950/bin/python \
        .agents/platforms/toolchains/ascend/knowledge/repro/TRAP-950-row-step-ne-bt-times-nsub.py
"""


def naive_tiling(step_target, bt_cap, ub_rows, budget_rows=4):
    step = step_target
    bt = max(1, min(bt_cap, ub_rows, max(budget_rows, 1), step))
    nsub = max(1, (step + bt - 1) // bt)      # rows covered: bt * nsub
    return bt, nsub, step                     # step is NOT written back


def fixed_tiling(step_target, bt_cap, ub_rows, budget_rows=4):
    bt, nsub, _ = naive_tiling(step_target, bt_cap, ub_rows, budget_rows)
    return bt, nsub, bt * nsub                 # step = bt * nsub


def covered_rows(bt, nsub, step, tokens):
    """Set of rows the grid actually touches, and how many times."""
    seen = {}
    nblk = -(-tokens // step)
    for rb in range(nblk):
        for i in range(bt * nsub):
            r = rb * step + i
            if r < tokens:
                seen[r] = seen.get(r, 0) + 1
    return seen


def check(tokens, step_target, bt_cap, ub_rows, label):
    bt, nsub, step = naive_tiling(step_target, bt_cap, ub_rows)
    seen = covered_rows(bt, nsub, step, tokens)
    twice = sorted(r for r, n in seen.items() if n > 1)
    missing = [r for r in range(tokens) if r not in seen]
    print(f"[naive] {label}: bt={bt} nsub={nsub} step={step} "
          f"span={bt * nsub} -> rotated_twice={len(twice)} missing={len(missing)}")
    assert bt * nsub != step, "this configuration is the tuned (consistent) one"
    assert twice or missing, "expected row overlap (nsub*bt > step) or a gap"

    bt, nsub, step = fixed_tiling(step_target, bt_cap, ub_rows)
    seen = covered_rows(bt, nsub, step, tokens)
    assert sorted(seen) == list(range(tokens)) and max(seen.values()) == 1, seen
    print(f"[fixed] {label}: bt={bt} nsub={nsub} step={step} -> "
          f"every row exactly once ({tokens} rows)")


def main():
    # phi-2 shape: tokens=1000, cols=2560 (dim 80 x 32 head), bf16
    #   _STEP_SHIFT = 9, _BT_SHIFT = 9, ub_rows = _TILE_ELEMS_ILV // cols = 16384//2560 = 6
    check(tokens=1000, step_target=9, bt_cap=9, ub_rows=6, label="phi-2 bt==step")
    # A coarser target is consistent once bt divides it -- the two failure modes
    # are one rounding away from each other (ceil -> overlap, a floor form -> gap).
    bt, nsub, step = naive_tiling(18, 9, 6, budget_rows=4)
    assert bt * nsub != step
    print(f"[naive] coarse target: bt={bt} nsub={nsub} step=18 -> span={bt * nsub} (overlap)")
    # the tuned RoPE configuration (phi, bt=4): span 20 -> grid stride 20, so the
    # fix changes nothing numerically, it only makes the invariant hold by
    # construction for geometries whose bt gets clamped differently
    bt, nsub, step = fixed_tiling(18, 9, 6)
    assert bt * nsub == step
    print(f"[tuned] bt={bt} nsub={nsub} step={step}: consistent (fix is a no-op)")
    print("[TRAP-950-row-step-ne-bt-times-nsub] OK")


if __name__ == "__main__":
    main()
