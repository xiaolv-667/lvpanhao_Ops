#!/usr/bin/env python3
"""Capacity / byte arithmetic of the dq-accumulation candidates (PA-B round).

Every number the PA-B report quotes is produced here, so a reviewer can re-derive
it.  Pure Python, no device, no torch: it is the *document* side of the probes.

Sections
    A. atomic-byte ledger of the three schemes (dq / dk+dv / two-pass scratch)
    B. L0C / L0B / L0A budget of the (BM, BN) grid  -- which constraint binds
    C. the "one CTA owns K key blocks" variant (dq accumulated across blocks)
    D. the cost curve from the four measured probes and the projections

Constants (platform ascend-950pr-9579, CANN 9.2.1):
    L0C 262_144 B (design red line 240 KiB = 245_760 B)
    L0B  65_536 B      L0A 65_536 B      L1 524_288 B      UB 253_952 B
"""

from __future__ import annotations

FP32 = 4
BF16 = 2
L0C_CAP, L0B_CAP, L0A_CAP, L1_CAP = 262_144, 65_536, 65_536, 524_288
L0C_RED_LINE = 245_760
DIM_QK, DIM_V, BM = 192, 128, 64  # fixed: BM=64 is the SIMD-epilogue gate

CASES = {
    "ds-v3-mixed": dict(lens=[512, 1024, 2048, 4096, 8192, 16384], H=128),
    "ds-v3-8x4k": dict(lens=[4096] * 8, H=128),
    "kimi-k2-4x8k": dict(lens=[8192] * 4, H=64),
}


def iterations(case, block_n=96, block_m=64):
    c = CASES[case]
    total = 0
    for s in c["lens"]:
        shift = 0
        n_kn = -(-s // block_n)
        for kn in range(n_kn):
            loop_st = max(0, (block_n * kn - shift) // block_m)
            loop_ed = max(-(-s // block_m), loop_st + 1)
            total += max(0, loop_ed - loop_st)
    return total * c["H"]


def gib(n):
    return n / 2**30


def section_a():
    print("=" * 96)
    print("A. atomic-byte ledger (mixed = ds-v3-mixed-bfloat16, H=128)")
    print("=" * 96)
    dq_store = BM * DIM_QK * FP32          # 49 152 B per (key block, q block)
    dkdv_store = 96 * (DIM_QK + DIM_V) * FP32  # 122 880 B (K=96 key rows)
    print(f"  dq   store per iteration : {BM}x{DIM_QK} fp32 = {dq_store:,} B")
    print(f"  dk+dv store per iteration: 96x({DIM_QK}+{DIM_V}) fp32 = {dkdv_store:,} B"
          f"   ratio = {dkdv_store / dq_store:.3f}x")
    for name in CASES:
        it = iterations(name)
        dq = it * dq_store
        print(f"\n  {name:14s} iterations={it:10,d}")
        print(f"    dq   store-atomic  : {dq:14,d} B = {gib(dq):7.2f} GiB one-way"
              f"  = {gib(2 * dq):7.2f} GiB RMW")
        print(f"    dk/dv (P1 model)   : {it * dkdv_store:14,d} B = "
              f"{gib(it * dkdv_store):7.2f} GiB one-way  = "
              f"{gib(2 * it * dkdv_store):7.2f} GiB RMW  "
              f"({dkdv_store / dq_store:.2f}x)")
        print(f"    two-pass scratch fp32 (P2): {gib(dq):7.2f} GiB"
              f"   bf16 variant: {gib(dq / 2):7.2f} GiB")
        print(f"    dq output size     : {gib(sum(CASES[name]['lens']) * CASES[name]['H'] * DIM_QK * FP32):7.3f} GiB"
              f"   atomic/output = {dq / (sum(CASES[name]['lens']) * CASES[name]['H'] * DIM_QK * FP32):5.1f}x")
    print("\n  P2 feasibility: scratch must be ONE allocation for the whole call")
    print(f"    mixed needs {gib(iterations('ds-v3-mixed') * dq_store):.1f} GiB fp32"
          f" / {gib(iterations('ds-v3-mixed') * dq_store / 2):.1f} GiB bf16"
          f"  vs 128 GiB device  -> fp32 {'FITS' if gib(iterations('ds-v3-mixed') * dq_store) < 128 else 'DOES NOT FIT'}")


def l0c(bm, bn):
    # st + dpt (transient, per iteration) + dq (transient) + dk + dv (persistent)
    return (2 * bn * bm * FP32                      # st_c + dpt_c
            + bm * DIM_QK * FP32                    # dq_c
            + bn * DIM_QK * FP32                    # dk_c
            + bn * DIM_V * FP32)                    # dv_c


def l0b(bm, bn, chunk_kT=False):
    # b_lo: (BM, 192)  q / do       b_hi: (192, BN) qT / doT / kT
    hi = DIM_QK * (64 if chunk_kT else bn) * BF16
    return bm * DIM_QK * BF16 + hi


def l0a(bm, bn):
    return bn * DIM_QK * BF16 + bn * bm * BF16     # a_k + a_t


def section_b():
    print("\n" + "=" * 96)
    print("B. L0 budget over the (BM, BN) grid  [BM=64 is fixed by the SIMD gate]")
    print("=" * 96)
    print(f"  {'BM':>3} {'BN':>4} {'half':>5} {'L0C':>18} {'L0B':>18} {'L0A':>16}  verdict")
    for bm, bn in ((64, 96), (64, 112), (64, 128), (48, 112), (48, 128), (32, 128)):
        c, b, a = l0c(bm, bn), l0b(bm, bn), l0a(bm, bn)
        half_ok = (bn // 2) % 16 == 0
        bad = []
        if c > L0C_CAP:
            bad.append(f"L0C {100 * c / L0C_CAP:.1f}%")
        if b > L0B_CAP:
            bad.append(f"L0B {100 * b / L0B_CAP:.1f}%")
        if a > L0A_CAP:
            bad.append(f"L0A {100 * a / L0A_CAP:.1f}%")
        if not half_ok:
            bad.append(f"half tile {bn // 2} not x16")
        if bm != 64:
            bad.append("_BM!=64 breaks the SIMD epilogue")
        print(f"  {bm:3d} {bn:4d} {bn // 2:5d} "
              f"{c:8,d} ({100 * c / L0C_CAP:5.1f}%) {b:8,d} ({100 * b / L0B_CAP:5.1f}%) "
              f"{a:8,d} ({100 * a / L0A_CAP:5.1f}%)  "
              f"{'OK' if not bad else 'BLOCKED: ' + ', '.join(bad)}")
    print("\n  with the dq GEMM's B operand chunked to (192,64) (reduction dim = key rows,")
    print("  dq_c accumulates the chunks), b_hi no longer scales with BN:")
    for bm, bn in ((64, 112), (64, 128)):
        b = l0b(bm, bn, chunk_kT=True)
        print(f"    BM={bm} BN={bn}: L0B {b:,} ({100 * b / L0B_CAP:.1f}%)"
              f"  -> L0B free; L0C still {100 * l0c(bm, bn) / L0C_CAP:.1f}%"
              f"  -> {'OK' if l0c(bm, bn) <= L0C_CAP else 'BLOCKED by L0C'}")
    print("\n  binding constraint: L0C <= 262 144  =>  1792*BN + 49 152 <= 262 144  =>  BN <= 118.9")
    print("  with BN a multiple of 32 (half tile x16): BN in {96, 128}.  128 is blocked by L0C")
    print(f"  ({100 * l0c(64, 128) / L0C_CAP:.1f}%), so BN=96 is the maximum -> P3 closed.")


def section_c():
    print("\n" + "=" * 96)
    print("C. one CTA owns K key blocks, dq_c accumulates across them (the 16.3% model)")
    print("=" * 96)
    print("  persistent accumulators do NOT scale down: dk_c+dv_c must hold every key row")
    print("  the CTA owns, because the q loop is outside the sub-block loop.")
    for k in (1, 2):
        rows = 96 * k
        pers = rows * (DIM_QK + DIM_V) * FP32
        trans = 2 * 96 * BM * FP32 + BM * DIM_QK * FP32
        print(f"\n  K={k} ({rows} key rows/CTA):")
        print(f"    dk_c {rows}x{DIM_QK}x4 = {rows * DIM_QK * FP32:8,d} B")
        print(f"    dv_c {rows}x{DIM_V}x4 = {rows * DIM_V * FP32:8,d} B")
        print(f"    st_c+dpt_c (96x64x4 x2) = {2 * 96 * BM * FP32:8,d} B")
        print(f"    dq_c (64x192x4)         = {BM * DIM_QK * FP32:8,d} B")
        print(f"    total = {pers + trans:8,d} B  = {100 * (pers + trans) / L0C_CAP:6.1f}% of L0C")
        l1 = (rows * (DIM_QK + DIM_QK + DIM_V) * BF16) + 3 * (2 * (BM * DIM_QK * BF16)
                                                              + 2 * (BM * DIM_V * BF16)
                                                              + 2 * (96 * BM * BF16))
        print(f"    L1 (3 query versions + {rows}-row k/v/kT) = {l1:,} B"
              f" = {100 * l1 / L1_CAP:.1f}%")
    print("\n  K=2 needs 131.2% L0C and 98.4% L1 -> not realizable; K=1 is the deployed point.")


def section_d():
    print("\n" + "=" * 96)
    print("D. cost curve (measured, ds-v3-mixed, _bwd_main main us, one session)")
    print("=" * 96)
    pts = [
        ("0.0x  no store        (p0)", 296_154.5),
        ("0.5x  even heads only (p3h)", 314_916.9),
        ("1.0x  plain store     (p2)", 322_577.7),
        ("1.0x  store-atomic    (base)", 377_662.9),
        ("2.5x  query-stationary (p1)", 442_882.3),
    ]
    base = 377_662.9
    zero = 296_154.5
    for label, v in pts:
        print(f"  {label:32s} main = {v:9.1f}   vs base {100 * (v - base) / base:+7.2f}%"
              f"   atomic cost = {(v - zero) / 1e3:7.1f} ms")
    print("\n  decomposition: write 172.6 GiB = "
          f"{(322_577.7 - 296_154.5) / 1e3:.1f} ms;  RMW read 172.6 GiB = "
          f"{(377_662.9 - 322_577.7) / 1e3:.1f} ms;  total = {(377_662.9 - 296_154.5) / 1e3:.1f} ms")
    half = 377_662.9 - 314_916.9
    print(f"  halving the volume recovers {half / 1e3:.1f} ms = "
          f"{100 * half / (377_662.9 - 296_154.5):.0f}% of the whole atomic cost")
    print(f"    => marginal cost 0.5x->1.0x : {(377_662.9 - 322_577.7 - (314_916.9 - 296_154.5)) / 1e3:.1f} ms"
          f" for the second 172.6 GiB RMW")
    print(f"    => marginal cost 1.0x->2.5x : {(442_882.3 - 322_577.7 - (377_662.9 - 322_577.7)) / 1e3:.1f} ms"
          f" for +517.8 GiB RMW")
    print("\n  effective bandwidth: atomic 345.20 GiB RMW / "
          f"{(377_662.9 - 296_154.5) / 1e3:.3f} ms = "
          f"{345.20 / ((377_662.9 - 296_154.5) / 1e3):.2f} GiB/ms")
    print("                       streaming land: 2.953 GiB / 3.148 ms = "
          f"{2.953 / 3.148:.2f} GiB/ms (total I/O 4.42/3.148 = {4.42 / 3.148:.2f} GiB/ms)")
    print("\n  (a 2.0x calibration point -- p4_double_atomic -- was queued but the run was")
    print("   aborted to free the device for the BN=128 experiment; 2.5x bounds the curve")
    print("   on the expensive side and 0.5x on the cheap side, which is what the")
    print("   verdict uses.)")


if __name__ == "__main__":
    section_a()
    section_b()
    section_c()
    section_d()
