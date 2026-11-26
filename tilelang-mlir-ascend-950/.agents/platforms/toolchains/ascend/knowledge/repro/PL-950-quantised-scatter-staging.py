"""PL-950-quantised-scatter-staging -- repro (slow -> fast delta).

First verified: TileLang ascend 0.1.15 + CANN 9.2.1 / Ascend950PR_9579 (dav-3510), 2026-11-26;
origin_task paged_cache_write-PagedKVCacheWriteFwdOp-20261126T122450Z (Stage 4 round 3).
toolchain_stamp: 7a52f2f1274df07d8f4c9c01353ce9d290f88c16e85047de0c425b6a009de4aa

Claim (byte-exact in every variant, so the delta is purely scheduling/retiling):
  * issue both pools' row-tile loads before either conversion  -> V's MTE2 runs under K's
    conversion                                              (fp8 4096x512: 19.4 -> 15.8 us)
  * stage the block's slots with one descriptor instead of one scalar GM read per row
    (once the conversion is cheap; it was a tie before)       (14.4 -> 12.0 us, clamp off)
  * conversion lane count 1024 -> 2048 (issue bound, not bandwidth bound)
    (15.8 -> 11.4 us, clamp off; ties once the exact clamp is on)
  * tile 48x512 x 86 blocks -> 40x512 x 103 blocks (fill whole 56-core waves)
    (15.8 -> 15.1 us at 1024 lanes; 12.4 us at 2048)

The two variants below are the round-2 kernel shape and the delivered one; the script asserts they
produce the same pool bytes (the delta is scheduling/retiling only).  ``--time`` prints an
in-process wall clock, which for a kernel this small is host-launch bound -- see
``time_in_process`` for the measured limit; use msopprof for the real numbers.

    python repro/PL-950-quantised-scatter-staging.py [--shape 4096x512|1024x512] [--time]
    python repro/PL-950-quantised-scatter-staging.py --dump-src    # print both CCE programs
"""

import argparse
import csv
import glob
import os
import shutil
import subprocess
import sys
import tempfile

import torch
import torch_npu  # noqa: F401,E402

import tilelang
import tilelang.ascend.language as T

FP8 = "float8_e4m3fn"
MAX = 448.0
SHAPES = {"4096x512": (4096, 4, 128, 65536, 48, 40),
          "1024x512": (1024, 4, 128, 16384, 32, 24)}

def build(tokens, heads, dim, physical, rows, hoist, threads, slot_dma):
    row_width = heads * dim
    cols = row_width
    chunks = 1

    @T.prim_func
    def kernel(
        K: T.Tensor((tokens, row_width), "bfloat16"),
        V: T.Tensor((tokens, row_width), "bfloat16"),
        KPages: T.Tensor((physical, row_width), FP8),
        VPages: T.Tensor((physical, row_width), FP8),
        Slots: T.Tensor((tokens,), "int64"),
        KScale: T.Tensor((1,), "float32"),
        VScale: T.Tensor((1,), "float32"),
    ) -> None:
        with T.Kernel(T.ceildiv(tokens, rows) * chunks) as bx:
            rb = bx // chunks
            cb = bx % chunks
            row0 = rb * rows
            nr = T.min(rows, tokens - row0)
            c0 = cb * cols
            nsl = T.max(T.min(T.ceildiv(rows * 8, 32) * 4, rows), 4)
            slot_ub = T.alloc_shared((nsl,), "int64")
            xk = T.alloc_shared((rows, cols), "bfloat16")
            xv = T.alloc_shared((rows, cols), "bfloat16")
            yk = T.alloc_shared((rows, cols), FP8)
            yv = T.alloc_shared((rows, cols), FP8)
            if slot_dma:
                T.copy(Slots[row0 : row0 + nr], slot_ub[0:nr])
                T.ascend_set_flag("MTE2_S", 2)
            T.copy(K[row0 : row0 + nr, c0 : c0 + cols], xk[0:nr, 0:cols])
            T.ascend_set_flag("MTE2_V", 0)
            if hoist:
                T.copy(V[row0 : row0 + nr, c0 : c0 + cols], xv[0:nr, 0:cols])
                T.ascend_set_flag("MTE2_V", 1)
            if slot_dma:
                T.ascend_wait_flag("MTE2_S", 2)
            T.ascend_wait_flag("MTE2_V", 0)
            with T.SimtVF(threads=threads):
                for i, c in T.Parallel(rows, cols):
                    yk[i, c] = T.cast(
                        T.clamp(T.cast(xk[i, c], "float32") / KScale[0], -MAX, MAX), FP8)
            T.ascend_set_flag("V_MTE3", 0)
            if not hoist:
                T.copy(V[row0 : row0 + nr, c0 : c0 + cols], xv[0:nr, 0:cols])
                T.ascend_set_flag("MTE2_V", 1)
            T.ascend_wait_flag("MTE2_V", 1)
            with T.SimtVF(threads=threads):
                for i, c in T.Parallel(rows, cols):
                    yv[i, c] = T.cast(
                        T.clamp(T.cast(xv[i, c], "float32") / VScale[0], -MAX, MAX), FP8)
            T.ascend_set_flag("V_MTE3", 1)
            T.ascend_wait_flag("V_MTE3", 0)
            for i in T.unroll(rows):
                if row0 + i < tokens:
                    if slot_dma:
                        slot = T.cast(slot_ub[i], "int32")
                    else:
                        slot = T.cast(Slots[row0 + i], "int32")
                    if slot >= 0:
                        T.copy(yk[i : i + 1, 0:cols], KPages[slot : slot + 1, c0 : c0 + cols])
            T.ascend_wait_flag("V_MTE3", 1)
            for i in T.unroll(rows):
                if row0 + i < tokens:
                    if slot_dma:
                        slot = T.cast(slot_ub[i], "int32")
                    else:
                        slot = T.cast(Slots[row0 + i], "int32")
                    if slot >= 0:
                        T.copy(yv[i : i + 1, 0:cols], VPages[slot : slot + 1, c0 : c0 + cols])
            T.ascend_pipe_barrier("PIPE_MTE3")

    return tilelang.compile(kernel, target="ascend", out_idx=[],
                            pass_configs={"tl.enable_auto_schedule": False})


def make_inputs(tokens, heads, dim, physical):
    gen = torch.Generator().manual_seed(0)
    row_width = heads * dim
    k = torch.randn((tokens, row_width), generator=gen, dtype=torch.float32).bfloat16()
    v = torch.randn((tokens, row_width), generator=gen, dtype=torch.float32).bfloat16()
    kp = torch.randn((physical, row_width), generator=gen, dtype=torch.float32).to(torch.float8_e4m3fn)
    vp = torch.randn((physical, row_width), generator=gen, dtype=torch.float32).to(torch.float8_e4m3fn)
    slots = torch.randperm(physical, generator=gen)[:tokens].to(torch.int64)
    ks = torch.tensor([1.25], dtype=torch.float32)
    vs = torch.tensor([0.75], dtype=torch.float32)
    return k, v, kp, vp, slots, ks, vs


def time_in_process(fn, args, iters=30):
    """Per-launch wall clock (mean of ``iters`` launches, one sync).

    Note the limit measured on 950PR: a tight host loop is *host* bound for these
    small kernels (~5.1 us/launch for both variants of the 1024x512 case, while
    msopprof reports 7.31 vs 5.39 us), so this only proves the two variants run
    at comparable host cost.  The authoritative timing is the origin task's
    msopprof captures (``--warm-up=5 --launch-count=10``, median of 10 launches),
    recorded in ``paged_cache_write_perf3/perf_opt/opt_log.md`` sections 3-4.
    """
    import time
    for _ in range(5):
        fn(*args)
    torch.npu.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(*args)
    torch.npu.synchronize()
    return (time.perf_counter() - t0) * 1e6 / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="4096x512", choices=sorted(SHAPES))
    ap.add_argument("--time", action="store_true")
    ap.add_argument("--dump-src", action="store_true")
    args = ap.parse_args()
    tokens, heads, dim, physical, rows_slow, rows_fast = SHAPES[args.shape]
    variants = {
        "round2_slow": dict(rows=rows_slow, hoist=False, threads=1024, slot_dma=False),
        "round3_fast": dict(rows=rows_fast, hoist=True, threads=2048, slot_dma=True),
    }
    k, v, kp, vp, slots, ks, vs = make_inputs(tokens, heads, dim, physical)
    dev = "npu"
    outs = {}
    for name, cfg in variants.items():
        fn = build(tokens, heads, dim, physical, **cfg)
        src = getattr(fn, "get_kernel_source", None)
        if args.dump_src:
            text = src() if callable(src) else str(fn)
            print(f"----- {name} ({len(text)} chars) -----")
            print(text)
            continue
        kd, vd = k.to(dev), v.to(dev)
        kpd, vpd = kp.to(dev), vp.to(dev)
        ks_d, vs_d = ks.to(dev), vs.to(dev)
        sd = slots.to(dev)
        fn(kd, vd, kpd, vpd, sd, ks_d, vs_d)
        torch.npu.synchronize()
        outs[name] = (kpd.cpu().clone(), vpd.cpu().clone())
        print(f"{name}: rows={cfg['rows']} hoist={cfg['hoist']} threads={cfg['threads']} "
              f"slot_dma={cfg['slot_dma']}")
    if args.dump_src:
        return 0
    a, b = outs["round2_slow"], outs["round3_fast"]
    same = torch.equal(a[0].view(torch.uint8), b[0].view(torch.uint8)) and torch.equal(
        a[1].view(torch.uint8), b[1].view(torch.uint8))
    print(f"RESULT byte_exact_between_variants={same}")
    if args.time:
        for name, cfg in variants.items():
            fn = build(tokens, heads, dim, physical, **cfg)
            kd, vd = k.to(dev), v.to(dev)
            kpd, vpd = kp.to(dev), vp.to(dev)
            us = time_in_process(fn, (kd, vd, kpd, vpd, slots.to(dev), ks.to(dev), vs.to(dev)))
            print(f"TIME {name}: {us:.3f} us/launch (indicative wall clock)")
    return 0 if same else 1


if __name__ == "__main__":
    sys.exit(main())
