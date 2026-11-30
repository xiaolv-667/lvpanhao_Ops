"""PL-950-persistent-grid-round-robin -- minimal before/after reproduction.

First verified: TileLang ascend 0.1.15 / CANN 9.2.1, Ascend950PR_9579, 2026-11-29.

Pattern under test (Stage 4, ``ssd_chunk_coupling-SSDChunkCouplingFwdOp``):

    when an operator's parallel axis is "independent output panels" and
    ``panels > #Cube cores``, launching ``grid = panels`` pays one block
    prologue per panel and quantises the makespan to whole waves
    (``panels = k*cores + r`` -> the ``r`` blocks of the last wave run alone).
    Launching ``grid = #cores`` and letting block ``bid`` walk
    ``bid, bid+cores, ...`` removes the tail wave and lets panel n+1's load
    overlap panel n's epilogue inside the same block.

    It is NOT a win when ``panels <= #cores`` (no second task to schedule, the
    task loop is pure overhead) -- measured +6.6 % on the 16-panel shape of the
    origin task -- so the pattern comes with a ``panels > cores`` dispatch.

This file reduces it to the smallest kernel that still has the property: one
output panel = ``tril(C @ B^T)`` of a single 128x128 tile with K = 64
(``chunk_len = 128``, ``d_state = 64``), fp16.  ``panels=32`` so 32 blocks
quantise onto 28 cores (``32 = 28 + 4``) while the persistent variant runs 28
blocks with 1 or 2 tasks each.

Run (cwd = ``examples/TileOPs`` so that ``tilelang``/``torch_npu`` resolve):

    python PL-950-persistent-grid-round-robin.py

Asserts:
  * both variants reproduce ``tril(C @ B^T)`` for every panel (<= 4e-2 absolute
    on fp16 outputs of magnitude up to ~30, i.e. ~2 output ulp;
    ``reference`` accumulates in fp32 like the kernel, but the summation order
    differs), and the two variants agree bit-for-bit with each other, so the
    scheduling change is numerics-neutral;
  * the persistent variant is not slower on ``panels > cores``
    (measured ratio on Ascend950PR_9579: 82 % of the per-panel variant).
Timing here is wall clock (profiler-free); the origin task's numbers are
``msopprof`` Task Duration, 11.47 -> 9.40 us.
"""

import functools
import time

import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T

BATCH, NC, Q, N, G = 4, 8, 128, 64, 1     # panels = 32 = 28 + 4
PANELS = BATCH * NC * G
CORES = 28
DTYPE = "float16"


def build(persistent):
    grid = CORES if persistent else PANELS

    @T.prim_func
    def main(
        C_mat: T.Tensor((BATCH, NC * Q, G, N), DTYPE),
        B_mat: T.Tensor((BATCH, NC * Q, G, N), DTYPE),
        cb: T.Tensor((BATCH, NC, G, Q, Q), DTYPE),
    ):
        with T.Kernel(grid) as bid:
            # the ONLY structural difference: grid size + block->panel mapping
            if persistent:
                nlocal = T.max(T.ceildiv(PANELS - bid, CORES), 0)
            else:
                nlocal = 1
            cl1 = T.alloc_l1((Q, N), DTYPE)
            bl1 = T.alloc_l1((Q, N), DTYPE)
            x0 = T.alloc_l0a((Q, N), DTYPE)
            y0 = T.alloc_l0b((Q, N), DTYPE)
            acc = T.alloc_l0c((Q, Q), "float32")
            cv = T.alloc_shared((Q // 2, Q), "float32")
            co = T.alloc_shared((Q // 2, Q), DTYPE)

            for w in T.serial(nlocal):
                pid = bid + w * CORES if persistent else bid
                bb = pid // (NC * G)
                cg = pid % (NC * G)
                bc = cg // G
                bg = cg % G
                T.copy(C_mat[bb, bc * Q : bc * Q + Q, bg, 0:N], cl1)
                T.copy(B_mat[bb, bc * Q : bc * Q + Q, bg, 0:N], bl1)
                T.copy(cl1, x0)
                T.copy(bl1, y0)
                T.gemm(x0, y0, acc, transpose_B=True, clear_accum=True)
                T.dual_copy(acc, cv)
                sid = T.call_extern("int64", "asc_get_sub_block_id")
                with T.SimtVF(threads=128):
                    for i, j in T.Parallel(Q // 2, Q):
                        co[i, j] = T.cast(
                            T.if_then_else(
                                (j - i) <= T.cast(sid, "int32") * (Q // 2),
                                cv[i, j],
                                T.float32(0.0),
                            ),
                            DTYPE,
                        )
                T.dual_copy(co, cb[bb, bc, bg, 0:Q, 0:Q])

    return tilelang.compile(main, target="ascend", out_idx=-1)


def reference(c, b):
    cf = c.reshape(BATCH, NC, Q, G, N).float()
    bf = b.reshape(BATCH, NC, Q, G, N).float()
    out = torch.einsum("bcqgn,bcsgn->bcgqs", cf, bf)
    mask = torch.tril(torch.ones(Q, Q, dtype=torch.bool))
    return torch.where(mask, out, torch.zeros(())).to(torch.float16)


def timed(fn, c, b, reps=30):
    fn(c, b)
    torch.npu.synchronize()
    samples = []
    for _ in range(reps):
        started = time.perf_counter()
        fn(c, b)
        torch.npu.synchronize()
        samples.append((time.perf_counter() - started) * 1e6)
    return sorted(samples)[len(samples) // 2]


def main():
    gen = torch.Generator().manual_seed(0)
    shape = (BATCH, NC * Q, G, N)
    c = torch.randn(shape, generator=gen, dtype=torch.float32).to(torch.float16)
    b = torch.randn(shape, generator=gen, dtype=torch.float32).to(torch.float16)
    gold = reference(c, b)
    c_dev, b_dev = c.to("npu"), b.to("npu")

    panel_fn = build(False)
    pers_fn = build(True)
    out_panel = panel_fn(c_dev, b_dev).cpu()
    out_pers = pers_fn(c_dev, b_dev).cpu()
    torch.npu.synchronize()

    err_panel = (out_panel.float() - gold.float()).abs().max().item()
    err_pers = (out_pers.float() - gold.float()).abs().max().item()
    t_ms = (out_pers.float() - out_panel.float()).abs().max().item()
    print(f"[repro] panels={PANELS} cores={CORES} (tail wave r={PANELS % CORES})")
    print(f"[repro] max|err| vs tril(C@B^T): per-panel {err_panel:.3e}, persistent {err_pers:.3e}")
    print(f"[repro] |persistent - per-panel| = {t_ms:.3e}")
    # fp16 outputs of magnitude up to ~30: one ulp is 2^-10 * |v| ~ 2.9e-2,
    # so 4e-2 is a ~1.5 ulp budget against the fp32-accumulated reference.
    assert err_panel <= 4e-2 and err_pers <= 4e-2, "scheduling change altered the numerics"
    assert t_ms == 0.0, "the two mappings must produce bit-identical output"

    t_panel = timed(panel_fn, c_dev, b_dev)
    t_pers = timed(pers_fn, c_dev, b_dev)
    print(f"[repro] wall clock: grid=panels {t_panel:.2f} us, grid=28 persistent {t_pers:.2f} us "
          f"({100.0 * t_pers / t_panel:.1f} %)")
    assert t_pers <= 1.02 * t_panel, "persistent grid lost on panels > cores; pattern does not apply"


if __name__ == "__main__":
    main()
