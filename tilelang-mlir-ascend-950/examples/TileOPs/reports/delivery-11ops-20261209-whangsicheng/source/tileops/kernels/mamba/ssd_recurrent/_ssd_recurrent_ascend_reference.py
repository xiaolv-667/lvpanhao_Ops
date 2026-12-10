"""Ascend baseline drafts for the mamba-2 SSD recurrent decode step.

Verbatim copies (no edits) of the two kernel factories that serve
``SSDRecurrentFwdOp`` in the GPU TileOPs repository's hand-written Ascend
backend::

    <container-path>/scans.py
      _recurrent       lines 168-215  (SIMT path, T.SimtVF(threads=256))
      _recurrent_simd  lines 218-297  (SIMD path, T.SimdVF + T.simd.v* ops)

They are the performance baseline candidate #0 for this migration
(``AscendSSDRecurrentKernel`` selects ``_recurrent_simd`` when
``d_state <= 512 and d_state % 64 == 0 and d_head % 16 == 0``, else
``_recurrent``), recorded here as porting drafts and as the target the
migrated kernel must match or beat.  The porting source of truth remains the
CUDA kernel extracted into ``_ssd_recurrent_fwd_kernels.py``; both files are
input to the NPU kernel re-implementation.

This module is a reference only: it is **not** imported by
``ssd_recurrent.py`` and is not executed by the scaffold's structural checks.
Its first line imports the Ascend TileLang language module
(``tilelang.ascend.language``), which need not exist in a CUDA-only TileLang
install.
"""

import functools

import tilelang
import tilelang.ascend.language as T


@functools.lru_cache(maxsize=64)
def _recurrent(batch, heads, width, states, groups, dtype):
    # A warp reduces one output coordinate; each lane owns disjoint mutable state elements.
    rows = batch * heads * width
    blocks = min(64, (rows + 7) // 8)

    @T.prim_func
    def main(
        A: T.Tensor((heads, width, states), "float32"),
        Dt: T.Tensor((batch, heads, width), "float32"),
        X: T.Tensor((batch, heads, width), dtype),
        B: T.Tensor((batch, groups, states), dtype),
        C: T.Tensor((batch, groups, states), dtype),
        State: T.Tensor((batch, heads, width, states), "float32"),
        Y: T.Tensor((batch, heads, width), "float32"),
    ):
        with T.Kernel(blocks) as bx, T.SimtVF(threads=256):
            tx = T.get_thread_binding()
            lane = tx % 32
            for step in T.serial(T.ceildiv(rows, blocks * 8)):
                row = (step * blocks + bx) * 8 + tx // 32
                if row < rows:
                    b = row // (heads * width)
                    h = row // width % heads
                    p = row % width
                    g = h // (heads // groups)
                    accum = T.alloc_local((1,), "float32")
                    accum[0] = 0
                    for k in T.serial(T.ceildiv(states, 32)):
                        n = k * 32 + lane
                        if n < states:
                            dt = Dt[b, h, p]
                            v = T.exp(dt * A[h, p, n]) * State[b, h, p, n] + dt * T.cast(
                                X[b, h, p], "float32"
                            ) * T.cast(B[b, g, n], "float32")
                            State[b, h, p, n] = v
                            accum[0] = accum[0] + v * T.cast(C[b, g, n], "float32")
                    for shift in T.unroll(5):
                        accum[0] = (
                            accum[0]
                            + T.call_extern(  # lint: extern-target allow: CANN shuffle has no wrapper in the pinned Ascend API.
                                "float32", "asc_shfl_xor", accum[0], T.int32(1) << shift
                            )
                        )
                    if lane == 0:
                        Y[b, h, p] = accum[0]

    return tilelang.compile(main, target="ascend", out_idx=[6])


@functools.lru_cache(maxsize=64)
def _recurrent_simd(batch, heads, width, states, groups, dtype):
    # Sixteen output coordinates share DMA setup and each group's B/C vectors.
    tile_p = 16
    tiles = width // tile_p
    blocks = min(64, batch * heads * tiles)

    @T.prim_func
    def main(
        A: T.Tensor((heads, width, states), "float32"),
        Dt: T.Tensor((batch, heads, width), "float32"),
        X: T.Tensor((batch, heads, width), dtype),
        B: T.Tensor((batch, groups, states), dtype),
        C: T.Tensor((batch, groups, states), dtype),
        State: T.Tensor((batch, heads, width, states), "float32"),
        Y: T.Tensor((batch, heads, width), "float32"),
    ):
        with T.Kernel(blocks) as bx:
            a = T.alloc_shared((tile_p, states), "float32")
            state = T.alloc_shared((tile_p, states), "float32")
            dt = T.alloc_shared((tile_p,), "float32")
            x = T.alloc_shared((tile_p,), dtype)
            bv = T.alloc_shared((states,), dtype)
            cv = T.alloc_shared((states,), dtype)
            out = T.alloc_shared((tile_p,), "float32")
            for step in T.serial(T.ceildiv(batch * heads * tiles, blocks)):
                work = step * blocks + bx
                if work < batch * heads * tiles:
                    b = work // (heads * tiles)
                    h = work // tiles % heads
                    p0 = work % tiles * tile_p
                    g = h // (heads // groups)
                    T.copy(A[h, p0 : p0 + tile_p, :], a)
                    T.copy(State[b, h, p0 : p0 + tile_p, :], state)
                    T.copy(Dt[b, h, p0 : p0 + tile_p], dt)
                    T.copy(X[b, h, p0 : p0 + tile_p], x)
                    T.copy(B[b, g, :], bv)
                    T.copy(C[b, g, :], cv)
                    with T.SimdVF():
                        full = T.simd.pset(32)
                        for p in T.serial(tile_p):
                            delta = T.simd.vld(dt[p], dist="BRC_B32")
                            if dtype == "float32":
                                value = T.simd.vld(x[p], dist="BRC_B32")
                            else:
                                value = T.simd.vcvt(
                                    T.simd.vld(x[p], dist="BRC_B16"), "float32", part=0
                                )
                            drive = T.simd.vmul(delta, value, full)
                            accum = T.simd.alloc_local(1, "float32")
                            accum[0] = T.simd.vdup(T.float32(0), "float32")
                            for segment in T.serial(states // 64):
                                n = segment * 64
                                if dtype == "float32":
                                    input_b = T.simd.vld(bv[n])
                                    input_c = T.simd.vld(cv[n])
                                else:
                                    input_b = T.simd.vcvt(
                                        T.simd.vld(bv[n], dist="UNPK_B16"), "float32", part=0
                                    )
                                    input_c = T.simd.vcvt(
                                        T.simd.vld(cv[n], dist="UNPK_B16"), "float32", part=0
                                    )
                                decay = T.simd.vexp(T.simd.vmul(delta, T.simd.vld(a[p, n]), full))
                                updated = T.simd.vadd(
                                    T.simd.vmul(decay, T.simd.vld(state[p, n]), full),
                                    T.simd.vmul(drive, input_b, full),
                                    full,
                                )
                                T.simd.vsts(state[p, n], updated, full)
                                accum[0] = T.simd.vadd(
                                    accum[0], T.simd.vmul(updated, input_c, full), full
                                )
                            T.simd.vsts(
                                out[p], T.simd.vcadd(accum[0], full), full, dist="ONEPT_B32"
                            )
                    T.copy(state, State[b, h, p0 : p0 + tile_p, :])
                    T.copy(out, Y[b, h, p0 : p0 + tile_p])

    return tilelang.compile(main, target="ascend", out_idx=[6])

