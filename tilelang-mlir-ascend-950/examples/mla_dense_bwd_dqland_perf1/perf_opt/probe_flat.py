"""Bandwidth-ceiling probe: fully contiguous ``fp32 -> dtype`` elementwise map.

``_dq_land`` is a pure elementwise map, so its absolute floor is the achievable
rate of a 4-byte-read / 2-byte-write stream.  This probe measures that rate on a
2-D ``(M, W)`` contiguous tensor (so the JIT can bind the dynamic symbol from
``shape[0]``), tiling ``rows x W``.  Consecutive tiles are adjacent rows, i.e.
each core walks one contiguous band of memory -- the best case a flat
elementwise kernel can have.

    python perf_opt/probe_flat.py --width 16384 --rows 1 --versions 2 \
        --tq 4096 --heads 128 --dtype bfloat16 --warm-up 5 --launch-count 3

``--tq``/``--heads``/``--dim_qk`` only size the stream and the reported
effective bandwidth (6 B/element; the probe applies no scale).
"""

import argparse
import functools

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401  -- registers torch.npu

_SEG = 64
_DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def _cores():
    try:
        return int(torch.npu.get_device_properties(torch.npu.current_device()).vector_core_num)
    except Exception:  # noqa: BLE001
        return 56


@functools.lru_cache(maxsize=16)
def _build(width, rows, versions, out_dtype, grid, read_only=False):
    nseg = width // _SEG
    total = T.dynamic("mrows")

    @T.prim_func
    def main_flat(
        src: T.Tensor((total, width), "float32"),  # type: ignore
        dst: T.Tensor((total, width), out_dtype),  # type: ignore
    ) -> None:
        ntiles = T.ceildiv(total, rows)
        with T.Kernel(grid) as bx:
            acc = T.alloc_shared((rows, width), "float32")
            out = T.alloc_shared((rows, width), out_dtype)
            T.annotate_buffer_versions({acc: versions, out: versions})
            cpt = T.ceildiv(ntiles, grid)
            i0 = bx * cpt
            i1 = T.min(i0 + cpt, ntiles)
            for it in T.Pipelined(i0, i1, num_stages=versions):
                t0 = it * rows
                n = T.min(rows, total - t0)
                T.copy(src[t0 : t0 + n, 0:width], acc[0:n, 0:width])
                with T.SimdVF():
                    m = T.simd.pset(32, "PAT_ALL")
                    for i in T.serial(rows):
                        if read_only:
                            # full-width load stays; convert+store only one segment
                            v = T.simd.vcvt(T.simd.vld(acc[i, 0]),
                                            out_dtype, part=0, sat=False)
                            T.simd.vsts(out[i, 0], v, m, "PK_B32", extent=_SEG)
                        else:
                            for s in T.serial(nseg):
                                v = T.simd.vcvt(T.simd.vld(acc[i, s * _SEG]),
                                                out_dtype, part=0, sat=False)
                                T.simd.vsts(out[i, s * _SEG], v, m, "PK_B32", extent=_SEG)
                if read_only:
                    T.copy(out[0:1, 0:_SEG], dst[t0 : t0 + 1, 0:_SEG])
                else:
                    T.copy(out[0:n, 0:width], dst[t0 : t0 + n, 0:width])

    return tilelang.compile(main_flat, target="ascend", out_idx=[1])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--width", type=int, default=16384)
    p.add_argument("--rows", type=int, default=1)
    p.add_argument("--versions", type=int, default=2)
    p.add_argument("--tq", type=int, default=4096)
    p.add_argument("--heads", type=int, default=128)
    p.add_argument("--dim_qk", type=int, default=192)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--cores", type=int, default=0)
    p.add_argument("--warm-up", type=int, default=5)
    p.add_argument("--launch-count", type=int, default=3)
    p.add_argument("--check", action="store_true")
    p.add_argument("--read-only", action="store_true")
    a = p.parse_args()

    n = a.tq * a.heads * a.dim_qk
    if n % a.width:
        raise SystemExit(f"N={n} not a multiple of width={a.width}")
    m = n // a.width
    grid = a.cores or _cores()
    fn = _build(a.width, a.rows, a.versions, a.dtype, grid, a.read_only)
    gen = torch.Generator().manual_seed(0)
    x = (torch.randn((m, a.width), generator=gen, dtype=torch.float32) * 3.0).to("npu")
    if a.check:
        got = fn(x)
        gold = x.cpu().to(_DTYPE[a.dtype])
        same = (got.cpu().view(torch.int16) == gold.view(torch.int16))
        print(f"[check] bit_diff={int((~same).sum())} n={n}")
    for _ in range(a.warm_up):
        fn(x)
    torch.npu.synchronize()
    for _ in range(a.launch_count):
        y = fn(x)
    torch.npu.synchronize()
    print(f"[probe] width={a.width} rows={a.rows} versions={a.versions} grid={grid} "
          f"N={n} bytes={6 * n / 1e9:.3f} GB")


if __name__ == "__main__":
    main()
