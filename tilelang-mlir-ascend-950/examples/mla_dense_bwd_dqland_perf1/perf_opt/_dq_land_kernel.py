# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""_dq_land_kernel (ascend) -- Stage 4 tuned: MLA bwd dQ landing (hp=16, rows=6, v=2).

``dq[t, h, d] = cast_dtype(float32(dq_acc[t, h, d]) * scale)`` over the
contiguous ``(T_q, H, D_qk)`` float32 accumulator that ``_bwd_kernel`` leaves
behind.  One float32 multiply, one round-to-nearest-even narrowing, no
reduction, no cross-element dependency: a pure 4-byte-read / 2-byte-write
stream.

**What changed versus the Stage 3/package landing kernel** (same SIMD body --
``vld -> vmuls -> vcvt(part=0, sat=False) -> vsts(PK_B32)`` pinned by
``_simd_body_gate``):

* the tile is *hp = 16 adjacent heads x rows = 6 tokens* of ``dim_qk`` instead
  of *1 head x 64 tokens*.  The GM pitch is unchanged (``heads*dim_qk``), but
  each DMA run is ``hp*dim_qk*4 = 12 KB`` instead of ``768 B``, and consecutive
  tiles are adjacent head groups of the same token rows, so each core walks one
  contiguous band of the accumulator.
* ``versions = 2`` (unchanged) with a 221 KB tile pair; ``rows`` was chosen so
  the tile sits just under the 248 KB UB budget.

Measured (msopprof ``Task Duration``, 3 independent processes, median):
``ds-v3-4k`` 417.3 -> 400.6 us, ``ds-v3-b2-8k`` 1639.2 -> 1601.2 us,
``kimi-k2-8k`` 412.9 -> 401.4 us, ``ds-v2-lite-3k`` 154.6 -> 149.7 us
(effective 6 B/elem bandwidth 1.465 -> 1.51 TB/s).  The device ceiling for this
stream was measured independently (``perf_opt/probe_flat.py``, fully
contiguous, 56 and 28 cores): **1.512 TB/s**, i.e. this file is at the
read-bandwidth roofline (a pure-read probe of the same volume reaches only
1.53 TB/s).  ``dq`` stays bit-identical to the package kernel (``max_abs = 0``,
``bit_diff = 0`` on every L0/L1/boundary case, including the fp16 overflow and
NaN/Inf corners).

Boundary geometries whose ``dim_qk`` is not a multiple of 64 (96 / 144) keep the
original one-head, 64-padded-column path so they stay exact.
"""

import argparse
import functools
import time

import tilelang
import tilelang.ascend.language as T
import torch
import torch_npu  # noqa: F401  -- registers torch.npu

_IN_DTYPES = ("float16", "bfloat16")
_TORCH_DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16}
_ATOL = {"float16": 5e-3, "bfloat16": 1.6e-2}
_RTOL = {"float16": 1e-3, "bfloat16": 1.6e-2}

_SEG = 64
_HP = 16
_ROWS = 6
_VERSIONS = 2
_CORE_FALLBACK = 56
_UB_CAPACITY = 253952
_STORE_DIST = "PK_B32"

_COMPUTE_TOKENS = ("vlds_norm", "vmuls", "vcvt")
_STORE_TOKENS = ("vsts_pack_b32", "vsts_norm")
_SRC_EVIDENCE = {}


def golden_dq_land(dq_acc, scale, dtype, chunk_rows=4096):
    dt = _TORCH_DTYPE[dtype] if isinstance(dtype, str) else dtype
    x = dq_acc.detach().cpu() if dq_acc.device.type != "cpu" else dq_acc.detach()
    out = torch.empty(x.shape, dtype=dt)
    for s0 in range(0, x.shape[0], chunk_rows):
        s1 = min(s0 + chunk_rows, x.shape[0])
        out[s0:s1] = (x[s0:s1].float() * float(scale)).to(dt)
    return out


def _vector_cores():
    try:
        props = torch.npu.get_device_properties(torch.npu.current_device())
        cores = int(getattr(props, "vector_core_num"))
        if cores > 0:
            return cores
    except Exception:  # noqa: BLE001
        pass
    return _CORE_FALLBACK


def _largest_divisor(n, cap):
    for d in range(min(cap, n), 0, -1):
        if n % d == 0:
            return d
    return 1


def _geometry(heads, dim_qk):
    """Tile geometry of this candidate (see module docstring)."""
    if dim_qk % _SEG == 0:
        hp = _largest_divisor(heads, min(_HP, 16))
        rows = _ROWS
        dw = hp * dim_qk
        mode = "multihead"
    else:  # boundary fallback: one head, 64-padded columns (package geometry)
        hp, rows = 1, 64
        dw = ((dim_qk + _SEG - 1) // _SEG) * _SEG
        mode = "onehead"
    ub_bytes = _VERSIONS * rows * dw * 4 + _VERSIONS * rows * dw * 2
    return {"HP": hp, "R": rows, "DW": dw, "MODE": mode, "ub_bytes": ub_bytes}

def _simd_body_gate(kernel, key):
    src = kernel.get_kernel_source()
    missing = [tok for tok in _COMPUTE_TOKENS if tok not in src]
    store = [tok for tok in _STORE_TOKENS if tok in src]
    if missing or not store:
        raise RuntimeError(
            f"generated device code lost the SIMD body ({key}): missing {missing}, "
            f"store tokens {store}")
    _SRC_EVIDENCE[key] = {"compute": list(_COMPUTE_TOKENS), "store": store,
                         "lines": len(src.splitlines())}
    return _SRC_EVIDENCE[key]


def _build(heads, dim_qk, scale, dtype):
    if dtype not in _IN_DTYPES:
        raise ValueError(f"dtype: {dtype!r} is not one of {_IN_DTYPES}")
    if heads <= 0 or dim_qk <= 0:
        raise ValueError(f"shape: heads/dim_qk must be positive, got {heads}/{dim_qk}")
    if dim_qk % 16 != 0:
        raise ValueError(f"shape: dim_qk must be a multiple of 16 (got {dim_qk})")
    sval = float(scale)
    if not (sval > 0.0) or sval != sval or sval == float("inf"):
        raise ValueError(f"scale: must be finite and positive, got {scale!r}")

    geo = _geometry(heads, dim_qk)
    hp, rows, dw, mode = geo["HP"], geo["R"], geo["DW"], geo["MODE"]
    if geo["ub_bytes"] > _UB_CAPACITY:
        raise ValueError(f"tiling: {geo['ub_bytes']} B of UB exceeds {_UB_CAPACITY} B "
                         f"(hp={hp}, R={rows}, DW={dw}, v={_VERSIONS})")
    grid = _vector_cores()
    total = T.dynamic("total_q")
    htiles = heads // hp
    nseg = dw // _SEG
    scale_lit = sval
    versions = _VERSIONS

    @T.prim_func
    def _dq_land_main(
        dq_acc: T.Tensor((total, heads, dim_qk), "float32"),  # type: ignore
        dq: T.Tensor((total, heads, dim_qk), dtype),  # type: ignore
    ) -> None:
        ntiles = T.ceildiv(total, rows) * htiles
        with T.Kernel(grid) as bx:
            acc = T.alloc_shared((rows, dw), "float32")
            out = T.alloc_shared((rows, dw), dtype)
            T.annotate_buffer_versions({acc: versions, out: versions})
            cpt = T.ceildiv(ntiles, grid)
            it0 = bx * cpt
            it1 = T.min(it0 + cpt, ntiles)
            for it in T.Pipelined(it0, it1, num_stages=versions):
                hh = it % htiles
                t0 = (it // htiles) * rows
                n = T.min(rows, total - t0)
                if mode == "multihead":
                    T.copy(dq_acc[t0 : t0 + n, hh * hp : (hh + 1) * hp, :],
                           acc[0:n, 0 : hp * dim_qk])
                else:
                    T.copy(dq_acc[t0 : t0 + n, hh, :], acc[0:n, 0:dim_qk])
                with T.SimdVF():
                    m = T.simd.pset(32, "PAT_ALL")
                    for i in T.serial(rows):
                        for s in T.serial(nseg):
                            v = T.simd.vcvt(
                                T.simd.vmuls(T.simd.vld(acc[i, s * _SEG]),
                                             scale_lit),
                                dtype, part=0, sat=False)
                            T.simd.vsts(out[i, s * _SEG], v, m, _STORE_DIST,
                                        extent=_SEG)
                if mode == "multihead":
                    T.copy(out[0:n, 0 : hp * dim_qk],
                           dq[t0 : t0 + n, hh * hp : (hh + 1) * hp, :])
                else:
                    T.copy(out[0:n, 0:dim_qk], dq[t0 : t0 + n, hh, :])

    kernel = tilelang.compile(_dq_land_main, target="ascend", out_idx=[1])
    _simd_body_gate(kernel, (heads, dim_qk, sval, dtype, versions))
    return kernel


@functools.lru_cache(maxsize=32)
def _dq_land_kernel(heads, dim_qk, scale, dtype):
    return _build(heads, dim_qk, scale, dtype)


def describe(heads, dim_qk):
    return _geometry(heads, dim_qk)


# --- L0 harness: reuse the package implementation's cases verbatim ----------
_pkg = __import__(
    "tileops.kernels.attention.mla_dense_bwd.mla_dense_bwd_kernel._dq_land_kernel",
    fromlist=["*"])


@functools.lru_cache(maxsize=4)
def _dq_land_single_version(heads, dim_qk, scale, dtype):
    return _build(heads, dim_qk, scale, dtype)


def _with_candidate(fn):
    saved = (_pkg._dq_land_kernel, _pkg._dq_land_single_version, _pkg._SRC_EVIDENCE)
    _pkg._dq_land_kernel = _dq_land_kernel
    _pkg._dq_land_single_version = _dq_land_single_version
    _pkg._SRC_EVIDENCE = _SRC_EVIDENCE
    try:
        fn()
    finally:
        (_pkg._dq_land_kernel, _pkg._dq_land_single_version,
         _pkg._SRC_EVIDENCE) = saved


def run_L0():
    _with_candidate(_pkg.run_L0)


def run_L1():
    _with_candidate(_pkg.run_L1)


def run_L2():
    _with_candidate(_pkg.run_L2)


def run_boundary():
    _with_candidate(_pkg.run_boundary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", default="L0",
                        choices=["L0", "L1", "L2", "boundary", "all"])
    args, _ = parser.parse_known_args()
    levels = {"L0": run_L0, "L1": run_L1, "L2": run_L2, "boundary": run_boundary}
    chosen = list(levels.values()) if args.level == "all" else [levels[args.level]]
    started = time.perf_counter()
    for run in chosen:
        run()
    print(f"[TIME] {time.perf_counter() - started:.1f} s for level={args.level}", flush=True)
    print(f"[PRECISION_PASS] max_diff={_pkg._MAX_DIFF[0]:.6g} "
          f"bit_diff={_pkg._BIT_DIFF[0]}", flush=True)


if __name__ == "__main__":
    main()
