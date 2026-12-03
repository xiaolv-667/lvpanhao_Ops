"""Smoke-workload precision for one PagedKVCacheWrite candidate (byte-exact).

The benchmark's first manifest workload (``paged-write-smoke``, shapes
``k=[5,2,64] cache=[3,7,2,64]``) is marked ``smoke`` in three dtype combos, so it
gets no performance baseline and no winner; every merged candidate must still
reproduce both pools byte for byte.  This runner drives the candidate module's
own ``run_case`` / ``_assert_exact`` on exactly those three combos.

    python perf_opt/smoke_precision.py perf_opt/p5_final.py
"""

import importlib.util
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

SMOKE_COMBOS = (
    ("float16", "float16"),
    ("bfloat16", "bfloat16"),
    ("bfloat16", "float8_e4m3fn"),
)


def load(path):
    spec = importlib.util.spec_from_file_location("smoke_cand", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["smoke_cand"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    path = str(Path(sys.argv[1]).resolve())
    mod = load(path)
    ok = True
    for in_dtype, cache_dtype in SMOKE_COMBOS:
        quantized = cache_dtype == "float8_e4m3fn"
        ok &= mod.run_case(
            level="smoke",
            name=f"paged-write-smoke-{in_dtype}-{cache_dtype}",
            tokens=5,
            heads_kv=2,
            dim=64,
            num_pages=3,
            page_size=7,
            in_dtype=in_dtype,
            cache_dtype=cache_dtype,
            k_scale=1.25 if quantized else None,
            v_scale=0.75 if quantized else None,
            seed=7,
        )
    print(f"[SMOKE] {'PASS' if ok else 'FAIL'} {path}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
