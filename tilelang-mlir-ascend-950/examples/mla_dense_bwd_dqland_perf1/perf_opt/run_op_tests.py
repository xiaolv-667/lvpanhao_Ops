"""Run the op-level L0 (smoke) tests with a candidate ``_dq_land_kernel`` patched in.

The op wrappers bind ``_dq_land_kernel`` with a module-level ``from ... import``
at import time (and ``mla_dense_bwd/__init__.py`` imports the wrapper, so the
binding happens before this script can touch the kernel module).  This stage
must not modify the wrappers, so the patch replaces the *op module attribute*
that ``_compile`` resolves at call time -- that is what actually selects the
program.  A counting wrapper proves the candidate factory ran.

    cd examples/TileOPs && source ../mla_dense_bwd_dqland_perf1/perf_opt/env.sh
    python ../mla_dense_bwd_dqland_perf1/perf_opt/run_op_tests.py \
        --impl ../mla_dense_bwd_dqland_perf1/perf_opt/_dq_land_kernel_c1.py
"""

import argparse
import importlib.util
import sys
from pathlib import Path

import pytest

CALLS = {"n": 0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--select", default="not full",
                    help="pytest -m expression (default: the L0/smoke set)")
    ap.add_argument("--tests", nargs="*",
                    default=["tests/ops/test_mla_dense_bwd.py",
                             "tests/ops/test_mla_varlen_bwd.py"])
    a = ap.parse_args()

    path = Path(a.impl).resolve()
    spec = importlib.util.spec_from_file_location("_dqland_candidate", path)
    cand = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cand)
    inner = cand._dq_land_kernel

    def counted(*args, **kw):
        CALLS["n"] += 1
        return inner(*args, **kw)

    for name in ("tileops.kernels.attention.mla_dense_bwd.mla_dense_bwd",
                 "tileops.kernels.attention.mla_varlen_bwd.mla_varlen_bwd"):
        mod = __import__(name, fromlist=["*"])
        had = getattr(mod, "_dq_land_kernel", None)
        if had is None:
            print(f"[patch] {name}: no module-level _dq_land_kernel")
            continue
        mod._dq_land_kernel = counted
        print(f"[patch] {name}: bound (was {getattr(had, '__module__', '?')})")

    code = pytest.main([*a.tests, "-m", a.select, "-q", "--no-header",
                        "-p", "no:cacheprovider"])
    print(f"[check] candidate factory calls during tests: {CALLS['n']}")
    if CALLS["n"] == 0:
        print("[check] FAIL: the candidate was never built")
        return 2
    return int(code)


if __name__ == "__main__":
    raise SystemExit(main())
