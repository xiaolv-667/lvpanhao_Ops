"""P4 (control) -- one block per row band (Stage-4 `c-band` re-measured).

This is the probe the prompt asks for as the *control*: it changes only the
number of rows a block owns (one 128-row band per block instead of one 256-row
panel), i.e. exactly the Stage-4 candidate that was reported as a regression
(-46 % / -10 % / -48 %).  It is re-measured here in the same session, with the
same interleaved A/B protocol and the deployed module as the baseline, so that
P1-P3 can be compared against a number produced by *this* session.

The kernel body is `examples/ssd_chunk_coupling_perf3/perf_opt/experiments/
_band.py::build(base)` -- the Stage-4 candidate source, unmodified; only the
baseline object passed to it changes (the deployed module instead of the
perf2 copy).
"""

import importlib.util
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import probe_common  # noqa: E402

_BAND = ("/workspace/tilelang-mlir-ascend-950/examples/ssd_chunk_coupling_perf3/"
         "perf_opt/experiments/_band.py")


def _load_band():
    spec = importlib.util.spec_from_file_location("ssd_cc_band", _BAND)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ssd_cc_band"] = mod
    spec.loader.exec_module(mod)
    return mod


base = probe_common.load_deployed()
_launch = _load_band().build(base, zs=8)
golden_ssd_chunk_coupling = base.golden_ssd_chunk_coupling

if __name__ == "__main__":
    probe_common.main(probe_common.install(base, _launch), "P4 row-band (control)")
