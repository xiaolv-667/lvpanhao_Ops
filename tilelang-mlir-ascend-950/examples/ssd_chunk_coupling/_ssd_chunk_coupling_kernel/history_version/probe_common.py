"""Shared loader for the Stage-1 design probes (P1-P4, 2026-11-29).

**A/B baseline (single legal definition).** The only baseline used by these
probes is the module the TileOPs op wrapper actually imports::

    tileops/kernels/mamba/ssd_chunk_coupling/ssd_chunk_coupling_kernel/
        perf_opt/_ssd_chunk_coupling_kernel.py

(``ssd_chunk_coupling.py`` imports exactly this symbol; see its "perf_opt
source selection" block).  No frozen copy from an earlier task directory is
ever loaded -- the MLADense v5 counter-example (frozen baseline, Stage-3 said
-4 %, production +28.7 %) is the reason.

Every probe module loads this file **by path** and re-computes its sha256, so a
log line always carries the exact bytes that were measured.  The probe body is
installed by rebinding ``_launch`` / ``_ssd_chunk_coupling_kernel`` on that
module, which keeps the golden, the L0/L1/L2/boundary case set and the
``--level`` entry point byte-identical to the deployed module.
"""

import hashlib
import importlib.util
import os
import sys

DEPLOYED = os.environ.get(
    "SSD_CC_DEPLOYED",
    "/workspace/tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/mamba/"
    "ssd_chunk_coupling/ssd_chunk_coupling_kernel/perf_opt/"
    "_ssd_chunk_coupling_kernel.py",
)
EXPECTED_SHA = "491dab800e351403786ae38ec3a2e4a84995d25d8cf2e95190ad06e8627fc8b2"


def sha256(path=DEPLOYED):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_deployed(verbose=True):
    """Import the deployed module (the A/B baseline) by path."""
    got = sha256()
    if verbose:
        print(f"[BASELINE] {DEPLOYED}", flush=True)
        print(f"[BASELINE-SHA256] {got}", flush=True)
    if got != EXPECTED_SHA:
        print(
            f"[BASELINE-WARNING] sha256 differs from the recorded {EXPECTED_SHA}; "
            "the A/B numbers below describe a *different* baseline",
            flush=True,
        )
    spec = importlib.util.spec_from_file_location("ssd_cc_deployed", DEPLOYED)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["ssd_cc_deployed"] = mod
    spec.loader.exec_module(mod)
    return mod


def install(mod, factory):
    """Point the deployed harness at a probe factory (drop-in rebind)."""
    mod._ssd_chunk_coupling_kernel = factory
    mod._launch = factory
    return mod


def main(mod, label):
    print(f"[PROBE] {label}", flush=True)
    mod.main()
