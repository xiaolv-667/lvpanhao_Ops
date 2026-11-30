#!/usr/bin/env python3
"""Compile one probe/candidate module (no device run) and report what the code
generator actually emitted.

Answers, per probe, the two questions a fill probe must answer before any
measurement is worth taking:

  1. does it build for the packed geometry (and how big is the device source);
  2. which transpose the compiler chose -- `asc_copy_l12l0b_transpose`
     (L1->L0B, MTE1) means the second GM read really moved off MTE2, while a
     plain `asc_copy_l12l0b` would mean the operand went in as "ZZ" and the
     probe is *not* what it claims.

Usage (task dir, platform python):
    python history_version/compile_probe.py <module.py> [...]
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

import tilelang  # noqa: F401  -- target registration
import torch

TOKENS = (
    "asc_copy_l12l0b_transpose",
    "asc_copy_l12l0b",
    "asc_copy_l12l0a_transpose",
    "asc_copy_l12l0a",
    "asc_copy_gm2l1_dn2nz",
    "asc_copy_gm2l1_nd2nz",
    "asc_copy_ub2l1",
    "asc_copy_l0c2ub",
    "vaxpy",
    "vexp",
    "vsts_pack_b32",
    "expf",
)

# DS-V3 mixed-shaped small stand-in: the packed decode + slab path exercised,
# but only a handful of blocks so this stays a compile probe.
GEOM = dict(batch=3, heads=4, dim_qk=192, dim_v=128, is_causal=True,
            dtype="bfloat16", head_slab=2)


def load(path):
    name = "probe_" + hashlib.sha256(str(path).encode()).hexdigest()[:8]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main(argv):
    for raw in argv:
        path = Path(raw).resolve()
        module = load(path)
        scale = GEOM["dim_qk"] ** -0.5
        fn = module._bwd_kernel(
            GEOM["batch"], GEOM["heads"], GEOM["dim_qk"], GEOM["dim_v"], 0, 0,
            GEOM["is_causal"], scale, GEOM["dtype"], True, GEOM["head_slab"],
        )
        src = fn.get_kernel_source()
        counts = {token: src.count(token) for token in TOKENS}
        print(f"\n=== {path.name} sha256={hashlib.sha256(path.read_bytes()).hexdigest()[:12]}")
        print(f"    device source: {len(src)} chars, {len(src.splitlines())} lines")
        print("    " + "  ".join(f"{k}={v}" for k, v in counts.items() if v))
        (Path(__file__).resolve().parent / (path.stem + "_src.cpp")).write_text(src)
    return 0


if __name__ == "__main__":
    torch.npu.set_device(0) if hasattr(torch, "npu") else None
    raise SystemExit(main(sys.argv[1:]))
