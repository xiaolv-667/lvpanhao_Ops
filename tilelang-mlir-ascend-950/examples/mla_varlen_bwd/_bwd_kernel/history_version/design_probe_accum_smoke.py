#!/usr/bin/env python3
"""Run one impl once on a tiny geometry and print a checksum.

Each impl runs in its own process so a probe that leaves the device in an error
state cannot poison the other.  The claim under test is "the probe compiles and
runs"; numerics are expected to be wrong for the accum probes (they are byte
models).  A checksum that is *finite* is the only requirement here.

    python design_probe_accum_smoke.py --impl baseline
    python design_probe_accum_smoke.py --impl history_version/design_probe_accum_p1_swap.py
"""

import argparse
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

REPO = Path(__file__).resolve().parents[3]
PERF6 = REPO / "examples/mla_varlen_bwd_perf6"
sys.path.insert(0, str(REPO / "examples/TileOPs"))
sys.path.insert(0, str(PERF6 / "perf_opt"))

from mla_bwd_case import INPUT_KEYS, build_inputs, run_module_call  # noqa: E402
from verify_parity import load_module  # noqa: E402

GEOM = dict(q_lens=[320], kv_lens=[320], heads=2, dim_qk=192, dim_v=128,
            is_causal=True, sm_scale=None, dtype=torch.bfloat16)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", default="baseline")
    args = parser.parse_args()
    torch.npu.set_device(0)
    torch.manual_seed(0)
    tensors = build_inputs(GEOM)
    inputs = {key: tensors[key].to("npu") for key in INPUT_KEYS}
    impl = load_module(args.impl)
    dq, dk, dv = run_module_call(impl, dict(GEOM), inputs)
    torch.npu.synchronize()
    print(f"[{impl.label}] dk_sum={float(dk.float().abs().sum()):.6f} "
          f"dv_sum={float(dv.float().abs().sum()):.6f} "
          f"dq_sum={float(dq.float().abs().sum()):.6f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
