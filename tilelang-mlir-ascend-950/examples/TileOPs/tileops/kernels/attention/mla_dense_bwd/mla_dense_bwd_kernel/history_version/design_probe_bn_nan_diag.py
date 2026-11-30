"""Diagnostic: NaN in dk at S=1000 (tail 40) found by design_probe_bn stage small.

Bisects the shape so the finding is attributed correctly: is it the BN=96 tail
block, the fast/masked arm, or the probe harness?
"""
import importlib.util
import os
import sys

import torch
import torch_npu  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(os.path.dirname(HERE), "perf_opt", "_bwd_kernel.py")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(mod, B, S, H, causal=True, a2_fast=True, seed=1, tag=""):
    dt = torch.bfloat16
    g = torch.Generator().manual_seed(seed)
    q = torch.randn((B, S, H, 192), generator=g, dtype=torch.float32).npu().to(dt)
    k = torch.randn((B, S, H, 192), generator=g, dtype=torch.float32).npu().to(dt)
    v = torch.randn((B, S, H, 128), generator=g, dtype=torch.float32).npu().to(dt)
    do = torch.randn((B, S, H, 128), generator=g, dtype=torch.float32).npu().to(dt)
    lse, delta = mod._stats_npu(q, k, v, do, causal, chunk=4096)
    fn = mod._launch(B, H, 192, 128, S, S, causal, 192 ** -0.5, "bfloat16", a2_fast)
    dq = torch.zeros((B, S, H, 192), dtype=torch.float32, device="npu")
    dk = torch.empty((B, S, H, 192), dtype=dt, device="npu")
    dv = torch.empty((B, S, H, 128), dtype=dt, device="npu")
    cu = torch.zeros(B + 1, dtype=torch.int32, device="npu")
    fn(q, k, v, do, lse, delta, cu, cu, dq, dk, dv)
    torch.npu.synchronize()
    nan_k = torch.isnan(dk.float())
    rows = nan_k[0, :, 0, :].any(-1).nonzero().flatten().tolist()
    print(f"[diag] {tag:22s} S={S:5d} H={H} causal={int(causal)} fast={int(a2_fast)} "
          f"dk_nan={int(nan_k.sum())} dv_nan={int(torch.isnan(dv.float()).sum())} "
          f"dq_nan={int(torch.isnan(dq).sum())} lse_nan={int(torch.isnan(lse).sum())} "
          f"delta_nan={int(torch.isnan(delta).sum())} nan_rows(h0)={rows[:4]}"
          f"..{rows[-2:] if len(rows) > 4 else ''} (n={len(rows)})", flush=True)
    return int(nan_k.sum()), rows


def main():
    base = load(BASE, "diag_base")
    run(base, 1, 1000, 2, tag="base S=1000")
    run(base, 1, 1000, 2, a2_fast=False, tag="base S=1000 masked")
    run(base, 1, 1000, 1, tag="base S=1000 H=1")
    run(base, 2, 1000, 2, tag="base S=1000 B=2")
    for S in (960, 992, 1008, 1024, 1032, 200, 129, 65, 4096, 8192):
        run(base, 1, S, 2, tag=f"base S={S}")
    run(base, 1, 1000, 2, causal=False, tag="base S=1000 nc")
    b64 = load(os.path.join(HERE, "design_probe_bn_b64.py"), "diag_b64")
    run(b64, 1, 1000, 2, tag="b64 S=1000")
    run(b64, 1, 1032, 2, tag="b64 S=1032")


if __name__ == "__main__":
    sys.exit(main())
