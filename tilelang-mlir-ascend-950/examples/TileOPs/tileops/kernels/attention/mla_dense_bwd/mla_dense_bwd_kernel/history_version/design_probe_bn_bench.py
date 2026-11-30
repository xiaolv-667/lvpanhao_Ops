"""Application entry for `msopprof` (one probe variant, one geometry).

    msopprof --output=<dir> --launch-count=2 --warm-up=1 \
        --aic-metrics=BasicInfo,PipeUtilization,ArithmeticUtilization \
        --kernel-name=_bwd_main \
        /workspace/venv-ascend950/bin/python design_probe_bn_bench.py --variant b64 --H 128
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="base")
    ap.add_argument("--B", type=int, default=2)
    ap.add_argument("--S", type=int, default=8192)
    ap.add_argument("--H", type=int, default=128)
    ap.add_argument("--reps", type=int, default=4)
    a = ap.parse_args()
    path = BASE if a.variant == "base" else os.path.join(HERE, f"design_probe_bn_{a.variant}.py")
    mod = load(path, f"bench_{a.variant}")
    dt = torch.bfloat16
    B, S, H = a.B, a.S, a.H
    q = torch.randn((B, S, H, 192), dtype=torch.float32, device="npu").to(dt)
    k = torch.randn((B, S, H, 192), dtype=torch.float32, device="npu").to(dt)
    v = torch.randn((B, S, H, 128), dtype=torch.float32, device="npu").to(dt)
    do = torch.randn((B, S, H, 128), dtype=torch.float32, device="npu").to(dt)
    lse, delta = mod._stats_npu(q, k, v, do, True, chunk=4096)
    fn = mod._launch(B, H, 192, 128, S, S, True, 192 ** -0.5, "bfloat16")
    dq = torch.zeros((B, S, H, 192), dtype=torch.float32, device="npu")
    dk = torch.empty((B, S, H, 192), dtype=dt, device="npu")
    dv = torch.empty((B, S, H, 128), dtype=dt, device="npu")
    cu = torch.zeros(B + 1, dtype=torch.int32, device="npu")
    args = (q, k, v, do, lse, delta, cu, cu, dq, dk, dv)
    fn(*args)
    torch.npu.synchronize()
    for _ in range(a.reps):
        fn(*args)
        torch.npu.synchronize()
    print(f"[bench] {a.variant} B={B} S={S} H={H} bn={mod._BN} reps={a.reps} done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
