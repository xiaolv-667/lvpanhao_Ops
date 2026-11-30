#!/usr/bin/env python3
"""Stage-1 probe (revision v5), calibration step: time the *production* kernel
(`_bwd_kernel.py` in this directory, i.e. the v4 body the probe's `rot` mirrors)
with the same Event harness the chunk probe uses.

用途：把探针里的 `rot` 与生产在跑的 `_bwd_main` 放在**同一套计时口径**下对齐，
避免用探针的绝对 µs 直接外推到生产（两者相差的固定量必须在设计文档里写清）。

    source .agents/platforms/toolchains/ascend/env-950pr.sh
    TMPDIR=/workspace /workspace/venv-ascend950/bin/python history_version/calib_prod_body.py
"""

import importlib.util
import os
import sys

import torch
import torch_npu  # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))
KPY = os.path.join(os.path.dirname(HERE), "_bwd_kernel.py")


def load_kernel():
    spec = importlib.util.spec_from_file_location("bwd_kernel_prod", KPY)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bwd_kernel_prod"] = mod
    spec.loader.exec_module(mod)
    return mod


def run(batch, heads, s_q, s_kv, dtype="bfloat16", reps=3):
    mod = load_kernel()
    dt = getattr(torch, dtype)
    dqk, dv = 192, 128
    g = torch.Generator().manual_seed(0)
    dev = "npu:0"
    q = (torch.randn(batch, s_q, heads, dqk, generator=g) * 0.5).to(dt).to(dev)
    k = (torch.randn(batch, s_kv, heads, dqk, generator=g) * 0.5).to(dt).to(dev)
    v = (torch.randn(batch, s_kv, heads, dv, generator=g) * 0.5).to(dt).to(dev)
    do = (torch.randn(batch, s_q, heads, dv, generator=g) * 0.5).to(dt).to(dev)
    lse = torch.zeros(batch, heads, s_q, dtype=torch.float32, device=dev)
    delta = torch.zeros(batch, heads, s_q, dtype=torch.float32, device=dev)
    cu = torch.zeros(batch + 1, dtype=torch.int32, device=dev)
    dq_acc = torch.zeros(batch, s_q, heads, dqk, dtype=torch.float32, device=dev)
    dk = torch.zeros(batch, s_kv, heads, dqk, dtype=dt, device=dev)
    dv_t = torch.zeros(batch, s_kv, heads, dv, dtype=dt, device=dev)
    fn = mod._launch(batch, heads, dqk, dv, s_q, s_kv, True, dqk**-0.5, dtype)
    args = (q, k, v, do, lse, delta, cu, cu, dq_acc, dk, dv_t)
    fn(*args)
    torch.npu.synchronize()
    best = float("inf")
    for _ in range(reps):
        e0 = torch.npu.Event(enable_timing=True)
        e1 = torch.npu.Event(enable_timing=True)
        e0.record()
        fn(*args)
        e1.record()
        torch.npu.synchronize()
        best = min(best, e0.elapsed_time(e1))
    it = mod._geometry(batch, heads, dqk, dv, s_q, s_kv, True)
    # 迭代数与探针同一口径
    nt, bm, bn = it["ntiles"], 64, 96
    n_q = -(-s_q // bm)
    tot = 0
    for kn in range(nt):
        n0 = kn * bn
        st = max(0, n0 // bm)
        tot += max(0, max(n_q, st + 1) - st)
    tot *= heads * batch
    print(f"[CALIB] production _bwd_main B={batch} S={s_q} H={heads}: T={best:.3f} ms "
          f"iters={tot} per-iter={best * 1e3 / tot * 28:.3f} us", flush=True)
    return best


if __name__ == "__main__":
    run(2, 128, 8192, 8192)
    run(1, 128, 4096, 4096)
