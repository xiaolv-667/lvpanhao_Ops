"""Wall-clock screening sweep (NOT a reported metric).

Compilation dominates a sweep, so every config is built in one process and timed
with ``perf_counter`` around ``reps`` launches after a warm-up.  Numbers are a
screening signal only; anything that matters is re-measured through
``capture.py`` (msopprof Task Duration) before it is written to
``perf_records.jsonl``.

Kinds
-----
* ``gate_up`` -- the fused ``silu(gate)*up`` Cube+Vector kernel
  (``_build_gate_up_fused(m, s, k, dtype, block_m, block_n, block_k, ns)``).
* ``gemm``    -- one dense NT GEMM through ``_gemm_call(m, n, k, cfg, dtype)``
  (``n`` is the output width of that GEMM, e.g. ``hidden`` for the down pass).
* ``op``      -- the whole operator (gate/up + activation + down) for one config.

Usage::

    python sweep.py --impl ../SharedExpertMLPFwdOp.py --kind gate_up \
        --m 4096 --s 2048 --k 7168 --configs '[{"block_m":128,"block_n":256,
        "block_k":128,"num_stages":3}]' --reps 5
"""

import argparse
import importlib.util
import json
import os
import statistics
import sys
import time

import torch
import torch_npu  # noqa: F401 -- registers torch.npu


def load_module(path):
    name = "sweep_cand"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _time(fn, args3, reps=5, warmup=20):
    """Steady-state wall clock: long warm-up, then min / median-of-last-half.

    The NPU downclocks while the host compiles, so the first calls after a
    compile ramp up for seconds; a short warm-up reports that ramp, not the
    kernel (measured: a 27 us kernel showed 384/331/125/30/27 us in one series).
    """
    for _ in range(warmup):
        fn(*args3)
    torch.npu.synchronize()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(*args3)
        torch.npu.synchronize()
        samples.append((time.perf_counter() - t0) * 1e6)
    tail = samples[len(samples) // 2:]
    return min(samples), statistics.median(tail), samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", required=True)
    ap.add_argument("--kind", required=True, choices=["gate_up", "gemm", "op"])
    ap.add_argument("--m", type=int, required=True)
    ap.add_argument("--n", type=int, default=0, help="gemm: output width of that GEMM")
    ap.add_argument("--s", type=int, default=0, help="gate_up: ffn size")
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--configs", required=True, help="JSON list of config dicts")
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()

    module = load_module(args.impl)
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(0)
    configs = json.loads(args.configs)
    rows = []
    # One allocation per sweep: re-allocating per config adds a first-touch
    # transient that is larger than the differences being ranked.
    if args.kind == "gate_up":
        a = torch.randn(args.m, args.k, dtype=dtype).npu()
        b = torch.randn(2 * args.s, args.k, dtype=dtype).npu()
        args3 = (a, b)
        flops = 2.0 * args.m * 2 * args.s * args.k
    elif args.kind == "gemm":
        a = torch.randn(args.m, args.k, dtype=dtype).npu()
        b = torch.randn(args.n, args.k, dtype=dtype).npu()
        args3 = (a, b)
        flops = 2.0 * args.m * args.n * args.k
    else:
        a = torch.randn(args.m, args.k, dtype=dtype).npu()
        b = torch.randn(2 * args.s, args.k, dtype=dtype).npu()
        c = torch.randn(args.k, args.s, dtype=dtype).npu()
        args3 = (a, b, c)
        flops = 2 * args.m * args.s * args.k * 3
    for cfg in configs:
        t0 = time.perf_counter()
        try:
            if args.kind == "gate_up":
                fn = module._build_gate_up_fused(
                    args.m, args.s, args.k, args.dtype,
                    cfg["block_m"], cfg["block_n"], cfg["block_k"],
                    cfg["num_stages"])
            elif args.kind == "gemm":
                fn = module._gemm_call(
                    args.m, args.n, args.k,
                    dict(block_m=cfg["block_m"], block_n=cfg["block_n"],
                         block_k=cfg["block_k"], num_stages=cfg["num_stages"],
                         split_k=cfg.get("split_k")),
                    args.dtype)
            else:
                fn = module.SharedExpertMLPKernel(
                    args.m, args.k, args.s, dtype, cfg)
            full = dict(cfg)
            full["_compile_s"] = round(time.perf_counter() - t0, 1)
            best, med, samples = _time(fn, args3, args.reps, args.warmup)
            rows.append((med, best, flops / med / 1e6, full, samples))
        except Exception as exc:  # noqa: BLE001 - a rejected config is data
            print(f"  {cfg} -> REJECTED {type(exc).__name__}: {str(exc)[:200]}")
    for med, best, tf, cfg, samples in sorted(rows, key=lambda item: item[0]):
        print(f"  {json.dumps({k: v for k, v in cfg.items() if not k.startswith('_')})}"
              f" -> med {med:9.2f} us  best {best:9.2f} us  {tf:7.1f} TF/s "
              f"compile={cfg['_compile_s']}s "
              f"all={['%.1f' % v for v in samples]}")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
