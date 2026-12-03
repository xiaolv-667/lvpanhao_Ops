"""Bit-identity check: baseline artifact vs candidate on the tune workloads.

The persistent grid only changes which block computes a tile, never the
arithmetic, so the outputs must agree bit-for-bit (``max|delta| == 0`` and equal
dtype).  Also prints the resolved compile plan of both artifacts, so a workload
whose plan is identical is explicitly known to be unaffected.

Usage::

    python bit_identity.py --a ../_baseline_r0.py --b ../SharedExpertMLPFwdOp.py
"""

import argparse
import importlib.util
import sys

import torch
import torch_npu  # noqa: F401 -- registers torch.npu

WORKLOADS = [
    ("ds-v3-t4096", 4096, 7168, 2048, "bfloat16"),
    ("kimi-k2-t512", 512, 7168, 18432, "bfloat16"),
    ("ds-v3-t32-bf16", 32, 7168, 2048, "bfloat16"),
    ("glm45-t32", 32, 5120, 1536, "bfloat16"),
    ("kimi-k2-t1", 1, 7168, 18432, "bfloat16"),
]


def load(path, tag):
    spec = importlib.util.spec_from_file_location(tag, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[tag] = module
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="../_baseline_r0.py")
    ap.add_argument("--b", default="../SharedExpertMLPFwdOp.py")
    args = ap.parse_args()
    a_mod = load(args.a, "bit_a")
    b_mod = load(args.b, "bit_b")
    worst = 0.0
    for name, T_, H_, S_, dtype_str in WORKLOADS:
        dtype = getattr(torch, dtype_str)
        torch.manual_seed(7)
        hidden = torch.randn(T_, H_, dtype=dtype).npu()
        wgu = (torch.randn(2 * S_, H_, dtype=dtype) * 0.05).npu()
        wd = (torch.randn(H_, S_, dtype=dtype) * 0.05).npu()
        out = {}
        plan = {}
        for tag, mod in (("A", a_mod), ("B", b_mod)):
            fn = mod.build_kernel(T_, H_, S_, dtype_str, {})
            out[tag] = fn(hidden, wgu, wd)
            torch.npu.synchronize()
            cfg = dict(fn.resolved_config)
            plan[tag] = {
                k: cfg.get(k)
                for k in ("region", "block_m", "block_n", "block_k", "num_stages",
                          "gu_bn", "gu_bk", "gu_ns", "down_bn", "down_bk", "down_ns")
            }
        diff = (out["A"].float() - out["B"].float()).abs().max().item()
        same_dtype = out["A"].dtype == out["B"].dtype
        worst = max(worst, diff)
        flag = "identical" if diff == 0.0 and same_dtype else f"DIFF {diff:.3e}"
        print(f"{name:16s} A/B {flag}  dtype_eq={same_dtype}  plan_eq={plan['A'] == plan['B']}")
        if plan["A"] != plan["B"]:
            print(f"    A={plan['A']}\n    B={plan['B']}")
    print(f"worst |delta| = {worst:.3e}")
    raise SystemExit(0 if worst == 0.0 else 1)


if __name__ == "__main__":
    main()
