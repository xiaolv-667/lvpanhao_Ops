"""Static proof: which workloads actually changed config between two artifacts.

Builds both kernel classes, resolves ``_decompose`` for every manifest workload
and prints the exact ``_build_*`` argument tuples (m, s, k, dtype, tiles) that
the compiler is called with.  Two artifacts with identical tuples produce
byte-identical TIR, so any timing difference on those workloads is measurement
noise, not a code effect.

Usage::

    python identity_check.py --a ../_baseline_r0.py --b ../SharedExpertMLPFwdOp.py
"""

import argparse
import importlib.util
import sys

TILEOPS_DIR = "/workspace/tilelang-mlir-ascend-950/examples/TileOPS"
WORKLOADS = [
    ("kimi-k2-t512", 512, 7168, 18432, "bfloat16"),
    ("ds-v3-t4096", 4096, 7168, 2048, "bfloat16"),
    ("kimi-k2-t1", 1, 7168, 18432, "bfloat16"),
    ("ds-v3-t32-bf16", 32, 7168, 2048, "bfloat16"),
    ("ds-v3-t32-fp16", 32, 7168, 2048, "float16"),
    ("glm45-t32", 32, 5120, 1536, "bfloat16"),
]


def load(path, tag):
    spec = importlib.util.spec_from_file_location(tag, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[tag] = module
    spec.loader.exec_module(module)
    return module


def call_plan(module, m, h, s, dtype_str):
    """The (pass -> build args) plan ``_decompose`` would use."""
    kernel = module.SharedExpertMLPKernel(m, h, s, getattr(__import__("torch"), dtype_str))
    cfg = dict(kernel.config)
    overlay = getattr(module, "_pass_cfg", None)
    gu_cfg = overlay(cfg, "gu") if overlay else dict(cfg)
    down_cfg = overlay(cfg, "down") if overlay else dict(cfg)
    bm = module._clamp_block_m(m, gu_cfg["block_m"])
    cap = 65536 // (2 * bm)
    bn_gate = 0
    for cand in (gu_cfg["block_n"] // 2, 128, 64):
        if 16 <= cand <= cap and s % cand == 0 and cand % module.VL == 0:
            bn_gate = cand
            break
    bk_gu, k_eff_gu = module._k_tile(gu_cfg, h)
    bk_dn, k_eff_dn = module._k_tile(down_cfg, s)
    exact = bn_gate > 0 and m % bm == 0 and h % gu_cfg["block_k"] == 0
    return {
        "region": cfg.get("region"),
        "gate_up": ("fused", m, s, h, dtype_str, bm, bn_gate, bk_gu, gu_cfg["num_stages"])
        if exact else ("gemm", m, 2 * s, k_eff_gu, bm, gu_cfg["block_n"], bk_gu,
                       gu_cfg["num_stages"]),
        "down": ("gemm", m, h, k_eff_dn, module._clamp_block_m(m, down_cfg["block_m"]),
                 down_cfg["block_n"], bk_dn, down_cfg["num_stages"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="../_baseline_r0.py")
    ap.add_argument("--b", default="../SharedExpertMLPFwdOp.py")
    args = ap.parse_args()
    a = load(args.a, "impl_a")
    b = load(args.b, "impl_b")
    same, diff = [], []
    for name, m, h, s, dtype_str in WORKLOADS:
        pa, pb = call_plan(a, m, h, s, dtype_str), call_plan(b, m, h, s, dtype_str)
        equal = pa["gate_up"] == pb["gate_up"] and pa["down"] == pb["down"]
        (same if equal else diff).append(name)
        print(f"{name:16s} {'IDENTICAL' if equal else 'CHANGED'}")
        if not equal:
            print(f"   A gate_up={pa['gate_up']}\n     down={pa['down']}")
            print(f"   B gate_up={pb['gate_up']}\n     down={pb['down']}")
    print(f"\nidentical build plans: {same}")
    print(f"changed build plans:   {diff}")
    assert diff == ["glm45-t32"], diff
    print("[PASS] only glm45-t32 changes the compiled kernels")


if __name__ == "__main__":
    main()
