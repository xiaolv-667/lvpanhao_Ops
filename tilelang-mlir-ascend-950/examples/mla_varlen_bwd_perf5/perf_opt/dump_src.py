"""Dump the generated device source of the fast-arm epilogue (baseline vs SIMD).

Compiles one small geometry of each module (no device run) and writes the
source to ``logs/round1/src_{base,simd}.txt`` plus the token counts that prove
the SIMD body really landed (and that the SIMT fast arm is gone from the
candidate's fast branch).
"""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILEOPS = HERE.parents[1] / "TileOPS"
sys.path.insert(0, str(TILEOPS))

import torch  # noqa: E402
import torch_npu  # noqa: F401,E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, HERE / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    scale = 192 ** -0.5
    out = HERE / "logs" / "round1"
    out.mkdir(parents=True, exist_ok=True)
    for label, path in (("base", "MLAVarlenBwdOp_baseline_prod.py"),
                        ("simd", "MLAVarlenBwdOp.py")):
        mod = load(f"dump_{label}", path)
        fn = mod._bwd_kernel(2, 2, 192, 128, 0, 0, True, scale, "bfloat16", True, 2)
        src = fn.get_kernel_source()
        (out / f"src_{label}.txt").write_text(src)
        toks = {tok: src.count(tok) for tok in
                ("vaxpy", "vexp", "vcvt<", "vsts_pack_b32", "expf",
                 "__float22bfloat162_rn")}
        print(label, toks, "lines", len(src.splitlines()))


if __name__ == "__main__":
    main()
