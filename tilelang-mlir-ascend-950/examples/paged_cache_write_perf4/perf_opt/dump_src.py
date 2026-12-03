"""Dump the generated device source of the deployed PagedKV write kernel.

    python perf_opt/dump_src.py --impl <file> --out <path> --workload decode
"""
import argparse
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TILEOPS_ROOT = HERE.parents[1] / "TileOPs"
if str(TILEOPS_ROOT) not in sys.path:
    sys.path.insert(0, str(TILEOPS_ROOT))

DEPLOYED = (
    TILEOPS_ROOT
    / "tileops/kernels/attention/paged_cache_write/paged_cache_write_kernel/perf_opt/_paged_cache_write_kernel.py"
)

WORKLOADS = {
    "decode": (64, 8, 128, 4096, 16, "bfloat16", "bfloat16"),
    "gpt-oss": (256, 8, 64, 4096, 16, "bfloat16", "bfloat16"),
    "odd": (7, 2, 64, 5, 7, "float16", "float16"),
    "fp8": (4096, 4, 128, 4096, 16, "bfloat16", "float8_e4m3fn"),
    "fp8-fp16": (1024, 4, 128, 512, 32, "float16", "float8_e4m3fn"),
    "prefill": (8192, 8, 128, 4096, 16, "bfloat16", "bfloat16"),
}


def load(impl):
    path = impl or str(DEPLOYED)
    spec = importlib.util.spec_from_file_location("dump_cand", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dump_cand"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--impl", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workload", default="decode")
    args = ap.parse_args()
    mod = load(args.impl)
    tokens, hkv, dim, npages, psize, in_dt, cache_dt = WORKLOADS[args.workload]
    physical = npages * psize
    fn = mod._paged_cache_write_kernel(hkv, dim, physical, in_dt, cache_dt)
    cfg = mod.pick_config(tokens, hkv, dim, physical, in_dt, cache_dt)
    src = fn(*cfg).get_kernel_source()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(f"// cfg={cfg} tokens={tokens}\n" + src)
    print(f"[dump] {args.workload} cfg={cfg} {len(src.splitlines())} lines -> {out}")


if __name__ == "__main__":
    main()
