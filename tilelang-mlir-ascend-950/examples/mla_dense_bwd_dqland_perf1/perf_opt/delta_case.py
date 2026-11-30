"""Calibration driver: one ``_delta`` launch (read-only-ish reference stream).

Measures the AIV read path of the *same operator family* (``delta = rowsum(o*do)``,
2 x 2-byte read + one fp32 scalar per row) to compare the achievable AIV DMA
bandwidth with ``_dq_land``'s 4-byte-read / 2-byte-write stream.
"""

import argparse
import importlib
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

TASK_DIR = Path(__file__).resolve().parents[1]
TILEOPS_ROOT = TASK_DIR.parent / "TileOPs"
if str(TILEOPS_ROOT) not in sys.path:
    sys.path.insert(0, str(TILEOPS_ROOT))

MOD = ("tileops.kernels.attention.mla_dense_bwd.mla_dense_bwd_kernel._delta_kernel")

_DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--seq", type=int, default=4096)
    p.add_argument("--heads", type=int, default=128)
    p.add_argument("--dim_v", type=int, default=128)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--warm-up", type=int, default=5)
    p.add_argument("--launch-count", type=int, default=3)
    a = p.parse_args()
    mod = importlib.import_module(MOD)
    fn = mod._delta_kernel(a.batch, a.heads, a.dim_v, a.seq, a.dtype)
    dt = _DTYPE[a.dtype]
    gen = torch.Generator().manual_seed(0)
    o = torch.randn((a.batch * a.seq, a.heads, a.dim_v), generator=gen,
                    dtype=torch.float32).to(dt).to("npu")
    do = torch.randn((a.batch * a.seq, a.heads, a.dim_v), generator=gen,
                     dtype=torch.float32).to(dt).to("npu")
    for _ in range(a.warm_up):
        fn(o, do)
    torch.npu.synchronize()
    for _ in range(a.launch_count):
        d = fn(o, do)
    torch.npu.synchronize()
    vol = 2 * a.batch * a.seq * a.heads * a.dim_v * 2
    print(f"[delta] vol={vol / 1e9:.3f} GB out={tuple(d.shape)}")


if __name__ == "__main__":
    main()
