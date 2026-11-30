"""One ``_dq_land`` launch for one benchmark workload, for a chosen kernel impl.

``_dq_land`` is the third and last launch of ``MLADenseBwdOp`` /
``MLAVarlenBwdOp``::

    dq[t, h, d] = cast(dtype)(float32(dq_acc[t, h, d]) * scale)

It is a pure elementwise map over the flattened ``(T_q, H, D_qk)`` tensor, so a
workload is fully described by ``(T_q, H, D_qk, scale, dtype)`` -- the batch /
request split of the upstream op is irrelevant here (both dense and packed
forms hand the same contiguous float32 accumulator to this launch).

The input is built on the CPU (torch RNG, no NPU kernel) and moved with one
H2D copy, so no ``StatelessNormal`` / ``ZerosLike`` launch enters the capture
window; the profiled kernels are exactly the ``_dq_land`` launches.

    cd examples/TileOPs && source ../mla_dense_bwd_dqland_perf1/perf_opt/env.sh
    python ../mla_dense_bwd_dqland_perf1/perf_opt/dq_land_case.py \
        --impl baseline --tq 16384 --heads 128 --dim_qk 192 --dtype bfloat16 \
        --warm-up 5 --launch-count 1
"""

import argparse
import importlib
import importlib.util
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401  -- registers torch.npu

TASK_DIR = Path(__file__).resolve().parents[1]
TILEOPS_ROOT = TASK_DIR.parent / "TileOPs"
if str(TILEOPS_ROOT) not in sys.path:
    sys.path.insert(0, str(TILEOPS_ROOT))

BASELINE_PACKAGE = "tileops.kernels.attention.mla_dense_bwd.mla_dense_bwd_kernel"
BASELINE_MODULE = BASELINE_PACKAGE + "._dq_land_kernel"

_DTYPE = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def load_impl(spec):
    """Return ``(label, factory)`` for one impl selector."""
    if spec == "baseline":
        module = importlib.import_module(BASELINE_MODULE)
        return "baseline", module._dq_land_kernel
    path = Path(spec)
    if not path.is_file():
        raise SystemExit(f"--impl {spec}: not a file and not 'baseline'")
    spec_obj = importlib.util.spec_from_file_location("_dqland_candidate", path)
    module = importlib.util.module_from_spec(spec_obj)
    spec_obj.loader.exec_module(module)
    if not hasattr(module, "_dq_land_kernel"):
        raise SystemExit(f"{path}: no _dq_land_kernel factory")
    return path.stem, module._dq_land_kernel


def build_input(tq, heads, dim_qk, seed=0):
    """float32 accumulator values on the device, built CPU-side (no NPU kernel)."""
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn((tq, heads, dim_qk), generator=gen, dtype=torch.float32) * 3.0
    return x.to("npu")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", default="baseline")
    parser.add_argument("--tq", type=int, default=512)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dim_qk", type=int, default=192)
    parser.add_argument("--dtype", default="bfloat16", choices=list(_DTYPE))
    parser.add_argument("--scale", type=float, default=-1.0,
                        help="<0 -> dim_qk ** -0.5 (manifest default)")
    parser.add_argument("--warm-up", type=int, default=5)
    parser.add_argument("--launch-count", type=int, default=1)
    parser.add_argument("--check", action="store_true",
                        help="compare with the torch golden and print max_abs/bit diff")
    args = parser.parse_args()

    scale = args.scale if args.scale >= 0 else float(args.dim_qk) ** -0.5
    x = build_input(args.tq, args.heads, args.dim_qk)

    _, factory = load_impl(args.impl)
    fn = factory(args.heads, args.dim_qk, scale, args.dtype)

    if args.check:
        dt = _DTYPE[args.dtype]
        gold = (x.float() * float(scale)).to(dt)
        got = fn(x)
        if isinstance(got, (tuple, list)):
            got = got[0]
        g = got.detach().cpu()
        diff = (g.float() - gold.cpu().float()).abs()
        diff = torch.nan_to_num(diff, nan=0.0, posinf=0.0, neginf=0.0)
        same = (g.view(torch.int16) == gold.cpu().view(torch.int16)) | (
            g.isnan() & gold.cpu().isnan())
        print(f"[check] max_abs={float(diff.max()):.4e} bit_diff={int((~same).sum())} "
              f"n={g.numel()}")

    for _ in range(args.warm_up):
        fn(x)
    torch.npu.synchronize()
    for _ in range(args.launch_count):
        y = fn(x)
    torch.npu.synchronize()
    if isinstance(y, (tuple, list)):
        y = y[0]
    print(f"[run] impl={args.impl} T_q={args.tq} H={args.heads} D={args.dim_qk} "
          f"{args.dtype} out={tuple(y.shape)} {y.dtype}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
