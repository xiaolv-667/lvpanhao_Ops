"""Feasibility probe: cross-block barrier primitives on the ascend target.

Stage 4 launch-merge investigation.  EngramGateConvBwdOp's launch #2 (ordered
reduction of ``PART[6, G, dw]``) can only be folded into launch #1 if a block can
wait until *every other block* has published its partial, i.e. a grid-wide
barrier with GM visibility.

Three mechanisms are checked, each in a plain vector ``T.Kernel(G)`` (no Cube
scope, exactly the shape of the Engram fused launch):

  A. ``T.sync_grid()``                       -- CUDA cooperative-groups grid sync
  B. ``T.ascend_sync_inter_arrive/wait``     -- AscendC::CrossCoreSetFlag/WaitFlag
  C. ``T.npuir_atomic_add`` on a GM fp32     -- the only other cross-block combine

For each: does it compile on target="ascend", and (for B) does a block actually
observe the other blocks' writes?

Usage (cwd = this task dir):
    python perf_opt/probe_barrier.py --probe sync_grid
    python perf_opt/probe_barrier.py --probe cross_core --grid 8 --run
    python perf_opt/probe_barrier.py --probe atomic   --grid 8 --run
"""

import argparse
import sys

import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T


def build_sync_grid(G: int):
    @T.prim_func
    def main(OUT: T.Tensor((G,), "float32"), GM: T.Tensor((G,), "float32")):
        with T.Kernel(G) as bx:
            GM[bx] = T.float32(1.0)
            T.sync_grid()
            acc = T.alloc_local((1,), "float32")
            acc[0] = T.float32(0.0)
            for i in T.serial(G):
                acc[0] = acc[0] + GM[i]
            OUT[bx] = acc[0]

    return main


def build_cross_core(G: int):
    @T.prim_func
    def main(OUT: T.Tensor((G,), "float32"), GM: T.Tensor((G,), "float32")):
        with T.Kernel(G) as bx:
            GM[bx] = T.float32(1.0)
            # mode 0 == AIC<->AIV pair on one AI core; this is the only
            # cross-core flag the installed toolchain exposes.
            T.ascend_sync_inter_arrive("PIPE_V", 0)
            T.ascend_sync_inter_wait("PIPE_V", 0)
            acc = T.alloc_local((1,), "float32")
            acc[0] = T.float32(0.0)
            for i in T.serial(G):
                acc[0] = acc[0] + GM[i]
            OUT[bx] = acc[0]

    return main


def build_atomic(G: int):
    @T.prim_func
    def main(OUT: T.Tensor((1,), "float32"), GM: T.Tensor((G,), "float32")):
        with T.Kernel(G) as bx:
            T.ascend_pipe_barrier("PIPE_V")
            T.npuir_atomic_add(GM[0], T.float32(1.0))

    return main


BUILDERS = {"sync_grid": build_sync_grid, "cross_core": build_cross_core, "atomic": build_atomic}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe", choices=sorted(BUILDERS), required=True)
    ap.add_argument("--grid", type=int, default=8)
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    G = args.grid
    try:
        prog = tilelang.compile(BUILDERS[args.probe](G), target="ascend", out_idx=[0])
    except Exception as exc:  # noqa: BLE001
        print("COMPILE_FAIL")
        print(type(exc).__name__ + ": " + str(exc)[:3000])
        return 2
    print("COMPILE_OK")

    if not args.run:
        return 0

    dev = "npu:0"
    if args.probe == "atomic":
        gm = torch.zeros(G, dtype=torch.float32, device=dev)
        prog(gm)
        torch.npu.synchronize()
        print("GM[0] =", gm[0].item(), "(expect 0: OUT is out_idx)")
        return 0

    gm = torch.zeros(G, dtype=torch.float32, device=dev)
    out = prog(gm)
    torch.npu.synchronize()
    vals = out.cpu().tolist()
    print("OUT =", vals)
    ok = all(v == float(G) for v in vals)
    print("GRID_WIDE_VISIBLE =", ok, "(G =", G, ")")
    # Repeat: a non-barrier that happens to pass once will vary run to run.
    flips = 0
    for _ in range(20):
        o2 = prog(torch.zeros(G, dtype=torch.float32, device=dev))
        torch.npu.synchronize()
        if o2.cpu().tolist() != [float(G)] * G:
            flips += 1
    print("non_conforming_runs = %d / 20" % flips)
    return 0


if __name__ == "__main__":
    sys.exit(main())
