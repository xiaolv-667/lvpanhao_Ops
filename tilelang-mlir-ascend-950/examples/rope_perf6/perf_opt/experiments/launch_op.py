"""Bare launch driver for the interleaved A/B protocol (``.agents/tools/ab_test.py``).

Builds one RoPE variant, allocates the workload's inputs, and launches the
kernel ``--launches`` times.  No profiler here: ab_test wraps this command in
one msopprof window (``--launch-count/--warm-up``) itself.

    python perf_opt/experiments/launch_op.py --module perf_opt/RoPEFwdOp_x.py \
        --workload llama3-8b-b2-2k-float32 --launches 15
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch  # noqa: E402
import torch_npu  # noqa: F401,E402

from bench_one import geometry, load_module, make_inputs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--workload", required=True)
    ap.add_argument("--launches", type=int, default=15)
    a = ap.parse_args()

    torch.npu.set_device(0)
    mod = load_module(os.path.abspath(a.module))
    g = geometry(a.workload)
    fn = mod._build(g["query_heads"], g["key_heads"], g["head_size"], g["rotary_dim"],
                    g["max_position"], g["dtype"], g["position_dtype"], None, g["neox"],
                    mod._UNITS_PER_BLOCK, False)
    pos, query, key, cos, sin = make_inputs(a.workload)
    pos, query, cos, sin = pos.npu(), query.npu(), cos.npu(), sin.npu()
    key = None if key is None else key.npu()
    torch.npu.synchronize()
    for _ in range(a.launches):
        mod._launch(fn, pos, query, key, cos, sin, None, g["key_heads"])
    torch.npu.synchronize()
    return 0


if __name__ == "__main__":
    sys.exit(main())
