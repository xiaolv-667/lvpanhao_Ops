"""Stage-4 metrics audit: capture HBM read/write counters for the 3 ">100% MBU" cases.

Read-only audit. It does not touch any kernel/op/manifest. For each case it

  1. builds the *deployed* op + the exact benchmark workload inputs,
  2. runs one call in-process (populates the TileLang JIT cache),
  3. measures one launch through the production profiler path
     (``msprof op --aic-metrics=Roofline``), exactly as the TileOPs report does,
  4. leaves the raw ``Memory.csv`` / ``L2Cache.csv`` / ``OpBasicInfo.csv`` under
     ``examples/metrics_audit_perf1/raw/<case>/``.

Run (from ``examples/TileOPs``, after sourcing env-950pr.sh):

    python ../../metrics_audit_perf1/audit_bench.py --case ssd

Usage of the counters:
  * ``read_main_memory_datas(KB)`` / ``write_main_memory_datas(KB)`` are HBM
    (main-memory) byte counters, in KiB, summed over every sub-block of the
    captured launch.
  * ``L2Cache.csv`` hit/miss/victim counts give the L2 transaction hit rate.
"""

from __future__ import annotations

import argparse
import json

import torch
import torch_npu  # noqa: F401

from tileops.benchmark.msprof import bench_kernel_msprof

# ---------------------------------------------------------------------------
# Case builders: (op, inputs, kernel_name, model_bytes_formula)
# ---------------------------------------------------------------------------


def build_ssd():
    from tileops.ops.mamba.ssd_chunk_coupling import SSDChunkCouplingFwdOp
    from tileops.workloads.mamba import SSDChunkCouplingFwdWorkload

    # mamba2-grouped-prefill-fp16
    wl = SSDChunkCouplingFwdWorkload(
        batch=3, num_chunks=12, chunk_len=256, n_groups=8, d_state=128,
        dtype=torch.float16,
    )
    op = SSDChunkCouplingFwdOp(256)
    return op, tuple(wl.gen_inputs()), "main_kernel"


def build_paged():
    from tileops.ops.attention.paged_cache_write import PagedKVCacheWriteFwdOp
    from tileops.workloads.attention import PagedKVCacheWriteWorkload

    # llama-8b-prefill-bfloat16
    wl = PagedKVCacheWriteWorkload(
        tokens=8192, heads_kv=8, dim=128, page_size=16, num_pages=4096,
        dtype=torch.bfloat16, cache_dtype=torch.bfloat16,
    )
    op = PagedKVCacheWriteFwdOp(
        heads_kv=8, dim=128, num_pages=4096, page_size=16,
        dtype=torch.bfloat16, cache_dtype=torch.bfloat16,
    )
    return op, tuple(wl.gen_inputs()), "_16bit_kernel"


def build_rope():
    from tileops.ops.rope.rope import RoPEFwdOp
    from tileops.workloads.rope import RoPEFwdWorkload

    # gptj-6b-prefill
    wl = RoPEFwdWorkload(
        positions_shape=(2048,),
        query_shape=(2048, 4096),
        key_shape=(2048, 4096),
        head_size=256,
        rotary_dim=64,
        max_position_embeddings=2048,
        base=10000.0,
        is_neox_style=False,
        dtype=torch.float16,
        position_dtype=torch.int64,
    )
    op = RoPEFwdOp(
        head_size=256, rotary_dim=64, max_position_embeddings=2048,
        base=10000.0, is_neox_style=False, dtype=torch.float16,
    )
    return op, tuple(wl.gen_inputs()), "main_kernel"


BUILDERS = {"ssd": build_ssd, "paged": build_paged, "rope": build_rope}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True, choices=sorted(BUILDERS))
    ap.add_argument("--out-root", default=None)
    ap.add_argument("--launch-count", type=int, default=1)
    ap.add_argument("--warm-up", type=int, default=1)
    args = ap.parse_args()

    import os

    root = args.out_root or os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")
    out = os.path.join(root, args.case)
    os.makedirs(out, exist_ok=True)

    op, inputs, kernel_name = BUILDERS[args.case]()
    # In-process call: compiles the kernel and binds the dynamic shape so
    # eval_roofline() reports the exact manifest bytes for this call.
    op(*inputs)
    torch.npu.synchronize()

    flops, nbytes = op.eval_roofline()
    latency_ms, out_dir = bench_kernel_msprof(
        op,
        args=inputs,
        kernel_name=kernel_name,
        launch_count=args.launch_count,
        warm_up=args.warm_up,
        output_dir=out,
        keep_output=True,
    )
    print(json.dumps({
        "case": args.case,
        "kernel_name": kernel_name,
        "latency_us": round(latency_ms * 1e3, 4),
        "roofline_flops": flops,
        "model_bytes": nbytes,
        "capture": out_dir,
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
