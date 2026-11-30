"""Non-silent acceptance of one *candidate* kernel module at the real head count.

``check_nonsilent.py`` calls the active production op; this variant loads an
arbitrary kernel module (the Stage 4 candidate/final file) through the same
``mla_bwd_case`` call sequence, so the per-request / per-head coverage can be
checked before the wrapper's switch block is flipped (which this stage must not
touch).  Same checks as the production script:

* ds-v3-8x4k at H=128, request 0..7: dk/dv non-zero on every (row, head) cell,
  dq non-zero on all but at most H single-key rows;
* tail-slab heads 96/112/126/127 non-zero;
* the launch plan still satisfies ``blocks == useful`` / ``idle == 0``.

Usage (cwd examples/TileOPs):
    python ../mla_varlen_bwd_perf5/perf_opt/check_nonsilent_impl.py \
        --impl ../mla_varlen_bwd_perf5/perf_opt/MLAVarlenBwdOp.py \
        --inputs /workspace/mla_bwd_opt/inputs/ds-v3-8x4k-bfloat16.pt
"""

import argparse
import sys
from pathlib import Path

import torch
import torch_npu  # noqa: F401

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mla_bwd_case import INPUT_KEYS, load_impl, run_module_call  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--impl", required=True)
    parser.add_argument("--inputs", default="/workspace/mla_bwd_opt/inputs/ds-v3-8x4k-bfloat16.pt")
    args = parser.parse_args()

    torch.npu.set_device(0)
    payload = torch.load(args.inputs, weights_only=False)
    kwargs = dict(payload["_meta"]["kwargs"])
    kwargs["dtype"] = getattr(torch, kwargs["dtype"].split(".")[-1])
    tensors = {key: payload[key].to("npu") for key in INPUT_KEYS}
    heads = kwargs["heads"]

    kind, impl = load_impl(args.impl)
    dq, dk, dv = run_module_call(impl, kwargs, tensors)
    torch.npu.synchronize()

    import importlib
    helpers = importlib.import_module(
        "tileops.kernels.attention.mla_varlen_bwd.mla_varlen_bwd_kernel.perf_opt._bwd_kernel"
    )
    plan = helpers.plan_launch(len(kwargs["q_lens"]), int(tensors["k"].shape[0]), heads)
    print(f"impl={args.impl} H={heads} plan: tiles={plan.tiles} slab={plan.slab} "
          f"launches={len(plan.launches)} max_grid={plan.max_grid} "
          f"blocks={plan.total_blocks} useful={plan.useful_blocks} idle={plan.idle_blocks}")

    cu = tensors["cu_q"].tolist()
    fails = []
    print("request |      rows | dq nonzero | dk nonzero | dv nonzero | zero heads")
    for b in range(len(kwargs["q_lens"])):
        lo, hi = cu[b], cu[b + 1]
        row_nz = (dq[lo:hi].float().abs().sum(-1) > 0)
        nz_dq = int(row_nz.sum())
        dq_zero_heads = [h for h in range(heads)
                         if float(dq[lo:hi, h].float().abs().sum()) == 0.0]
        nz_dk = int((dk[lo:hi].float().abs().sum(-1) > 0).sum())
        nz_dv = int((dv[lo:hi].float().abs().sum(-1) > 0).sum())
        zero_heads = [h for h in range(heads)
                      if float(dk[lo:hi, h].float().abs().sum()) == 0.0
                      or float(dv[lo:hi, h].float().abs().sum()) == 0.0]
        zero_heads += [("dq", h) for h in dq_zero_heads]
        print(f"{b:7d} | {hi - lo:9d} | {nz_dq:10d} | {nz_dk:10d} | {nz_dv:10d} | "
              f"{zero_heads if zero_heads else '[]'}")
        cells = (hi - lo) * heads
        if (zero_heads or nz_dk != cells or nz_dv != cells or nz_dq < cells - heads):
            fails.append(b)
    tail = [h for h in (96, 112, 126, 127)
            if float(dk[:, h].float().abs().sum()) > 0
            and float(dv[:, h].float().abs().sum()) > 0]
    print(f"tail-slab heads non-zero: {tail} (expect all of [96, 112, 126, 127])")
    if len(tail) != 4:
        fails.append("tail-slab")
    if plan.idle_blocks != 0 or plan.total_blocks != plan.useful_blocks:
        fails.append("plan")
    print(f"[{'NONSILENT_PASS' if not fails else 'NONSILENT_FAIL'}] failing: {fails or 'none'}")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
