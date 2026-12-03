"""Bit-exactness gate on the **production path** after adoption.

Compares the deployed op (op -> wrapper -> kernel, i.e. exactly what the benchmark
dispatches to) against the pre-adoption kernel
(``history_version/ChainSpeculativeSamplingFwdOp_pre_simd.py``, sha 5978c174…)
loaded as a module, on the same inputs.  ``output_token_ids`` and
``num_accepted`` must agree bit for bit on all 26 cases, and ``num_accepted``
must agree with the torch reference.

Usage (cwd = examples/TileOPs, after sourcing env-950pr.sh):

  python verify_exact_prod.py [--only substr]
"""

import argparse
import hashlib
import importlib.util
import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "TileOPs"))

import torch  # noqa: E402
import torch_npu  # noqa: F401,E402

BASE = Path(
    "/workspace/tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/sampling/"
    "chain_speculative_sampling/chain_speculative_sampling_kernel/history_version/"
    "ChainSpeculativeSamplingFwdOp_pre_simd.py"
)
CASES = [
    ("smoke (2,2,64)", 2, 2, 64, 11, "random", False),
    ("(4,3,64)", 4, 3, 64, 12, "random", False),
    ("all accepted (4,3,64)", 4, 3, 64, 13, "all_accepted", False),
    ("reject first (4,3,64)", 4, 3, 64, 14, "reject_first", False),
    ("reject mid (4,5,64)", 4, 5, 64, 15, "reject_mid", False),
    ("B=1 (1,2,64)", 1, 2, 64, 16, "random", False),
    ("llama-8b-b16-n4", 16, 4, 128256, 21, "random", False),
    ("llama-8b-b64-n4", 64, 4, 128256, 22, "random", False),
    ("ds-v3-mtp-n1", 64, 1, 129280, 23, "random", False),
    ("ds-v3-mtp-n3", 64, 3, 129280, 24, "random", False),
    ("qwen3-235b-eagle-n5", 32, 5, 151936, 25, "random", False),
    ("llama-8b-b17-n8", 17, 8, 128256, 26, "random", False),
    ("llama2-7b-b256-n1", 256, 1, 32000, 27, "random", False),
    ("V not a multiple of 4 (8,3,4099)", 8, 3, 4099, 31, "random", False),
    ("19 tiles (2,3,151936)", 2, 3, 151936, 32, "random", False),
    ("per-core 6 rows (300,3,32000)", 300, 3, 32000, 33, "random", False),
    ("N=600 (4,600,64)", 4, 600, 64, 34, "random", False),
    ("V one tile (16,2,8192)", 16, 2, 8192, 35, "random", False),
    ("V past a tile (16,2,8193)", 16, 2, 8193, 36, "random", False),
    ("all accepted big V (2,4,32000)", 2, 4, 32000, 44, "all_accepted", False),
    ("zero residual (4,3,64)", 4, 3, 64, 55, "zero_residual", False),
    ("shifted (2,2,64)", 2, 2, 64, 51, "random", True),
    ("shifted odd V (3,3,4099)", 3, 3, 4099, 52, "random", True),
    ("one-token V (4,2,1)", 4, 2, 1, 53, "random", False),
    ("B=256 N=3 (256,3,32000)", 256, 3, 32000, 41, "random", False),
    ("all rejected (64,3,129280)", 64, 3, 129280, 61, "all_rejected", False),
]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    import tileops.kernels.sampling.chain_speculative_sampling.chain_speculative_sampling as w
    from tileops.ops.sampling.chain_speculative_sampling import ChainSpeculativeSamplingFwdOp

    fn = w._chain_speculative_sampling_kernel
    inner = getattr(fn, "__wrapped__", fn)
    src = inspect.getsourcefile(inner)
    print("op path factory source:", src)
    print("op path sha256       :", hashlib.sha256(open(src, "rb").read()).hexdigest())

    base = load(BASE, "chain_base_pre_simd")
    producer = load(HERE / "ChainSpeculativeSamplingFwdOp.py", "chain_input_gen")
    op = ChainSpeculativeSamplingFwdOp()

    failures = 0
    for name, batch, num_draft, vocab, gen_seed, mode, shift in CASES:
        if args.only and args.only not in name:
            continue
        draft, ids, target, seed, offset = producer._make_inputs(
            batch, num_draft, vocab, gen_seed, mode)
        if shift:
            dd, dt = producer._shifted_views(draft, target, "npu")
        else:
            dd, dt = draft.to("npu"), target.to("npu")
        di, ds, do = ids.to("npu"), seed.to("npu"), offset.to("npu")
        torch.npu.synchronize()
        # reference: the pre-adoption kernel, same inputs
        bt = torch.empty(batch, num_draft + 1, dtype=torch.int32, device="npu")
        ba = torch.empty(batch, dtype=torch.int32, device="npu")
        base._chain_speculative_sampling_kernel(batch, num_draft, vocab)(
            dd.contiguous().view(-1), di.contiguous().view(-1), dt.contiguous().view(-1),
            ds.view(torch.int32).reshape(-1), do.view(torch.int32).reshape(-1),
            bt.view(-1), ba.view(-1))
        torch.npu.synchronize()
        # production path: op -> wrapper -> deployed kernel
        gt, ga = op(dd, di, dt, ds, do)
        torch.npu.synchronize()
        bt, ba, gt, ga = bt.cpu(), ba.cpu(), gt.cpu(), ga.cpu()
        ref_tok, ref_acc = producer.golden_chain_speculative_sampling(
            draft, ids, target, seed, offset)
        tok_diff = int((gt != bt).sum())
        acc_diff = int((ga != ba).sum())
        ref_diff = int((ga != ref_acc).sum())
        ok = tok_diff == 0 and acc_diff == 0 and ref_diff == 0
        failures += 0 if ok else 1
        print(f"[{'PASS' if ok else 'FAIL'}] {name:34s} tok_diff={tok_diff} "
              f"acc_diff={acc_diff} acc_vs_ref={ref_diff}", flush=True)
    print(f"{'ALL CASES BIT-EXACT' if not failures else f'{failures} CASE(S) FAILED'}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
