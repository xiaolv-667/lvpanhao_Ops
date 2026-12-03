"""Bit-exactness probe for the fold kernel alone (fast iteration, no chain/locate).

Builds ``_build_fold_dma`` in both spellings (``fold_simd=0`` and ``1``) for one
shape, runs both on the same inputs and requires the ``tile_sum`` tensors to be
bit-identical (int32 view).  Also reports the two kernels' launch time with
``--time``.

Usage (cwd = examples/TileOPs, after sourcing env-950pr.sh):
  python probe_fold_simd.py --shape ds-v3-mtp-n3 [--time 20]
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import torch  # noqa: E402
import torch_npu  # noqa: F401,E402

HERE = Path(__file__).resolve().parent

SHAPES = {
    "ds-v3-mtp-n3": (64, 3, 129280),
    "ds-v3-mtp-n1": (64, 1, 129280),
    "qwen3-235b-eagle-n5": (32, 5, 151936),
    "llama-8b-b16-n4": (16, 4, 128256),
    "llama-8b-b17-n8": (17, 8, 128256),
    "llama-8b-b64-n4": (64, 4, 128256),
    "llama2-7b-b256-n1": (256, 1, 32000),
}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=str(HERE / "ChainSpeculativeSamplingFwdOp_round1_A.py"))
    ap.add_argument("--shape", default="ds-v3-mtp-n3")
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--blocks", type=int, default=0)
    args = ap.parse_args()
    mod = load(args.cand, "cand_fold")
    batch, num_draft, vocab = SHAPES[args.shape]
    tile, threads, parts, chunk, _ = mod._plan_split(batch, num_draft, vocab,
                                                     mod._KNOBS.get("parts", 0))
    ntile = -(-vocab // tile)
    total = batch * ntile
    blocks = args.blocks or (
        mod.FOLD_BLOCKS_LARGE if ntile >= mod.FOLD_LARGE_MIN_NTILE else mod.FOLD_BLOCKS_SMALL)
    blocks = min(blocks, total)
    print(f"{args.shape} B={batch} N={num_draft} V={vocab} tile={tile} ntile={ntile} "
          f"per_lane={tile // threads} blocks={blocks}")

    draft, ids, target, seed, offset = mod._make_inputs(batch, num_draft, vocab, 24, "random")
    draft = draft.to("npu")
    target = target.to("npu")
    gen = torch.Generator().manual_seed(7)
    ns = torch.randint(0, num_draft + 1, (batch,), generator=gen).to(torch.int32).npu()

    kerns = {}
    for name, fs in (("simt", 0), ("simd", 1)):
        mod._KNOBS["fold_simd"] = fs
        kerns[name] = mod.tilelang.compile(
            mod._build_fold_dma(batch, num_draft, vocab, tile, threads, blocks,
                                mod._KNOBS.get("fold", "hoist"), fs),
            target="ascend", out_idx=[])
    out = {}
    for name in ("simt", "simd"):
        ts = torch.empty(batch * ntile, dtype=torch.float32, device="npu")
        kerns[name](draft.view(-1), target.view(-1), ns, ts)
        torch.npu.synchronize()
        out[name] = ts.cpu()
    d = (out["simd"].view(torch.int32) != out["simt"].view(torch.int32)).sum().item()
    md = (out["simd"] - out["simt"]).abs().max().item()
    print(f"[{'PASS' if d == 0 else 'FAIL'}] fold tile_sum bit-identical: diff={d} maxabs={md:g}")

    if args.time:
        for name in ("simt", "simd"):
            ts = torch.empty(batch * ntile, dtype=torch.float32, device="npu")
            for _ in range(3):
                kerns[name](draft.view(-1), target.view(-1), ns, ts)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            for _ in range(args.time):
                kerns[name](draft.view(-1), target.view(-1), ns, ts)
            torch.npu.synchronize()
            print(f"  {name}: {(time.perf_counter() - t0) / args.time * 1e6:.2f} us/launch "
                  f"(wall, incl. host)")
    return 0 if d == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
