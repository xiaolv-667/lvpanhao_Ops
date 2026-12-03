"""Full semantic check for a MoEPermuteAlignFwdOp variant (beyond the project L0).

Why this exists: `tests/ops/test_moe_permute_align.py` compares ``sorted_token_ids``
only inside each expert's routed slots; the padded tail past
``num_tokens_post_pad`` is deliberately not compared.  A change to the sentinel
fill (the r1_m1 candidate replaces ``T.fill`` with a SIMT store) is therefore
invisible to L0, so this script adds the missing assertion:

  * ``num_tokens_post_pad`` exact,
  * ``expert_ids[:total//B]`` exact, ``expert_ids[total//B:]`` outside ``[0, E)``,
  * routed slots route-equivalent (same test key as the project's L0),
  * **``sorted_token_ids[total:]`` is entirely ``numel`` -- the op contract's
    padding**, checked at full length.

Usage (cwd = examples/TileOPs):
    python <this file> --variant <path.py> [--baseline <path.py>]
"""

import argparse
import importlib
import os
import sys

import torch
import torch_npu  # noqa: F401

sys.path.insert(0, os.getcwd())

from tileops.workloads.moe import MoEPermuteAlignWorkload, ref_permute_align  # noqa: E402

LABELS = [
    ("kimi-k2-t1", 1, 384), ("kimi-k2-t32", 32, 384),
    ("kimi-k2-t512", 512, 384), ("kimi-k2-t4096", 4096, 384),
    ("ds-v3-t1", 1, 256), ("ds-v3-t32", 32, 256),
    ("ds-v3-t512", 512, 256), ("ds-v3-t4096", 4096, 256),
    ("qwen3-235b-t1", 1, 128), ("qwen3-235b-t32", 32, 128),
    ("qwen3-235b-t512", 512, 128), ("qwen3-235b-t4096", 4096, 128),
]
TOP_K = 8
B = 64
WRAPPER = "tileops.kernels.moe.moe_permute_align.moe_permute_align"


def load_module(path, alias):
    import importlib.util

    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


def install(mod):
    w = importlib.import_module(WRAPPER)
    for name in ("_make_align_kernel", "_make_scatter_kernel", "_make_small_batch_kernel"):
        setattr(w, name, getattr(mod, name))
        w.MoEPermuteAlignKernel.__init__.__globals__[name] = getattr(mod, name)


def routed_slots(flat, numel, E, B):
    flat = flat.flatten()
    counts = torch.bincount(flat.cpu(), minlength=E)
    padded = ((counts + B - 1) // B) * B
    starts = torch.cat([torch.zeros(1, dtype=torch.long), padded.cumsum(0)])[:E]
    rank = torch.zeros(numel, dtype=torch.long)
    seen = torch.zeros(E, dtype=torch.long)
    for i in range(numel):
        e = int(flat[i])
        rank[i] = starts[e] + seen[e]
        seen[e] += 1
    return rank


def check(label, tokens, E, variant_mod):
    install(variant_mod)
    from tileops.ops.moe.permute_align import MoEPermuteAlignFwdOp

    numel = tokens * TOP_K
    test = MoEPermuteAlignWorkload(tokens, TOP_K, E, B, torch.int32)
    (flat,) = test.gen_inputs()
    op = MoEPermuteAlignFwdOp(num_experts=E, block_size=B)
    got_sorted, got_experts, got_n = op(flat)
    ref_sorted, ref_experts, ref_n = ref_permute_align(flat, B, E)

    problems = []
    if not torch.equal(got_n.cpu(), ref_n.cpu()):
        problems.append(f"num_tokens_post_pad {got_n.tolist()} != {ref_n.tolist()}")
        return label, problems
    total = int(ref_n.item())
    blocks = total // B

    if not torch.equal(got_experts.cpu()[:blocks], ref_experts.cpu()[:blocks]):
        problems.append("expert_ids prefix differs")
    tail = got_experts.cpu()[blocks:]
    if not ((tail < 0) | (tail >= E)).all():
        problems.append("expert_ids tail names a real expert")

    slots = routed_slots(flat, numel, E, B)
    gs = got_sorted.cpu()
    # Every routed slot must hold one distinct route index, each exactly once.
    have = torch.sort(gs[slots]).values
    want = torch.arange(numel, dtype=have.dtype)
    if not torch.equal(have, want):
        problems.append("routed slots do not hold a permutation of the route indices")

    # The assertion the project test does not make:
    pad_tail = gs[total:]
    if pad_tail.numel() and not torch.equal(pad_tail, torch.full_like(pad_tail, numel)):
        bad = int((pad_tail != numel).sum())
        problems.append(f"padded sentinel tail wrong at {bad}/{pad_tail.numel()} entries")

    return label, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--labels", default="")
    args = ap.parse_args()

    want = {s for s in args.labels.split(",") if s}
    mod = load_module(os.path.abspath(args.variant), "moe_check_variant")
    bad = 0
    for label, tokens, E in LABELS:
        if want and label not in want:
            continue
        name, problems = check(label, tokens, E, mod)
        if problems:
            bad += 1
            print(f"FAIL {name}: " + "; ".join(problems))
        else:
            print(f"ok   {name}")
    print(f"{'ALL PASS' if bad == 0 else f'{bad} FAILURES'}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
