"""Generate a Stage 4 variant module from the round-0 kernel + the new section.

The variant is a *self-contained* module (golden + kernel + layered tests), i.e.
exactly the deliverable shape: the round-0 file's head and test half are kept
verbatim and only the kernel section is replaced with
``perf_opt/_kernel_section.py`` plus the knob values this variant sets.

    python perf_opt/experiments/make_variant.py --name round1_m2 --clamp \\
        --slot-dma --rows-policy balanced

Knobs (defaults = round-0 behaviour, so ``--name x`` with no flags reproduces
the round-0 program):
    --clamp / --no-clamp        clamp to +-448 before the e4m3 cast
    --slot-dma / --no-slot-dma  stage the block's slots with one descriptor
    --hoist / --no-hoist        issue both K and V loads before converting
    --rows-policy base|balanced quantised row-tile policy
"""

import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PERF_OPT = os.path.dirname(HERE)
BASE = os.path.join(PERF_OPT, "PagedKVCacheWriteFwdOp_round0_base.py")
SECTION = os.path.join(PERF_OPT, "_kernel_section.py")
SECTION_PIPE = os.path.join(PERF_OPT, "_kernel_section_pipe.py")
KNOB_ANCHOR = "_FP8_MAX = 448.0\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--clamp", dest="clamp", action="store_true", default=True)
    ap.add_argument("--no-clamp", dest="clamp", action="store_false")
    ap.add_argument("--slot-dma", dest="slot_dma", action="store_true", default=False)
    ap.add_argument("--no-slot-dma", dest="slot_dma", action="store_false")
    ap.add_argument("--hoist", dest="hoist", action="store_true", default=False)
    ap.add_argument("--no-hoist", dest="hoist", action="store_false")
    ap.add_argument("--clamp-mode", default="torch", choices=["torch", "minmax1", "minmax2", "minmax_nan"])
    ap.add_argument("--conv", default="div", choices=["div", "mul", "castonly"])
    ap.add_argument("--store", default="dma", choices=["dma", "fixedslot", "none"])
    ap.add_argument("--pipe", action="store_true", default=False)
    ap.add_argument("--sub", type=int, default=8)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--fullguard", dest="fullguard", action="store_true",
                    default=False)
    ap.add_argument("--interleave", dest="interleave", action="store_true",
                    default=False)
    ap.add_argument("--drain", default="flag", choices=["flag", "subtile"])
    ap.add_argument("--rows-policy", default="base", choices=["base", "balanced", "snap"])
    args = ap.parse_args()

    base = open(BASE).read()
    start = base.index("# ---------------------------------------------------------------------------\n"
                       "# 2. Kernel")
    end = base.index("# 3. Launch + exact comparison of both page pools")
    section = open(SECTION_PIPE if args.pipe else SECTION).read()
    knobs = (
        f"_K_CLAMP = {args.clamp}\n"
        f"_K_SLOT_DMA = {args.slot_dma}\n"
        f"_K_HOIST = {args.hoist}\n"
        f"_K_INTERLEAVE = {args.interleave}\n"
        f"_K_THREADS = {args.threads}\n"
        f"_K_FULLGUARD = {args.fullguard}\n"
        f'_K_ROWS_POLICY = "{args.rows_policy}"\n'
        f'_K_CLAMP_MODE = "{args.clamp_mode}"\n'
        f'_K_CONV = "{args.conv}"\n'
        f'_K_STORE = "{args.store}"\n'
        f"_K_PIPE = {args.pipe}\n"
        f"_K_SUB = {args.sub}\n"
        f'_K_DRAIN = "{args.drain}"\n'
        "_VECTOR_CORES = 56  # Ascend950PR_9579 vector cores (statectl platform)\n"
        "_FP8_MAX_ROWS = 64  # single-buffered: rows x cols x (2+1) B x 2 pools <= 196 KB\n"
        "_FP8_MAX_ROWS_PIPE = 128  # pipelined: UB is sized by the sub-tile, not rows\n"
    )
    head = base[:start].replace(KNOB_ANCHOR, KNOB_ANCHOR + knobs)
    assert knobs in head, "knob anchor not found"
    out = head + section + "\n" + base[end:]
    # the module docstring still describes round 0; note the variant instead
    out = out.replace(
        '"""Paged KV cache write (ascend) -- Stage 4 tuned, round 2 (perf_opt).',
        f'"""Paged KV cache write (ascend) -- Stage 4 variant {args.name}.',
        1,
    )
    path = os.path.join(PERF_OPT, f"PagedKVCacheWriteFwdOp_{args.name}.py")
    with open(path, "w") as f:
        f.write(out)
    print(f"{path}  clamp={args.clamp} slot_dma={args.slot_dma} "
          f"hoist={args.hoist} rows_policy={args.rows_policy}")


if __name__ == "__main__":
    main()
