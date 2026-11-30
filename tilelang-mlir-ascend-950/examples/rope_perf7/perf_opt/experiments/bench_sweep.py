"""Token-count sweep for the two 16-bit NeoX row-step variants (round 7b).

The dispatch threshold is decided from measurements, not from a guess: this
script measures one variant at an arbitrary token count with the **production
capture window** (msopprof ``--launch-count=10 --warm-up=5``, median of the 10
captured ``Task Duration(us)``), on the llama3-8b geometry (32 q heads / 8 k
heads / head_size 128 / rotary 128 / NeoX / bf16 / max_position 8192).

    python perf_opt/experiments/bench_sweep.py --module perf_opt/RoPEFwdOp_var16.py \
        --tokens 256 --reps 2
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from msprof_util import run_capture  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PERF = os.path.dirname(HERE)
TASK = os.path.dirname(PERF)

# llama3-8b geometry (the manifest workload's head layout, arbitrary token count)
GEOM = dict(query_heads=32, key_heads=8, head_size=128, rotary_dim=128,
            max_position=8192, dtype="bfloat16", position_dtype="int64",
            neox=True)

CHILD = r'''
import importlib.util, sys, torch, torch_npu
torch.npu.set_device(0)
torch.manual_seed(0)
path, tokens, nlaunch = {path!r}, {tokens!r}, {nlaunch!r}
spec = importlib.util.spec_from_file_location("variant_mod", path)
mod = importlib.util.module_from_spec(spec)
sys.modules["variant_mod"] = mod
spec.loader.exec_module(mod)
g = {geom!r}
pos = torch.arange(tokens, dtype=torch.int64)
query = torch.randn(tokens, g["query_heads"] * g["head_size"], dtype=torch.float32).to(torch.bfloat16)
key = torch.randn(tokens, g["key_heads"] * g["head_size"], dtype=torch.float32).to(torch.bfloat16)
cos = torch.randn(g["max_position"], g["rotary_dim"] // 2, dtype=torch.float32).to(torch.bfloat16)
sin = torch.randn(g["max_position"], g["rotary_dim"] // 2, dtype=torch.float32).to(torch.bfloat16)
pos, query, key, cos, sin = pos.npu(), query.npu(), key.npu(), cos.npu(), sin.npu()
fn = mod._build(g["query_heads"], g["key_heads"], g["head_size"], g["rotary_dim"],
                g["max_position"], g["dtype"], g["position_dtype"], None, g["neox"],
                mod._UNITS_PER_BLOCK, False)
torch.npu.synchronize()
for _ in range(nlaunch):
    fn(pos, query, key, cos, sin)
torch.npu.synchronize()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--launch-count", type=int, default=10)
    ap.add_argument("--warm-up", type=int, default=5)
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()

    module = os.path.abspath(args.module)
    out_dir = os.path.join(PERF, "profiles", "sweep", f"{args.tag}_t{args.tokens}")
    os.makedirs(os.path.dirname(out_dir), exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="rope_sweep_", dir=os.environ.get("TMPDIR", "/tmp"))
    script = os.path.join(tmp, "run.py")
    with open(script, "w") as f:
        f.write(CHILD.format(path=module, tokens=args.tokens,
                             nlaunch=args.warm_up + args.launch_count, geom=GEOM))
    med = []
    for rep in range(args.reps):
        res = run_capture(script, f"{out_dir}_r{rep}", metrics="Roofline",
                          launch_count=args.launch_count, warm_up=args.warm_up)
        med.append(res["median_us"])
    med.sort()
    summary = {"tag": args.tag, "module": os.path.basename(module),
               "tokens": args.tokens, "medians": med,
               "median_us": med[len(med) // 2]}
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
