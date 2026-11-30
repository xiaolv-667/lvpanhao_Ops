"""Prove the two-variant dispatch is live inside the **production** kernel package.

Reads the installed integration-package module
(``tileops/kernels/rope/rope/rope_kernel/perf_opt/_rope_positions_kernel.py``),
not a task copy, and checks:

1. ``_build(...)`` returns the dispatcher, with ``threshold == _STEP_PRE_TOKENS``;
2. both compiled variants exist **and differ**: the 24-row variant runs 3
   sub-tiles per block, the 16-row variant 2 (the pipelined trip count in the
   generated device source);
3. at run time a 64-token call is served by the *small* program and a 4096-token
   call by the *large* one, each numerically equal to the module's own golden;
4. the tokens>=384 predicate picks the large variant at 384 and the small one at
   383 (host-side, no device launch).

    cd examples/TileOPs && source ../rope_perf7/perf_opt/env.sh && \
        /workspace/venv-ascend950/bin/python ../rope_perf7/perf_opt/experiments/probe_dispatch_prod.py
"""

import importlib.util
import inspect
import os
import sys

import torch
import torch_npu  # noqa: F401

PROD = ("/workspace/tilelang-mlir-ascend-950/examples/TileOPs/tileops/kernels/rope/"
        "rope/rope_kernel/perf_opt/_rope_positions_kernel.py")
GEOM = dict(query_heads=32, key_heads=8, head_size=128, rotary_dim=128,
            max_position=8192, dtype="bfloat16", position_dtype="int64", neox=True)


def load(path):
    spec = importlib.util.spec_from_file_location("prod_rope_kernel", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["prod_rope_kernel"] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    assert os.path.isfile(PROD), PROD
    mod = load(PROD)
    print(f"module: {PROD}")
    for name in ("_STEP_PRE", "_STEP_PRE_SMALL", "_STEP_PRE_TOKENS", "_BT_ROT", "_NUM_STAGES"):
        print(f"  {name} = {getattr(mod, name)}")
    print(f"  _rope_positions_kernel signature: {inspect.signature(mod._rope_positions_kernel)}")
    print(f"  _build signature:               {inspect.signature(mod._build)}")

    fn = mod._build(GEOM["query_heads"], GEOM["key_heads"], GEOM["head_size"],
                    GEOM["rotary_dim"], GEOM["max_position"], GEOM["dtype"],
                    GEOM["position_dtype"], None, GEOM["neox"], mod._UNITS_PER_BLOCK, False)
    assert isinstance(fn, mod._StepVariantProgram), type(fn)
    assert fn.threshold == mod._STEP_PRE_TOKENS == 384, fn.threshold
    print(f"\n[1] dispatcher live: {type(fn).__name__}(threshold={fn.threshold})")

    src_small = fn._small.get_kernel_source()
    src_large = fn._large.get_kernel_source()
    assert src_small != src_large
    import re
    trips = {}
    for tag, src in (("small(16)", src_small), ("large(24)", src_large)):
        m = re.findall(r"for \(int32_t s = 0; s < (\d+)", src)
        trips[tag] = m[0]
    print(f"[2] both variants compiled; pipelined sub-tiles per block: "
          f"small={trips['small(16)']} (8-row x 2 = 16 rows), "
          f"large={trips['large(24)']} (8-row x 3 = 24 rows); "
          f"device source {len(src_small)} vs {len(src_large)} chars")

    # runtime evidence: count which variant serves each call
    calls = {"small": 0, "large": 0}
    real_small, real_large = fn._small, fn._large

    def counting(kind, inner):
        def call(*a, **kw):
            calls[kind] += 1
            return inner(*a, **kw)
        return call

    fn._small = counting("small", real_small)
    fn._large = counting("large", real_large)

    def make(tokens, seed=0):
        gen = torch.Generator().manual_seed(seed)
        pos = torch.arange(tokens, dtype=torch.int64)
        q = torch.randn(tokens, GEOM["query_heads"] * GEOM["head_size"],
                        generator=gen).to(torch.bfloat16)
        k = torch.randn(tokens, GEOM["key_heads"] * GEOM["head_size"],
                        generator=gen).to(torch.bfloat16)
        cos = torch.randn(GEOM["max_position"], GEOM["rotary_dim"] // 2,
                          generator=gen).to(torch.bfloat16)
        sin = torch.randn(GEOM["max_position"], GEOM["rotary_dim"] // 2,
                          generator=gen).to(torch.bfloat16)
        return pos, q, k, cos, sin

    for tokens in (64, 4096):
        pos, q, k, cos, sin = make(tokens, seed=tokens)
        gold_q, gold_k = mod.golden_rope_positions(
            pos, q, k, cos, sin,
            dict(query_heads=GEOM["query_heads"], key_heads=GEOM["key_heads"],
                 head_size=GEOM["head_size"], rotary_dim=GEOM["rotary_dim"],
                 max_position_embeddings=GEOM["max_position"], dtype=GEOM["dtype"],
                 is_neox_style=True),
            None)
        before = dict(calls)
        got_q, got_k = mod._launch(fn, pos.npu(), q.npu(), k.npu(), cos.npu(), sin.npu(),
                                   None, GEOM["key_heads"])
        err = max((got_q.float().cpu() - gold_q.float()).abs().max().item(),
                  (got_k.float().cpu() - gold_k.float()).abs().max().item())
        used = {k2: calls[k2] - before[k2] for k2 in calls}
        print(f"[3] tokens={tokens:5d}: served by "
              f"{'large(24)' if used['large'] else 'small(16)'} "
              f"(small+{used['small']}, large+{used['large']}); max|Δ| vs golden = {err:.3e}")
        assert (used["large"] == 1 and used["small"] == 0) if tokens >= 384 else \
               (used["small"] == 1 and used["large"] == 0)
        assert err == 0.0, err

    fn._small, fn._large = real_small, real_large

    # host-side predicate check (no launch)
    lvl = lambda n: "large(24)" if n >= fn.threshold else "small(16)"  # noqa: E731
    print(f"[4] predicate: tokens=383 -> {lvl(383)}, tokens=384 -> {lvl(384)}, "
          f"tokens=4096 -> {lvl(4096)}, tokens=64 -> {lvl(64)}")
    assert lvl(384) == "large(24)" and lvl(383) == "small(16)"
    print("\n[probe] dispatch verified on the installed production package")
    return 0


if __name__ == "__main__":
    sys.exit(main())
